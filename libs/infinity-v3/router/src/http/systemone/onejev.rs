//! OneJev's qev-labels-v2 text/image protocol, using the shared decision queue.
mod prefix;

use super::super::result_value::{AnswerError, ResultValue};
use super::*;
use infinity_v3_core::{
    chat::ChatProcessor,
    input::{ContentPart, ImageDetail, MessageContent, MessageRole},
    multimodal::{
        image_positions, Gemma4ImageProcessor, PreparedGemmaImages, PreparedQwenImages,
        Qwen3VlProcessor,
    },
};

const SYSTEM: &str = "Apply the question to the state. Choose exactly one of the listed options. Respond with only its uppercase letter, with no explanation or reasoning.";
const SPLIT_LABELS: &[&str] = &[
    "BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ", "GJ", "GK", "GQ",
    "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ",
];

enum OnejevImages {
    Qwen(Qwen3VlProcessor),
    Gemma(Gemma4ImageProcessor),
    Unsupported(&'static str),
}

pub(super) enum OnejevPreparedImages {
    Qwen(PreparedQwenImages),
    Gemma(PreparedGemmaImages),
}

pub struct Onejev {
    tokenizer: Tokenizer,
    chat: ChatProcessor,
    codes: Vec<String>,
    token_ids: Vec<u32>,
    max_input_length: usize,
    images: Option<OnejevImages>,
    block_attention: bool,
    reuse_prefix: bool,
}

impl Onejev {
    pub(super) fn load(
        path: &Path,
        mut tokenizer: Tokenizer,
        max_input_length: usize,
    ) -> anyhow::Result<Self> {
        let block_attention = infinity_v3_backend::block_attention_config::block_attention(path)
            .map_err(anyhow::Error::msg)?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let chat = ChatProcessor::load(path)
            .map_err(anyhow::Error::msg)?
            .ok_or_else(|| anyhow::anyhow!("OneJev requires the checkpoint's chat template"))?;
        let mut codes = (b'A'..=b'Z')
            .map(|c| (c as char).to_string())
            .chain(
                (b'A'..=b'Z')
                    .flat_map(|a| (b'A'..=b'Z').map(move |b| format!("{}{}", a as char, b as char)))
                    .filter(|s| !SPLIT_LABELS.contains(&s.as_str())),
            )
            .take(256)
            .collect::<Vec<_>>();
        let ids = codes
            .iter()
            .map(|code| {
                let encoded = tokenizer
                    .encode(code.as_str(), false)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                Ok(
                    if encoded.len() == 1
                        && tokenizer
                            .decode(encoded.get_ids(), false)
                            .map_err(|e| anyhow::anyhow!(e.to_string()))?
                            == *code
                    {
                        Some(encoded.get_ids()[0])
                    } else {
                        None
                    },
                )
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        anyhow::ensure!(
            ids[..26].iter().all(Option::is_some),
            "OneJev requires single-token A-Z answer labels"
        );
        if ids.iter().any(Option::is_none) {
            codes.truncate(26);
        }
        let token_ids = ids
            .into_iter()
            .take(codes.len())
            .map(Option::unwrap)
            .collect();
        let reuse_prefix = prefix::supported(&tokenizer);
        Ok(Self {
            tokenizer,
            chat,
            codes,
            token_ids,
            max_input_length,
            images: None,
            block_attention,
            reuse_prefix,
        })
    }

    pub(super) fn with_images(
        mut self,
        path: &Path,
        config: infinity_v3_core::multimodal::MultimodalConfig,
    ) -> anyhow::Result<Self> {
        let model: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        let family = model["model_type"]
            .as_str()
            .or_else(|| model["text_config"]["model_type"].as_str())
            .unwrap_or_default();
        let vision = model["vision_config"].is_object();
        if matches!(family, "gemma4" | "gemma4_text" | "gemma4_unified") {
            self.images = if vision && path.join("processor_config.json").exists() {
                Some(OnejevImages::Gemma(
                    Gemma4ImageProcessor::load(path, config)
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?,
                ))
            } else {
                Some(OnejevImages::Unsupported("Gemma4"))
            };
            return Ok(self);
        }
        if !vision
            || !(path.join("processor_config.json").exists()
                || path.join("preprocessor_config.json").exists())
        {
            return Ok(self);
        }
        if !family.starts_with("qwen3_5") {
            self.images = Some(OnejevImages::Unsupported("this model"));
            return Ok(self);
        }
        self.images = Some(OnejevImages::Qwen(
            Qwen3VlProcessor::load_images_only(
                path,
                self.tokenizer.clone(),
                self.max_input_length,
                config,
            )
            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
        ));
        Ok(self)
    }

    fn image_marker(&self) -> Option<&'static str> {
        match &self.images {
            Some(OnejevImages::Gemma(_)) => Some("<|image|>"),
            Some(OnejevImages::Unsupported(_)) => None,
            // Preparation-only callers without a loaded processor keep the
            // historical Qwen marker; requests are gated by image_sources.
            Some(OnejevImages::Qwen(_)) | None => {
                Some("<|vision_start|><|image_pad|><|vision_end|>")
            }
        }
    }

    pub(super) fn max_images(&self) -> usize {
        match &self.images {
            Some(OnejevImages::Qwen(images)) => images.max_images(),
            Some(OnejevImages::Gemma(images)) => images.max_images(),
            Some(OnejevImages::Unsupported(_)) | None => 0,
        }
    }

    pub(super) fn unsupported_images(&self) -> Option<&'static str> {
        match &self.images {
            Some(OnejevImages::Unsupported(family)) => Some(*family),
            _ => None,
        }
    }

    pub(super) fn image_sources(
        request: &mut SystemOneRequest,
        max_images: usize,
        unsupported: Option<&str>,
    ) -> Result<Vec<String>, String> {
        let check_text = |text: &str| {
            if text.contains("<image:") || text.contains("<video:") {
                Err("State text must not contain reserved media placeholders".to_string())
            } else {
                Ok(())
            }
        };
        let ModelInput::Messages(state) = &mut request.state else {
            if let ModelInput::Text(text) = &request.state {
                check_text(text)?;
            }
            return Ok(vec![]);
        };
        let mut sources = Vec::new();
        for message in &mut state.messages {
            match &mut message.content {
                MessageContent::Text(text) => check_text(text)?,
                MessageContent::Parts(parts) => {
                    for part in parts {
                        match part {
                            ContentPart::Text { text } => check_text(text)?,
                            ContentPart::ImageUrl { image_url }
                                if matches!(message.role, MessageRole::User) =>
                            {
                                if let Some(family) = unsupported {
                                    return Err(format!(
                                        "OneJev image inputs are unsupported for {family}"
                                    ));
                                }
                                if !matches!(image_url.detail, None | Some(ImageDetail::Auto)) {
                                    return Err(
                                        "OneJev image detail must be auto or omitted".into()
                                    );
                                }
                                if sources.len() >= max_images {
                                    return Err(format!(
                                        "OneJev supports at most {max_images} images per request"
                                    ));
                                }
                                let placeholder = format!("<image:{}>", sources.len() + 1);
                                sources.push(std::mem::replace(&mut image_url.url, placeholder));
                            }
                            _ => return Err("OneJev supports user images and text only".into()),
                        }
                    }
                }
            }
        }
        Ok(sources)
    }

    pub(super) async fn prepare_images(
        &self,
        sources: Vec<String>,
    ) -> Result<OnejevPreparedImages, infinity_v3_core::TextEmbeddingsError> {
        match &self.images {
            Some(OnejevImages::Qwen(images)) => images
                .prepare_images(sources, 4096)
                .await
                .map(OnejevPreparedImages::Qwen),
            Some(OnejevImages::Gemma(images)) => images
                .prepare(sources)
                .await
                .map(OnejevPreparedImages::Gemma),
            Some(OnejevImages::Unsupported(family)) => {
                Err(infinity_v3_core::TextEmbeddingsError::Validation(format!(
                    "OneJev image inputs are unsupported for {family}"
                )))
            }
            None => Err(infinity_v3_core::TextEmbeddingsError::Validation(
                "OneJev image processor unavailable".into(),
            )),
        }
    }

    pub(super) fn attach_images(
        &self,
        questions: &mut [Question],
        images: OnejevPreparedImages,
        max_len: Option<usize>,
    ) -> Result<(), String> {
        match images {
            OnejevPreparedImages::Qwen(images) => {
                self.attach_qwen_images(questions, images, max_len)
            }
            OnejevPreparedImages::Gemma(images) => {
                self.attach_gemma_images(questions, images, max_len)
            }
        }
    }

    fn attach_qwen_images(
        &self,
        questions: &mut [Question],
        images: PreparedQwenImages,
        max_len: Option<usize>,
    ) -> Result<(), String> {
        let image_id = self
            .tokenizer
            .token_to_id("<|image_pad|>")
            .ok_or("Missing image token")?;
        let limit = max_len
            .unwrap_or(self.max_input_length)
            .min(self.max_input_length);
        for question in questions {
            let prefix_length = match &question.input {
                DecisionInput::BlockOptionTokens { prefix_length, .. } => Some(*prefix_length),
                _ => None,
            };
            let mut expanded_prefix = None;
            let encoding = &mut question.encoding;
            let mut ids = Vec::new();
            let mut spans = Vec::new();
            let mut patches = images.images.iter();
            for (index, &id) in encoding.input_ids.iter().enumerate() {
                if id == image_id {
                    let image = patches.next().ok_or("Too many image markers")?;
                    spans.push((ids.len(), image.clone()));
                    ids.resize(ids.len() + image.token_count(), image_id);
                } else {
                    ids.push(id);
                }
                if prefix_length == Some(index + 1) {
                    expanded_prefix = Some(ids.len());
                }
            }
            if patches.next().is_some() {
                return Err("Image marker count mismatch".into());
            }
            if ids.len() > limit {
                return Err(
                    "OneJev image prompt exceeds token limit; image spans cannot be truncated"
                        .into(),
                );
            }
            let positions = image_positions(
                ids.len(),
                &spans
                    .iter()
                    .map(|(start, image)| (*start, image.as_ref()))
                    .collect::<Vec<_>>(),
            )?;
            if let DecisionInput::BlockOptionTokens { prefix_length, .. } = &mut question.input {
                *prefix_length = expanded_prefix.ok_or("Invalid OneJev image prefix boundary")?;
            }
            encoding.token_type_ids = vec![0; ids.len()];
            encoding.position_ids = positions[0].clone();
            encoding.input_ids = ids;
            encoding.multimodal = Some(Arc::new(infinity_v3_backend::MultimodalEncoding {
                audios: vec![],
                images: spans,
                position_ids: positions,
                memory: Some(images.memory.clone()),
            }));
        }
        Ok(())
    }

    fn attach_gemma_images(
        &self,
        questions: &mut [Question],
        images: PreparedGemmaImages,
        max_len: Option<usize>,
    ) -> Result<(), String> {
        let image_id = self
            .tokenizer
            .token_to_id("<|image|>")
            .ok_or("Gemma tokenizer is missing image token")?;
        let begin = self
            .tokenizer
            .token_to_id("<|image>")
            .ok_or("Gemma tokenizer is missing image boundary")?;
        let end = self
            .tokenizer
            .token_to_id("<image|>")
            .ok_or("Gemma tokenizer is missing image boundary")?;
        let limit = max_len
            .unwrap_or(self.max_input_length)
            .min(self.max_input_length);
        for question in questions {
            let prefix_length = match &question.input {
                DecisionInput::BlockOptionTokens { prefix_length, .. } => Some(*prefix_length),
                _ => None,
            };
            let mut expanded_prefix = None;
            let encoding = &mut question.encoding;
            let mut ids = Vec::new();
            let mut spans = Vec::new();
            let mut patches = images.images.iter();
            for (index, &id) in encoding.input_ids.iter().enumerate() {
                if id == image_id {
                    let image = patches.next().ok_or("Too many image markers")?;
                    ids.push(begin);
                    spans.push((ids.len(), image.clone()));
                    let end_id = ids
                        .len()
                        .checked_add(image.token_count())
                        .ok_or("Image span overflow")?;
                    ids.resize(end_id, image_id);
                    ids.push(end);
                } else {
                    ids.push(id);
                }
                if prefix_length == Some(index + 1) {
                    expanded_prefix = Some(ids.len());
                }
            }
            if patches.next().is_some() {
                return Err("Image marker count mismatch".into());
            }
            if ids.len() > limit {
                return Err(
                    "OneJev image prompt exceeds token limit; image spans cannot be truncated"
                        .into(),
                );
            }
            if let DecisionInput::BlockOptionTokens { prefix_length, .. } = &mut question.input {
                *prefix_length = expanded_prefix.ok_or("Invalid OneJev image prefix boundary")?;
            }
            let length =
                u32::try_from(ids.len()).map_err(|_| "OneJev prompt exceeds position range")?;
            let positions = (0..length).collect::<Vec<_>>();
            encoding.token_type_ids = vec![0; ids.len()];
            encoding.position_ids = positions.clone();
            encoding.multimodal = Some(Arc::new(infinity_v3_backend::MultimodalEncoding {
                audios: vec![],
                images: spans,
                position_ids: std::array::from_fn(|_| positions.clone()),
                memory: Some(images.memory.clone()),
            }));
            encoding.input_ids = ids;
        }
        Ok(())
    }

    pub(super) fn prepare(&self, request: SystemOneRequest) -> Result<Vec<Question>, String> {
        let mut image_count = 0;
        let state = match request.state {
            ModelInput::Text(text) => text,
            ModelInput::Messages(messages) => {
                if messages.messages.is_empty() {
                    return Err("State messages must not be empty".into());
                }
                for message in &messages.messages {
                    if !matches!(message.role, MessageRole::User | MessageRole::Assistant) {
                        return Err("OneJev state accepts user and assistant roles".into());
                    }
                    if let MessageContent::Parts(parts) = &message.content {
                        for part in parts {
                            match part {
                                ContentPart::Text { .. } => {}
                                ContentPart::ImageUrl { image_url }
                                    if image_url.url == format!("<image:{}>", image_count + 1) =>
                                {
                                    image_count += 1;
                                }
                                _ => {
                                    return Err(
                                        "OneJev image sources must be validated before prompting"
                                            .into(),
                                    )
                                }
                            }
                        }
                    }
                }
                serde_json::to_string_pretty(&messages).map_err(|e| e.to_string())?
            }
        };
        if request.head_max_len.is_some() {
            return Err("head_max_len is specific to Laya".into());
        }
        if request.questions.is_empty() {
            return Err("OneJev requires at least one question".into());
        }
        let limit = request
            .max_len
            .unwrap_or(self.max_input_length)
            .min(self.max_input_length);
        let mut total_options = 0;
        let mut tokenizer = prefix::PromptTokenizer::new(
            &self.tokenizer,
            self.reuse_prefix && request.questions.len() > 1,
        );
        request.questions.into_iter().map(|(id, spec)| {
            let spec = spec.as_object().ok_or("Question must be an object")?;
            if spec.keys().any(|key| !matches!(key.as_str(), "type" | "instructions" | "criteria")) { return Err("OneJev question supports only type, instructions and criteria".into()); }
            let kind = spec.get("type").and_then(Value::as_str).ok_or("Question needs type")?;
            let default = match kind {
                "choice" => "Which option applies to the state?",
                "score" => "Which level describes the state?",
                "noul" => "Is the statement true, or is the answer to the question yes?",
                _ => return Err("Question type must be choice, noul or score".into()),
            };
            let instructions = entry(spec.get("instructions").unwrap_or(&Value::Null))?;
            let instructions = if instructions.is_empty() { default } else { &instructions };
            let criteria = spec.get("criteria").cloned().unwrap_or(Value::Null);
            let (labels, names, descriptions): (Vec<String>, Vec<String>, Vec<String>) = match kind {
                "choice" => {
                    let options = criteria.as_object().ok_or("Choice criteria must be an object")?;
                    let labels = options.keys().cloned().collect::<Vec<_>>();
                    (labels.clone(), labels, options.values().map(entry).collect::<Result<_, _>>()?)
                }
                "score" => {
                    let options = criteria.as_array().ok_or("Score criteria must be an array")?;
                    ((0..options.len()).map(|i| i.to_string()).collect(), (0..options.len()).map(|i| format!("level {i}")).collect(), options.iter().map(entry).collect::<Result<_, _>>()?)
                }
                "noul" => {
                    if !criteria.is_null() && criteria.as_object().is_none_or(|v| !v.is_empty() && (v.len() != 2 || !v.contains_key("true") || !v.contains_key("false"))) { return Err("Noul criteria must be empty or contain exactly false and true".into()); }
                    let descriptions = [("true", "the statement is true / the answer is yes"), ("false", "the statement is false / the answer is no")].into_iter().map(|(key, default)| {
                        match criteria.get(key).filter(|v| !v.is_null()) { Some(value) => entry(value), None => Ok(default.into()) }
                    }).collect::<Result<_, _>>()?;
                    (vec!["false".into(), "true".into()], vec!["yes".into(), "no".into()], descriptions)
                }
                _ => unreachable!(),
            };
            let n = labels.len();
            total_options += n;
            if n == 0 || n > self.codes.len().min(255) || (kind == "score" && n > 10) || total_options > 512 { return Err(format!("OneJev supports 1-{} options per question and 512 per request", self.codes.len().min(255))); }
            let options = self.codes.iter().zip(names.iter().zip(&descriptions)).map(|(code, (name, description))| {
                if description.is_empty() { format!("{code}. {name}") } else { format!("{code}. {name}: {description}") }
            }).collect::<Vec<_>>().join("\n");
            let header = if kind == "score" { "Rate the state:" } else { "Question:" };
            let word = if n <= 26 { "letter" } else { "label" };
            let user = format!("<state>\n{state}\n</state>\n\n{header} {instructions}\n\nOptions:\n{options}\n\nAnswer with one {word}: {}.", self.codes[..n].join(", "));
            if [
                "<|im_start|>",
                "<|im_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
                "<|image>",
                "<|image|>",
                "<image|>",
                "<|audio>",
                "<|audio|>",
                "<audio|>",
                "<|video|>",
            ]
            .iter()
            .any(|token| user.contains(token))
            {
                return Err("State and questions must not contain reserved chat or media tokens".into());
            }
            if instructions.contains("<image:") || options.contains("<image:") || user.contains("<video:") { return Err("Questions must not contain media placeholders".into()); }
            let mut prompt = self.chat.render_decision(SYSTEM, &user)?;
            if image_count > 0 {
                let marker = self
                    .image_marker()
                    .ok_or("OneJev image processor unavailable")?;
                for i in 1..=image_count {
                    prompt = prompt.replace(&format!("<image:{i}>"), marker);
                }
            }
            let boundary = if self.block_attention {
                let suffix = format!("{header} {instructions}\n\nOptions:\n{options}\n\nAnswer with one {word}: {}.", self.codes[..n].join(", "));
                Some(prompt.rfind(&suffix).ok_or("OneJev question missing from rendered template")?)
            } else { None };
            let (ids, prefix_length) = tokenizer.encode(&prompt, boundary)?;
            if self.block_attention && (prefix_length == 0 || prefix_length >= ids.len()) { return Err("Invalid OneJev prefix boundary".into()); }
            if ids.is_empty() || ids.len() > limit { return Err(format!("OneJev prompt has {} tokens, exceeding max_len {limit}; prompts are never truncated", ids.len())); }
            let length = ids.len();
            Ok(Question { id, kind: kind.into(), labels, criteria, compute_chars: prompt.chars().count(),
                encoding: ValidEncoding { multimodal: None, input_ids: ids, token_type_ids: vec![0; length], position_ids: (0..length as u32).collect(), tokens: vec![], offsets: vec![] },
                input: if self.block_attention {
                    DecisionInput::BlockOptionTokens { token_ids: self.token_ids[..n].to_vec(), prefix_length, group: None }
                } else { DecisionInput::OptionTokens { token_ids: self.token_ids[..n].to_vec() } } })
        }).collect()
    }
}

fn entry(value: &Value) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.trim().into()),
        Value::Object(_) | Value::Array(_) => {
            serde_json::to_string_pretty(value).map_err(|e| e.to_string())
        }
        _ => Err("Instructions and criteria must be strings, objects, arrays or null".into()),
    }
}

pub(super) fn answer(
    question: &Question,
    mut output: DecisionOutput,
) -> Result<ResultValue, AnswerError> {
    // OneJev trains A=yes/B=no; the shared answer formatter expects false/true.
    if question.kind == "noul" && output.logits.len() == 2 {
        output.logits.swap(0, 1);
    }
    rune::answer(question, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare_preparation(model: &mut Onejev, request: Value) -> anyhow::Result<()> {
        model.reuse_prefix = true;
        let actual = model
            .prepare(serde_json::from_value(request.clone())?)
            .map_err(anyhow::Error::msg)?;
        model.reuse_prefix = false;
        let expected = model
            .prepare(serde_json::from_value(request)?)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(
            super::input_token_count(&actual),
            super::input_token_count(&expected)
        );
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(
                actual.encoding.input_ids, expected.encoding.input_ids,
                "{}",
                actual.id
            );
            assert_eq!(actual.encoding.position_ids, expected.encoding.position_ids);
            assert_eq!(
                actual.encoding.token_type_ids,
                expected.encoding.token_type_ids
            );
            assert_eq!(actual.compute_chars, expected.compute_chars);
            let block = |q: &Question| match &q.input {
                DecisionInput::BlockOptionTokens {
                    token_ids,
                    prefix_length,
                    group: None,
                } => (token_ids.clone(), *prefix_length),
                _ => panic!("Missing block metadata"),
            };
            assert_eq!(block(actual), block(expected));
        }
        Ok(())
    }

    #[test]
    fn cached_preparation_preserves_prompts_limits_and_image_markers() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("onejev-prefix-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        // A content-dependent template must still be rendered per question.
        std::fs::write(path.join("chat_template.jinja"),
            "{% if 'Rate the state:' in messages[1].content %}Rating!{% endif %}{{ messages[0].content }}\n{{ messages[1].content }}<|im_end|>")?;
        let chat = ChatProcessor::load(&path)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        std::fs::remove_dir_all(&path)?;
        let tokenizer = prefix::tests::tokenizer();
        assert!(prefix::supported(&tokenizer));
        let mut model = Onejev {
            tokenizer,
            chat,
            codes: vec!["A".into(), "B".into()],
            token_ids: vec![1, 2],
            max_input_length: 32768,
            images: None,
            block_attention: true,
            reuse_prefix: true,
        };
        let mut request = json!({"state": "cafe\u{301} 東京\n\nQuestion: yes?", "questions": {
            "noul": {"type":"noul"},
            "choice": {"type":"choice", "criteria":{"one":"first", "two":"second"}},
            "score": {"type":"score", "criteria":["good", "bad"]},
            "last": {"type":"noul", "instructions":"Is the state empty?"}
        }});
        compare_preparation(&mut model, request.clone())?;
        request["state"] = json!({"messages":[{"role":"user", "content":[
            {"type":"text", "text":"Before cafe\u{301}"},
            {"type":"image_url", "image_url":{"url":"https://example.com/image.png"}},
            {"type":"text", "text":"Between 東京"},
            {"type":"image_url", "image_url":{"url":"https://example.com/second.png"}}
        ]}]});
        let mut with_images: SystemOneRequest = serde_json::from_value(request.clone())?;
        assert_eq!(
            Onejev::image_sources(&mut with_images, 2, None)
                .unwrap()
                .len(),
            2
        );
        request["state"] = serde_json::to_value(with_images.state)?;
        compare_preparation(&mut model, request.clone())?;
        for reuse in [true, false] {
            model.reuse_prefix = reuse;
            let prepared = model
                .prepare(serde_json::from_value(request.clone())?)
                .unwrap();
            let max_len = prepared
                .iter()
                .map(|q| q.encoding.input_ids.len())
                .max()
                .unwrap();
            request["max_len"] = json!(max_len);
            assert!(model
                .prepare(serde_json::from_value(request.clone())?)
                .is_ok());
            request["max_len"] = json!(max_len - 1);
            assert!(model
                .prepare(serde_json::from_value(request.clone())?)
                .err()
                .unwrap()
                .contains("never truncated"));
            request.as_object_mut().unwrap().remove("max_len");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires ONEJEV_CHECKPOINT_DIR; verifies and times 13k-state fanout preparation"]
    fn checkpoint_prefix_cache_matches_full_preparation() -> anyhow::Result<()> {
        let path = std::env::var("ONEJEV_CHECKPOINT_DIR")?;
        let tokenizer = Tokenizer::from_file(Path::new(&path).join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let mut model = Onejev::load(Path::new(&path), tokenizer, 32768)?;
        assert!(model.block_attention && model.reuse_prefix);
        for count in [1, 50, 100] {
            let questions: serde_json::Map<String, Value> = (0..count).map(|i| (format!("q{i:03}"), match i % 3 {
                0 => json!({"type":"noul", "instructions":format!("Item {i}: cafe\u{301} 東京 {}", "reference ".repeat(120))}),
                1 => json!({"type":"choice", "criteria":{"one":"first", "two":"second"}}),
                _ => json!({"type":"score", "criteria":["good", "bad"]}),
            })).collect();
            let request = json!({"state":" ledger".repeat(13000), "questions":questions});
            compare_preparation(&mut model, request.clone())?;
            for reuse in [false, true] {
                model.reuse_prefix = reuse;
                let start = std::time::Instant::now();
                for _ in 0..3 {
                    std::hint::black_box(
                        model
                            .prepare(serde_json::from_value(request.clone())?)
                            .map_err(anyhow::Error::msg)?,
                    );
                }
                eprintln!(
                    "{count} questions, reuse={reuse}: {:.2} ms/request",
                    start.elapsed().as_secs_f64() * 1000.0 / 3.0
                );
            }
        }
        Ok(())
    }

    #[test]
    fn empty_noul_criteria_use_defaults_in_mixed_requests() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("onejev-criteria-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("chat_template.jinja"),
            "{{ messages[0].content }}\n{{ messages[1].content }}",
        )?;
        let chat = ChatProcessor::load(&path)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        std::fs::remove_dir_all(&path)?;
        let mut tokenizer = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    ["[UNK]", "A", "B", "yes", "no", "malicious", "legitimate"]
                        .into_iter()
                        .enumerate()
                        .map(|(id, word)| (word.to_owned(), id as u32))
                        .collect(),
                )
                .unk_token("[UNK]".into())
                .build()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?,
        );
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        let model = Onejev {
            tokenizer,
            chat,
            codes: vec!["A".into(), "B".into()],
            token_ids: vec![1, 2],
            max_input_length: 2048,
            images: None,
            block_attention: true,
            reuse_prefix: false,
        };
        let prepare = |criteria: Option<Value>| {
            let mut request = json!({
                "state": "An email asks the reader to enter their password.",
                "questions": {
                    "phishing": {"type": "noul", "instructions": "Is this phishing?"},
                    "category": {"type": "choice", "criteria": {"phishing": "malicious", "safe": "legitimate"}}
                }
            });
            if let Some(criteria) = criteria {
                request["questions"]["phishing"]["criteria"] = criteria;
            }
            model.prepare(serde_json::from_value(request).unwrap())
        };
        let expected = prepare(None).unwrap();
        assert_eq!(expected.len(), 2);
        for criteria in [Value::Null, json!({}), json!({"true": null, "false": null})] {
            let actual = prepare(Some(criteria)).unwrap();
            assert_eq!(actual.len(), 2);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.id, expected.id);
                assert_eq!(actual.encoding.input_ids, expected.encoding.input_ids);
                assert_eq!(actual.compute_chars, expected.compute_chars);
                assert_eq!(actual.labels, expected.labels);
                let block = |question: &Question| match &question.input {
                    DecisionInput::BlockOptionTokens {
                        token_ids,
                        prefix_length,
                        group: None,
                    } => (token_ids.clone(), *prefix_length),
                    _ => panic!("Missing block metadata"),
                };
                assert_eq!(block(actual), block(expected));
            }
        }
        let custom = prepare(Some(json!({"true": "malicious", "false": "legitimate"}))).unwrap();
        assert_ne!(custom[0].encoding.input_ids, expected[0].encoding.input_ids);
        for invalid in [
            json!([]),
            json!(""),
            json!(false),
            json!({"true": "malicious"}),
            json!({"yes": "malicious", "no": "legitimate"}),
            json!({"true": null, "false": null, "other": null}),
        ] {
            assert!(prepare(Some(invalid))
                .err()
                .unwrap()
                .contains("Noul criteria"));
        }
        let mut request = json!({"state":"a".repeat(50_001),"questions":{"q":{"type":"noul"}}});
        assert!(model
            .prepare(serde_json::from_value(request.clone())?)
            .is_ok());
        request["state"] = json!("a ".repeat(2048));
        assert!(model
            .prepare(serde_json::from_value(request)?)
            .err()
            .unwrap()
            .contains("exceeding max_len"));
        Ok(())
    }

    #[test]
    fn block_image_expansion_preserves_prefix_boundaries_and_limits() -> anyhow::Result<()> {
        use infinity_v3_backend::ImagePatches;
        let path = std::env::temp_dir().join(format!("onejev-images-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("chat_template.jinja"),
            "{{ messages[0].content }}",
        )?;
        let chat = ChatProcessor::load(&path)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        std::fs::remove_dir_all(&path)?;
        let tokenizer = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(std::collections::HashMap::from([
                    ("[UNK]".into(), 0),
                    ("<|image_pad|>".into(), 42),
                ]))
                .unk_token("[UNK]".into())
                .build()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?,
        );
        let model = Onejev {
            tokenizer,
            chat,
            codes: vec![],
            token_ids: vec![],
            max_input_length: 64,
            images: None,
            block_attention: true,
            reuse_prefix: false,
        };
        let image = |width| {
            Arc::new(ImagePatches {
                pixels: vec![0.; 2 * width * 6],
                grid_thw: [1, 2, width],
                patch_dim: 6,
                merge_size: 2,
            })
        };
        let prepared = || {
            OnejevPreparedImages::Qwen(PreparedQwenImages {
                images: vec![image(4), image(6)],
                memory: Arc::new(
                    Arc::new(tokio::sync::Semaphore::new(1))
                        .try_acquire_owned()
                        .unwrap(),
                ),
            })
        };
        let question = |prefix_length| Question {
            id: "q".into(),
            kind: "noul".into(),
            labels: vec![],
            criteria: Value::Null,
            compute_chars: 0,
            encoding: ValidEncoding {
                multimodal: None,
                input_ids: vec![1, 42, 2, 42, 3, 4],
                token_type_ids: vec![0; 6],
                position_ids: (0..6).collect(),
                tokens: vec![],
                offsets: vec![],
            },
            input: DecisionInput::BlockOptionTokens {
                token_ids: vec![11, 12],
                prefix_length,
                group: None,
            },
        };
        for (original, expanded) in [(5, 8), (3, 4)] {
            let mut questions = vec![question(original), question(original)];
            model
                .attach_images(&mut questions, prepared(), None)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(
                questions[0].encoding.input_ids,
                [1, 42, 42, 2, 42, 42, 42, 3, 4]
            );
            let DecisionInput::BlockOptionTokens { prefix_length, .. } = &questions[0].input else {
                panic!("Lost block metadata")
            };
            assert_eq!(*prefix_length, expanded);
            assert_eq!(
                super::input_token_count(&questions),
                expanded + 2 * (9 - expanded)
            );
            let media = questions[0].encoding.multimodal.as_ref().unwrap();
            assert_eq!(
                media
                    .images
                    .iter()
                    .map(|(start, _)| *start)
                    .collect::<Vec<_>>(),
                [1, 4]
            );
            assert!(media.position_ids.iter().all(|axis| axis.len() == 9));
        }
        assert!(model
            .attach_images(&mut [question(5)], prepared(), Some(8))
            .unwrap_err()
            .contains("token limit"));
        for invalid in [0, 7] {
            assert!(model
                .attach_images(&mut [question(invalid)], prepared(), None)
                .unwrap_err()
                .contains("prefix boundary"));
        }
        Ok(())
    }

    #[test]
    fn native_images_are_ordered_and_unsupported_parts_are_rejected() {
        let value = json!({"state":{"messages":[{"role":"user","content":[
            {"type":"text","text":"Compare."},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,first"}},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,second"}}
        ]}]},"questions":{"q":{"type":"noul"}}});
        let mut request = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            Onejev::image_sources(&mut request, 16, None).unwrap(),
            [
                "data:image/png;base64,first",
                "data:image/png;base64,second"
            ]
        );
        assert!(serde_json::to_string(&request.state)
            .unwrap()
            .contains("<image:2>"));
        for case in 0..3 {
            let mut invalid = value.clone();
            match case {
                0 => invalid["state"]["messages"][0]["role"] = json!("assistant"),
                1 => invalid["state"]["messages"][0]["content"][0]["text"] = json!("<image:1>"),
                _ => {
                    invalid["state"]["messages"][0]["content"][1]["image_url"]["detail"] =
                        json!("high")
                }
            }
            assert!(
                Onejev::image_sources(&mut serde_json::from_value(invalid).unwrap(), 16, None)
                    .is_err()
            );
        }
        for limit in [1, 16] {
            for count in [limit, limit + 1] {
                let mut request = value.clone();
                request["state"]["messages"][0]["content"] =
                    json!(vec![
                        value["state"]["messages"][0]["content"][1].clone();
                        count
                    ]);
                assert_eq!(
                    Onejev::image_sources(
                        &mut serde_json::from_value(request).unwrap(),
                        limit,
                        None
                    )
                    .is_ok(),
                    count == limit
                );
            }
        }
    }

    #[test]
    fn gemma_images_load_and_keep_text_startup() -> anyhow::Result<()> {
        let path =
            std::env::temp_dir().join(format!("onejev-gemma-images-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("config.json"),
            r#"{"model_type":"gemma4","vision_config":{"model_type":"gemma4_vision"}}"#,
        )?;
        std::fs::write(
            path.join("processor_config.json"),
            r#"{"image_processor":{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280,"resample":3,"do_resize":true,"do_rescale":true,"do_normalize":false,"do_convert_rgb":true,"rescale_factor":0.00392156862745098}}"#,
        )?;
        std::fs::write(
            path.join("chat_template.jinja"),
            "{{ messages[0].content }}\n{{ messages[1].content }}",
        )?;
        let chat = ChatProcessor::load(&path)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        let model = Onejev {
            tokenizer: prefix::tests::tokenizer(),
            chat,
            codes: vec!["A".into(), "B".into()],
            token_ids: vec![1, 2],
            max_input_length: 512,
            images: None,
            block_attention: false,
            reuse_prefix: false,
        }
        .with_images(&path, Default::default())?;
        assert!(model.unsupported_images().is_none());
        assert_eq!(model.max_images(), 16);
        let request: SystemOneRequest = serde_json::from_value(json!({
            "state": "cafe",
            "questions": {"q": {"type": "noul"}}
        }))?;
        let questions = model.prepare(request).map_err(anyhow::Error::msg)?;
        assert_eq!(questions.len(), 1);
        assert!(!questions[0].encoding.input_ids.is_empty());
        let reserved: SystemOneRequest = serde_json::from_value(json!({
            "state": "<|image|>",
            "questions": {"q": {"type": "noul"}}
        }))?;
        let error = model.prepare(reserved).err().unwrap();
        assert!(error.contains("reserved"));
        std::fs::remove_dir_all(&path)?;
        Ok(())
    }

    #[test]
    fn gemma_image_expansion_preserves_prefix_boundaries_and_limits() -> anyhow::Result<()> {
        use infinity_v3_backend::ImagePatches;
        let path =
            std::env::temp_dir().join(format!("onejev-gemma-images-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("chat_template.jinja"),
            "{{ messages[0].content }}",
        )?;
        let chat = ChatProcessor::load(&path)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        std::fs::remove_dir_all(&path)?;
        let tokenizer = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(std::collections::HashMap::from([
                    ("[UNK]".into(), 0),
                    ("<|image>".into(), 1),
                    ("<|image|>".into(), 2),
                    ("<image|>".into(), 3),
                    ("a".into(), 10),
                    ("b".into(), 11),
                    ("c".into(), 12),
                ]))
                .unk_token("[UNK]".into())
                .build()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?,
        );
        let model = Onejev {
            tokenizer,
            chat,
            codes: vec![],
            token_ids: vec![],
            max_input_length: 64,
            images: None,
            block_attention: true,
            reuse_prefix: false,
        };
        let image = |grid_thw| {
            Arc::new(ImagePatches {
                pixels: Vec::new(),
                grid_thw,
                patch_dim: 768,
                merge_size: 3,
            })
        };
        let prepared = || {
            OnejevPreparedImages::Gemma(PreparedGemmaImages {
                images: vec![image([1, 3, 3]), image([1, 6, 6])],
                memory: Arc::new(
                    Arc::new(tokio::sync::Semaphore::new(1))
                        .try_acquire_owned()
                        .unwrap(),
                ),
            })
        };
        let question = |prefix_length| Question {
            id: "q".into(),
            kind: "noul".into(),
            labels: vec![],
            criteria: Value::Null,
            compute_chars: 0,
            encoding: ValidEncoding {
                multimodal: None,
                input_ids: vec![10, 2, 11, 2, 12],
                token_type_ids: vec![0; 5],
                position_ids: (0..5).collect(),
                tokens: vec![],
                offsets: vec![],
            },
            input: DecisionInput::BlockOptionTokens {
                token_ids: vec![11, 12],
                prefix_length,
                group: None,
            },
        };
        for (original, expanded) in [(2, 4), (4, 11), (5, 12)] {
            let mut questions = vec![question(original), question(original)];
            model
                .attach_images(&mut questions, prepared(), None)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(
                questions[0].encoding.input_ids,
                [10, 1, 2, 3, 11, 1, 2, 2, 2, 2, 3, 12]
            );
            let DecisionInput::BlockOptionTokens { prefix_length, .. } = &questions[0].input else {
                panic!("Lost block metadata")
            };
            assert_eq!(*prefix_length, expanded);
            assert_eq!(
                super::input_token_count(&questions),
                expanded + 2 * (12 - expanded)
            );
            let media = questions[0].encoding.multimodal.as_ref().unwrap();
            assert_eq!(
                media
                    .images
                    .iter()
                    .map(|(start, _)| *start)
                    .collect::<Vec<_>>(),
                [2, 6]
            );
            let sequential = (0..12).collect::<Vec<_>>();
            assert!(media.position_ids.iter().all(|axis| axis == &sequential));
            assert_eq!(questions[0].encoding.position_ids, sequential);
        }
        assert!(model
            .attach_images(&mut [question(4)], prepared(), Some(11))
            .unwrap_err()
            .contains("token limit"));
        let mut missing = question(4);
        missing.encoding.input_ids = vec![10, 2, 11, 12];
        assert!(model
            .attach_images(&mut [missing], prepared(), None)
            .unwrap_err()
            .contains("count mismatch"));
        let mut extra = question(4);
        extra.encoding.input_ids = vec![10, 2, 11, 2, 12, 2];
        assert!(model
            .attach_images(&mut [extra], prepared(), None)
            .unwrap_err()
            .contains("Too many image markers"));
        Ok(())
    }

    #[test]
    #[ignore = "requires ONEJEV_BLOCK_REFERENCE generated with a trained checkpoint"]
    fn block_prompt_boundaries_match_transformers() -> anyhow::Result<()> {
        let reference: Value =
            serde_json::from_slice(&std::fs::read(std::env::var("ONEJEV_BLOCK_REFERENCE")?)?)?;
        let path = Path::new(reference["model"].as_str().unwrap());
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let model = Onejev::load(path, tokenizer, 32768)?;
        for case in reference["cases"].as_array().unwrap() {
            let request = serde_json::from_value(
                json!({"state":case["state"],"questions":{"q":{"type":"noul","instructions":case["question"]}}}),
            )?;
            let questions = model.prepare(request).map_err(anyhow::Error::msg)?;
            assert_eq!(
                questions[0].encoding.input_ids,
                serde_json::from_value::<Vec<u32>>(case["input_ids"].clone())?
            );
            let DecisionInput::BlockOptionTokens {
                token_ids,
                prefix_length,
                group: None,
            } = &questions[0].input
            else {
                panic!("Missing block metadata")
            };
            assert_eq!(
                *prefix_length,
                case["prefix_length"].as_u64().unwrap() as usize
            );
            assert_eq!(
                *token_ids,
                serde_json::from_value::<Vec<u32>>(case["token_ids"].clone())?
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires OneJev checkpoint and upstream prompt fixtures"]
    fn checkpoint_matches_upstream_prompts() -> anyhow::Result<()> {
        let path = std::env::var("ONEJEV_CHECKPOINT_DIR")?;
        let fixtures: Vec<Value> =
            serde_json::from_slice(&std::fs::read(std::env::var("ONEJEV_REFERENCE_FILE")?)?)?;
        let tokenizer = Tokenizer::from_file(Path::new(&path).join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let model = Onejev::load(Path::new(&path), tokenizer, 32768)?
            .with_images(Path::new(&path), Default::default())?;
        let runtime = tokio::runtime::Runtime::new()?;
        for case in fixtures {
            let mut request: SystemOneRequest = serde_json::from_value(case["request"].clone())?;
            let sources =
                Onejev::image_sources(&mut request, model.max_images(), model.unsupported_images())
                    .map_err(anyhow::Error::msg)?;
            let mut questions = model.prepare(request).map_err(anyhow::Error::msg)?;
            if !sources.is_empty() {
                let images = runtime.block_on(model.prepare_images(sources))?;
                model
                    .attach_images(&mut questions, images, None)
                    .map_err(anyhow::Error::msg)?;
            }
            for reference in case["fixtures"].as_array().unwrap() {
                let question = questions
                    .iter()
                    .find(|q| q.id == reference["id"].as_str().unwrap())
                    .unwrap();
                let expected: Vec<u32> = serde_json::from_value(reference["input_ids"].clone())?;
                assert_eq!(question.encoding.input_ids, expected, "{}", question.id);
                if let Some(expected) = reference.get("position_ids") {
                    assert_eq!(
                        question.encoding.multimodal.as_ref().unwrap().position_ids,
                        serde_json::from_value::<[Vec<u32>; 3]>(expected.clone())?
                    );
                }
                let DecisionInput::OptionTokens { token_ids } = &question.input else {
                    panic!("expected option tokens");
                };
                assert_eq!(
                    *token_ids,
                    serde_json::from_value::<Vec<u32>>(reference["token_ids"].clone())?
                );
                let logits = serde_json::from_value(reference["logits"].clone())?;
                let actual = answer(
                    question,
                    DecisionOutput {
                        memory: None,
                        logits,
                        action_probability: 1.0,
                    },
                )
                .map_err(anyhow::Error::msg)?;
                let expected = &case["answers"][&question.id];
                for field in ["noul", "score", "confidence"] {
                    if let Some(value) = expected[field].as_f64() {
                        assert!((actual[field].as_f64().unwrap() - value).abs() < 1e-6);
                    }
                }
                assert_eq!(actual["choice"], expected["choice"]);
            }
        }
        let media = json!({"state":{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/image.png"}}]}]},"questions":{"q":{"type":"noul"}}});
        assert!(model
            .prepare(serde_json::from_value(media)?)
            .err()
            .unwrap()
            .contains("validated before prompting"));
        let oversized =
            json!({"state":"Invoice is paid.","max_len":1,"questions":{"q":{"type":"noul"}}});
        assert!(model
            .prepare(serde_json::from_value(oversized)?)
            .err()
            .unwrap()
            .contains("never truncated"));
        Ok(())
    }
}
