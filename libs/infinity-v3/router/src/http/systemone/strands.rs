//! Strands Decider (`interface: strands-decider`, prompt `strands-chat`).
//!
//! Each question is its own prompt: the shared state part, then the question part, under the
//! prefix_bidir mask. The backend returns `z = bf16(W bf16(h_last))[:k]` from the checkpoint's
//! `readout.safetensors`; the router applies the soft-cap and temperature, the softmax over the
//! question's k codes and the strands-decider response formulas, rounded to 4 places.
//!
//! Prompt rendering follows strands_decider.core (Apache-2.0) token for token: control tokens by
//! id, each run of text encoded once with special-token matching off, Python `str.strip` /
//! `str.split` whitespace, and `json.dumps(indent=2, ensure_ascii=False)` for structured content.
use super::super::result_value::{AnswerError, ResultValue};
use super::*;
use crate::http::types::ServiceTier;

pub(crate) const INTERFACE: &str = "strands-decider";
const IMAGE_OPEN: u32 = 255_999;
const IMAGE_SOFT: u32 = 258_880;
const IMAGE_CLOSE: u32 = 258_882;
const CONTROL: [(&str, u32); 6] = [
    ("<bos>", 2),
    ("<|turn>", 105),
    ("<turn|>", 106),
    ("<|image>", IMAGE_OPEN),
    ("<|image|>", IMAGE_SOFT),
    ("<image|>", IMAGE_CLOSE),
];
const BOS: u32 = 2;
const TURN_OPEN: u32 = 105;
const TURN_CLOSE: u32 = 106;
/// strands-decider's image limits (v1's): 16 MiB per file, 4096 x 4096 pixels.
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// What a backend without a vision tower answers (strands_decider.core.runtime.NO_VISION).
pub(crate) const NO_VISION: &str = "this engine has no vision tower; images are not supported";

fn headers(kind: &str) -> &'static str {
    match kind {
        "noul" => "Decide whether the statement is true of the state.",
        "choice" => "Select exactly one option.",
        _ => "Rate the state against the ordered levels below (lowest first).",
    }
}

/// The 255 codes: spreadsheet columns A..IV without GZ.
pub(crate) fn codes() -> Vec<String> {
    let mut names: Vec<String> = (b'A'..=b'Z').map(|c| (c as char).to_string()).collect();
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            names.push(format!("{}{}", a as char, b as char));
        }
    }
    names.truncate(256);
    names.retain(|c| c != "GZ");
    names
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    interface: String,
    format_version: u64,
    prompt: String,
    inputs: Vec<String>,
    codes: Vec<String>,
    token_ids: Vec<u32>,
    temperature: f64,
    final_logit_softcapping: f64,
    attention_mode: String,
    pooling: String,
    max_length_validated: usize,
    #[allow(dead_code)]
    provenance: Value,
}

pub struct Strands {
    tokenizer: Tokenizer,
    softcap: f32,
    temperature: f32,
    takes_images: bool,
    max_input_length: usize,
    images: Option<infinity_v3_core::multimodal::Gemma4ImageProcessor>,
}

impl Strands {
    pub(super) fn load(
        path: &Path,
        mut tokenizer: Tokenizer,
        max_input_length: usize,
        multimodal_config: infinity_v3_core::multimodal::MultimodalConfig,
        backend_vision: bool,
    ) -> anyhow::Result<Self> {
        let config: Config =
            serde_json::from_slice(&std::fs::read(path.join("decision_config.json"))?)?;
        anyhow::ensure!(
            config.interface == INTERFACE
                && config.format_version == 1
                && config.prompt == "strands-chat"
                && config.attention_mode == "prefix_bidir"
                && config.pooling == "last",
            "--decision-protocol strands requires a strands-decider v1 decision_config.json (strands-chat, prefix_bidir, last)"
        );
        anyhow::ensure!(
            config.inputs.iter().any(|i| i == "text")
                && config.inputs.iter().all(|i| i == "text" || i == "image"),
            "strands-decider inputs must include text and be text or image"
        );
        anyhow::ensure!(
            config.temperature.is_finite()
                && config.temperature > 0.
                && config.final_logit_softcapping.is_finite()
                && config.final_logit_softcapping > 0.
                && config.max_length_validated > 0,
            "Invalid strands-decider temperature, soft-cap or max_length_validated"
        );
        anyhow::ensure!(
            config.codes == codes() && config.token_ids.len() == 255,
            "strands-decider codes must be Gemma 4's 255 answer codes"
        );
        let header = crate::http::systemone::readout_header(path)?;
        anyhow::ensure!(
            header.0 == "BF16" && header.1.len() == 2 && header.1[0] == 255,
            "strands-decider readout.safetensors weight must be BF16 [255, hidden]"
        );
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        // Request text that spells a control token must stay text.
        tokenizer.set_encode_special_tokens(true);
        for (token, id) in CONTROL {
            anyhow::ensure!(
                tokenizer.token_to_id(token) == Some(id),
                "the tokenizer's control token {token} is not Gemma 4's id {id}"
            );
        }
        let plain: Vec<_> = tokenizer
            .get_added_tokens_decoder()
            .into_values()
            .filter(|t| !t.special)
            .map(|t| t.content)
            .take(5)
            .collect();
        anyhow::ensure!(
            plain.is_empty(),
            "the tokenizer has added tokens that request text could match: {plain:?}"
        );
        for (code, &id) in config.codes.iter().zip(&config.token_ids) {
            let encoded = tokenizer
                .encode(code.as_str(), false)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            anyhow::ensure!(
                encoded.get_ids() == [id],
                "the tokenizer doesn't encode code {code} as Gemma 4's single token {id}"
            );
        }
        let takes_images = config.inputs.iter().any(|i| i == "image");
        // A backend without a vision tower fails the batch, which retires the replica pool:
        // refuse images here instead (NO_VISION) unless the backend declares one.
        let images = if takes_images
            && backend_vision
            && path.join("processor_config.json").exists()
        {
            match infinity_v3_core::multimodal::Gemma4ImageProcessor::load(path, multimodal_config)
            {
                Ok(processor) => Some(processor),
                Err(error) => {
                    tracing::warn!(%error, "strands-decider image requests are refused");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            tokenizer,
            softcap: config.final_logit_softcapping as f32,
            temperature: config.temperature as f32,
            takes_images,
            max_input_length: max_input_length.min(config.max_length_validated),
            images,
        })
    }

    /// Request images as data URLs for the image processor, after strands-decider's checks.
    pub(super) fn image_sources(&self, request: &Request) -> Result<Vec<String>, String> {
        if request.images.is_empty() {
            return Ok(vec![]);
        }
        if !self.takes_images {
            return Err("this checkpoint does not take images: its decision_config.json inputs are [\"text\"]".into());
        }
        if self.images.is_none() {
            return Err(NO_VISION.into());
        }
        request.images.iter().map(|image| data_url(image)).collect()
    }

    pub(super) async fn prepare_images(
        &self,
        sources: Vec<String>,
    ) -> Result<
        infinity_v3_core::multimodal::PreparedGemmaImages,
        infinity_v3_core::TextEmbeddingsError,
    > {
        let processor = self
            .images
            .as_ref()
            .ok_or_else(|| infinity_v3_core::TextEmbeddingsError::Validation(NO_VISION.into()))?;
        processor.prepare(sources).await
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        let encoded = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?;
        ids.extend_from_slice(encoded.get_ids());
        Ok(())
    }

    /// The state part's ids, and each image's first soft-token index.
    pub(crate) fn state_ids(
        &self,
        state: &str,
        image_tokens: &[usize],
    ) -> Result<(Vec<u32>, Vec<usize>), String> {
        let mut ids = vec![BOS, TURN_OPEN];
        let mut text = String::from("user\n<state>\n");
        let mut starts = Vec::new();
        for &count in image_tokens {
            self.encode_text(&text, &mut ids)?;
            text.clear();
            ids.push(IMAGE_OPEN);
            starts.push(ids.len());
            ids.resize(ids.len() + count, IMAGE_SOFT);
            ids.push(IMAGE_CLOSE);
            text.push('\n');
        }
        if !state.is_empty() {
            text.push_str(state);
            text.push('\n');
        }
        text.push_str("</state>\n");
        self.encode_text(&text, &mut ids)?;
        Ok((ids, starts))
    }

    pub(crate) fn question_ids(&self, question: &Rendered) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        self.encode_text(&question.text, &mut ids)?;
        ids.push(TURN_CLOSE);
        self.encode_text("\n", &mut ids)?;
        ids.push(TURN_OPEN);
        self.encode_text("model\n", &mut ids)?;
        Ok(ids)
    }

    /// Every question of `request` as an Infinity block decision.
    pub(super) fn prepare(
        &self,
        request: Request,
        images: Option<infinity_v3_core::multimodal::PreparedGemmaImages>,
    ) -> Result<Vec<Question>, String> {
        let limit = request
            .max_len
            .unwrap_or(self.max_input_length)
            .min(self.max_input_length);
        let state = render_content(&request.state);
        let patches = images
            .as_ref()
            .map(|i| i.images.clone())
            .unwrap_or_default();
        let counts: Vec<usize> = patches.iter().map(|p| p.token_count()).collect();
        let (state_ids, starts) = self.state_ids(&state, &counts)?;
        let state_chars = state.chars().count();
        let mut out = Vec::with_capacity(request.questions.len());
        for (name, question) in &request.questions {
            let question_ids = self.question_ids(question)?;
            let length = state_ids.len() + question_ids.len();
            if length > limit {
                return Err(format!(
                    "question {name:?}: prompt of {length} tokens ({} state + {} question) exceeds the limit of {limit} tokens",
                    state_ids.len(),
                    question_ids.len()
                ));
            }
            let mut input_ids = Vec::with_capacity(length);
            input_ids.extend_from_slice(&state_ids);
            input_ids.extend_from_slice(&question_ids);
            let positions: Vec<u32> = (0..length as u32).collect();
            let multimodal = images.as_ref().map(|images| {
                Arc::new(infinity_v3_backend::MultimodalEncoding {
                    audios: vec![],
                    images: starts
                        .iter()
                        .copied()
                        .zip(patches.iter().cloned())
                        .collect(),
                    position_ids: std::array::from_fn(|_| positions.clone()),
                    memory: Some(images.memory.clone()),
                })
            });
            let k = question.options.len();
            out.push(Question {
                id: name.clone(),
                kind: question.kind.into(),
                labels: question.options.clone(),
                criteria: Value::Array(
                    question
                        .descriptions
                        .iter()
                        .map(|d| Value::String(d.clone()))
                        .collect(),
                ),
                compute_chars: state_chars + question.text.chars().count(),
                encoding: ValidEncoding {
                    multimodal,
                    input_ids,
                    token_type_ids: vec![0; length],
                    position_ids: positions,
                    tokens: vec![],
                    offsets: vec![],
                },
                input: DecisionInput::BlockOptionTokens {
                    token_ids: (0..k as u32).collect(),
                    prefix_length: state_ids.len(),
                    group: None,
                },
            });
        }
        Ok(out)
    }

    pub(super) fn answer(
        &self,
        question: &Question,
        output: DecisionOutput,
    ) -> Result<ResultValue, AnswerError> {
        let k = question.labels.len();
        if output.logits.len() != k || output.logits.iter().any(|v| !v.is_finite()) {
            return Err("Model returned invalid strands-decider code logits".into());
        }
        let p = code_probabilities(&output.logits, self.softcap, self.temperature);
        answer(question, &p)
    }
}

/// `softmax(tanh(z / c) * c / T)` in float32, as strands_decider.core.readout does with numpy:
/// element-wise float32 operations and numpy's pairwise float32 sum. tanh and exp are computed in
/// float64 and rounded, which can differ from numpy's float32 kernels by one or two ulp.
pub(crate) fn code_probabilities(z: &[f32], softcap: f32, temperature: f32) -> Vec<f32> {
    let s: Vec<f32> = z
        .iter()
        .map(|&z| ((((z / softcap) as f64).tanh() as f32) * softcap) / temperature)
        .collect();
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = s.iter().map(|&v| ((v - max) as f64).exp() as f32).collect();
    let total = pairwise_sum(&e);
    e.iter().map(|&v| v / total).collect()
}

/// numpy's float32 pairwise summation (`pairwise_sum` in loops_utils.h, blocks of 8 below 128).
fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(-0.0f32, |s, &v| s + v) + 0.0
    } else if n <= 128 {
        let mut r = [0f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Python's `sum` of floats (3.12+): Neumaier-compensated, starting from the integer 0.
fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut iter = values.into_iter();
    let Some(mut f) = iter.next() else {
        return 0.;
    };
    let mut c = 0.0f64;
    for x in iter {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0. && c.is_finite() {
        f += c;
    }
    f
}

/// Python's `round(x, 4)` (correctly rounded through the decimal string).
pub(crate) fn round4(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.4}").parse().unwrap_or(x)
}

fn choice_confidence(p: &[f64]) -> f64 {
    let n = p.len() as f64;
    if p.len() <= 1 {
        return 1.;
    }
    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ((n * max - 1.) / (n - 1.)).clamp(0., 1.)
}

/// strands_decider.confidence.derive_score_confidence with no ordinal smoothing.
fn score_confidence(probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n <= 1 {
        return 1.;
    }
    let total = py_sum(probabilities.iter().copied());
    if total <= 0. {
        return 0.;
    }
    let p: Vec<f64> = probabilities.iter().map(|x| x / total).collect();
    let mean = py_sum(p.iter().enumerate().map(|(i, pi)| i as f64 * pi));
    // `**` is libm pow, which differs from x*x and sqrt in the last bit.
    let var = py_sum(
        p.iter()
            .enumerate()
            .map(|(i, pi)| pi * (i as f64 - mean).powf(2.)),
    );
    let sigma = var.powf(0.5);
    let sigma_max = (n as f64 - 1.) / 2.;
    ((sigma_max - sigma) / sigma_max).clamp(0., 1.)
}

fn answer(question: &Question, p32: &[f32]) -> Result<ResultValue, AnswerError> {
    let p: Vec<f64> = p32.iter().map(|&v| v as f64).collect();
    let labels = &question.labels;
    match question.kind.as_str() {
        "noul" => ResultValue::fields([
            ("type", ResultValue::string("noul")?),
            ("noul", ResultValue::number(round4(p[1]))),
        ]),
        "choice" => {
            // Python's max keeps the first maximum.
            let best = (0..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
            let rounded: Vec<f64> = p.iter().map(|&v| round4(v)).collect();
            ResultValue::fields([
                ("type", ResultValue::string("choice")?),
                ("choice", ResultValue::string(&labels[best])?),
                (
                    "probabilities",
                    ResultValue::probabilities(labels.iter().map(String::as_str), &rounded)?,
                ),
                (
                    "confidence",
                    ResultValue::number(round4(choice_confidence(&p))),
                ),
            ])
        }
        "score" => {
            let descriptions = question.criteria.as_array().ok_or("Invalid score levels")?;
            let mut legend = ResultValue::object(descriptions.len())?;
            for (i, d) in descriptions.iter().enumerate() {
                legend.put(
                    &super::super::result_storage::index(i)?,
                    ResultValue::string(d.as_str().unwrap_or_default())?,
                )?;
            }
            let rounded: Vec<f64> = p.iter().map(|&v| round4(v)).collect();
            let score = py_sum(p.iter().enumerate().map(|(i, q)| i as f64 * q));
            ResultValue::fields([
                ("type", ResultValue::string("score")?),
                ("score", ResultValue::number(round4(score))),
                ("legend", legend),
                (
                    "probabilities",
                    ResultValue::probabilities(labels.iter().map(String::as_str), &rounded)?,
                ),
                (
                    "confidence",
                    ResultValue::number(round4(score_confidence(&p))),
                ),
            ])
        }
        _ => Err("Invalid strands-decider question type".into()),
    }
}

// ---- the request, with strands-decider's validation ------------------------------------

/// One question, normalised: its options in request order and their rendered descriptions.
pub(crate) struct Rendered {
    pub kind: &'static str,
    pub options: Vec<String>,
    pub descriptions: Vec<String>,
    /// The question part's text before `<turn|>`.
    pub text: String,
}

/// A strands-decider System One request. Undeclared fields are ignored, values are never
/// coerced, and `audio` is refused, as strands_decider.core.request does.
pub(crate) struct Request {
    pub service_tier: ServiceTier,
    pub state: Value,
    pub questions: Vec<(String, Rendered)>,
    pub images: Vec<String>,
    pub max_len: Option<usize>,
}

fn is_content(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Object(_) | Value::Array(_))
}

pub(crate) fn parse(raw: Value) -> Result<Request, String> {
    let Value::Object(mut body) = raw else {
        return Err("the request must be a JSON object".into());
    };
    if body.get("audio").is_some_and(|v| !v.is_null()) {
        return Err("audio input is not supported".into());
    }
    let service_tier = match body.remove("service_tier") {
        None => ServiceTier::default(),
        Some(v) => serde_json::from_value(v).map_err(|e| format!("service_tier: {e}"))?,
    };
    let max_len = match body.remove("max_len") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|&n| n > 0)
                .ok_or("max_len must be a positive integer")? as usize,
        ),
    };
    if let Some(model) = body.get("model") {
        if !model.is_string() {
            return Err("model: Input should be a valid string".into());
        }
    }
    let state = body
        .remove("state")
        .unwrap_or_else(|| Value::String(String::new()));
    if !is_content(&state) {
        return Err("state: Input should be a valid string, object or array".into());
    }
    let images = match body.remove("images") {
        None => vec![],
        Some(Value::Array(items)) => items
            .into_iter()
            .enumerate()
            .map(|(i, v)| match v {
                Value::String(s) => Ok(s),
                _ => Err(format!("images.{i}: Input should be a valid string")),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("images: Input should be a valid list".into()),
    };
    let Some(Value::Object(questions)) = body.remove("questions") else {
        return Err("questions: Field required, as an object".into());
    };
    if questions.is_empty() {
        return Err("questions: Dictionary should have at least 1 item".into());
    }
    let codes = codes();
    let questions = questions
        .into_iter()
        .map(|(name, q)| {
            let q = question(q, &codes).map_err(|e| format!("questions.{name}: {e}"))?;
            Ok((name, q))
        })
        .collect::<Result<_, String>>()?;
    Ok(Request {
        service_tier,
        state,
        questions,
        images,
        max_len,
    })
}

fn question(spec: Value, codes: &[String]) -> Result<Rendered, String> {
    let Value::Object(spec) = spec else {
        return Err("Input should be an object".into());
    };
    let criteria = spec.get("criteria").cloned().unwrap_or(Value::Null);
    let kind: &'static str = match spec.get("type") {
        None => match &criteria {
            Value::Null => "noul",
            Value::Object(m) if m.keys().all(|k| k == "false" || k == "true") => "noul",
            Value::Object(_) => "choice",
            Value::Array(_) => "score",
            _ => {
                return Err("cannot tell the question's type from its criteria; give `type`".into())
            }
        },
        Some(Value::String(t)) if t == "noul" => "noul",
        Some(Value::String(t)) if t == "choice" => "choice",
        Some(Value::String(t)) if t == "score" => "score",
        Some(_) => return Err("type: Input should be 'noul', 'choice' or 'score'".into()),
    };
    let instructions = spec
        .get("instructions")
        .ok_or("instructions: Field required")?;
    if !is_content(instructions) {
        return Err("instructions: Input should be a valid string, object or array".into());
    }
    let content_or_null = |v: &Value| v.is_null() || is_content(v);
    let (options, descriptions): (Vec<String>, Vec<String>) = match kind {
        "noul" => {
            let given = match &criteria {
                Value::Null => Map::new(),
                Value::Object(m) => {
                    if let Some(k) = m.keys().find(|k| *k != "false" && *k != "true") {
                        return Err(format!("criteria.{k}: Input should be 'false' or 'true'"));
                    }
                    if m.values().any(|v| !content_or_null(v)) {
                        return Err(
                            "criteria: values must be strings, objects, arrays or null".into()
                        );
                    }
                    m.clone()
                }
                _ => return Err("criteria: Input should be a valid dictionary".into()),
            };
            let defaults = [
                ("false", "the statement does not hold for this state"),
                ("true", "the statement holds for this state"),
            ];
            (
                vec!["false".into(), "true".into()],
                defaults
                    .iter()
                    .map(|(k, d)| match given.get(*k) {
                        None => d.to_string(),
                        Some(v) => render_content(v),
                    })
                    .collect(),
            )
        }
        "choice" => {
            let Value::Object(m) = &criteria else {
                return Err("criteria: Input should be a valid dictionary".into());
            };
            if m.len() < 2 || m.len() > 255 {
                return Err("criteria: a choice has 2 to 255 options".into());
            }
            if m.values().any(|v| !content_or_null(v)) {
                return Err("criteria: values must be strings, objects, arrays or null".into());
            }
            (
                m.keys().cloned().collect(),
                m.values().map(render_content).collect(),
            )
        }
        _ => {
            let Value::Array(levels) = &criteria else {
                return Err("criteria: Input should be a valid list".into());
            };
            if levels.len() < 2 || levels.len() > 10 {
                return Err("criteria: a score has 2 to 10 levels".into());
            }
            if levels.iter().any(|v| !v.is_string()) {
                return Err("criteria: score levels must be strings".into());
            }
            (
                (0..levels.len()).map(|i| i.to_string()).collect(),
                levels.iter().map(render_content).collect(),
            )
        }
    };
    let instructions = render_content(instructions);
    let mut text = format!("<question type=\"{kind}\">\n{}\n", headers(kind));
    if !instructions.is_empty() {
        text.push_str(&instructions);
        text.push('\n');
    }
    text.push_str("<options>\n");
    for ((code, name), description) in codes.iter().zip(&options).zip(&descriptions) {
        text.push_str(&option_line(code, name, description));
    }
    text.push_str("</options>\nAnswer with the code of one option.\n</question>");
    Ok(Rendered {
        kind,
        options,
        descriptions,
        text,
    })
}

/// `"A. name — description\n"`, each part on one line.
pub(crate) fn option_line(code: &str, name: &str, description: &str) -> String {
    let (name, description) = (collapse(name), collapse(description));
    let mut line = format!("{code}.");
    if !name.is_empty() {
        line.push(' ');
        line.push_str(&name);
    }
    if !description.is_empty() {
        line.push_str(" — ");
        line.push_str(&description);
    }
    line.push('\n');
    line
}

/// Python's `str.isspace`, 29 code points.
pub(crate) fn py_space(c: char) -> bool {
    matches!(
        c,
        '\t'..='\r'
            | '\x1c'..='\x1f'
            | ' '
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Python's `" ".join(s.split())`.
fn collapse(s: &str) -> String {
    s.split(py_space)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// strands_decider.core.render_content: None -> "", a string stripped, structured content as
/// `json.dumps(indent=2, ensure_ascii=False)`.
pub(crate) fn render_content(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(s) => s.trim_matches(py_space).to_owned(),
        _ => {
            let mut out = String::new();
            dumps(value, 0, &mut out);
            out
        }
    }
}

fn dumps(value: &Value, indent: usize, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => json_string(s, out),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Object(items) if items.is_empty() => out.push_str("{}"),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i == 0 { "\n" } else { ",\n" });
                out.push_str(&" ".repeat(indent + 2));
                dumps(item, indent + 2, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(indent));
            out.push(']');
        }
        Value::Object(items) => {
            out.push('{');
            for (i, (key, item)) in items.iter().enumerate() {
                out.push_str(if i == 0 { "\n" } else { ",\n" });
                out.push_str(&" ".repeat(indent + 2));
                json_string(key, out);
                out.push_str(": ");
                dumps(item, indent + 2, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(indent));
            out.push('}');
        }
    }
}

/// A JSON string literal as `json.dumps(ensure_ascii=False)` writes it (and serde_json): `"` and
/// `\` escaped, `\b \f \n \r \t` by name, other control characters below U+0020 as `\u00XX`,
/// everything else (including non-ASCII) as is.
fn json_string(s: &str, out: &mut String) {
    use std::fmt::Write;
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => {
                // Writing to a String cannot fail.
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A JSON number as Python prints it: integers exactly, floats as `repr(float)`.
fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    py_float(n.as_f64().unwrap_or(f64::NAN))
}

/// `repr(float)`: the shortest round-trip digits, positional for 1e-4 <= |x| < 1e16.
pub(crate) fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0. { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0. {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let sci = format!("{x:e}"); // shortest digits, e.g. "-1.2345e-5"
                                // `{:e}` of a finite, nonzero f64 always has an integer exponent; fall back to Rust's
                                // own shortest form rather than panic if that ever changed.
    let Some((mantissa, exp)) = sci
        .split_once('e')
        .and_then(|(m, e)| e.parse::<i32>().ok().map(|e| (m, e)))
    else {
        return x.to_string();
    };
    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        let point = exp + 1;
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            let (a, b) = digits.split_at(point as usize);
            format!("{a}.{b}")
        };
        format!("{sign}{body}")
    } else {
        let m = if digits.len() == 1 {
            digits
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        format!(
            "{sign}{m}e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

/// A request image as a data URL: strands-decider's base64 (optionally a data URI), at most
/// 16 MiB, PNG/JPEG/WebP. (strands-decider also takes GIF, which this runtime's decoder lacks.)
fn data_url(image: &str) -> Result<String, String> {
    use base64::Engine;
    let trimmed = image.trim_matches(py_space);
    let payload = match trimmed.strip_prefix("data:image/") {
        Some(rest) => {
            let (subtype, data) = rest
                .split_once(";base64,")
                .ok_or("image is not valid base64: malformed data URI")?;
            if subtype.is_empty()
                || !subtype
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "_.+-".contains(c))
            {
                return Err("image is not valid base64: malformed data URI".into());
            }
            data
        }
        None => trimmed,
    };
    let raw = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| format!("image is not valid base64: {e}"))?;
    if raw.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "image is {} bytes; at most 16,777,216 bytes are accepted",
            raw.len()
        ));
    }
    let mime = if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if raw.starts_with(b"\xff\xd8\xff") {
        "jpeg"
    } else if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        "webp"
    } else if raw.starts_with(b"GIF8") {
        return Err("GIF images are not supported by this runtime; send PNG, JPEG or WebP".into());
    } else {
        return Err("image could not be read as PNG/JPEG/WEBP/GIF".into());
    };
    Ok(format!("data:image/{mime};base64,{payload}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_255_without_gz() {
        let c = codes();
        assert_eq!(c.len(), 255);
        assert_eq!(
            (c[0].as_str(), c[26].as_str(), c[254].as_str()),
            ("A", "AA", "IV")
        );
        assert!(!c.contains(&"GZ".to_string()) && c.contains(&"HA".to_string()));
    }

    #[test]
    fn python_float_repr() {
        for (x, s) in [
            (1.5, "1.5"),
            (1.0, "1.0"),
            (1000.0, "1000.0"),
            (0.30000000000000004, "0.30000000000000004"),
            (0.0001, "0.0001"),
            (1e-05, "1e-05"),
            (1e15, "1000000000000000.0"),
            (1.5e16, "1.5e+16"),
            (1e300, "1e+300"),
            (-0.0, "-0.0"),
            (1.2345678901234567e19, "1.2345678901234567e+19"),
            (5e-324, "5e-324"),
            (3e-07, "3e-07"),
            (-42.25, "-42.25"),
        ] {
            assert_eq!(py_float(x), s);
        }
    }

    #[test]
    fn json_string_matches_serde_json() {
        let mut cases: Vec<String> = (0u32..0x80)
            .filter_map(char::from_u32)
            .map(String::from)
            .collect();
        cases.extend(
            [
                "",
                "quote \" and \\ backslash",
                "é ü 中文 😀",
                "\u{2028}\u{2029}",
                "a\u{0}b\u{1b}c",
            ]
            .map(String::from),
        );
        for s in cases {
            let mut out = String::new();
            json_string(&s, &mut out);
            assert_eq!(out, serde_json::to_string(&s).unwrap(), "{s:?}");
        }
    }

    #[test]
    fn json_dumps_indent_two() {
        let v: Value = serde_json::from_str(
            r#"{"a": [], "b": {}, "c": [1, {"d": "x\ty\u001f\u007f é"}], "e": null, "f": true}"#,
        )
        .unwrap();
        assert_eq!(
            render_content(&v),
            "{\n  \"a\": [],\n  \"b\": {},\n  \"c\": [\n    1,\n    {\n      \"d\": \"x\\ty\\u001f\u{7f} é\"\n    }\n  ],\n  \"e\": null,\n  \"f\": true\n}"
        );
    }

    #[test]
    fn python_whitespace_strip_and_collapse() {
        assert_eq!(
            render_content(&json!(
                "\u{a0}\u{2028}\x1f\u{feff} Hello\u{a0}\u{a0}world\r\n \u{feff}\x1f\u{2028}\u{a0}"
            )),
            "\u{feff} Hello\u{a0}\u{a0}world\r\n \u{feff}"
        );
        assert_eq!(
            option_line("A", " warm  and\x1fkind ", "\x1f  friendly  tone  "),
            "A. warm and kind — friendly tone\n"
        );
        assert_eq!(option_line("B", "x", ""), "B. x\n");
        assert_eq!(option_line("C", "", " \u{3000}"), "C.\n");
    }

    #[test]
    fn requests_follow_strands_validation() {
        for (body, ok) in [
            (json!({"questions":{"q":{"instructions":"x"}}}), true),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x"}},"audio":null,"extra":1}),
                true,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x"}},"audio":[]}),
                false,
            ),
            (json!({"state":"x","questions":{}}), false),
            (
                json!({"state":null,"questions":{"q":{"instructions":"x"}}}),
                false,
            ),
            (json!({"state":"x","questions":{"q":{}}}), false),
            (
                json!({"state":"x","questions":{"q":{"instructions":null}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x","type":"bogus"}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x","criteria":5}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x","criteria":{"true":5}}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":null}}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":["a",{"b":1}]}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"yes":"x"}}}}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":{"false":"x","true":"y"}}}}),
                true,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x"}},"model":5}),
                false,
            ),
            (
                json!({"state":"x","questions":{"q":{"instructions":"x"}},"images":["a",5]}),
                false,
            ),
            (json!([1]), false),
        ] {
            assert_eq!(parse(body.clone()).is_ok(), ok, "{body}");
        }
        let r = parse(json!({"state":"s","questions":{
            "a":{"instructions":"i","criteria":{"true":null}},
            "b":{"instructions":"i","criteria":{"x":"y","z":null}},
            "c":{"instructions":"i","criteria":[" lo ","hi"]}}}))
        .unwrap();
        let kinds: Vec<_> = r.questions.iter().map(|(_, q)| q.kind).collect();
        assert_eq!(kinds, ["noul", "choice", "score"]);
        assert_eq!(
            r.questions[0].1.descriptions,
            ["the statement does not hold for this state", ""]
        );
        assert_eq!(r.questions[2].1.descriptions, ["lo", "hi"]);
    }

    #[test]
    fn python_sum_and_rounding() {
        assert_eq!(py_sum([0.1, 0.2, 0.3]), 0.6);
        assert_eq!(round4(0.00015), 0.0001);
        assert_eq!(round4(2.67505), 2.6751);
        assert_eq!(round4(0.5), 0.5);
    }

    #[test]
    fn readout_goldens_match_the_core() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/strands/readout_goldens.json");
        let goldens: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let cap = goldens["final_logit_softcapping"].as_f64().unwrap() as f32;
        let mut worst = 0f32;
        for case in goldens["cases"].as_array().unwrap() {
            let t = case["temperature"].as_f64().unwrap() as f32;
            let z: Vec<f32> = case["z"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            for (k, expected) in case["probabilities"].as_object().unwrap() {
                let k: usize = k.parse().unwrap();
                let p = code_probabilities(&z[..k], cap, t);
                for (a, e) in p.iter().zip(expected.as_array().unwrap()) {
                    let e = e.as_f64().unwrap() as f32;
                    assert!((a - e).abs() < 1e-6, "{} k={k}: {a} vs {e}", case["name"]);
                    if e > 1e-6 {
                        worst = worst.max(((a - e) / e).abs());
                    }
                }
            }
        }
        // numpy's float32 SIMD tanh/exp differ from correctly rounded ones by 1-2 ulp; the
        // temperature amplifies that to about 1e-5 relative, below the 4-place rounding.
        assert!(worst < 2e-5, "relative error {worst}");
        eprintln!("readout goldens: worst relative error {worst:e}");
    }

    #[test]
    fn answers_take_the_strands_shape() {
        let r = parse(json!({"state":"s","questions":{
            "n":{"type":"noul","instructions":"i"},
            "c":{"type":"choice","instructions":"i","criteria":{"x":null,"y":"Y"}},
            "s":{"type":"score","instructions":"i","criteria":["lo","mid","hi"]}}}))
        .unwrap();
        let q = |i: usize| {
            let (name, r) = &r.questions[i];
            Question {
                id: name.clone(),
                kind: r.kind.into(),
                labels: r.options.clone(),
                criteria: Value::Array(r.descriptions.iter().map(|d| json!(d)).collect()),
                compute_chars: 0,
                encoding: ValidEncoding {
                    multimodal: None,
                    input_ids: vec![],
                    token_type_ids: vec![],
                    position_ids: vec![],
                    tokens: vec![],
                    offsets: vec![],
                },
                input: DecisionInput::Warmup,
            }
        };
        let v = |a: ResultValue| serde_json::to_value(a).unwrap();
        let noul = v(answer(&q(0), &[0.25, 0.75]).unwrap());
        assert_eq!(noul, json!({"type":"noul","noul":0.75}));
        let choice = v(answer(&q(1), &[0.5, 0.5]).unwrap());
        assert_eq!(
            choice,
            json!({"type":"choice","choice":"x","probabilities":{"x":0.5,"y":0.5},"confidence":0.0})
        );
        let score = v(answer(&q(2), &[0.0, 0.5, 0.5]).unwrap());
        assert_eq!(score["score"], json!(1.5));
        assert_eq!(score["legend"], json!({"0":"lo","1":"mid","2":"hi"}));
        assert_eq!(score["confidence"], json!(0.5));
        let keys: Vec<_> = score.as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            keys,
            ["type", "score", "legend", "probabilities", "confidence"]
        );
    }

    #[test]
    fn data_urls_follow_strands_checks() {
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        assert_eq!(
            data_url(png).unwrap(),
            format!("data:image/png;base64,{png}")
        );
        assert!(data_url(&format!(" data:image/x-foo;base64,{png}\n")).is_ok());
        assert!(data_url("QUI").is_err());
        assert!(data_url("R0lGODdhAQABAAAAACw=")
            .unwrap_err()
            .contains("GIF"));
        assert!(data_url("QUJD").is_err());
    }

    /// The token-id gate: every golden_vectors.jsonl request renders to the ids strands_decider
    /// publishes, text and image layouts both. STRANDS_CHECKPOINT_DIR holds the checkpoint's
    /// small files (tokenizer.json, decision_config.json, readout.safetensors,
    /// processor_config.json, golden_vectors.jsonl).
    #[test]
    #[ignore = "requires STRANDS_CHECKPOINT_DIR"]
    fn golden_vectors_render_to_strands_ids() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(std::env::var("STRANDS_CHECKPOINT_DIR")?);
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let model = Strands::load(&root, tokenizer, 1 << 20, Default::default(), true)?;
        let (mut text_q, mut image_q, mut bad) = (0, 0, 0);
        for (line, row) in std::fs::read_to_string(root.join("golden_vectors.jsonl"))?
            .lines()
            .enumerate()
        {
            let row: Value = serde_json::from_str(row)?;
            let request = parse(row["request"].clone()).map_err(anyhow::Error::msg)?;
            // Image token counts from the published spans; the processor is checked separately.
            let counts: Vec<usize> = row["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| (i["span"][1].as_u64().unwrap() - i["span"][0].as_u64().unwrap()) as usize)
                .collect();
            let spans: Vec<usize> = row["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i["span"][0].as_u64().unwrap() as usize)
                .collect();
            let state = render_content(&request.state);
            let (state_ids, starts) = model
                .state_ids(&state, &counts)
                .map_err(anyhow::Error::msg)?;
            let expected: Vec<u32> = serde_json::from_value(row["state_ids"].clone())?;
            if state_ids != expected || starts != spans {
                bad += 1;
                eprintln!("line {line}: state ids differ");
            }
            for (name, q) in &request.questions {
                let ids = model.question_ids(q).map_err(anyhow::Error::msg)?;
                let expected: Vec<u32> =
                    serde_json::from_value(row["questions"][name]["question_ids"].clone())?;
                if ids != expected {
                    bad += 1;
                    eprintln!("line {line} {name}: question ids differ");
                }
                if counts.is_empty() {
                    text_q += 1;
                } else {
                    image_q += 1;
                }
            }
        }
        eprintln!("golden: {text_q} text questions, {image_q} image questions, {bad} mismatches");
        assert_eq!(bad, 0);
        assert_eq!(text_q, 1227);
        Ok(())
    }

    /// The image placeholder counts Infinity's Gemma 4 processor gives the golden images equal
    /// the spans strands_decider publishes.
    #[tokio::test]
    #[ignore = "requires STRANDS_CHECKPOINT_DIR"]
    async fn golden_image_token_counts_match() -> anyhow::Result<()> {
        let root = std::path::PathBuf::from(std::env::var("STRANDS_CHECKPOINT_DIR")?);
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let model = Strands::load(&root, tokenizer, 1 << 20, Default::default(), true)?;
        let mut checked = 0;
        for row in std::fs::read_to_string(root.join("golden_vectors.jsonl"))?.lines() {
            let row: Value = serde_json::from_str(row)?;
            if row["images"].as_array().unwrap().is_empty() {
                continue;
            }
            let request = parse(row["request"].clone()).map_err(anyhow::Error::msg)?;
            let sources = model.image_sources(&request).map_err(anyhow::Error::msg)?;
            let images = model.prepare_images(sources).await?;
            let questions = model
                .prepare(request, Some(images))
                .map_err(anyhow::Error::msg)?;
            let expected: Vec<u32> = serde_json::from_value(row["state_ids"].clone())?;
            let q = &questions[0];
            assert_eq!(&q.encoding.input_ids[..expected.len()], expected.as_slice());
            let media = q.encoding.multimodal.as_ref().unwrap();
            for ((start, patches), span) in
                media.images.iter().zip(row["images"].as_array().unwrap())
            {
                assert_eq!(*start as u64, span["span"][0].as_u64().unwrap());
                assert_eq!(
                    (*start + patches.token_count()) as u64,
                    span["span"][1].as_u64().unwrap()
                );
            }
            checked += 1;
        }
        eprintln!("{checked} image requests match");
        assert_eq!(checked, 60);
        Ok(())
    }
}
