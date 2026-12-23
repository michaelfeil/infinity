use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser};
use infinity_v3_backend::DType;
use infinity_v3_config::{DynamicQuantization, DynamicQuantizationScope};
use opentelemetry::global;
use veil::Redact;

mod kernel_cache;

#[cfg(not(target_os = "linux"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn pct_parser(s: &str) -> Result<f32, String> {
    let v = s.parse::<f32>().map_err(|e| e.to_string())?;
    if !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "The value must be between 0.0 and 1.0, but got {}",
            v
        ));
    }
    Ok(v)
}

#[derive(Clone, Debug)]
struct Optional<T>(Option<T>);
fn optional<T>(value: &str) -> Result<Optional<T>, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    if value.eq_ignore_ascii_case("none") {
        Ok(Optional(None))
    } else {
        value
            .parse()
            .map(|v| Optional(Some(v)))
            .map_err(|e: T::Err| e.to_string())
    }
}
fn optional_string(value: &str) -> Result<Optional<String>, String> {
    optional(value)
}
fn optional_usize(value: &str) -> Result<Optional<usize>, String> {
    optional(value)
}
fn optional_pool(value: &str) -> Result<Optional<infinity_v3_backend::Pool>, String> {
    if matches!(value, "none" | "auto") {
        Ok(Optional(None))
    } else {
        clap::ValueEnum::from_str(value, false).map(|v| Optional(Some(v)))
    }
}
fn optional_protocol(
    value: &str,
) -> Result<Optional<infinity_v3_router::DecisionProtocol>, String> {
    if value == "none" {
        Ok(Optional(None))
    } else {
        clap::ValueEnum::from_str(value, false).map(|v| Optional(Some(v)))
    }
}
fn expand<T: Clone>(values: &[T], count: usize, name: &str) -> Result<Vec<T>> {
    anyhow::ensure!(
        values.is_empty() || values.len() == 1 || values.len() == count,
        "--{name} expects one value or {count} values, got {}",
        values.len()
    );
    Ok(if values.len() == 1 {
        vec![values[0].clone(); count]
    } else {
        values.to_vec()
    })
}
fn expand_optional<T: Clone>(
    values: &[Optional<T>],
    count: usize,
    name: &str,
) -> Result<Vec<Option<T>>> {
    if values.is_empty() {
        Ok(vec![None; count])
    } else {
        Ok(expand(values, count, name)?
            .into_iter()
            .map(|v| v.0)
            .collect())
    }
}

/// App Configuration
#[derive(Parser, Redact)]
#[clap(name = "infinity_v3", author, version, about, long_about = None)]
struct Args {
    /// The Hugging Face model ID, can be any model listed on <https://huggingface.co/models> with
    /// the `text-embeddings-inference` tag (meaning it's compatible with Text Embeddings
    /// Inference)
    ///
    /// Alternatively, the specified ID can also be a path to a local directory containing the
    /// necessary model files saved by the `save_pretrained(...)` methods of either Transformers or
    /// Sentence Transformers.
    /// Registered Decider, D3, and Vela3 aliases select their native decision protocols.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("MODEL_ID"),
        required = true,
        value_delimiter = ';'
    )]
    #[redact(partial)]
    model_id: Vec<String>,

    /// Public model names. Repeat per model; defaults to the checkpoint ID.
    #[clap(long, env = infinity_v3_config::infinity_env!("SERVED_MODEL_NAME"), value_delimiter = ';', value_parser = optional_string)]
    served_model_name: Vec<Optional<String>>,

    /// The actual revision of the model if you're referring to a model
    /// on the hub. You can use a specific commit id or a branch like `refs/pr/2`.
    #[clap(long, env = infinity_v3_config::infinity_env!("REVISION"), value_parser = optional_string, value_delimiter = ';')]
    revision: Vec<Optional<String>>,

    /// Optionally control the number of tokenizer workers used for payload tokenization, validation
    /// and truncation.
    /// Defaults to CPU cores minus one. Values are clamped to 1–16.
    #[clap(long, env = infinity_v3_config::infinity_env!("TOKENIZATION_WORKERS"), value_parser = optional_usize, value_delimiter = ';')]
    tokenization_workers: Vec<Optional<usize>>,

    /// Maximum waiting tokenizer jobs, independent of worker count. Counts individual inputs,
    /// not HTTP requests. When full, producers wait for space.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("TOKENIZATION_QUEUE_CAPACITY"),
        default_value = "1024",
        value_delimiter = ';'
    )]
    tokenization_queue_capacity: Vec<std::num::NonZeroUsize>,

    /// Model dtype. Auto selects bfloat16 from model config when supported, otherwise the backend default.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("DTYPE"),
        value_enum,
        default_value = "auto",
        value_delimiter = ';'
    )]
    dtype: Vec<DType>,

    /// Advanced backend override; normally determined by the build/image.
    /// Runtime selection is rarely needed; single-backend builds select it automatically.
    /// When several are compiled, defaults to LibTorch, then python-backend.
    /// This flag cannot enable an uncompiled backend.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("BACKEND"),
        value_enum,
        default_value = infinity_v3_backend::BackendKind::default().as_str(),
        value_delimiter = ';'
    )]
    backend: Vec<infinity_v3_backend::BackendKind>,

    /// Accelerator family for LibTorch. Auto selects CUDA when available, otherwise CPU;
    /// `mps` (Apple GPU) must be requested explicitly.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("TORCH_DEVICE"),
        value_enum,
        default_value = "auto",
        value_delimiter = ';'
    )]
    torch_device: Vec<infinity_v3_backend::TorchDevice>,

    /// JSON object for the Python backend. The backend key selects the plugin.
    /// Other keys are passed to the plugin.
    #[clap(long, env = infinity_v3_config::infinity_env!("PYTHON_CONFIG"), value_parser = optional_string)]
    python_config: Vec<Optional<String>>,

    /// Optionally control the pooling method for embedding models.
    ///
    /// If `pooling` is not set, the pooling configuration will be parsed from the
    /// model `1_Pooling/config.json` configuration.
    ///
    /// If `pooling` is set, it will override the model pooling configuration
    #[clap(long, env = infinity_v3_config::infinity_env!("POOLING"), value_parser = optional_pool, value_delimiter = ';')]
    pooling: Vec<Optional<infinity_v3_backend::Pool>>,

    /// Serve a decision model with its trained prompt on /v1/systemone.
    #[clap(long, env = infinity_v3_config::infinity_env!("DECISION_PROTOCOL"), value_parser = optional_protocol, value_delimiter = ';')]
    decision_protocol: Vec<Optional<infinity_v3_router::DecisionProtocol>>,

    /// HTTPS host patterns for remote media. Defaults to trusted cloud object-storage endpoints.
    /// An explicit list replaces the defaults; --image-allowed-hosts= permits inline media only.
    /// Wildcards occupy whole DNS labels; a leading *. matches any subdomain depth.
    #[clap(long, env = infinity_v3_config::infinity_env!("IMAGE_ALLOWED_HOSTS"), value_delimiter = ',', default_values_t = infinity_v3_core::multimodal::default_image_allowed_hosts())]
    image_allowed_hosts: Vec<String>,

    /// Memory budget for encoded images, CPU processing and prepared image patches, in MiB.
    #[clap(
        long,
        env = infinity_v3_config::infinity_env!("IMAGE_MEMORY_BUDGET_MIB"),
        default_value = "4096",
        value_delimiter = ';'
    )]
    image_memory_budget_mib: Vec<usize>,

    /// The maximum amount of concurrent requests for this particular deployment.
    /// Having a low limit will refuse clients requests instead of having them
    /// wait for too long and is usually good to handle backpressure correctly.
    #[clap(
        default_value = "512",
        long,
        env = infinity_v3_config::infinity_env!("MAX_CONCURRENT_REQUESTS"),
        value_delimiter = ';'
    )]
    max_concurrent_requests: Vec<usize>,

    /// Virtual queue age bonus for priority requests, in milliseconds; zero disables priority scheduling.
    #[clap(long, default_value = "1000", env = infinity_v3_config::infinity_env!("PRIORITY_QUEUE_BONUS_MS"), value_delimiter = ';')]
    priority_queue_bonus_ms: Vec<u64>,

    /// Virtual enqueue-time offset for flex requests, in milliseconds; zero disables flex scheduling.
    #[clap(long, default_value = "10000", env = infinity_v3_config::infinity_env!("FLEX_QUEUE_OFFSET_MS"), value_delimiter = ';')]
    flex_queue_offset_ms: Vec<u64>,

    /// **IMPORTANT** This is one critical control to allow maximum usage
    /// of the available hardware.
    ///
    /// This represents the total amount of potential tokens within a batch.
    ///
    /// For `max_batch_tokens=1000`, you could fit `10` queries of `total_tokens=100`
    /// or a single query of `1000` tokens.
    ///
    /// Overall this number should be the largest possible until the model is compute bound.
    /// Since the actual memory overhead depends on the model implementation,
    /// infinity_v3 cannot infer this number automatically.
    #[clap(
        default_value = "16384",
        long,
        env = infinity_v3_config::infinity_env!("MAX_BATCH_TOKENS"),
        value_delimiter = ';'
    )]
    max_batch_tokens: Vec<usize>,

    /// Expanded token ceiling for block-attention question fanout. Defaults to
    /// --max-batch-tokens. A larger value budgets shared prefixes once for compute,
    /// while bounding expanded input and attention K/V storage separately.
    #[clap(long, env = infinity_v3_config::infinity_env!("MAX_BATCH_EXPANDED_TOKENS"), value_parser = optional_usize, value_delimiter = ';')]
    max_batch_expanded_tokens: Vec<Optional<usize>>,

    /// Maximum tokens per sequence, including formatted prompts and image tokens.
    /// Defaults to the model limit, bounded by --max-batch-tokens.
    #[clap(long, env = infinity_v3_config::infinity_env!("MAX_SEQUENCE_LENGTH"), value_parser = optional::<std::num::NonZeroUsize>, value_delimiter = ';')]
    max_sequence_length: Vec<Optional<std::num::NonZeroUsize>>,

    /// Optionally control the maximum number of individual requests in a batch
    #[clap(long, env = infinity_v3_config::infinity_env!("MAX_BATCH_REQUESTS"), value_parser = optional_usize, value_delimiter = ';')]
    max_batch_requests: Vec<Optional<usize>>,

    /// Dynamic projection quantization for LibTorch models: none, fp8, mxfp8, or nvfp4.
    /// This is independent of --dtype. MXFP8 and NVFP4 require bfloat16; FP8 accepts float16 or bfloat16.
    /// Per-model values may be separated by ';' or passed repeatedly. Defaults to none.
    #[clap(long, env = infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION"), value_enum, default_value = "none", value_delimiter = ';')]
    dynamic_quantization: Vec<DynamicQuantization>,

    /// Dynamic quantization scope: auto, mlp, or all.
    /// Auto uses all-linear dynamic quantization for eligible dense decoders and MLP-only for encoders.
    /// Per-model values may be separated by ';' or passed repeatedly. Defaults to auto.
    #[clap(long, env = infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION_SCOPE"), value_enum, default_value = "auto", value_delimiter = ';')]
    dynamic_quantization_scope: Vec<DynamicQuantizationScope>,

    /// RadixMLP threshold.
    ///
    /// Set the threshold for RadixMLP.
    /// If the compression ratio is lower than the threshold, RadixMLP will be used.
    /// The default is 0.92 for most models, and 0.0 (force disabled) for bidirectional models.
    #[clap(long, env = infinity_v3_config::infinity_env!("RADIX_MLP_THRESHOLD"), default_value = "0.92", value_parser = pct_parser, value_delimiter = ';')]
    radix_mlp_threshold: Vec<f32>,

    /// Control the maximum number of inputs that a client can send in a single request
    #[clap(
        default_value = "32",
        long,
        env = infinity_v3_config::infinity_env!("MAX_CLIENT_BATCH_SIZE"),
        value_delimiter = ';'
    )]
    max_client_batch_size: Vec<usize>,

    /// Maximum number of questions in one /v1/systemone request.
    /// Independent of max-client-batch-size; model option budgets still apply.
    #[clap(
        default_value = "512",
        long,
        env = infinity_v3_config::infinity_env!("MAX_DECISION_QUESTIONS"),
        value_delimiter = ';'
    )]
    max_decision_questions: Vec<std::num::NonZeroUsize>,

    /// Automatically truncate inputs that are longer than the maximum supported size.
    /// Enabled by default; use --auto-truncate=false to reject oversized inputs.
    #[clap(long, env = infinity_v3_config::infinity_env!("AUTO_TRUNCATE"), action = clap::ArgAction::Append, num_args = 0..=1, default_missing_value = "true", default_value = "true", value_delimiter = ';')]
    auto_truncate: Vec<bool>,

    /// The name of the prompt that should be used by default for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``default_prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    ///
    /// The argument '--default-prompt-name <DEFAULT_PROMPT_NAME>' cannot be used with
    /// '--default-prompt <DEFAULT_PROMPT>`
    #[clap(long, env = infinity_v3_config::infinity_env!("DEFAULT_PROMPT_NAME"), value_parser = optional_string, value_delimiter = ';')]
    default_prompt_name: Vec<Optional<String>>,

    /// The prompt that should be used by default for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// For example if ``default_prompt`` is "query: " then the sentence "What is the capital of
    /// France?" will be encoded as "query: What is the capital of France?" because the prompt
    /// text will be prepended before any text to encode.
    ///
    /// The argument '--default-prompt <DEFAULT_PROMPT>' cannot be used with
    /// '--default-prompt-name <DEFAULT_PROMPT_NAME>`
    #[clap(long, env = infinity_v3_config::infinity_env!("DEFAULT_PROMPT"), value_parser = optional_string)]
    default_prompt: Vec<Optional<String>>,

    /// Optionally, define the path to the Dense module required for some embedding models.
    ///
    /// Some embedding models require an extra `Dense` module which contains a single Linear layer
    /// and an activation function. By default, those `Dense` modules are stored under the `2_Dense`
    /// directory, but there might be cases where different `Dense` modules are provided, to
    /// convert the pooled embeddings into different dimensions, available as `2_Dense_<dims>` e.g.
    /// https://huggingface.co/NovaSearch/stella_en_400M_v5.
    ///
    /// Note that this argument is optional, only required to be set if there is no `modules.json`
    /// file or when you want to override a single Dense module path.
    #[clap(long, env = infinity_v3_config::infinity_env!("DENSE_PATH"), value_parser = optional_string, value_delimiter = ';')]
    dense_path: Vec<Optional<String>>,

    /// Use one explicit accelerator device. CUDA otherwise uses all visible devices.
    #[clap(long, env = infinity_v3_config::infinity_env!("DEVICE_ID"), value_parser = optional_usize, value_delimiter = ';')]
    device_id: Vec<Optional<usize>>,

    /// Visible CUDA ordinals for data-parallel replicas, e.g. 0,1, or auto.
    #[clap(long, env = infinity_v3_config::infinity_env!("BACKEND_DEVICE_IDS"), value_parser = optional_string, value_delimiter = ';')]
    backend_device_ids: Vec<Optional<String>>,

    /// [DEPRECATED IN FAVOR OF `--hf-token`] Your Hugging Face Hub token
    #[clap(long, env = infinity_v3_config::infinity_env!("HF_API_TOKEN"), hide = true)]
    #[redact(partial)]
    hf_api_token: Option<String>,

    /// Your Hugging Face Hub token
    #[clap(long, env = infinity_v3_config::infinity_env!("HF_TOKEN"), conflicts_with = "hf_api_token")]
    #[redact(partial)]
    hf_token: Option<String>,

    /// The IP address to listen on
    #[clap(default_value = "0.0.0.0", long, env = infinity_v3_config::infinity_env!("HOSTNAME"))]
    hostname: String,

    /// The port to listen on.
    #[clap(default_value = "3000", long, short, env = infinity_v3_config::infinity_env!("PORT"))]
    port: u16,

    /// The location of the huggingface hub cache.
    /// Used to override the location if you want to provide a mounted disk for instance
    #[clap(long, env = infinity_v3_config::infinity_env!("HUGGINGFACE_HUB_CACHE"))]
    huggingface_hub_cache: Option<String>,

    /// Payload size limit in bytes
    ///
    /// Default is 8MB
    #[clap(default_value = "8000000", long, env = infinity_v3_config::infinity_env!("PAYLOAD_LIMIT"))]
    payload_limit: usize,

    /// Set an api key for request authorization.
    ///
    /// By default the server responds to every request. With an api key set, the requests must have the Authorization header set with the api key as Bearer token.
    #[clap(long, env = infinity_v3_config::infinity_env!("API_KEY"))]
    api_key: Option<String>,

    /// Outputs the logs in JSON format (useful for telemetry)
    #[clap(long, env = infinity_v3_config::infinity_env!("JSON_OUTPUT"))]
    json_output: bool,

    // Whether or not to include the log trace through spans
    #[clap(long, env = infinity_v3_config::infinity_env!("DISABLE_SPANS"))]
    disable_spans: bool,

    /// The grpc endpoint for opentelemetry. Telemetry is sent to this endpoint as OTLP over gRPC.
    /// e.g. `http://localhost:4317`
    #[clap(long, env = infinity_v3_config::infinity_env!("OTLP_ENDPOINT"))]
    otlp_endpoint: Option<String>,

    /// The service name for opentelemetry.
    /// e.g. `infinity_v3.server`
    #[clap(
        default_value = "infinity_v3.server",
        long,
        env = infinity_v3_config::infinity_env!("OTLP_SERVICE_NAME")
    )]
    otlp_service_name: String,

    /// The Prometheus port to listen on.
    #[clap(default_value = "9000", long, env = infinity_v3_config::infinity_env!("PROMETHEUS_PORT"))]
    prometheus_port: u16,

    #[clap(long, env = infinity_v3_config::infinity_env!("CORS_ALLOW_ORIGIN"))]
    cors_allow_origin: Option<Vec<String>>,
}

impl Args {
    fn models(&self) -> Result<Vec<infinity_v3_router::ModelSettings>> {
        let count = self.model_id.len();
        anyhow::ensure!(count > 0, "At least one --model-id is required");
        let served_model_name =
            expand_optional(&self.served_model_name, count, "served-model-name")?;
        let tokenization_queue_capacity = expand(
            &self.tokenization_queue_capacity,
            count,
            "tokenization-queue-capacity",
        )?;
        let backend = expand(&self.backend, count, "backend")?;
        let torch_device = expand(&self.torch_device, count, "torch-device")?;
        let python_config = expand_optional(&self.python_config, count, "python-config")?;
        let image_memory_budget_mib = expand(
            &self.image_memory_budget_mib,
            count,
            "image-memory-budget-mib",
        )?;
        let priority_queue_bonus_ms = expand(
            &self.priority_queue_bonus_ms,
            count,
            "priority-queue-bonus-ms",
        )?;
        let flex_queue_offset_ms =
            expand(&self.flex_queue_offset_ms, count, "flex-queue-offset-ms")?;
        let max_concurrent_requests = expand(
            &self.max_concurrent_requests,
            count,
            "max-concurrent-requests",
        )?;
        let max_batch_tokens = expand(&self.max_batch_tokens, count, "max-batch-tokens")?;
        let max_batch_expanded_tokens = expand_optional(
            &self.max_batch_expanded_tokens,
            count,
            "max-batch-expanded-tokens",
        )?;
        let max_sequence_length =
            expand_optional(&self.max_sequence_length, count, "max-sequence-length")?;
        let radix_mlp_threshold = expand(&self.radix_mlp_threshold, count, "radix-mlp-threshold")?;
        let max_client_batch_size =
            expand(&self.max_client_batch_size, count, "max-client-batch-size")?;
        let max_decision_questions = expand(
            &self.max_decision_questions,
            count,
            "max-decision-questions",
        )?;
        let revision = expand_optional(&self.revision, count, "revision")?;
        let tokenization_workers =
            expand_optional(&self.tokenization_workers, count, "tokenization-workers")?;
        let dtype = expand(&self.dtype, count, "dtype")?;
        let pooling = expand_optional(&self.pooling, count, "pooling")?;
        let decision_protocol =
            expand_optional(&self.decision_protocol, count, "decision-protocol")?;
        let max_batch_requests =
            expand_optional(&self.max_batch_requests, count, "max-batch-requests")?;
        let default_prompt_name =
            expand_optional(&self.default_prompt_name, count, "default-prompt-name")?;
        let default_prompt = expand_optional(&self.default_prompt, count, "default-prompt")?;
        let dense_path = expand_optional(&self.dense_path, count, "dense-path")?;
        let device_id = expand_optional(&self.device_id, count, "device-id")?;
        let backend_device_ids =
            expand_optional(&self.backend_device_ids, count, "backend-device-ids")?;
        let dynamic_quantization =
            expand(&self.dynamic_quantization, count, "dynamic-quantization")?;
        let dynamic_quantization_scope = expand(
            &self.dynamic_quantization_scope,
            count,
            "dynamic-quantization-scope",
        )?;
        let auto_truncate = expand(&self.auto_truncate, count, "auto-truncate")?;
        (0..count)
            .map(|i| {
                Ok(infinity_v3_router::ModelSettings {
                    model_id: self.model_id[i].clone(),
                    served_model_name: served_model_name[i].clone(),
                    revision: revision[i].clone(),
                    tokenization_workers: tokenization_workers[i],
                    tokenization_queue_capacity: tokenization_queue_capacity[i],
                    dtype: Some(dtype[i].clone()),
                    pooling: pooling[i].clone(),
                    decision_protocol: decision_protocol[i].clone(),
                    priority_queue_bonus_ms: priority_queue_bonus_ms[i],
                    flex_queue_offset_ms: flex_queue_offset_ms[i],
                    max_concurrent_requests: max_concurrent_requests[i],
                    max_batch_tokens: max_batch_tokens[i],
                    max_batch_expanded_tokens: max_batch_expanded_tokens[i],
                    max_sequence_length: max_sequence_length[i],
                    max_batch_requests: max_batch_requests[i],
                    radix_mlp_threshold: radix_mlp_threshold[i],
                    dynamic_quantization: dynamic_quantization[i],
                    dynamic_quantization_scope: dynamic_quantization_scope[i],
                    max_client_batch_size: max_client_batch_size[i],
                    max_decision_questions: max_decision_questions[i].get(),
                    auto_truncate: auto_truncate[i],
                    default_prompt: default_prompt[i].clone(),
                    default_prompt_name: default_prompt_name[i].clone(),
                    dense_path: dense_path[i].clone(),
                    device_id: device_id[i],
                    backend_device_ids: backend_device_ids[i].clone(),
                    backend_kind: backend[i],
                    torch_device: torch_device[i],
                    python_config: python_config[i].clone(),
                    multimodal_config: infinity_v3_core::multimodal::MultimodalConfig {
                        allowed_image_hosts: self
                            .image_allowed_hosts
                            .iter()
                            .filter(|host| !host.is_empty())
                            .cloned()
                            .collect(),
                        memory_budget_bytes: image_memory_budget_mib[i]
                            .checked_mul(1024 * 1024)
                            .ok_or_else(|| anyhow::anyhow!("Image memory budget is too large"))?,
                        ..Default::default()
                    },
                })
            })
            .collect()
    }
}

fn command_with_environment() -> clap::Command {
    let mut command = Args::command();
    let fallbacks = command
        .get_arguments()
        .filter_map(|arg| {
            let env = arg.get_env()?.to_str()?;
            let legacy = env.strip_prefix(infinity_v3_config::infinity_env!(""))?;
            if std::env::var_os(env).is_none() && std::env::var_os(legacy).is_some() {
                Some((arg.get_id().to_string(), legacy.to_owned()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    for (id, env) in fallbacks {
        command = command.mut_arg(id, |arg| {
            arg.env(Box::leak(env.into_boxed_str()) as &'static str)
        });
    }
    command
}

fn args_from_matches(matches: &clap::ArgMatches) -> Result<Args> {
    let mut args = Args::from_arg_matches(matches)?;
    if matches.value_source("default_prompt") == Some(clap::parser::ValueSource::EnvVariable) {
        if let Some(Optional(Some(value))) = args.default_prompt.first() {
            if value.trim_start().starts_with('[') {
                args.default_prompt = serde_json::from_str::<Vec<Option<String>>>(value)
                    .context("Default prompt ENV list must be a JSON array of strings or null")?
                    .into_iter()
                    .map(Optional)
                    .collect();
            }
        }
    }
    Ok(args)
}

fn main() -> Result<()> {
    #[cfg(all(feature = "python-backend", target_os = "linux"))]
    if let Some(result) = infinity_v3_backend::python_child_from_environment() {
        return result.map_err(Into::into);
    }
    // Pattern match configuration
    let args = args_from_matches(&command_with_environment().get_matches())?;
    infinity_v3_config::validate_retired_dynamic_quantization_env(|name| std::env::var_os(name))
        .map_err(anyhow::Error::msg)?;

    let configs = args.models()?;
    let kernel_cache = kernel_cache::configure(&configs)?;

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Could not initialize Tokio runtime")?
        .block_on(run(args, configs, kernel_cache))
}

async fn run(
    args: Args,
    configs: Vec<infinity_v3_router::ModelSettings>,
    kernel_cache: Option<std::path::PathBuf>,
) -> Result<()> {
    // Initialize logging and telemetry
    let global_tracer = infinity_v3_router::init_logging(
        args.otlp_endpoint.as_ref(),
        args.otlp_service_name.clone(),
        args.json_output,
        args.disable_spans,
    );

    tracing::info!("{args:?}");
    if let Some(directory) = kernel_cache {
        tracing::info!(directory = %directory.display(), "GPU kernel cache configured");
    }

    // Hack to trim pages regularly
    // see: https://www.algolia.com/blog/engineering/when-allocators-are-hoarding-your-precious-memory/
    // and: https://github.com/huggingface/text-embeddings-inference/issues/156
    #[cfg(target_os = "linux")]
    tokio::spawn(async move {
        use tokio::time::Duration;
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            unsafe {
                libc::malloc_trim(0);
            }
        }
    });

    // Since `--hf-api-token` is deprecated in favor of `--hf-token`, we need to still make sure
    // that if the user provides the token with `--hf-api-token` the token is still parsed properly
    if args.hf_api_token.is_some() {
        tracing::warn!("The `--hf-api-token` argument (and the `HF_API_TOKEN` env var) is deprecated and will be removed in a future version. Please use `--hf-token` (or the `HF_TOKEN` env var) instead.");
    }
    infinity_v3_router::run_models(
        configs,
        args.hf_token.or(args.hf_api_token),
        Some(args.hostname),
        args.port,
        args.huggingface_hub_cache,
        args.payload_limit,
        args.api_key,
        args.prometheus_port,
        args.cors_allow_origin,
    )
    .await?;

    if global_tracer {
        // Shutdown tracer
        global::shutdown_tracer_provider();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[serial_test::serial]
    fn queue_tier_options_default_broadcast_and_validate() {
        let args = Args::try_parse_from(["infinity_v3", "--model-id", "a"]).unwrap();
        assert_eq!(args.models().unwrap()[0].priority_queue_bonus_ms, 1000);
        assert_eq!(args.models().unwrap()[0].flex_queue_offset_ms, 10000);
        for flag in ["--priority-queue-bonus-ms", "--flex-queue-offset-ms"] {
            for (value, expected) in [("250", [250, 250]), ("0;1500", [0, 1500])] {
                let args = Args::try_parse_from([
                    "infinity_v3",
                    "--model-id",
                    "a",
                    "--model-id",
                    "b",
                    flag,
                    value,
                ])
                .unwrap();
                let models = args.models().unwrap();
                assert_eq!(
                    [
                        if flag == "--priority-queue-bonus-ms" {
                            models[0].priority_queue_bonus_ms
                        } else {
                            models[0].flex_queue_offset_ms
                        },
                        if flag == "--priority-queue-bonus-ms" {
                            models[1].priority_queue_bonus_ms
                        } else {
                            models[1].flex_queue_offset_ms
                        }
                    ],
                    expected
                );
            }
            for invalid in ["-1", "1.5", "abc"] {
                assert!(
                    Args::try_parse_from(["infinity_v3", "--model-id", "a", flag, invalid])
                        .is_err()
                );
            }
            let args =
                Args::try_parse_from(["infinity_v3", "--model-id", "a", flag, "0;1000"]).unwrap();
            assert!(args.models().is_err());
        }
    }

    #[test]
    #[serial_test::serial]
    fn model_options_broadcast_align_and_preserve_single_model_flags() {
        for (flags, truncate, hosts) in [
            (
                vec![],
                true,
                infinity_v3_core::multimodal::default_image_allowed_hosts(),
            ),
            (
                vec!["--auto-truncate=false", "--image-allowed-hosts="],
                false,
                vec![],
            ),
            (
                vec!["--image-allowed-hosts=media.example.com"],
                true,
                vec!["media.example.com".into()],
            ),
        ] {
            let args =
                Args::try_parse_from(["infinity_v3", "--model-id", "a"].into_iter().chain(flags))
                    .unwrap();
            let model = args.models().unwrap().remove(0);
            assert_eq!(model.auto_truncate, truncate);
            assert_eq!(model.multimodal_config.allowed_image_hosts, hosts);
        }
        let env = infinity_v3_config::infinity_env!("IMAGE_ALLOWED_HOSTS");
        let previous = std::env::var_os(env);
        std::env::set_var(env, "");
        let args = Args::try_parse_from(["infinity_v3", "--model-id", "a"]).unwrap();
        assert!(args.models().unwrap()[0]
            .multimodal_config
            .allowed_image_hosts
            .is_empty());
        match previous {
            Some(value) => std::env::set_var(env, value),
            None => std::env::remove_var(env),
        }

        let args = Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--model-id",
            "b",
            "--served-model-name",
            "embed;rerank",
            "--backend",
            "libtorch",
            "--torch-device",
            "cpu",
            "--max-batch-tokens",
            "100;200",
            "--max-batch-expanded-tokens",
            "none;800",
            "--max-sequence-length",
            "64;none",
            "--revision",
            "none;main",
            "--pooling",
            "mean;none",
            "--decision-protocol",
            "none;pplx",
            "--auto-truncate",
            "true;false",
        ])
        .unwrap();
        let models = args.models().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].served_model_name.as_deref(), Some("embed"));
        assert_eq!(models[1].served_model_name.as_deref(), Some("rerank"));
        assert_eq!(models[0].max_batch_tokens, 100);
        assert_eq!(models[1].max_batch_tokens, 200);
        assert_eq!(models[0].max_batch_expanded_tokens, None);
        assert_eq!(models[1].max_batch_expanded_tokens, Some(800));
        assert_eq!(models[0].max_sequence_length.unwrap().get(), 64);
        assert_eq!(models[1].max_sequence_length, None);
        assert_eq!(models[0].revision, None);
        assert_eq!(models[1].revision.as_deref(), Some("main"));
        assert!(models[0].auto_truncate && !models[1].auto_truncate);
        assert_eq!(models[0].backend_kind, models[1].backend_kind);
        let truncated = Args::try_parse_from(["infinity_v3", "--model-id", "a", "--auto-truncate"])
            .unwrap()
            .models()
            .unwrap();
        assert!(truncated[0].auto_truncate);
        assert_eq!(truncated[0].dynamic_quantization, DynamicQuantization::None);
        assert_eq!(
            truncated[0].dynamic_quantization_scope,
            DynamicQuantizationScope::Auto
        );
        assert_eq!(truncated[0].max_sequence_length, None);
        assert!(Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--max-sequence-length",
            "0",
        ])
        .is_err());
        for ids in ["a", "a;b"] {
            let matches = Args::command()
                .try_get_matches_from([
                    "infinity_v3",
                    "--model-id",
                    ids,
                    "--default-prompt",
                    "Represent this; retrieve it",
                ])
                .unwrap();
            let models = args_from_matches(&matches).unwrap().models().unwrap();
            assert!(models.iter().all(
                |model| model.default_prompt.as_deref() == Some("Represent this; retrieve it")
            ));
        }
        let matches = Args::command()
            .try_get_matches_from([
                "infinity_v3",
                "--model-id",
                "a;b",
                "--default-prompt",
                "first; prompt",
                "--default-prompt",
                "second; prompt",
            ])
            .unwrap();
        let models = args_from_matches(&matches).unwrap().models().unwrap();
        assert_eq!(models[0].default_prompt.as_deref(), Some("first; prompt"));
        assert_eq!(models[1].default_prompt.as_deref(), Some("second; prompt"));
        let mismatch =
            Args::try_parse_from(["infinity_v3", "--model-id", "a;b;c", "--device-id", "0;1"])
                .unwrap();
        assert!(mismatch.models().is_err());
        // The build default applies to every model; per-model overrides remain available.
        let backend_env = infinity_v3_config::infinity_env!("BACKEND");
        let previous_backend = std::env::var_os(backend_env);
        std::env::remove_var(backend_env);
        let models = Args::try_parse_from(["infinity_v3", "--model-id", "a;b"])
            .unwrap()
            .models()
            .unwrap();
        let expected = infinity_v3_backend::BackendKind::default();
        assert!(models.iter().all(|m| m.backend_kind == expected));
        let models = Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a;b",
            "--backend",
            "libtorch;libtorch",
        ])
        .unwrap()
        .models()
        .unwrap();
        assert_eq!(
            models[0].backend_kind,
            infinity_v3_backend::BackendKind::Libtorch
        );
        assert_eq!(
            models[1].backend_kind,
            infinity_v3_backend::BackendKind::Libtorch
        );
        std::env::set_var(backend_env, "libtorch");
        let models = Args::try_parse_from(["infinity_v3", "--model-id", "a;b"])
            .unwrap()
            .models()
            .unwrap();
        assert!(models
            .iter()
            .all(|m| m.backend_kind == infinity_v3_backend::BackendKind::Libtorch));
        match previous_backend {
            Some(value) => std::env::set_var(backend_env, value),
            None => std::env::remove_var(backend_env),
        }
        // Verify that help and environment parsing use the same compiled names.
        let help = Args::command().render_long_help().to_string();
        assert!(help.contains(infinity_v3_config::infinity_env!("MODEL_ID")));
        let model_env = infinity_v3_config::infinity_env!("MODEL_ID");
        let previous = std::env::var_os(model_env);
        let previous_legacy = std::env::var_os("MODEL_ID");
        std::env::set_var("MODEL_ID", "legacy-model");
        std::env::remove_var(model_env);
        let matches = command_with_environment()
            .try_get_matches_from(["infinity_v3"])
            .unwrap();
        assert_eq!(
            args_from_matches(&matches).unwrap().model_id,
            vec!["legacy-model"]
        );
        std::env::set_var(model_env, "prefixed-model");
        let matches = command_with_environment()
            .try_get_matches_from(["infinity_v3"])
            .unwrap();
        assert_eq!(
            args_from_matches(&matches).unwrap().model_id,
            vec!["prefixed-model"]
        );
        let matches = command_with_environment()
            .try_get_matches_from(["infinity_v3", "--model-id", "cli-model"])
            .unwrap();
        assert_eq!(
            args_from_matches(&matches).unwrap().model_id,
            vec!["cli-model"]
        );
        for (key, value) in [(model_env, previous), ("MODEL_ID", previous_legacy)] {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        // Serialized so temporary environment changes do not race other tests.
        let original_prompt = std::env::var_os(infinity_v3_config::infinity_env!("DEFAULT_PROMPT"));
        std::env::set_var(
            infinity_v3_config::infinity_env!("DEFAULT_PROMPT"),
            r#"["first; prompt",null]"#,
        );
        let matches = Args::command()
            .try_get_matches_from(["infinity_v3", "--model-id", "a;b"])
            .unwrap();
        let models = args_from_matches(&matches).unwrap().models().unwrap();
        assert_eq!(models[0].default_prompt.as_deref(), Some("first; prompt"));
        assert_eq!(models[1].default_prompt, None);
        let matches = Args::command()
            .try_get_matches_from([
                "infinity_v3",
                "--model-id",
                "a;b",
                "--default-prompt",
                "[literal; prompt]",
            ])
            .unwrap();
        let models = args_from_matches(&matches).unwrap().models().unwrap();
        assert!(models
            .iter()
            .all(|model| model.default_prompt.as_deref() == Some("[literal; prompt]")));
        match original_prompt {
            Some(value) => {
                std::env::set_var(infinity_v3_config::infinity_env!("DEFAULT_PROMPT"), value)
            }
            None => std::env::remove_var(infinity_v3_config::infinity_env!("DEFAULT_PROMPT")),
        }
    }

    #[test]
    #[serial_test::serial]
    fn torch_device_flag_accepts_every_accelerator_family() {
        use infinity_v3_backend::TorchDevice;
        for (value, expected) in [
            ("auto", TorchDevice::Auto),
            ("cpu", TorchDevice::Cpu),
            ("cuda", TorchDevice::Cuda),
            ("mps", TorchDevice::Mps),
        ] {
            let models =
                Args::try_parse_from(["infinity_v3", "--model-id", "a", "--torch-device", value])
                    .unwrap()
                    .models()
                    .unwrap();
            assert_eq!(models[0].torch_device, expected);
        }
        assert!(Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--torch-device",
            "metal"
        ])
        .is_err());
    }

    #[test]
    #[serial_test::serial]
    fn dynamic_quantization_flags_expand_per_model_and_reject_invalid_values() {
        let models = Args::try_parse_from(["infinity_v3", "--model-id", "a"])
            .unwrap()
            .models()
            .unwrap();
        assert_eq!(models[0].dynamic_quantization, DynamicQuantization::None);
        assert_eq!(
            models[0].dynamic_quantization_scope,
            DynamicQuantizationScope::Auto
        );

        for (value, expected) in [
            ("none", DynamicQuantization::None),
            ("fp8", DynamicQuantization::Fp8),
            ("mxfp8", DynamicQuantization::Mxfp8),
            ("nvfp4", DynamicQuantization::Nvfp4),
        ] {
            let models = Args::try_parse_from([
                "infinity_v3",
                "--model-id",
                "a",
                "--dynamic-quantization",
                value,
            ])
            .unwrap()
            .models()
            .unwrap();
            assert_eq!(models[0].dynamic_quantization, expected);
        }

        let models = Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a;b",
            "--dynamic-quantization",
            "fp8;nvfp4",
            "--dynamic-quantization-scope",
            "mlp;all",
        ])
        .unwrap()
        .models()
        .unwrap();
        assert_eq!(models[0].dynamic_quantization, DynamicQuantization::Fp8);
        assert_eq!(
            models[0].dynamic_quantization_scope,
            DynamicQuantizationScope::Mlp
        );
        assert_eq!(models[1].dynamic_quantization, DynamicQuantization::Nvfp4);
        assert_eq!(
            models[1].dynamic_quantization_scope,
            DynamicQuantizationScope::All
        );

        let models = Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a;b",
            "--dynamic-quantization",
            "mxfp8",
            "--dynamic-quantization",
            "fp8",
        ])
        .unwrap()
        .models()
        .unwrap();
        assert_eq!(models[0].dynamic_quantization, DynamicQuantization::Mxfp8);
        assert_eq!(models[1].dynamic_quantization, DynamicQuantization::Fp8);

        assert!(Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--dynamic-quantization",
            "int8",
        ])
        .is_err());
        assert!(Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--dynamic-quantization-scope",
            "layers",
        ])
        .is_err());
        assert!(
            Args::try_parse_from(["infinity_v3", "--model-id", "a", "--enable-fp8-dynamic",])
                .is_err()
        );
        assert!(
            Args::try_parse_from(["infinity_v3", "--model-id", "a", "--quantization", "fp8",])
                .is_err()
        );
        assert!(Args::try_parse_from([
            "infinity_v3",
            "--model-id",
            "a",
            "--dynamic-quantization",
            "fp8;mxfp8",
        ])
        .unwrap()
        .models()
        .is_err());
    }

    #[test]
    #[serial_test::serial]
    fn dynamic_quantization_environment_precedence_and_mixed_models() {
        let names = [
            infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION"),
            "DYNAMIC_QUANTIZATION",
            infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION_SCOPE"),
            "DYNAMIC_QUANTIZATION_SCOPE",
        ];
        let previous: Vec<_> = names
            .iter()
            .map(|name| (*name, std::env::var_os(name)))
            .collect();
        for name in names {
            std::env::remove_var(name);
        }
        let parse = |models: &str| {
            let matches = command_with_environment()
                .try_get_matches_from(["infinity_v3", "--model-id", models])
                .unwrap();
            args_from_matches(&matches)
                .unwrap()
                .models()
                .unwrap()
                .into_iter()
                .map(|model| (model.dynamic_quantization, model.dynamic_quantization_scope))
                .collect::<Vec<_>>()
        };

        std::env::set_var("DYNAMIC_QUANTIZATION", "mxfp8");
        std::env::set_var("DYNAMIC_QUANTIZATION_SCOPE", "mlp");
        let fallback = parse("a");
        std::env::set_var(
            infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION"),
            "fp8;nvfp4",
        );
        std::env::set_var(
            infinity_v3_config::infinity_env!("DYNAMIC_QUANTIZATION_SCOPE"),
            "mlp;all",
        );
        let mixed = parse("a;b");
        for (name, value) in previous {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }

        assert_eq!(
            fallback,
            vec![(DynamicQuantization::Mxfp8, DynamicQuantizationScope::Mlp)]
        );
        assert_eq!(
            mixed,
            vec![
                (DynamicQuantization::Fp8, DynamicQuantizationScope::Mlp),
                (DynamicQuantization::Nvfp4, DynamicQuantizationScope::All),
            ]
        );
    }
}
