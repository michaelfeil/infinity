//! Local Rust-to-Rust transport for the Python backend.
use crate::{parse_config, PythonBackend, PythonBackendConfig};
use iceoryx2::port::{client::Client, server::Server};
use iceoryx2::prelude::*;
use iceoryx2::service::port_factory::request_response::PortFactory as RequestResponseFactory;
use infinity_v3_backend_core::{
    Backend, BackendError, Batch, Embedding, Embeddings, ModelType, Predictions, ServingLimits,
    TokenPredictions,
};
use pyo3::prelude::*;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "INFINITY_INTERNAL_PYTHON_CHILD_V1";
const MAX_MESSAGE: usize = 64 * 1024 * 1024;
const POLL: Duration = Duration::from_millis(1);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60 * 60);
type Service = ipc_threadsafe::Service;
type RpcClient = Client<Service, [u8], (), [u8], ()>;
type RpcServer = Server<Service, [u8], (), [u8], ()>;
type RpcService = RequestResponseFactory<Service, [u8], (), [u8], ()>;

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessGroup {
    #[serde(default)]
    env: BTreeMap<String, String>,
    devices: Option<Vec<usize>>,
}

fn process_groups(config: &PythonBackendConfig) -> Result<Vec<ProcessGroup>, BackendError> {
    let parsed = parse_config(config)?;
    let groups = Python::attach(|py| {
        crate::executor::add_python_paths(py);
        let discovery = py.import("infinity_v3_python.discovery")?;
        let Some(hook) = discovery.getattr("load_process_groups").ok() else {
            return Ok(None);
        };
        let groups = hook.call1((parsed.selector, parsed.config_json))?;
        if groups.is_none() {
            return Ok(None);
        }
        py.import("json")?
            .call_method1("dumps", (groups,))?
            .extract()
    })
    .map_err(start_error)?;
    let Some(groups): Option<String> = groups else {
        return Ok(vec![ProcessGroup::default()]);
    };
    let groups: Vec<ProcessGroup> = serde_json::from_str(&groups).map_err(start_error)?;
    if groups.is_empty() {
        return Err(start_error("process_groups must return at least one group"));
    }
    for group in &groups {
        if let Some(devices) = &group.devices {
            if devices.is_empty() || devices.iter().collect::<HashSet<_>>().len() != devices.len() {
                return Err(start_error("each process group must select unique devices"));
            }
        }
    }
    Ok(groups)
}

fn start_error(error: impl std::fmt::Display) -> BackendError {
    BackendError::Start(format!("Python process backend: {error}"))
}
fn transport_error(error: impl std::fmt::Debug) -> BackendError {
    BackendError::Inference(format!("Python process IPC: {error:?}"))
}

#[derive(Serialize, Deserialize)]
enum Request {
    Discover {
        config: Option<String>,
        devices: Option<Vec<usize>>,
    },
    Initialize {
        path: PathBuf,
        dtype: String,
        model: ModelType,
        config: Option<String>,
        limits: ServingLimits,
    },
    Health,
    Probe(WireBatch, ModelType),
    Embed(WireBatch),
    Predict(WireBatch),
}

#[derive(Serialize, Deserialize)]
struct WireBatch {
    input_ids: Vec<u32>,
    token_type_ids: Vec<u32>,
    position_ids: Vec<u32>,
    cumulative_seq_lengths: Vec<u32>,
    max_length: u32,
    pooled_indices: Vec<u32>,
    raw_indices: Vec<u32>,
}

impl TryFrom<Batch> for WireBatch {
    type Error = BackendError;

    fn try_from(batch: Batch) -> Result<Self, Self::Error> {
        crate::batch::validate_text_layout(&batch)?;
        Ok(Self {
            input_ids: batch.input_ids,
            token_type_ids: batch.token_type_ids,
            position_ids: batch.position_ids,
            cumulative_seq_lengths: batch.cumulative_seq_lengths,
            max_length: batch.max_length,
            pooled_indices: batch.pooled_indices,
            raw_indices: batch.raw_indices,
        })
    }
}

impl From<WireBatch> for Batch {
    fn from(batch: WireBatch) -> Self {
        Self {
            multimodal: vec![],
            input_ids: batch.input_ids,
            token_type_ids: batch.token_type_ids,
            position_ids: batch.position_ids,
            cumulative_seq_lengths: batch.cumulative_seq_lengths,
            max_length: batch.max_length,
            pooled_indices: batch.pooled_indices,
            raw_indices: batch.raw_indices,
            compact_input_ids: None,
            compact_position_ids: None,
            scatter_unfold: None,
            fold_gather: None,
            tokens: vec![],
            offsets: vec![],
        }
    }
}

#[derive(Serialize, Deserialize)]
enum Response {
    Devices(Vec<usize>, bool),
    Ready,
    Embeddings(Vec<(usize, WireEmbedding)>),
    Predictions(Vec<(usize, Vec<f32>)>),
}

#[derive(Serialize, Deserialize)]
enum WireEmbedding {
    Pooled(Vec<f32>),
    All(Vec<Vec<f32>>),
}

#[derive(Default)]
struct Frame(Vec<u8>);

impl Write for Frame {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_MESSAGE.saturating_sub(self.0.len()) {
            return Err(io::Error::other("Python process message exceeds 64 MiB"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>, BackendError> {
    let mut frame = Frame::default();
    value
        .serialize(&mut rmp_serde::Serializer::new(&mut frame))
        .map_err(transport_error)?;
    Ok(frame.0)
}

fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, BackendError> {
    if bytes.len() > MAX_MESSAGE {
        return Err(transport_error("message exceeds 64 MiB"));
    }
    let mut decoder = rmp_serde::Deserializer::from_read_ref(bytes);
    decoder.set_max_depth(32);
    T::deserialize(&mut decoder).map_err(transport_error)
}

fn service_name(name: &str) -> Result<ServiceName, BackendError> {
    ServiceName::new(name).map_err(transport_error)
}

fn endpoint(node: &Node<Service>, name: &str) -> Result<RpcService, BackendError> {
    node.service_builder(&service_name(name)?)
        .request_response::<[u8], [u8]>()
        .max_servers(1)
        .max_clients(1)
        .max_active_requests_per_client(1)
        .max_response_buffer_size(1)
        .enable_safe_overflow_for_requests(false)
        .enable_safe_overflow_for_responses(false)
        .enable_fire_and_forget_requests(false)
        .open_or_create()
        .map_err(transport_error)
}

#[derive(Debug)]
struct Process(Mutex<Child>);

impl Process {
    fn launch(name: &str, group: &ProcessGroup) -> Result<Self, BackendError> {
        let mut command = Command::new(std::env::current_exe().map_err(start_error)?);
        let child = command
            .envs(&group.env)
            .env(CHILD_ENV, name)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(start_error)?;
        Ok(Self(Mutex::new(child)))
    }

    fn check(&self) -> Result<(), BackendError> {
        let mut child = self.0.lock().map_err(|_| BackendError::Unhealthy)?;
        if let Some(status) = child.try_wait().map_err(transport_error)? {
            tracing::warn!(pid = child.id(), %status, "Python backend child exited");
            return Err(BackendError::ReplicaLost);
        }
        Ok(())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let Ok(child) = self.0.get_mut() else { return };
        drop(child.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            match child.try_wait() {
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Ok(Some(_)) => return,
                Err(_) => break,
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

struct Link {
    client: RpcClient,
    process: Arc<Process>,
}

impl Link {
    fn connect(name: &str, process: Arc<Process>) -> Result<Self, BackendError> {
        let node = NodeBuilder::new()
            .create::<Service>()
            .map_err(transport_error)?;
        let service = endpoint(&node, name)?;
        let client = service
            .client_builder()
            .initial_max_slice_len(4096)
            .allocation_strategy(AllocationStrategy::PowerOfTwo)
            .create()
            .map_err(transport_error)?;
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        while service.dynamic_config().number_of_servers() == 0 {
            process.check()?;
            if Instant::now() >= deadline {
                return Err(start_error("timed out connecting to a child"));
            }
            thread::sleep(POLL);
        }
        Ok(Self { client, process })
    }

    fn request(&self, request: Request) -> Result<Response, BackendError> {
        let bytes = encode(&request)?;
        self.process.check()?;
        let pending = self
            .client
            .loan_slice_uninit(bytes.len())
            .map_err(transport_error)?
            .write_from_slice(&bytes)
            .send()
            .map_err(transport_error)?;
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        loop {
            match pending.receive() {
                Ok(Some(response)) => {
                    return decode::<Result<Response, BackendError>>(response.payload())?;
                }
                Ok(None) => self.process.check()?,
                Err(error) => {
                    self.process.check()?;
                    return Err(transport_error(error));
                }
            }
            if Instant::now() >= deadline {
                return Err(BackendError::Unhealthy);
            }
            thread::sleep(POLL);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Replica {
    name: String,
    child: Arc<Process>,
}

#[derive(Debug)]
pub struct Placement {
    pub replicas: Vec<Replica>,
    pub supports_replication: bool,
}

impl Placement {
    pub fn discover(config: &PythonBackendConfig) -> Result<Self, BackendError> {
        let groups = process_groups(config)?;
        let custom_placement =
            groups.len() > 1 || groups.iter().any(|group| group.devices.is_some());
        let namespace = format!("infinity/python/v1/{}", uuid::Uuid::new_v4());
        let children = groups
            .iter()
            .enumerate()
            .map(|(index, group)| {
                let name = format!("{namespace}/{index}");
                let child = Arc::new(Process::launch(&name, group)?);
                Ok((name, child, group.devices.clone()))
            })
            .collect::<Result<Vec<_>, BackendError>>()?;

        let mut replicas = Vec::new();
        let mut supports_replication = false;
        for (name, child, devices) in children {
            let control = Link::connect(&name, child.clone())?;
            let Response::Devices(devices, replicates) = control.request(Request::Discover {
                config: config.config.clone(),
                devices,
            })?
            else {
                return Err(start_error("unexpected discovery response"));
            };
            supports_replication |= replicates;
            replicas.extend(devices.into_iter().map(|device| Replica {
                name: format!("{name}/{device}"),
                child: child.clone(),
            }));
        }
        supports_replication |= custom_placement && replicas.len() > 1;
        Ok(Self {
            replicas,
            supports_replication,
        })
    }
}

pub struct RemoteBackend(Link);

impl Replica {
    pub fn initialize(
        self,
        path: PathBuf,
        dtype: String,
        model: ModelType,
        config: PythonBackendConfig,
        limits: ServingLimits,
    ) -> Result<RemoteBackend, BackendError> {
        let link = Link::connect(&self.name, self.child)?;
        match link.request(Request::Initialize {
            path,
            dtype,
            model,
            config: config.config,
            limits,
        })? {
            Response::Ready => Ok(RemoteBackend(link)),
            _ => Err(start_error("unexpected initialization response")),
        }
    }
}

fn reserve_result(
    floats: usize,
) -> Result<infinity_v3_backend_core::result_memory::ResultLease, BackendError> {
    infinity_v3_backend_core::result_memory::global_pool()?.reserve(floats * size_of::<f32>())
}

impl Backend for RemoteBackend {
    fn probe(&self, batch: Batch, model: &ModelType) -> Result<(), BackendError> {
        match self
            .0
            .request(Request::Probe(batch.try_into()?, model.clone()))?
        {
            Response::Ready => Ok(()),
            _ => Err(transport_error("unexpected probe response")),
        }
    }

    fn health(&self) -> Result<(), BackendError> {
        match self.0.request(Request::Health)? {
            Response::Ready => Ok(()),
            _ => Err(transport_error("unexpected health response")),
        }
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError> {
        match self.0.request(Request::Embed(batch.try_into()?))? {
            Response::Embeddings(values) => {
                let floats = values
                    .iter()
                    .map(|(_, value)| match value {
                        WireEmbedding::Pooled(row) => row.len(),
                        WireEmbedding::All(rows) => rows.iter().map(Vec::len).sum(),
                    })
                    .sum::<usize>();
                let mut results = Embeddings::default();
                results.memory = Some(reserve_result(floats)?);
                results.extend(values.into_iter().map(|(id, value)| {
                    (
                        id,
                        match value {
                            WireEmbedding::Pooled(row) => Embedding::Pooled(row),
                            WireEmbedding::All(rows) => Embedding::All(rows),
                        },
                    )
                }));
                Ok(results)
            }
            _ => Err(transport_error("unexpected embedding response")),
        }
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError> {
        match self.0.request(Request::Predict(batch.try_into()?))? {
            Response::Predictions(values) => {
                let mut results = Predictions::default();
                results.memory = Some(reserve_result(
                    values.iter().map(|(_, row)| row.len()).sum(),
                )?);
                results.extend(values);
                Ok(results)
            }
            _ => Err(transport_error("unexpected prediction response")),
        }
    }

    fn predict_tokens(&self, _: Batch) -> Result<TokenPredictions, BackendError> {
        Err(BackendError::Inference(
            "Python backend does not support token predictions".into(),
        ))
    }
}

fn server(name: &str) -> Result<RpcServer, BackendError> {
    let node = NodeBuilder::new()
        .create::<Service>()
        .map_err(transport_error)?;
    endpoint(&node, name)?
        .server_builder()
        .initial_max_slice_len(4096)
        .allocation_strategy(AllocationStrategy::PowerOfTwo)
        .create()
        .map_err(transport_error)
}

fn serve(
    server: &RpcServer,
    stop: &AtomicBool,
    mut handle: impl FnMut(Request) -> Result<Response, BackendError>,
) -> Result<(), BackendError> {
    while !stop.load(Ordering::Acquire) {
        if let Some(request) = server.receive().map_err(transport_error)? {
            let result = decode(request.payload()).and_then(&mut handle);
            let response = encode(&result).or_else(|error| encode(&Err::<Response, _>(error)))?;
            let sent = request
                .loan_slice_uninit(response.len())
                .map_err(transport_error)?
                .write_from_slice(&response)
                .send();
            // The parent may have canceled this request or started shutdown.
            if let Err(error) = sent {
                tracing::debug!(?error, "Python backend IPC response was not delivered");
            }
        } else {
            thread::sleep(POLL);
        }
    }
    Ok(())
}

fn serve_replica(
    name: &str,
    stop: &AtomicBool,
    device: usize,
    server: RpcServer,
) -> Result<(), BackendError> {
    let mut backend = None;
    serve(&server, stop, |request| {
        if let Request::Initialize {
            path,
            dtype,
            model,
            config,
            limits,
        } = request
        {
            if backend.is_some() {
                return Err(start_error("replica is already initialized"));
            }
            backend = Some(PythonBackend::new(
                &path,
                &dtype,
                model,
                device,
                PythonBackendConfig { config },
                limits,
            )?);
            tracing::info!(
                pid = std::process::id(),
                device,
                endpoint = name,
                "Python replica initialized"
            );
            return Ok(Response::Ready);
        }
        let backend = backend.as_ref().ok_or(BackendError::Unhealthy)?;
        match request {
            Request::Health => backend.health().map(|()| Response::Ready),
            Request::Probe(batch, model) => backend
                .probe(batch.into(), &model)
                .map(|()| Response::Ready),
            Request::Embed(batch) => backend.embed(batch.into()).map(|values| {
                Response::Embeddings(
                    values
                        .into_iter()
                        .map(|(id, value)| {
                            (
                                id,
                                match value {
                                    Embedding::Pooled(row) => WireEmbedding::Pooled(row),
                                    Embedding::Shared(row) => WireEmbedding::Pooled(row.to_vec()),
                                    Embedding::All(rows) => WireEmbedding::All(rows),
                                    Embedding::SharedAll(rows) => WireEmbedding::All(
                                        rows.into_iter().map(|row| row.to_vec()).collect(),
                                    ),
                                },
                            )
                        })
                        .collect(),
                )
            }),
            Request::Predict(batch) => backend
                .predict(batch.into())
                .map(|values| Response::Predictions(values.into_iter().collect())),
            _ => Err(transport_error("invalid replica request")),
        }
    })
}

fn run_child(name: &str) -> Result<(), BackendError> {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_on_eof = stop.clone();
    thread::Builder::new()
        .name("python-parent-watch".into())
        .spawn(move || {
            let _ = io::stdin().read(&mut [0]);
            stop_on_eof.store(true, Ordering::Release);
        })
        .map_err(start_error)?;

    let control = server(name)?;
    thread::scope(|scope| {
        let mut discovered = false;
        let result = serve(&control, &stop, |request| {
            let Request::Discover { config, devices } = request else {
                return Err(start_error("invalid discovery request"));
            };
            if discovered {
                return Err(start_error("process was already discovered"));
            }
            let (count, replicates) =
                PythonBackend::discover_capabilities(&PythonBackendConfig { config })?;
            let devices = devices.unwrap_or_else(|| (0..count).collect());
            if devices.iter().any(|&device| device >= count) {
                return Err(start_error(format!(
                    "plugin selected a local device outside 0..{count}"
                )));
            }
            for &device in &devices {
                let endpoint_name = format!("{name}/{device}");
                let endpoint = server(&endpoint_name)?;
                let stop = &stop;
                thread::Builder::new()
                    .name(format!("python-replica-{device}"))
                    .spawn_scoped(scope, move || {
                        if let Err(error) = serve_replica(&endpoint_name, stop, device, endpoint) {
                            tracing::error!(%error, "Python replica IPC loop failed");
                            stop.store(true, Ordering::Release);
                        }
                    })
                    .map_err(start_error)?;
            }
            discovered = true;
            Ok(Response::Devices(devices, replicates))
        });
        stop.store(true, Ordering::Release);
        result
    })
}

/// Called by the executable before parsing arguments or initializing runtimes.
pub fn child_from_environment() -> Option<Result<(), BackendError>> {
    std::env::var(CHILD_ENV).ok().map(|name| run_child(&name))
}
