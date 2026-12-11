//! Local Rust-to-Rust transport for the Python backend.
use crate::{parse_config, PythonBackend, PythonBackendConfig};
use iceoryx2::port::{client::Client, listener::Listener, notifier::Notifier, server::Server};
use iceoryx2::prelude::*;
use iceoryx2::service::port_factory::request_response::PortFactory as RequestResponseFactory;
use infinity_v3_backend_core::{
    Backend, BackendError, Batch, DecisionInput, DecisionOutput, Embeddings, ModelType,
    Predictions, ServingLimits, ShutdownHandle, TokenPredictions,
};
use pyo3::prelude::*;
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::io;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "INFINITY_INTERNAL_PYTHON_CHILD_V2";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(60);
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
        let Ok(hook) = discovery.getattr("load_process_groups") else {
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
    if groups
        .iter()
        .filter_map(|group| group.devices.as_ref())
        .any(|devices| {
            devices.is_empty() || devices.iter().collect::<HashSet<_>>().len() != devices.len()
        })
    {
        return Err(start_error("each process group must select unique devices"));
    }
    Ok(groups)
}

fn start_error(error: impl std::fmt::Display) -> BackendError {
    BackendError::Start(format!("Python process backend: {error}"))
}
fn transport_error(error: impl std::fmt::Debug) -> BackendError {
    BackendError::Inference(format!("Python process IPC: {error:?}"))
}

mod wire;

use wire::{Request, Response};

fn endpoint(node: &Node<Service>, name: &str) -> Result<RpcService, BackendError> {
    let alignment = Alignment::new(align_of::<u32>())
        .ok_or_else(|| transport_error("invalid packed input alignment"))?;
    node.service_builder(&ServiceName::new(name).map_err(transport_error)?)
        .request_response::<[u8], [u8]>()
        .request_payload_alignment(alignment)
        .response_payload_alignment(alignment)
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

type EventService = iceoryx2::service::port_factory::event::PortFactory<Service>;

fn events(node: &Node<Service>, name: &str, direction: &str) -> Result<EventService, BackendError> {
    node.service_builder(
        &ServiceName::new(&format!("{name}/{direction}")).map_err(transport_error)?,
    )
    .event()
    .max_listeners(1)
    .max_notifiers(1)
    .open_or_create()
    .map_err(transport_error)
}

enum Wake {
    Message,
    PeerClosed,
    Shutdown,
    Retry,
}

/// Wait for an iceoryx2 event or for a peer/shutdown FD to become readable.
fn wait_for_event(
    listener: &Listener<Service>,
    peer: RawFd,
    shutdown: RawFd,
    timeout: Option<Duration>,
) -> Result<Wake, BackendError> {
    // SAFETY: the descriptor is borrowed from the live listener for this call.
    let notification = unsafe { listener.file_descriptor().native_handle() };
    let mut fds = [notification, peer, shutdown].map(|fd| libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    });
    let ms = timeout.map_or(-1, |timeout| {
        i32::try_from(timeout.as_millis())
            .unwrap_or(i32::MAX)
            .max(1)
    });
    // SAFETY: fds is valid for three pollfd entries and remains live during poll.
    let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
    if ready < 0 {
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            return Ok(Wake::Retry);
        }
        return Err(transport_error(error));
    }
    if fds[2].revents != 0 {
        return Ok(Wake::Shutdown);
    }
    if fds[1].revents != 0 {
        return Ok(Wake::PeerClosed);
    }
    if fds[0].revents & libc::POLLIN != 0 {
        listener.try_wait(|_| {}).map_err(transport_error)?;
        return Ok(Wake::Message);
    }
    if fds[0].revents != 0 {
        return Err(transport_error("event descriptor closed"));
    }
    Ok(Wake::Retry)
}

#[derive(Debug)]
struct ProcessStop {
    stopped: AtomicBool,
    tx: UnixStream,
    rx: UnixStream,
}

impl ProcessStop {
    fn check(&self) -> Result<(), BackendError> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(BackendError::ReplicaLost);
        }
        Ok(())
    }

    fn signal(&self) -> bool {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return false;
        }
        // EOF wakes every replica poll sharing this process.
        let _ = self.tx.shutdown(Shutdown::Write);
        true
    }
}

impl ShutdownHandle for ProcessStop {
    fn interrupt(&self) {
        self.signal();
    }
}

#[derive(Debug)]
struct Process {
    child: Mutex<Child>,
    exit_fd: Option<OwnedFd>,
    stop: Arc<ProcessStop>,
}

impl Process {
    fn launch(name: &str, group: &ProcessGroup) -> Result<Self, BackendError> {
        let (tx, rx) = UnixStream::pair().map_err(start_error)?;
        let mut command = Command::new(std::env::current_exe().map_err(start_error)?);
        let child = command
            .envs(&group.env)
            .env(CHILD_ENV, name)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(start_error)?;
        // SAFETY: pidfd_open takes a numeric PID and returns a newly owned FD.
        let raw_fd = unsafe { libc::syscall(libc::SYS_pidfd_open, child.id(), 0) };
        let exit_fd = if raw_fd < 0 {
            tracing::debug!(error = %io::Error::last_os_error(), "pidfd unavailable");
            None
        } else {
            // SAFETY: pidfd_open has transferred ownership of this valid FD.
            Some(unsafe { OwnedFd::from_raw_fd(raw_fd as RawFd) })
        };
        Ok(Self {
            child: Mutex::new(child),
            exit_fd,
            stop: Arc::new(ProcessStop {
                stopped: AtomicBool::new(false),
                tx,
                rx,
            }),
        })
    }

    fn check(&self) -> Result<(), BackendError> {
        self.stop.check()?;
        let mut child = self.child.lock().map_err(|_| BackendError::Unhealthy)?;
        if let Some(status) = child.try_wait().map_err(transport_error)? {
            tracing::warn!(pid = child.id(), %status, "Python backend child exited");
            return Err(BackendError::ReplicaLost);
        }
        Ok(())
    }
    fn rpc<T>(&self, result: Result<T, impl std::fmt::Debug>) -> Result<T, BackendError> {
        result.or_else(|error| {
            self.check()?;
            Err(transport_error(error))
        })
    }

    fn wait(&self, listener: &Listener<Service>, remaining: Duration) -> Result<(), BackendError> {
        let (fd, timeout) = match &self.exit_fd {
            Some(fd) => (fd.as_raw_fd(), remaining),
            // Older Linux kernels may lack pidfd_open. The event still wakes
            // immediately for messages; the timeout is only for child exit detection.
            None => (-1, remaining.min(Duration::from_millis(100))),
        };
        match wait_for_event(listener, fd, self.stop.rx.as_raw_fd(), Some(timeout))? {
            Wake::Message => Ok(()),
            Wake::PeerClosed | Wake::Retry => self.check(),
            Wake::Shutdown => Err(BackendError::ReplicaLost),
        }
    }

    fn inference_timed_out(self: &Arc<Self>) -> BackendError {
        if self.stop.signal() {
            let process = self.clone();
            // Reap the stuck child without extending the inference deadline.
            if let Err(error) = thread::Builder::new().spawn(move || {
                if let Ok(mut child) = process.child.lock() {
                    tracing::warn!(pid = child.id(), "Python backend IPC inference timed out");
                    if let Err(error) = child.kill().and_then(|()| child.wait()) {
                        tracing::debug!(%error, "Could not reap timed-out Python backend");
                    }
                }
            }) {
                tracing::warn!(%error, "Could not start timed-out Python backend cleanup");
            }
        }
        BackendError::ReplicaLost
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let Ok(child) = self.child.get_mut() else {
            return;
        };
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
    request_ready: Notifier<Service>,
    response_ready: Listener<Service>,
    process: Arc<Process>,
}

impl Link {
    fn connect(name: &str, process: Arc<Process>) -> Result<Self, BackendError> {
        let node = NodeBuilder::new()
            .create::<Service>()
            .map_err(transport_error)?;
        let response_ready = events(&node, name, "response")?
            .listener_builder()
            .create()
            .map_err(transport_error)?;
        let request_ready = events(&node, name, "request")?
            .notifier_builder()
            .create()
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
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(start_error("timed out connecting to a child"));
            }
            process.wait(&response_ready, remaining)?;
        }
        Ok(Self {
            client,
            request_ready,
            response_ready,
            process,
        })
    }

    fn request(&self, request: Request<'_>) -> Result<Response, BackendError> {
        let startup = matches!(
            request,
            Request::Discover { .. } | Request::Initialize { .. } | Request::Probe(_)
        );
        let timeout = if startup {
            STARTUP_TIMEOUT
        } else {
            INFERENCE_TIMEOUT
        };
        let deadline = Instant::now() + timeout;
        self.process.stop.check()?;
        let frame = request.encode()?;
        let mut loan = self
            .client
            .loan_slice_uninit(frame.len())
            .map_err(transport_error)?;
        frame.write_to(loan.payload_mut())?;
        // SAFETY: a successful write_to initializes every byte in the loan.
        let pending = self.process.rpc(unsafe { loan.assume_init() }.send())?;
        self.process.rpc(self.request_ready.notify())?;
        loop {
            if let Some(response) = self.process.rpc(pending.receive())? {
                return Response::decode(response.payload());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(if startup {
                    start_error("startup RPC timed out")
                } else {
                    self.process.inference_timed_out()
                });
            }
            self.process.wait(&self.response_ready, remaining)?;
        }
    }

    fn ready(&self, request: Request<'_>) -> Result<(), BackendError> {
        match self.request(request)? {
            Response::Ready => Ok(()),
            _ => Err(transport_error("unexpected IPC response")),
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
        let namespace = format!("infinity/python/v2/{}", uuid::Uuid::new_v4());
        let mut children = Vec::with_capacity(groups.len());
        for (index, group) in groups.into_iter().enumerate() {
            let name = format!("{namespace}/{index}");
            let child = Arc::new(Process::launch(&name, &group)?);
            children.push((name, child, group.devices));
        }

        let mut replicas = Vec::new();
        let mut supports_replication = false;
        let count = children.len();
        for (index, (name, child, devices)) in children.into_iter().enumerate() {
            let control = Link::connect(&name, child.clone())?;
            let Response::Devices(devices, replicates) = control.request(Request::Discover {
                config: config.config.clone(),
                devices,
                position: crate::ProcessGroupPosition { index, count },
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
        link.ready(Request::Initialize {
            path,
            dtype,
            model,
            config: config.config,
            limits,
        })?;
        Ok(RemoteBackend(link))
    }
}

impl Backend for RemoteBackend {
    fn shutdown_handle(&self) -> Option<Arc<dyn ShutdownHandle>> {
        Some(self.0.process.stop.clone())
    }

    fn probe(&self, batch: Batch, _: &ModelType) -> Result<(), BackendError> {
        self.0.ready(Request::Probe((&batch).try_into()?))
    }

    fn health(&self) -> Result<(), BackendError> {
        self.0.ready(Request::Health)
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError> {
        match self.0.request(Request::Embed((&batch).try_into()?))? {
            Response::Embeddings(values) => Ok(values),
            _ => Err(transport_error("unexpected embedding response")),
        }
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError> {
        match self.0.request(Request::Predict((&batch).try_into()?))? {
            Response::Predictions(values) => Ok(values),
            _ => Err(transport_error("unexpected prediction response")),
        }
    }

    fn decide(
        &self,
        batch: Batch,
        inputs: Vec<DecisionInput>,
    ) -> Result<Vec<DecisionOutput>, BackendError> {
        let arrays = crate::batch::DecisionArrays::new(&inputs)?;
        let images = crate::images::ImageTables::from_batch(&batch.multimodal)?;
        let packed = crate::without_output_rows(crate::batch::PackedInputs::for_decision(&batch)?);
        match self.0.request(Request::Decide(
            packed,
            Box::new(Cow::Borrowed(&arrays)),
            Box::new(Cow::Borrowed(&images)),
        ))? {
            Response::Decisions(values) if values.len() == inputs.len() => Ok(values),
            Response::Decisions(_) => Err(transport_error("decision response row count mismatch")),
            _ => Err(transport_error("unexpected decision response")),
        }
    }

    fn predict_tokens(&self, _: Batch) -> Result<TokenPredictions, BackendError> {
        Err(BackendError::Inference(
            "Python backend does not support token predictions".into(),
        ))
    }
}

struct ServerLink {
    server: RpcServer,
    request_ready: Listener<Service>,
    response_ready: Notifier<Service>,
}

impl ServerLink {
    fn open(name: &str) -> Result<Self, BackendError> {
        let node = NodeBuilder::new()
            .create::<Service>()
            .map_err(transport_error)?;
        let request_ready = events(&node, name, "request")?
            .listener_builder()
            .create()
            .map_err(transport_error)?;
        let response_ready = events(&node, name, "response")?
            .notifier_builder()
            .create()
            .map_err(transport_error)?;
        let server = endpoint(&node, name)?
            .server_builder()
            // Each link completes one request and drops its reply before sending the next.
            .override_response_preallocation(|_| 1)
            .initial_max_slice_len(4096)
            .allocation_strategy(AllocationStrategy::PowerOfTwo)
            .create()
            .map_err(transport_error)?;
        response_ready.notify().map_err(transport_error)?;
        Ok(Self {
            server,
            request_ready,
            response_ready,
        })
    }

    fn serve(
        &self,
        shutdown: &UnixStream,
        mut handle: impl FnMut(Request<'_>) -> Result<Response, BackendError>,
    ) -> Result<(), BackendError> {
        let stdin = io::stdin();
        loop {
            if let Some(request) = self.server.receive().map_err(transport_error)? {
                let result = Request::decode(request.payload()).and_then(&mut handle);
                let error;
                let frame = match wire::encode_result(&result) {
                    Ok(frame) => frame,
                    Err(problem) => {
                        error = Err(problem);
                        wire::encode_result(&error)?
                    }
                };
                let mut loan = request
                    .loan_slice_uninit(frame.len())
                    .map_err(transport_error)?;
                frame.write_to(loan.payload_mut())?;
                // SAFETY: a successful write_to initializes every byte in the loan.
                if let Err(error) = unsafe { loan.assume_init() }.send() {
                    tracing::debug!(?error, "Python backend IPC response was not delivered");
                } else {
                    self.response_ready.notify().map_err(transport_error)?;
                }
            } else if matches!(
                wait_for_event(
                    &self.request_ready,
                    stdin.as_raw_fd(),
                    shutdown.as_raw_fd(),
                    None
                )?,
                Wake::PeerClosed | Wake::Shutdown
            ) {
                return Ok(());
            }
        }
    }
}

fn serve_replica(
    name: &str,
    shutdown: &UnixStream,
    device: usize,
    position: crate::ProcessGroupPosition,
    server: ServerLink,
) -> Result<(), BackendError> {
    let mut backend = None;
    server.serve(shutdown, |request| {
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
            let instance = PythonBackend::new_with_dispatch(
                &path,
                &dtype,
                model,
                device,
                PythonBackendConfig { config },
                limits,
                Some(position),
            )?;
            backend = Some(instance);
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
            Request::Probe(batch) => backend.probe_packed(batch).map(|()| Response::Ready),
            Request::Decide(batch, arrays, images) => backend
                .submit_padded_decide(
                    batch.pad_decision_with_images(arrays.into_owned(), images.into_owned())?,
                )?
                .complete()
                .map(Response::Decisions),
            Request::Embed(batch) => backend
                .submit_padded_embed(batch.pad()?)?
                .complete()
                .map(Response::Embeddings),
            Request::Predict(batch) => backend
                .submit_padded_predict(batch.pad()?)?
                .complete()
                .map(Response::Predictions),
            _ => Err(transport_error("invalid replica request")),
        }
    })
}

fn run_child(name: &str) -> Result<(), BackendError> {
    let (stop_tx, stop_rx) = UnixStream::pair().map_err(start_error)?;
    let control = ServerLink::open(name)?;
    thread::scope(|scope| {
        let mut discovered = false;
        let result = control.serve(&stop_rx, |request| {
            let Request::Discover {
                config,
                devices,
                position,
            } = request
            else {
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
                let endpoint = ServerLink::open(&endpoint_name)?;
                let (stop_tx, stop_rx) = (&stop_tx, &stop_rx);
                thread::Builder::new()
                    .name(format!("python-replica-{device}"))
                    .spawn_scoped(scope, move || {
                        // Keep the factory, requests, and close on the same Python
                        // thread state. Release the GIL during IPC and async waits.
                        let result = pyo3::Python::attach(|py| {
                            py.detach(|| {
                                serve_replica(&endpoint_name, stop_rx, device, position, endpoint)
                            })
                        });
                        if let Err(error) = result {
                            tracing::error!(%error, "Python replica IPC loop failed");
                            let _ = stop_tx.shutdown(Shutdown::Write);
                        }
                    })
                    .map_err(start_error)?;
            }
            discovered = true;
            Ok(Response::Devices(devices, replicates))
        });
        let _ = stop_tx.shutdown(Shutdown::Write);
        result
    })
}

/// Called by the executable before parsing arguments or initializing runtimes.
pub fn child_from_environment() -> Option<Result<(), BackendError>> {
    std::env::var(CHILD_ENV).ok().map(|name| run_child(&name))
}
