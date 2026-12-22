//! Exclusive replica leases shared by inference and health calls.
//! The pool contains no prepared-batch queue.
//! All transitions use one short lock; model calls and queue operations run outside it.
use infinity_v3_backend::{
    Backend, BackendError, Batch, Embeddings, ModelType, PrefixCacheStats, Submission,
};
use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;

fn bytes_to_mb(bytes: u64) -> f64 {
    (bytes as f64 / 1e4).round() / 100.
}

fn prefix_cache_hit_rate(stats: PrefixCacheStats) -> f64 {
    let lookups = stats.hits.saturating_add(stats.misses);
    if lookups == 0 {
        0.0
    } else {
        (stats.hits as f64 * 1000. / lookups as f64).round() / 1000.
    }
}

#[derive(Debug)]
struct Replica {
    busy: bool,
    healthy: bool,
    batches: u64,
    prefix_cache_stats: Option<PrefixCacheStats>,
}

#[derive(Debug)]
struct State {
    replicas: Vec<Replica>,
    idle: VecDeque<usize>,
    closed: bool,
}

impl State {
    fn healthy(&self) -> usize {
        self.replicas.iter().filter(|r| r.healthy).count()
    }
}

#[derive(Debug)]
struct Inner {
    model_name: metrics::SharedString,
    backends: Vec<Backend>,
    state: Mutex<State>,
    changed: watch::Sender<()>,
}

impl Inner {
    fn signal(&self, state: &State) {
        metrics::gauge!("infinity_backend_replicas_healthy", "model" => self.model_name.clone())
            .set(state.healthy() as f64);
        metrics::gauge!("infinity_backend_replicas_total", "model" => self.model_name.clone())
            .set(state.replicas.len() as f64);
        metrics::gauge!("infinity_backend_replicas_running", "model" => self.model_name.clone())
            .set(state.replicas.iter().filter(|r| r.busy).count() as f64);
        self.changed.send_replace(());
    }
}

#[derive(Debug, Clone)]
pub struct BackendPool {
    inner: Arc<Inner>,
    pub radix_mlp_supported: bool,
    pub max_batch_size: Option<usize>,
    pub model_type: ModelType,
}

impl BackendPool {
    pub fn new(backends: Vec<Backend>) -> Result<Self, BackendError> {
        Self::new_named(backends, String::new())
    }

    pub fn new_named(backends: Vec<Backend>, model_name: String) -> Result<Self, BackendError> {
        let first = backends.first().ok_or_else(|| {
            BackendError::Start("At least one backend replica is required".into())
        })?;
        if backends.iter().any(|b| {
            b.model_type != first.model_type || b.radix_mlp_supported != first.radix_mlp_supported
        }) {
            return Err(BackendError::Start(
                "Backend replicas have incompatible capabilities".into(),
            ));
        }
        let result = Self {
            radix_mlp_supported: first.radix_mlp_supported,
            max_batch_size: backends.iter().filter_map(|b| b.max_batch_size).min(),
            model_type: first.model_type.clone(),
            inner: Arc::new(Inner {
                model_name: model_name.into(),
                state: Mutex::new(State {
                    replicas: backends
                        .iter()
                        .map(|_| Replica {
                            busy: false,
                            healthy: true,
                            batches: 0,
                            prefix_cache_stats: None,
                        })
                        .collect(),
                    idle: (0..backends.len()).collect(),
                    closed: false,
                }),
                backends,
                changed: watch::channel(()).0,
            }),
        };
        result.inner.signal(&result.inner.state.lock().unwrap());
        Ok(result)
    }

    pub fn model_label(&self) -> metrics::SharedString {
        self.inner.model_name.clone()
    }

    pub fn len(&self) -> usize {
        self.inner.backends.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.backends.is_empty()
    }
    pub fn is_available(&self) -> bool {
        let state = self.inner.state.lock().unwrap();
        !state.closed && state.healthy() > 0
    }
    pub fn is_closed(&self) -> bool {
        self.inner.state.lock().unwrap().closed
    }

    pub async fn shutdown(&self) {
        self.close();
        for backend in &self.inner.backends {
            backend.shutdown().await;
        }
        let mut state = self.inner.state.lock().unwrap();
        for (id, replica) in state.replicas.iter_mut().enumerate() {
            if let Some(stats) = replica.prefix_cache_stats.as_mut() {
                stats.bytes = 0;
                metrics::gauge!("infinity_replica_prefix_cache_bytes", "model" => self.inner.model_name.clone(), "replica" => id.to_string())
                    .set(0.0);
            }
        }
    }

    pub fn interrupt(&self) {
        for backend in &self.inner.backends {
            backend.interrupt();
        }
    }

    pub fn close(&self) {
        self.interrupt();
        let mut state = self.inner.state.lock().unwrap();
        state.closed = true;
        self.inner.signal(&state);
    }

    pub(crate) fn changes(&self) -> watch::Receiver<()> {
        self.inner.changed.subscribe()
    }
    pub(crate) async fn acquire_replica(&self, id: usize) -> Result<Execution, BackendError> {
        self.acquire_matching(Some(id)).await
    }
    /// Wait until a replica is idle without taking its lease. This keeps idle
    /// backend tasks from repeatedly acquiring and releasing replicas while
    /// they wait for the shared dispatch channel.
    pub(crate) async fn wait_available(
        &self,
        id: usize,
        changed: &mut watch::Receiver<()>,
    ) -> Result<(), BackendError> {
        loop {
            changed.borrow_and_update();
            {
                let state = self.inner.state.lock().unwrap();
                let replica = state.replicas.get(id).ok_or(BackendError::Unhealthy)?;
                if state.closed || !replica.healthy {
                    return Err(BackendError::Unhealthy);
                }
                if !replica.busy {
                    return Ok(());
                }
            }
            changed
                .changed()
                .await
                .map_err(|_| BackendError::Unhealthy)?;
        }
    }
    async fn acquire_matching(&self, target: Option<usize>) -> Result<Execution, BackendError> {
        let mut changed = self.inner.changed.subscribe();
        let start = Instant::now();
        loop {
            changed.borrow_and_update();
            {
                let mut state = self.inner.state.lock().unwrap();
                if state.closed
                    || state.healthy() == 0
                    || target.is_some_and(|id| !state.replicas[id].healthy)
                {
                    return Err(BackendError::Unhealthy);
                }
                let position = state
                    .idle
                    .iter()
                    .position(|&id| target.is_none_or(|target| target == id));
                if let Some(position) = position {
                    let id = state.idle.remove(position).unwrap();
                    state.replicas[id].busy = true;
                    self.inner.signal(&state);
                    metrics::histogram!("infinity_pipeline_pool_wait_duration", "model" => self.inner.model_name.clone())
                        .record(start.elapsed().as_secs_f64());
                    return Ok(Execution {
                        pool: self.clone(),
                        id,
                        finished: false,
                        submitted: false,
                        released: false,
                        reserved_at: Instant::now(),
                        max_sequence_tokens: 0,
                        block_prefix_tokens: 0,
                    });
                }
            }
            let _ = changed.changed().await;
        }
    }

    pub fn observe_preparation(&self, duration: Duration) {
        metrics::histogram!("infinity_pipeline_preparation_duration", "model" => self.inner.model_name.clone()).record(duration.as_secs_f64());
    }

    pub async fn health(&self) -> Result<(), BackendError> {
        // Check idle replicas under exclusive leases. Busy replicas retain their
        // most recent status until their current operation completes.
        let executions = {
            let mut state = self.inner.state.lock().unwrap();
            if state.closed || state.healthy() == 0 {
                return Err(BackendError::Unhealthy);
            }
            let ids: Vec<_> = state.idle.drain(..).collect();
            let executions: Vec<_> = ids
                .into_iter()
                .map(|id| {
                    let r = &mut state.replicas[id];
                    r.busy = true;
                    Execution {
                        pool: self.clone(),
                        id,
                        finished: false,
                        submitted: false,
                        released: false,
                        reserved_at: Instant::now(),
                        max_sequence_tokens: 0,
                        block_prefix_tokens: 0,
                    }
                })
                .collect();
            self.inner.signal(&state);
            executions
        };
        // Like inference, keep leases alive if the HTTP health caller cancels.
        let pool = self.clone();
        tokio::spawn(async move {
            for mut execution in executions {
                execution.submitted = true;
                let result = execution.pool.inner.backends[execution.id]
                    .health()
                    .await
                    .map(|_| ((), Duration::ZERO));
                execution.finish(0, 0, &result);
            }
            let state = pool.inner.state.lock().unwrap();
            if state.closed || state.healthy() == 0 {
                Err(BackendError::Unhealthy)
            } else {
                Ok(())
            }
        })
        .await
        .map_err(|_| BackendError::Unhealthy)?
    }
}

impl Execution {
    async fn complete_submission<T>(
        &mut self,
        submission: Submission<T>,
    ) -> Result<(T, Duration), BackendError> {
        if matches!(submission, Submission::Deferred(_)) {
            self.release();
        }
        submission.complete().await
    }

    async fn run<T, F, Fut>(
        self,
        tokens: usize,
        sequences: usize,
        call: F,
    ) -> Result<(T, Duration), BackendError>
    where
        T: Send + 'static,
        F: FnOnce(Backend) -> Fut + Send + 'static,
        Fut: Future<Output = Result<Submission<T>, BackendError>> + Send + 'static,
    {
        let mut execution = self;
        execution.submitted = true;
        // Retain execution ownership even if its caller cancels. A deferred
        // submission may release the model lease, but completion still reports
        // failures and accounts for the full inference duration.
        // Libtorch's NativeOutput/OutputLease owns pending buffers separately:
        // releasing the replica here does not make those buffers reusable.
        tokio::spawn(async move {
            let backend = execution.pool.inner.backends[execution.id].clone();
            execution.started();
            let result = match call(backend).await {
                Ok(submission) => execution.complete_submission(submission).await,
                Err(error) => Err(error),
            };
            execution.finish(tokens, sequences, &result);
            result
        })
        .await
        .map_err(|_| BackendError::Inference("Replica execution task exited".into()))?
    }

    pub async fn embed(mut self, batch: Batch) -> Result<(Embeddings, Duration), BackendError> {
        self.max_sequence_tokens = batch.max_length;
        let tokens = batch.input_ids.len();
        self.run(tokens, batch.len(), move |backend| async move {
            backend.submit_embed(batch).await
        })
        .await
    }

    pub async fn decide(
        mut self,
        batch: Batch,
        inputs: Vec<infinity_v3_backend::DecisionInput>,
    ) -> Result<(Vec<infinity_v3_backend::DecisionOutput>, Duration), BackendError> {
        self.max_sequence_tokens = batch.max_length;
        // Declared prefix share before deduplication, not a cache-hit metric.
        self.block_prefix_tokens = inputs
            .iter()
            .map(|input| match input {
                infinity_v3_backend::DecisionInput::BlockOptionTokens { prefix_length, .. } => {
                    *prefix_length
                }
                _ => 0,
            })
            .sum();
        let tokens = batch.input_ids.len();
        self.run(tokens, batch.len(), move |backend| async move {
            backend
                .decide(batch, inputs)
                .await
                .map(|(output, duration)| Submission::Ready(output, duration))
        })
        .await
    }

    pub async fn predict(
        mut self,
        batch: Batch,
    ) -> Result<(infinity_v3_backend::Predictions, Duration), BackendError> {
        self.max_sequence_tokens = batch.max_length;
        let tokens = batch.input_ids.len();
        self.run(tokens, batch.len(), move |backend| async move {
            backend.submit_predict(batch).await
        })
        .await
    }
    pub async fn predict_tokens(
        mut self,
        batch: Batch,
    ) -> Result<(infinity_v3_backend::TokenPredictions, Duration), BackendError> {
        self.max_sequence_tokens = batch.max_length;
        let tokens = batch.input_ids.len();
        self.run(tokens, batch.len(), move |backend| async move {
            backend.submit_predict_tokens(batch).await
        })
        .await
    }
}

pub(crate) struct Execution {
    pool: BackendPool,
    id: usize,
    finished: bool,
    submitted: bool,
    released: bool,
    reserved_at: Instant,
    max_sequence_tokens: u32,
    block_prefix_tokens: usize,
}

impl Execution {
    fn release(&mut self) {
        let mut state = self.pool.inner.state.lock().unwrap();
        state.replicas[self.id].busy = false;
        if !state.closed && state.replicas[self.id].healthy {
            state.idle.push_back(self.id);
        }
        self.released = true;
        self.pool.inner.signal(&state);
    }

    fn started(&self) {
        metrics::histogram!("infinity_replica_dispatch_delay_duration", "model" => self.pool.inner.model_name.clone(), "replica" => self.id.to_string())
            .record(self.reserved_at.elapsed().as_secs_f64());
    }

    fn finish<T>(
        self,
        tokens: usize,
        sequences: usize,
        result: &Result<(T, Duration), BackendError>,
    ) {
        self.finish_with_prefix_cache_reader(tokens, sequences, result, |pool, id| {
            pool.inner
                .backends
                .get(id)
                .and_then(Backend::prefix_cache_stats)
        });
    }

    fn finish_with_prefix_cache_reader<T>(
        mut self,
        tokens: usize,
        sequences: usize,
        result: &Result<(T, Duration), BackendError>,
        read_prefix_cache: impl FnOnce(&BackendPool, usize) -> Option<PrefixCacheStats>,
    ) {
        let mut state = self.pool.inner.state.lock().unwrap();
        // Read while holding `state` so overlapping deferred completions
        // cannot regress the stored baseline or double-count counter deltas.
        let prefix_cache = read_prefix_cache(&self.pool, self.id);
        let r = &mut state.replicas[self.id];
        if !self.released {
            r.busy = false;
        }
        if result
            .as_ref()
            .is_err_and(|e| !matches!(e, BackendError::Overloaded(_)))
        {
            r.healthy = false;
        }
        if let Some(stats) = prefix_cache {
            let previous = r.prefix_cache_stats.unwrap_or_default();
            r.prefix_cache_stats = Some(stats);
            let replica_label = self.id.to_string();
            metrics::gauge!("infinity_replica_prefix_cache_bytes", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .set(stats.bytes as f64);
            metrics::counter!("infinity_replica_prefix_cache_hits", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(stats.hits.saturating_sub(previous.hits));
            metrics::counter!("infinity_replica_prefix_cache_misses", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(stats.misses.saturating_sub(previous.misses));
            metrics::counter!("infinity_replica_prefix_cache_reused_tokens", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(stats.reused_tokens.saturating_sub(previous.reused_tokens));
            metrics::counter!("infinity_replica_prefix_cache_admissions", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(stats.admissions.saturating_sub(previous.admissions));
            metrics::counter!("infinity_replica_prefix_cache_evictions", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(stats.evictions.saturating_sub(previous.evictions));
            metrics::counter!("infinity_replica_prefix_cache_bypasses", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label)
                .increment(stats.bypasses.saturating_sub(previous.bypasses));
        }
        if let Ok((_, duration)) = result {
            let replica_label = self.id.to_string();
            metrics::counter!("infinity_replica_tokens", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                .increment(tokens as u64);
            if !duration.is_zero() {
                r.batches += 1;
                if r.batches.is_multiple_of(100) {
                    // Sample the latest batch, using native inference time only.
                    let inference_seconds = duration.as_secs_f64();
                    tracing::info!(
                        replica = self.id,
                        batches = r.batches,
                        sequences,
                        tokens,
                        mean_sequence_tokens =
                            (tokens as f64 * 10. / sequences.max(1) as f64).round() / 10.,
                        max_sequence_tokens = self.max_sequence_tokens,
                        block_prefix_token_fraction = (self.block_prefix_tokens as f64 * 1000.
                            / tokens.max(1) as f64)
                            .round()
                            / 1000.,
                        inference_ms = (inference_seconds * 100_000.).round() / 100.,
                        tokens_per_second = (tokens as f64 / inference_seconds).round(),
                        prefix_cache_mb = prefix_cache.map(|s| bytes_to_mb(s.bytes)),
                        prefix_cache_hit_rate = prefix_cache.map(prefix_cache_hit_rate),
                        prefix_cache_hits = prefix_cache.map(|s| s.hits),
                        prefix_cache_misses = prefix_cache.map(|s| s.misses),
                        prefix_cache_reused_tokens = prefix_cache.map(|s| s.reused_tokens),
                        prefix_cache_admissions = prefix_cache.map(|s| s.admissions),
                        prefix_cache_evictions = prefix_cache.map(|s| s.evictions),
                        prefix_cache_bypasses = prefix_cache.map(|s| s.bypasses),
                        "Replica inference throughput (latest batch)"
                    );
                }
                metrics::histogram!("infinity_replica_inference_duration", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label.clone())
                    .record(duration.as_secs_f64());
                metrics::counter!("infinity_replica_batches", "model" => self.pool.inner.model_name.clone(), "replica" => replica_label)
                    .increment(1);
            }
            if !self.released && !state.closed {
                state.idle.push_back(self.id);
            }
        } else if matches!(result, Err(BackendError::Overloaded(_))) {
            if !self.released && !state.closed {
                state.idle.push_back(self.id);
            }
        } else if matches!(result, Err(BackendError::ReplicaLost)) {
            state.closed |= state.healthy() == 0;
            tracing::warn!(replica = self.id, "Removed an exited process replica");
        } else {
            state.closed = true;
            tracing::error!(
                replica = self.id,
                "Backend failure: closing the replica pool"
            );
        }
        self.finished = true;
        self.pool.inner.signal(&state);
    }
}

impl Drop for Execution {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = self.pool.inner.state.lock().unwrap();
            let r = &mut state.replicas[self.id];
            if !self.released {
                r.busy = false;
            }
            if self.submitted {
                r.healthy = false;
                state.closed = true;
            } else if r.healthy {
                state.idle.push_back(self.id);
            }
            self.pool.inner.signal(&state);
        }
    }
}

#[cfg(test)]
mod completion_tests {
    use super::*;
    fn execution() -> Execution {
        let pool = BackendPool {
            inner: Arc::new(Inner {
                model_name: "test".into(),
                backends: vec![],
                state: Mutex::new(State {
                    replicas: vec![Replica {
                        busy: true,
                        healthy: true,
                        batches: 0,
                        prefix_cache_stats: None,
                    }],
                    idle: VecDeque::new(),
                    closed: false,
                }),
                changed: watch::channel(()).0,
            }),
            model_type: ModelType::Classifier,
            radix_mlp_supported: false,
            max_batch_size: None,
        };
        Execution {
            pool,
            id: 0,
            finished: false,
            submitted: true,
            released: false,
            reserved_at: Instant::now(),
            max_sequence_tokens: 0,
            block_prefix_tokens: 0,
        }
    }
    #[tokio::test]
    async fn overload_keeps_replica_available_for_the_next_request() {
        let rejected = execution();
        let pool = rejected.pool.clone();
        rejected.finish::<()>(
            1,
            1,
            &Err(BackendError::Overloaded("memory admission".into())),
        );
        assert!(!pool.is_closed());
        let next = tokio::time::timeout(Duration::from_secs(1), pool.acquire_replica(0))
            .await
            .unwrap()
            .unwrap();
        next.finish(1, 1, &Ok(((), Duration::from_millis(1))));
        let state = pool.inner.state.lock().unwrap();
        assert!(state.replicas[0].healthy);
        assert!(!state.replicas[0].busy);
        assert_eq!(state.idle.len(), 1);
    }
    #[tokio::test]
    async fn queued_work_keeps_replica_busy_until_response_completion() {
        let mut execution = execution();
        let pool = execution.pool.clone();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let completion = tokio::spawn(async move {
            let result = execution
                .complete_submission(Submission::Queued(receiver))
                .await;
            execution.finish(1, 1, &result);
        });
        tokio::task::yield_now().await;
        {
            let state = pool.inner.state.lock().unwrap();
            assert!(state.replicas[0].busy);
            assert!(state.idle.is_empty());
        }
        sender.send(Ok(((), Duration::from_millis(1)))).unwrap();
        completion.await.unwrap();
        let next = tokio::time::timeout(Duration::from_secs(1), pool.acquire_replica(0))
            .await
            .unwrap()
            .unwrap();
        next.finish(1, 1, &Ok(((), Duration::ZERO)));
    }

    #[test]
    fn old_completion_does_not_release_the_next_model_lease() {
        let mut previous = execution();
        let pool = previous.pool.clone();
        previous.release();
        {
            let mut state = pool.inner.state.lock().unwrap();
            assert_eq!(state.idle.pop_front(), Some(0));
            state.replicas[0].busy = true;
        }
        previous.finish(1, 1, &Ok(((), Duration::from_millis(1))));
        let state = pool.inner.state.lock().unwrap();
        assert!(state.replicas[0].busy);
        assert!(state.idle.is_empty());
    }
    #[test]
    fn completion_error_closes_pool_without_releasing_new_lease() {
        let mut previous = execution();
        let pool = previous.pool.clone();
        previous.release();
        {
            let mut state = pool.inner.state.lock().unwrap();
            state.idle.clear();
            state.replicas[0].busy = true;
        }
        previous.finish::<()>(1, 1, &Err(BackendError::Inference("copy failed".into())));
        let state = pool.inner.state.lock().unwrap();
        assert!(state.closed);
        assert!(!state.replicas[0].healthy);
        assert!(state.replicas[0].busy);
        assert!(state.idle.is_empty());
    }
    #[tokio::test]
    async fn idle_waiter_neither_leases_nor_signals() {
        let execution = execution();
        let pool = execution.pool.clone();
        execution.finish(0, 0, &Ok(((), Duration::ZERO)));
        let mut changed = pool.changes();
        pool.wait_available(0, &mut changed).await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), changed.changed())
                .await
                .is_err()
        );
        let state = pool.inner.state.lock().unwrap();
        assert!(!state.replicas[0].busy);
        assert_eq!(state.idle, VecDeque::from([0]));
    }

    #[test]
    fn throughput_log_records_prefix_cache_stats_only_when_enabled() {
        use std::collections::BTreeMap;
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Metadata, Subscriber};

        #[derive(Default)]
        struct FieldRecorder(BTreeMap<String, String>);
        impl Visit for FieldRecorder {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                self.0.insert(field.name().to_owned(), value.to_string());
            }
            fn record_f64(&mut self, field: &Field, value: f64) {
                self.0.insert(field.name().to_owned(), value.to_string());
            }
        }

        #[derive(Default)]
        struct CaptureSubscriber {
            events: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
        }
        impl Subscriber for CaptureSubscriber {
            fn enabled(&self, _: &Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut fields = FieldRecorder::default();
                event.record(&mut fields);
                self.events.lock().unwrap().push(fields.0);
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        assert_eq!(prefix_cache_hit_rate(PrefixCacheStats::default()), 0.0);
        assert_eq!(bytes_to_mb(1_500_000_000), 1500.0);

        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = CaptureSubscriber {
            events: events.clone(),
        };
        tracing::subscriber::with_default(subscriber, || {
            let disabled = execution();
            disabled.pool.inner.state.lock().unwrap().replicas[0].batches = 99;
            disabled.finish_with_prefix_cache_reader(
                1000,
                4,
                &Ok(((), Duration::from_millis(10))),
                |_, _| None,
            );

            let stats = PrefixCacheStats {
                hits: 75,
                misses: 25,
                reused_tokens: 12_000,
                admissions: 10,
                evictions: 2,
                bypasses: 1,
                bytes: 1_500_000_000,
            };
            let enabled = execution();
            let pool = enabled.pool.clone();
            pool.inner.state.lock().unwrap().replicas[0].batches = 99;
            enabled.finish_with_prefix_cache_reader(
                1000,
                4,
                &Ok(((), Duration::from_millis(10))),
                |pool, _| {
                    // Snapshot read must occur while holding `state`.
                    assert!(pool.inner.state.try_lock().is_err());
                    Some(stats)
                },
            );
            assert_eq!(
                pool.inner.state.lock().unwrap().replicas[0].prefix_cache_stats,
                Some(stats)
            );

            // Failed inference clears native entries; completion must update the stored snapshot.
            let cleared = PrefixCacheStats { bytes: 0, ..stats };
            let failed = Execution {
                pool: pool.clone(),
                id: 0,
                finished: false,
                submitted: true,
                released: false,
                reserved_at: Instant::now(),
                max_sequence_tokens: 0,
                block_prefix_tokens: 0,
            };
            failed.finish_with_prefix_cache_reader::<()>(
                1000,
                4,
                &Err(BackendError::Inference("native failure".into())),
                |_, _| Some(cleared),
            );
            assert_eq!(
                pool.inner.state.lock().unwrap().replicas[0].prefix_cache_stats,
                Some(cleared)
            );
        });

        let captured = events.lock().unwrap();
        let throughput_events: Vec<_> = captured
            .iter()
            .filter(|fields| fields.contains_key("tokens_per_second"))
            .collect();
        assert_eq!(throughput_events.len(), 2);
        assert!(!throughput_events[0].contains_key("prefix_cache_mb"));
        assert!(!throughput_events[0].contains_key("prefix_cache_hits"));

        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_mb")
                .map(String::as_str),
            Some("1500")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_hit_rate")
                .map(String::as_str),
            Some("0.75")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_hits")
                .map(String::as_str),
            Some("75")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_misses")
                .map(String::as_str),
            Some("25")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_reused_tokens")
                .map(String::as_str),
            Some("12000")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_admissions")
                .map(String::as_str),
            Some("10")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_evictions")
                .map(String::as_str),
            Some("2")
        );
        assert_eq!(
            throughput_events[1]
                .get("prefix_cache_bypasses")
                .map(String::as_str),
            Some("1")
        );
    }

    #[tokio::test]
    async fn shutdown_resets_resident_prefix_cache_bytes() {
        let execution = execution();
        let pool = execution.pool.clone();
        let stats = PrefixCacheStats {
            hits: 5,
            bytes: 1_000_000,
            ..PrefixCacheStats::default()
        };
        execution.finish_with_prefix_cache_reader(
            16,
            1,
            &Ok(((), Duration::from_millis(1))),
            |_, _| Some(stats),
        );
        assert_eq!(
            pool.inner.state.lock().unwrap().replicas[0]
                .prefix_cache_stats
                .map(|s| s.bytes),
            Some(1_000_000)
        );
        pool.shutdown().await;
        assert_eq!(
            pool.inner.state.lock().unwrap().replicas[0]
                .prefix_cache_stats
                .map(|s| s.bytes),
            Some(0)
        );
    }
}
