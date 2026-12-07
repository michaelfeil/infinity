use anyhow::{Context, Result};
use std::env::{self, VarError};
use std::num::NonZeroU32;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};
use tokio::signal;

const DEFAULT_GRACE_PERIOD: Duration = Duration::from_secs(295);
const GRACE_PERIOD_ENV: &str = infinity_v3_config::infinity_env!("SHUTDOWN_GRACE_PERIOD_SECONDS");

/// Keep the deadline independent of Tokio and any native workers it is joining.
/// The first timestamp starts the drain. Dropping all senders cancels the deadline.
#[derive(Clone)]
pub(crate) struct ShutdownDeadline {
    sender: Sender<Instant>,
    grace_period: Duration,
}

impl ShutdownDeadline {
    pub(crate) fn new() -> Result<Self> {
        let grace_period = grace_period(env::var(GRACE_PERIOD_ENV))?;
        let (sender, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("shutdown-watchdog".into())
            .spawn(move || {
                if deadline_elapsed(receiver, grace_period) {
                    #[cfg(target_os = "linux")]
                    // SAFETY: The deadline expired. _exit terminates the process without
                    // running native exit handlers that might wait for a stuck worker.
                    unsafe {
                        libc::_exit(1);
                    }
                    #[cfg(not(target_os = "linux"))]
                    std::process::exit(1);
                }
            })
            .context("Could not start shutdown watchdog")?;
        Ok(Self {
            sender,
            grace_period,
        })
    }
}

fn grace_period(value: Result<String, VarError>) -> Result<Duration> {
    let seconds = match value {
        Ok(value) => value
            .parse::<NonZeroU32>()
            .map(|seconds| seconds.get().into()),
        Err(VarError::NotPresent) => return Ok(DEFAULT_GRACE_PERIOD),
        Err(error) => {
            return Err(error).with_context(|| format!("Could not read {GRACE_PERIOD_ENV}"))
        }
    }
    .with_context(|| format!("{GRACE_PERIOD_ENV} must be a positive integer in seconds"))?;
    Ok(Duration::from_secs(seconds))
}

fn deadline_elapsed(receiver: Receiver<Instant>, grace_period: Duration) -> bool {
    let Ok(started) = receiver.recv() else {
        return false;
    };
    let remaining = grace_period.saturating_sub(started.elapsed());
    matches!(
        receiver.recv_timeout(remaining),
        Err(RecvTimeoutError::Timeout)
    )
}

/// Shutdown signal handler
pub(crate) async fn shutdown_signal(deadline: ShutdownDeadline) {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    let _ = deadline.sender.send(Instant::now());
    tracing::info!(
        grace_period_seconds = deadline.grace_period.as_secs(),
        "signal received, starting graceful shutdown"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_expires_while_cleanup_is_pending() {
        let (sender, receiver) = mpsc::channel();
        sender.send(Instant::now()).unwrap();
        assert!(deadline_elapsed(receiver, Duration::from_millis(20)));
    }

    #[test]
    fn completed_cleanup_disarms_deadline() {
        let (sender, receiver) = mpsc::channel();
        sender.send(Instant::now()).unwrap();
        drop(sender);
        assert!(!deadline_elapsed(receiver, DEFAULT_GRACE_PERIOD));
    }

    #[test]
    fn grace_period_uses_default_and_validates_override() {
        assert_eq!(
            grace_period(Err(VarError::NotPresent)).unwrap(),
            Duration::from_secs(120)
        );
        assert_eq!(
            grace_period(Ok("30".into())).unwrap(),
            Duration::from_secs(30)
        );
        for invalid in ["0", "-1", "1m"] {
            assert!(grace_period(Ok(invalid.into())).is_err());
        }
    }
}
