//! Dynamic micro-batching scheduler coalescing concurrent `/v1/audio/speech`
//! requests within a configurable time window up to a maximum batch size.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, warn};
use voicebox_core::{AudioBuffer, SpeechRequest, TtsEngine};

#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub window: Duration,
    pub max_batch_size: usize,
    pub queue_capacity: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            window: Duration::from_millis(15),
            max_batch_size: 8,
            queue_capacity: 256,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchedulerStats {
    pub batches_executed: u64,
    pub requests_completed: u64,
    pub max_batch_seen: u64,
    pub batch_window_ms: u64,
    pub max_batch_size: usize,
}

struct PendingItem {
    engine_key: String,
    req: SpeechRequest,
    reply: oneshot::Sender<Result<AudioBuffer>>,
}

#[derive(Clone)]
pub struct SpeechScheduler {
    tx: mpsc::Sender<PendingItem>,
    stats: Arc<StatsInner>,
    window: Duration,
    max_batch_size: usize,
}

struct StatsInner {
    batches_executed: AtomicU64,
    requests_completed: AtomicU64,
    max_batch_seen: AtomicU64,
}

impl SpeechScheduler {
    pub fn spawn(
        engines: Arc<HashMap<String, Arc<dyn TtsEngine>>>,
        default_engine: Option<Arc<dyn TtsEngine>>,
        config: BatchConfig,
    ) -> Self {
        let max_batch_size = config.max_batch_size.max(1);
        let window = config.window;
        let (tx, rx) = mpsc::channel(config.queue_capacity.max(16));
        let stats = Arc::new(StatsInner {
            batches_executed: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            max_batch_seen: AtomicU64::new(0),
        });
        let worker_stats = Arc::clone(&stats);
        tokio::spawn(run_scheduler_loop(
            rx,
            engines,
            default_engine,
            window,
            max_batch_size,
            worker_stats,
        ));
        Self {
            tx,
            stats,
            window,
            max_batch_size,
        }
    }

    pub async fn submit(&self, engine_key: String, req: SpeechRequest) -> Result<AudioBuffer> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(PendingItem {
                engine_key,
                req,
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("speech scheduler is closed"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("speech scheduler dropped request"))?
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            batches_executed: self.stats.batches_executed.load(Ordering::Relaxed),
            requests_completed: self.stats.requests_completed.load(Ordering::Relaxed),
            max_batch_seen: self.stats.max_batch_seen.load(Ordering::Relaxed),
            batch_window_ms: self.window.as_millis() as u64,
            max_batch_size: self.max_batch_size,
        }
    }
}

fn resolve_engine(
    engines: &HashMap<String, Arc<dyn TtsEngine>>,
    default_engine: Option<&Arc<dyn TtsEngine>>,
    key: &str,
) -> Option<Arc<dyn TtsEngine>> {
    if let Some(engine) = engines.get(key) {
        return Some(Arc::clone(engine));
    }
    let lowered = key.to_ascii_lowercase();
    for (id, engine) in engines {
        if lowered == id.to_ascii_lowercase() || lowered.starts_with(&id.to_ascii_lowercase()) {
            return Some(Arc::clone(engine));
        }
    }
    default_engine.map(Arc::clone)
}

async fn run_scheduler_loop(
    mut rx: mpsc::Receiver<PendingItem>,
    engines: Arc<HashMap<String, Arc<dyn TtsEngine>>>,
    default_engine: Option<Arc<dyn TtsEngine>>,
    window: Duration,
    max_batch_size: usize,
    stats: Arc<StatsInner>,
) {
    while let Some(first) = rx.recv().await {
        let mut batch = Vec::with_capacity(max_batch_size);
        batch.push(first);

        if max_batch_size > 1 && !window.is_zero() {
            let deadline = tokio::time::Instant::now() + window;
            while batch.len() < max_batch_size {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(item)) => batch.push(item),
                    Ok(None) => break,
                    Err(_) => break,
                }
            }
        }

        // Partition the coalesced window by target engine key while preserving order.
        let mut groups: HashMap<String, Vec<PendingItem>> = HashMap::new();
        for item in batch {
            groups
                .entry(item.engine_key.clone())
                .or_default()
                .push(item);
        }

        for (engine_key, items) in groups {
            let count = items.len() as u64;
            let engines = Arc::clone(&engines);
            let default_engine = default_engine.clone();
            let stats = Arc::clone(&stats);

            tokio::spawn(async move {
                let Some(engine) = resolve_engine(&engines, default_engine.as_ref(), &engine_key)
                else {
                    for item in items {
                        let _ = item.reply.send(Err(anyhow::anyhow!(
                            "no TTS engine registered for '{engine_key}'"
                        )));
                    }
                    return;
                };

                let reqs: Vec<SpeechRequest> = items.iter().map(|i| i.req.clone()).collect();
                debug!(
                    engine = engine.id(),
                    batch_size = count,
                    "dispatching coalesced TTS micro-batch"
                );
                let result = engine.synthesize_batch(&reqs).await;

                stats.batches_executed.fetch_add(1, Ordering::Relaxed);
                stats.max_batch_seen.fetch_max(count, Ordering::Relaxed);

                match result {
                    Ok(outputs) if outputs.len() == items.len() => {
                        stats
                            .requests_completed
                            .fetch_add(count, Ordering::Relaxed);
                        for (item, buf) in items.into_iter().zip(outputs) {
                            let _ = item.reply.send(Ok(buf));
                        }
                    }
                    Ok(outputs) => {
                        warn!(
                            engine = engine.id(),
                            expected = items.len(),
                            got = outputs.len(),
                            "TTS engine returned mismatched batch size"
                        );
                        let msg = format!(
                            "engine '{}' returned {} audio buffers for {} requests",
                            engine.id(),
                            outputs.len(),
                            items.len()
                        );
                        for item in items {
                            let _ = item.reply.send(Err(anyhow::anyhow!(msg.clone())));
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        for item in items {
                            let _ = item.reply.send(Err(anyhow::anyhow!(msg.clone())));
                        }
                    }
                }
            });
        }
    }
}

/// Helper used by `/v1/audio/speech/batch` to validate engine availability.
pub fn dispatch_batch_validate(len: usize) -> Result<()> {
    if len == 0 {
        bail!("batch items must not be empty");
    }
    Ok(())
}
