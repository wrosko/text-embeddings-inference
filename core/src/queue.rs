//! Admission control for the two payload shapes TEI serves.
//!
//! [`Queue`] carries text: `Vec<u32>` token ids, concatenated into one flat [`Batch`].
//! [`MediaQueue`] carries still-encoded image and audio payloads, collected into a
//! [`MediaBatch`].
//!
//! # Why these are two queues rather than one generic one
//!
//! Both tasks share an admission *policy* — drop a request whose client went away, charge each
//! entry against `--max-batch-tokens`, stop at `--max-batch-requests` — and the part of it with
//! state to get wrong is factored out ([`drop_if_client_went_away`]) so the two cannot drift.
//!
//! What they do not share is batch *construction*, and that is the whole of the rest.
//! [`queue_blocking_task`] interleaves three parallel `Vec<u32>`s into one flat buffer while
//! tracking `cumulative_seq_lengths` and `max_length`; a [`MediaBatch`] has none of those axes —
//! it holds whole items whose bytes are not decoded until the backend sees them. Expressing both
//! through one generic `Entry<P>` would mean hoisting that interleaving behind a trait with an
//! associated accumulator, i.e. rewriting the one function whose output has to stay bit-identical,
//! in exchange for sharing a loop header. The split keeps the text batcher textually untouched.

use crate::infer::InferResult;
use crate::tokenization::ValidEncoding;
use std::cmp::max;
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use text_embeddings_backend::{BackendError, Batch, MediaBatch, MediaItem};
use tokio::sync::{mpsc, oneshot};
use tracing::{instrument, Span};

/// Queue entry
#[derive(Debug)]
pub struct Entry {
    /// Payload
    pub encoding: ValidEncoding,
    /// Entry metadata
    pub metadata: Metadata,
}

/// Queue entry for one non-text payload.
///
/// The media analogue of [`Entry`]: one item, already budgeted, with the same [`Metadata`] so the
/// response path is shared. A multi-item client request becomes several of these, one per
/// sequence, which is what keeps the image axis of `pixel_values` and the sequence axis of
/// `input_ids` in step at any batch size.
#[derive(Debug)]
pub struct MediaEntry {
    /// Payload: still-encoded bytes plus the token count it was admitted for.
    pub item: MediaItem,
    /// Entry metadata
    pub metadata: Metadata,
}

/// Entry metadata
#[derive(Debug)]
pub struct Metadata {
    /// InferResponse sender to communicate between the Infer struct and the batching_task
    pub(crate) response_tx: oneshot::Sender<Result<InferResult, BackendError>>,
    /// Tokenization duration
    pub(crate) tokenization: Duration,
    /// Instant when this entry was queued
    pub(crate) queue_time: Instant,
    /// Number of tokens in the prompt
    pub(crate) prompt_tokens: usize,
    /// Pooled embedding
    pub(crate) pooling: bool,
}

/// Request Queue
#[derive(Debug, Clone)]
pub struct Queue {
    /// Channel to communicate with the background queue task
    queue_sender: mpsc::Sender<QueueCommand>,
}

impl Queue {
    pub fn new(
        padded_model: bool,
        max_batch_tokens: usize,
        max_batch_requests: Option<usize>,
        max_concurrent_requests: usize,
    ) -> Self {
        // Create channels
        // The queue rarely fails to send the QueueCommand due to a lack of buffer size.
        // So, naively increasing the buffer size to twice than `max_concurrent_requests` to prevent the failure temporarily
        let (queue_sender, queue_receiver) = mpsc::channel(2 * max_concurrent_requests);

        // Launch background queue task
        std::thread::spawn(move || {
            queue_blocking_task(
                padded_model,
                max_batch_tokens,
                max_batch_requests,
                max_concurrent_requests,
                queue_receiver,
            )
        });

        Self { queue_sender }
    }

    /// Append an entry to the queue
    #[instrument(skip_all)]
    pub fn append(&self, entry: Entry) {
        // Send append command to the background task managing the state
        // Unwrap is safe here
        self.queue_sender
            .try_send(QueueCommand::Append(Box::new(entry), Span::current()))
            .expect("Queue background task dropped the receiver or the receiver is too behind. This is a bug.");
    }

    /// Get the next batch from the queue
    #[instrument(skip(self))]
    pub async fn next_batch(&self) -> Option<NextBatch> {
        let (response_sender, response_receiver) = oneshot::channel();

        // Send next batch command to the background task managing the state
        // Unwrap is safe here
        self.queue_sender
            .try_send(QueueCommand::NextBatch {
                response_sender,
                span: Span::current(),
            })
            .expect("Queue background task dropped the receiver or the receiver is too behind. This is a bug.");
        // Await on response channel
        // Unwrap is safe here
        response_receiver.await.expect(
            "Queue background task dropped the sender without sending a new batch. This is a bug.",
        )
    }
}

/// Request queue for non-text payloads.
///
/// The media twin of [`Queue`], with the same channel protocol and the same admission policy. It
/// exists so that media requests are *batched* — the backend's media sessions are as
/// batch-sensitive as its text session, and one item per `Session::run` leaves most of the card
/// idle.
#[derive(Debug, Clone)]
pub struct MediaQueue {
    /// Channel to communicate with the background queue task
    queue_sender: mpsc::Sender<MediaQueueCommand>,
}

impl MediaQueue {
    pub fn new(
        max_batch_tokens: usize,
        max_batch_requests: Option<usize>,
        max_concurrent_requests: usize,
    ) -> Self {
        // Same sizing rationale as `Queue::new`.
        let (queue_sender, queue_receiver) = mpsc::channel(2 * max_concurrent_requests);

        std::thread::spawn(move || {
            media_queue_blocking_task(
                max_batch_tokens,
                max_batch_requests,
                max_concurrent_requests,
                queue_receiver,
            )
        });

        Self { queue_sender }
    }

    /// Append an entry to the queue
    #[instrument(skip_all)]
    pub fn append(&self, entry: MediaEntry) {
        self.queue_sender
            .try_send(MediaQueueCommand::Append(Box::new(entry), Span::current()))
            .expect("Media queue background task dropped the receiver or the receiver is too behind. This is a bug.");
    }

    /// Get the next batch from the queue
    #[instrument(skip(self))]
    pub async fn next_batch(&self) -> Option<MediaNextBatch> {
        let (response_sender, response_receiver) = oneshot::channel();

        self.queue_sender
            .try_send(MediaQueueCommand::NextBatch {
                response_sender,
                span: Span::current(),
            })
            .expect("Media queue background task dropped the receiver or the receiver is too behind. This is a bug.");
        response_receiver.await.expect(
            "Media queue background task dropped the sender without sending a new batch. This is a bug.",
        )
    }
}

/// Drop a queued entry whose client went away, and account for it.
///
/// Shared by both queues so the `te_request_failure` / `te_queue_size` bookkeeping for a dropped
/// request cannot diverge between them. Returns `true` when the caller must skip the entry.
fn drop_if_client_went_away(metadata: &Metadata) -> bool {
    if metadata.response_tx.is_closed() {
        let counter = metrics::counter!("te_request_failure", "err" => "dropped");
        counter.increment(1);
        let gauge = metrics::gauge!("te_queue_size");
        gauge.decrement(1.0);
        true
    } else {
        false
    }
}

// Background task responsible of the media queue state
fn media_queue_blocking_task(
    max_batch_tokens: usize,
    max_batch_requests: Option<usize>,
    max_concurrent_requests: usize,
    mut queue_receiver: mpsc::Receiver<MediaQueueCommand>,
) {
    let capacity = max_batch_requests.unwrap_or(max_concurrent_requests);

    let mut entries: VecDeque<MediaEntry> = VecDeque::with_capacity(max_concurrent_requests);

    while let Some(cmd) = queue_receiver.blocking_recv() {
        match cmd {
            MediaQueueCommand::Append(entry, span) => {
                let _span = span.entered();
                entries.push_back(*entry);
                let gauge = metrics::gauge!("te_queue_size");
                gauge.increment(1.0);
            }
            MediaQueueCommand::NextBatch {
                response_sender,
                span,
            } => {
                let _span = span.entered();

                let mut items = Vec::with_capacity(capacity);
                let mut metadata = Vec::with_capacity(capacity);
                let mut current_tokens = 0usize;

                while let Some(entry) = entries.pop_front() {
                    if drop_if_client_went_away(&entry.metadata) {
                        continue;
                    }

                    // A media batch costs the *sum* of its items' admitted counts. Every count is
                    // exact rather than an upper bound — the geometry is closed-form in the
                    // declaration — so unlike the padded text path there is no per-batch padding
                    // to charge for, and `sum <= max_batch_tokens` is exactly the condition one
                    // request of that size would have had to pass.
                    let entry_tokens = entry.item.admitted_tokens;

                    if entry_tokens > max_batch_tokens {
                        // Unreachable: the request path budgets every item against the same
                        // `max_batch_tokens` before its bytes are ever read, so an item this large
                        // was already refused with `MediaBudgetError::OverBudget`. Failing the
                        // entry rather than deferring it anyway, because deferring an item that can
                        // never be admitted would hang its client forever.
                        let _ = entry.metadata.response_tx.send(Err(BackendError::Inference(
                            format!(
                                "a media item admitted for {entry_tokens} tokens cannot be \
                                 batched under `--max-batch-tokens` ({max_batch_tokens})"
                            ),
                        )));
                        let gauge = metrics::gauge!("te_queue_size");
                        gauge.decrement(1.0);
                        continue;
                    }

                    if current_tokens + entry_tokens > max_batch_tokens {
                        entries.push_front(entry);
                        break;
                    }

                    current_tokens += entry_tokens;
                    items.push(entry.item);
                    metadata.push(entry.metadata);

                    if Some(metadata.len()) == max_batch_requests {
                        break;
                    }
                }

                let batch_size = metadata.len();
                let next_batch = if metadata.is_empty() {
                    None
                } else {
                    Some((metadata, MediaBatch::from_items(items)))
                };

                let _ = response_sender.send(next_batch);

                let histogram = metrics::histogram!("te_batch_next_size");
                histogram.record(batch_size as f64);
                let histogram = metrics::histogram!("te_batch_next_tokens");
                histogram.record(current_tokens as f64);
            }
        }
    }
}

// Background task responsible of the queue state
fn queue_blocking_task(
    padded_model: bool,
    max_batch_tokens: usize,
    max_batch_requests: Option<usize>,
    max_concurrent_requests: usize,
    mut queue_receiver: mpsc::Receiver<QueueCommand>,
) {
    let capacity = max_batch_requests.unwrap_or(max_concurrent_requests);

    let mut entries: VecDeque<Entry> = VecDeque::with_capacity(max_concurrent_requests);

    while let Some(cmd) = queue_receiver.blocking_recv() {
        match cmd {
            QueueCommand::Append(entry, span) => {
                let _span = span.entered();
                entries.push_back(*entry);
                // The entry is counted as queued until it is either dropped by the client or
                // handed over to the backend as part of a batch (see `record_batch_dispatched`)
                let gauge = metrics::gauge!("te_queue_size");
                gauge.increment(1.0);
            }
            QueueCommand::NextBatch {
                response_sender,
                span,
            } => {
                let _span = span.entered();

                let mut input_ids = Vec::with_capacity(max_batch_tokens);
                let mut token_type_ids = Vec::with_capacity(max_batch_tokens);
                let mut position_ids = Vec::with_capacity(max_batch_tokens);

                let mut pooled_indices = Vec::with_capacity(capacity);
                let mut raw_indices = Vec::with_capacity(capacity);
                let mut metadata = Vec::with_capacity(capacity);
                let mut cu_seq_lengths = Vec::with_capacity(capacity);
                cu_seq_lengths.push(0);

                let mut current_tokens = 0;
                let mut max_length = 0;

                let mut entry_index = 0;

                while let Some(entry) = entries.pop_front() {
                    // Filter entries where the response receiver was dropped (== entries where the request
                    // was dropped by the client)
                    if drop_if_client_went_away(&entry.metadata) {
                        continue;
                    }

                    let entry_tokens = entry.encoding.input_ids.len();

                    let total_tokens = if padded_model {
                        (max(max_length, entry_tokens as u32) * (metadata.len() + 1) as u32)
                            as usize
                    } else {
                        current_tokens + entry_tokens
                    };

                    if total_tokens > max_batch_tokens {
                        entries.push_front(entry);
                        break;
                    }

                    match entry.metadata.pooling {
                        true => pooled_indices.push(entry_index),
                        false => raw_indices.push(entry_index),
                    }

                    max_length = max(max_length, entry_tokens as u32);

                    input_ids.extend(entry.encoding.input_ids);
                    token_type_ids.extend(entry.encoding.token_type_ids);
                    position_ids.extend(entry.encoding.position_ids);

                    current_tokens += entry_tokens;
                    metadata.push(entry.metadata);
                    cu_seq_lengths.push(current_tokens as u32);

                    entry_index += 1;

                    if Some(metadata.len()) == max_batch_requests {
                        break;
                    }
                }

                let batch_size = metadata.len();
                let next_batch = if metadata.is_empty() {
                    None
                } else {
                    Some((
                        metadata,
                        Batch {
                            input_ids,
                            token_type_ids,
                            position_ids,
                            cumulative_seq_lengths: cu_seq_lengths,
                            max_length,
                            pooled_indices,
                            raw_indices,
                        },
                    ))
                };

                let _ = response_sender.send(next_batch);

                let histogram = metrics::histogram!("te_batch_next_size");
                histogram.record(batch_size as f64);
                let histogram = metrics::histogram!("te_batch_next_tokens");
                histogram.record(current_tokens as f64);
            }
        }
    }
}

/// Record that a batch pulled from the queue was handed over to the backend for inference.
///
/// `te_queue_size` tracks the number of requests waiting for inference: a request is counted from
/// the moment it is appended to the queue until the batch it belongs to is dispatched to the
/// backend. Batches are pulled from the queue as soon as one can be prefetched, so the requests of
/// a prefetched batch are still waiting and must not be removed from the gauge before this point.
pub(crate) fn record_batch_dispatched(batch_size: usize) {
    let gauge = metrics::gauge!("te_queue_size");
    gauge.decrement(batch_size as f64);
}

pub type NextBatch = (Vec<Metadata>, Batch);

/// The media analogue of [`NextBatch`]: one [`Metadata`] per item, in batch order.
pub type MediaNextBatch = (Vec<Metadata>, MediaBatch);

#[derive(Debug)]
enum QueueCommand {
    Append(Box<Entry>, Span),
    NextBatch {
        response_sender: oneshot::Sender<Option<NextBatch>>,
        span: Span,
    },
}

#[derive(Debug)]
enum MediaQueueCommand {
    Append(Box<MediaEntry>, Span),
    NextBatch {
        response_sender: oneshot::Sender<Option<MediaNextBatch>>,
        span: Span,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use tokio::runtime::Runtime;
    use tokio::sync::oneshot::Receiver;

    /// Install a debugging recorder as the global metrics recorder (once per test binary) and
    /// return its snapshotter
    fn snapshotter() -> &'static Snapshotter {
        static SNAPSHOTTER: OnceLock<Snapshotter> = OnceLock::new();
        SNAPSHOTTER.get_or_init(|| {
            let recorder = DebuggingRecorder::new();
            let snapshotter = recorder.snapshotter();
            recorder
                .install()
                .expect("failed to install the debugging metrics recorder");
            snapshotter
        })
    }

    /// `te_queue_size` is global to the test binary: tests reading it must not run concurrently
    fn queue_size_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        snapshotter();
        guard
    }

    /// Current value of the `te_queue_size` gauge
    fn queue_size() -> f64 {
        snapshotter()
            .snapshot()
            .into_vec()
            .into_iter()
            .find(|(key, _, _, _)| key.key().name() == "te_queue_size")
            .map(|(_, _, _, value)| match value {
                DebugValue::Gauge(value) => value.0,
                other => panic!("te_queue_size is not a gauge: {other:?}"),
            })
            .unwrap_or(0.0)
    }

    /// Appends are processed by the background queue task: wait for the gauge to reach `expected`
    fn wait_for_queue_size(expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let value = queue_size();
            if value == expected as f64 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "te_queue_size is {value}, expected {expected}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn append(queue: &Queue, n_tokens: usize) -> Receiver<Result<InferResult, BackendError>> {
        let (response_tx, response_rx) = oneshot::channel();
        queue.append(Entry {
            encoding: ValidEncoding {
                input_ids: vec![1; n_tokens],
                token_type_ids: vec![0; n_tokens],
                position_ids: (0..n_tokens as u32).collect(),
            },
            metadata: Metadata {
                response_tx,
                tokenization: Duration::ZERO,
                queue_time: Instant::now(),
                prompt_tokens: n_tokens,
                pooling: true,
            },
        });
        response_rx
    }

    #[test]
    fn test_queue_size_counts_batched_requests_until_dispatched() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = Queue::new(false, 1024, None, 16);

        let _receivers: Vec<_> = (0..4).map(|_| append(&queue, 8)).collect();
        wait_for_queue_size(4);

        // The batching task pulls every queued request into a single batch as soon as it can
        // prefetch one, but the requests are still waiting for the backend
        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 4);
        assert_eq!(batch.input_ids.len(), 32);
        // The queue task processes commands in order: once this second `next_batch` returns, the
        // metric updates of the first one have been applied
        assert!(runtime.block_on(queue.next_batch()).is_none());
        assert_eq!(queue_size(), 4.0);

        // The requests leave the queue once the batch is handed over to the backend
        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }

    /// The shipped OmniDeBERTa geometry, so the admitted counts in the media tests below are the
    /// real ones: a 2.00 s clip is 55 tokens, a 1.00 s clip 30.
    const OMNI: text_embeddings_backend::MediaGeometry =
        text_embeddings_backend::MediaGeometry::OmniDeberta {
            image_size: 256,
            patch_size: 16,
        };

    fn append_media(
        queue: &MediaQueue,
        duration_ms: u64,
    ) -> Receiver<Result<InferResult, BackendError>> {
        let (response_tx, response_rx) = oneshot::channel();
        let item = text_embeddings_backend::MediaItem::new(
            text_embeddings_backend::MediaDeclaration::audio(duration_ms, 1_024),
            &OMNI,
            "audio/wav".to_string(),
            vec![0u8; 8],
        )
        .expect("budgetable");
        let prompt_tokens = item.admitted_tokens;
        queue.append(MediaEntry {
            item,
            metadata: Metadata {
                response_tx,
                tokenization: Duration::ZERO,
                queue_time: Instant::now(),
                prompt_tokens,
                pooling: true,
            },
        });
        response_rx
    }

    fn admitted(duration_ms: u64) -> usize {
        OMNI.sequence_tokens(&text_embeddings_backend::MediaKind::Audio { duration_ms })
            .expect("budgetable")
    }

    /// Several concurrent media requests are collected into one batch, charged the sum of their
    /// exact counts, and laid out as consecutive sequences in arrival order.
    #[test]
    fn media_requests_are_batched_across_clients() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = MediaQueue::new(4_096, None, 16);

        let _receivers: Vec<_> = (0..4).map(|_| append_media(&queue, 2_000)).collect();
        wait_for_queue_size(4);

        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 4);
        assert_eq!(batch.len(), 4);
        assert_eq!(batch.token_budget, 4 * admitted(2_000));
        assert_eq!(
            batch.cumulative_seq_lengths,
            (0..=4).map(|i| (i * admitted(2_000)) as u32).collect::<Vec<_>>()
        );
        assert_eq!(batch.pooled_indices, vec![0, 1, 2, 3]);
        assert!(runtime.block_on(queue.next_batch()).is_none());
        assert_eq!(queue_size(), 4.0);

        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }

    /// The budget is the sum of the admitted counts and nothing else: a batch stops one item
    /// before it would exceed what a single request of that size would have been refused for.
    #[test]
    fn a_media_batch_never_exceeds_the_token_budget() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        // Room for exactly two 2.00 s clips (55 tokens each) and not a token more.
        let max_batch_tokens = 2 * admitted(2_000) + admitted(2_000) - 1;
        let queue = MediaQueue::new(max_batch_tokens, None, 16);

        let _receivers: Vec<_> = (0..5).map(|_| append_media(&queue, 2_000)).collect();
        wait_for_queue_size(5);

        let mut seen = 0;
        while let Some((metadata, batch)) = runtime.block_on(queue.next_batch()) {
            assert!(
                batch.token_budget <= max_batch_tokens,
                "batch of {} costs {} > {max_batch_tokens}",
                batch.len(),
                batch.token_budget
            );
            assert_eq!(batch.token_budget, batch.len() * admitted(2_000));
            assert_eq!(batch.len(), metadata.len());
            seen += metadata.len();
            record_batch_dispatched(metadata.len());
        }
        assert_eq!(seen, 5);
        assert_eq!(queue_size(), 0.0);
    }

    /// Items of different sizes are charged individually, so a batch of mixed durations is still
    /// capped by the honest sum rather than by a padded maximum.
    #[test]
    fn mixed_media_sizes_are_charged_individually() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let durations = [2_000u64, 500, 4_000, 100];
        let total: usize = durations.iter().map(|&ms| admitted(ms)).sum();
        let queue = MediaQueue::new(total, None, 16);

        let _receivers: Vec<_> = durations.iter().map(|&ms| append_media(&queue, ms)).collect();
        wait_for_queue_size(durations.len());

        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), durations.len());
        assert_eq!(batch.token_budget, total);
        for (item, &ms) in batch.items.iter().zip(&durations) {
            assert_eq!(item.admitted_tokens, admitted(ms));
        }
        record_batch_dispatched(metadata.len());
    }

    /// `--max-batch-requests` caps a media batch exactly as it caps a text batch. This is the
    /// bound that matters on `ort`, whose `max_batch_size()` forces it to 8.
    #[test]
    fn media_batches_respect_max_batch_requests() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = MediaQueue::new(1 << 20, Some(3), 16);

        let _receivers: Vec<_> = (0..7).map(|_| append_media(&queue, 2_000)).collect();
        wait_for_queue_size(7);

        let mut sizes = Vec::new();
        while let Some((metadata, _)) = runtime.block_on(queue.next_batch()) {
            sizes.push(metadata.len());
            record_batch_dispatched(metadata.len());
        }
        assert_eq!(sizes, vec![3, 3, 1]);
    }

    /// A media request whose client went away is dropped before it reaches a batch, and leaves the
    /// gauge the way the text path leaves it.
    #[test]
    fn a_dropped_media_request_never_reaches_a_batch() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = MediaQueue::new(1 << 20, None, 16);

        let _first = append_media(&queue, 2_000);
        let dropped = append_media(&queue, 2_000);
        let _second = append_media(&queue, 2_000);
        wait_for_queue_size(3);
        drop(dropped);

        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 2);
        assert_eq!(batch.len(), 2);
        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }

    /// An item that could never fit fails its own request instead of blocking the queue forever.
    /// The request path makes this unreachable; the queue must not hang if it ever is reached.
    #[test]
    fn an_unbatchable_media_item_fails_rather_than_hanging() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = MediaQueue::new(admitted(2_000) - 1, None, 16);

        let receiver = append_media(&queue, 2_000);
        let _ok = append_media(&queue, 0);
        wait_for_queue_size(2);

        // The oversized item is failed, and the one behind it is still served.
        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(batch.len(), 1);
        record_batch_dispatched(metadata.len());
        let err = runtime.block_on(receiver).unwrap().unwrap_err();
        assert!(matches!(err, BackendError::Inference(_)), "{err}");
        assert_eq!(queue_size(), 0.0);
    }

    #[test]
    fn test_queue_size_accounts_for_partial_batches_and_dropped_requests() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        // Room for two 8 tokens requests per batch
        let queue = Queue::new(false, 16, None, 16);

        let _first = append(&queue, 8);
        let dropped = append(&queue, 8);
        let _second = append(&queue, 8);
        let _third = append(&queue, 8);
        wait_for_queue_size(4);

        // The client of the second request went away before it could be batched
        drop(dropped);

        let (metadata, _) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 2);
        record_batch_dispatched(metadata.len());

        // Only the third request is left in the queue
        let (metadata, _) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 1);
        assert!(runtime.block_on(queue.next_batch()).is_none());
        assert_eq!(queue_size(), 1.0);

        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }
}
