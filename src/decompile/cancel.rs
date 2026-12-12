//! Cooperative cancellation of one decompiler pipeline run.
//!
//! A [`CancelToken`] owns a flag. Its [`CancelId`] is a small `Copy` value a
//! [`super::pipeline::Context`] carries, so the context stays `Copy` and
//! needs no lifetime. The pipeline looks the flag up at its stage
//! boundaries (after SSA construction, after simplification, before the
//! emitter) and, once it is set, skips the remaining stages.
//!
//! The output of a cancelled run is incomplete and depends on when the flag
//! was set. A caller that cancels must discard it: it must not be saved under
//! the profile's cache key. [`super::pipeline::Context::is_cancelled`] tells
//! whether that happened.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Identifies a registered cancellation flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CancelId(u64);

struct CancelEntry {
    flag: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

fn registry() -> &'static Mutex<HashMap<u64, CancelEntry>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, CancelEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

impl CancelId {
    /// True once the token was cancelled, passed its deadline, or dropped.
    /// A dropped token has no owner left to use the output, so the run may stop.
    pub fn is_cancelled(self) -> bool {
        let registry = registry().lock().unwrap_or_else(|error| error.into_inner());
        registry.get(&self.0).is_none_or(|entry| {
            entry.flag.load(Ordering::SeqCst)
                || entry
                    .deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
        })
    }
}

/// The owner of a cancellation flag. Dropping it unregisters the flag.
#[derive(Debug)]
pub struct CancelToken {
    id: u64,
    flag: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::with_flag_and_deadline(Arc::new(AtomicBool::new(false)), None)
    }

    /// A token over a flag the caller already shares, such as a sweep's
    /// cancellation flag.
    pub fn with_flag(flag: Arc<AtomicBool>) -> Self {
        Self::with_flag_and_deadline(flag, None)
    }

    /// A token that cancels automatically once `deadline` is reached.
    pub fn with_deadline(deadline: Instant) -> Self {
        Self::with_flag_and_deadline(Arc::new(AtomicBool::new(false)), Some(deadline))
    }

    fn with_flag_and_deadline(flag: Arc<AtomicBool>, deadline: Option<Instant>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        registry()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(
                id,
                CancelEntry {
                    flag: Arc::clone(&flag),
                    deadline,
                },
            );
        Self { id, flag, deadline }
    }

    pub fn id(&self) -> CancelId {
        CancelId(self.id)
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
            || self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CancelToken {
    fn drop(&mut self) {
        registry()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(&self.id);
    }
}

thread_local! {
    /// The token of the pipeline run on this thread, set for the duration
    /// of `pipeline::run*` so stage functions need no extra parameter.
    static CURRENT: std::cell::Cell<Option<CancelId>> = const { std::cell::Cell::new(None) };
}

/// Run `work` with `id` as this thread's current token, restoring the
/// previous one afterwards, also on unwind.
pub(crate) fn scoped<T>(id: Option<CancelId>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<CancelId>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| current.set(self.0));
        }
    }
    let _restore = Restore(CURRENT.with(|current| current.replace(id)));
    work()
}

/// True when the current thread's pipeline run was cancelled.
pub(crate) fn requested() -> bool {
    CURRENT
        .with(|current| current.get())
        .is_some_and(CancelId::is_cancelled)
}

thread_local! {
    /// The token of the unit of work on this thread (a sweep candidate, a
    /// one-call decompile), set by its owner. A caller that builds a
    /// pipeline context inside that work adopts it with [`ambient`].
    static AMBIENT: std::cell::Cell<Option<CancelId>> = const { std::cell::Cell::new(None) };
}

/// Run `work` with `id` as this thread's ambient token, restoring the
/// previous one afterwards, also on unwind.
pub fn with_ambient<T>(id: Option<CancelId>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<CancelId>);
    impl Drop for Restore {
        fn drop(&mut self) {
            AMBIENT.with(|ambient| ambient.set(self.0));
        }
    }
    let _restore = Restore(AMBIENT.with(|ambient| ambient.replace(id)));
    work()
}

/// The ambient token of this thread's unit of work, if its owner set one.
pub fn ambient() -> Option<CancelId> {
    AMBIENT.with(|ambient| ambient.get())
}

/// True when this thread's unit of work was cancelled.
pub fn ambient_cancelled() -> bool {
    ambient().is_some_and(CancelId::is_cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_seen_by_its_scope_only() {
        let token = CancelToken::new();
        assert!(!scoped(Some(token.id()), requested));
        token.cancel();
        assert!(scoped(Some(token.id()), requested));
        // Outside the scope, and with no token, nothing is cancelled.
        assert!(!requested());
        assert!(!scoped(None, requested));
        // A dropped token counts as cancelled: nobody waits for the output.
        let id = token.id();
        drop(token);
        assert!(id.is_cancelled());
        // A shared flag cancels through the token built over it.
        let flag = Arc::new(AtomicBool::new(false));
        let shared = CancelToken::with_flag(Arc::clone(&flag));
        assert!(!shared.id().is_cancelled());
        flag.store(true, Ordering::SeqCst);
        assert!(shared.id().is_cancelled());
    }

    /// `xor eax, eax; ret` (31 c0 c3, Intel SDM) through the native
    /// pipeline: with a live token the output is the same as without one,
    /// and with a cancelled token the stages after SSA construction are
    /// skipped and the output says so.
    #[test]
    fn the_pipeline_stops_at_a_stage_boundary_once_cancelled() {
        use crate::decompile::{pipeline, profile};
        use crate::strings::{fixtures, import_fixture};

        let scratch = fixtures::Scratch::new("pipeline-cancel");
        let binary_id = import_fixture(&scratch.0, &fixtures::elf64_code(&[0x31, 0xc0, 0xc3]));
        let snapshot = crate::store::open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = crate::image::Image::open(&snapshot).unwrap();
        let graph = crate::analysis::analyze_function(
            &image,
            0x1000,
            crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )
        .unwrap();
        let plain = pipeline::Context::for_profile(profile::native());
        let text =
            |output: &pipeline::Output| serde_json::to_string(&output.decompilation).unwrap();
        let reference = text(&pipeline::run(&graph, &plain));

        let live = CancelToken::new();
        let context = plain.with_cancel(live.id());
        assert_eq!(text(&pipeline::run(&graph, &context)), reference);
        assert!(!context.is_cancelled());

        let stopped = CancelToken::new();
        stopped.cancel();
        let context = plain.with_cancel(stopped.id());
        let output = pipeline::run(&graph, &context);
        assert!(context.is_cancelled());
        assert!(output.emitted.is_none() && output.simplify.is_none());
        assert!(text(&output).contains("cancelled at a stage boundary"));
        assert_ne!(text(&output), reference);

        // A context without a token of its own adopts the ambient token of
        // the unit of work (a sweep candidate, a one-call request).
        let work = CancelToken::new();
        let output = with_ambient(Some(work.id()), || pipeline::run(&graph, &plain));
        assert_eq!(text(&output), reference);
        work.cancel();
        let (output, cancelled) = with_ambient(Some(work.id()), || {
            (pipeline::run(&graph, &plain), plain.is_cancelled())
        });
        assert!(cancelled && !ambient_cancelled());
        assert!(text(&output).contains("cancelled at a stage boundary"));
        // Outside the scope the same context runs to the end again.
        assert!(!plain.is_cancelled());
        assert_eq!(text(&pipeline::run(&graph, &plain)), reference);
        // The ambient token is restored when the scope unwinds.
        let outer = CancelToken::new();
        with_ambient(Some(outer.id()), || {
            let inner = std::panic::catch_unwind(|| {
                with_ambient(None, || panic!("unwinds through the scope"))
            });
            assert!(inner.is_err());
            assert_eq!(ambient(), Some(outer.id()));
        });
        assert_eq!(ambient(), None);
    }

    #[test]
    fn a_deadline_token_cancels_once_the_deadline_passes() {
        let past = Instant::now() - std::time::Duration::from_secs(1);
        let expired = CancelToken::with_deadline(past);
        assert!(expired.is_cancelled());
        assert!(expired.id().is_cancelled());
        assert!(with_ambient(Some(expired.id()), ambient_cancelled));

        let future = Instant::now() + std::time::Duration::from_secs(60);
        let live = CancelToken::with_deadline(future);
        assert!(!live.is_cancelled());
        assert!(!live.id().is_cancelled());
        assert!(!with_ambient(Some(live.id()), ambient_cancelled));
    }
}
