//! Running one piece of work per picture on a few threads.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A panic met in one piece of work, with its message.
pub(crate) struct Panicked(pub(crate) String);

/// Run `work`, turning a panic into an `E` made from [`Panicked`], so a bug
/// met on one picture fails that picture, or that call, and not the whole
/// batch or process.
///
/// Rust's panic hook still prints the panic to stderr. Nothing the closure
/// holds outlives it except a model's session, whose lock recovers from
/// poisoning: ONNX Runtime does not run Rust code, so a panic cannot leave it
/// half way through a call.
pub(crate) fn guarded<T, E: From<Panicked>>(work: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic with no message".to_string());
        Err(Panicked(message).into())
    })
}

/// `work(i)` for every `i` below `n`, on `workers` threads (at least one, at
/// most `n`), in order of `i`.
pub(crate) fn parallel_map<T, F>(n: usize, workers: usize, work: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    parallel_map_with(n, workers, |_: &mut (), i| work(i))
}

/// [`parallel_map`], with a `state` each thread keeps from one piece of work
/// to the next, such as a buffer to reuse.
pub(crate) fn parallel_map_with<S, T, F>(n: usize, workers: usize, work: F) -> Vec<T>
where
    S: Default,
    T: Send,
    F: Fn(&mut S, usize) -> T + Sync,
{
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.clamp(1, n.max(1)) {
            scope.spawn(|| {
                let mut state = S::default();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let result = work(&mut state, i);
                    *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .expect("every index below n is taken by one worker")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_map_keeps_the_order_for_any_number_of_workers() {
        for workers in [0, 1, 3, 64] {
            let squares = parallel_map(10, workers, |i| i * i);
            assert_eq!(squares, (0..10).map(|i| i * i).collect::<Vec<_>>());
        }
        assert!(parallel_map(0, 4, |i| i).is_empty());
    }
}
