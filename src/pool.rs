//! # Buffer pool (a caching allocator)
//!
//! Keeps freed GPU buffers and hands them out again, instead of returning them to the driver.
//!
//! Generating text runs the same model step over and over, one token at a time, and each step needs
//! the same scratch buffers again. Asking the device for memory on every step is slow on GPUs:
//! `cudaMalloc` and `cudaFree` can synchronise the whole device. A pool makes the second and later
//! requests for a size almost free. PyTorch's CUDA caching allocator works on the same idea.
//!
//! ```text
//!   take(len) --> size class --> free list for that class? --yes--> reuse a buffer
//!                                          | no
//!                                          +--> device.allocate(class size)
//!   PooledBuffer dropped --> back on its free list (or freed if the cache is full)
//! ```
//!
//! ## Size classes
//!
//! Requests are rounded up to a *size class*, so that a request for 1000 bytes can reuse a buffer
//! freed by a request for 1020 bytes. See [`size_class`] for the rule. A pooled buffer may therefore
//! be larger than asked for. [`PooledBuffer::len`] is the length asked for, which is what callers
//! should use.
//!
//! ## Contents
//!
//! A reused buffer still holds whatever its previous user wrote. Callers that need zeros must clear
//! it themselves.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::driver::{Device, GpuBuffer};
use crate::error::Result;

/// The smallest size class, in bytes. Smaller requests use a buffer of this size.
pub const MIN_CLASS: usize = 256;

/// Rounds a request of `len` bytes up to its size class.
///
/// - Up to 4096 bytes: the next power of two, at least [`MIN_CLASS`].
/// - Above that: the next multiple of a quarter of the largest power of two at or below `len`. For
///   example, 5000 rounds up to 5120 (a multiple of 1024). This gives four classes between each
///   power of two and the next, so a request never wastes more than about 25%.
///
/// DECISION: four classes per doubling follows the reasoning of PyTorch's allocator (bounded waste,
/// few classes). We rejected plain powers of two because they waste up to 50%, which for a
/// multi-gigabyte KV cache is a lot of VRAM.
///
/// Returns `len` unchanged if rounding up would overflow.
pub fn size_class(len: usize) -> usize {
    if len <= MIN_CLASS {
        return MIN_CLASS;
    }
    if len <= 4096 {
        return len.next_power_of_two();
    }
    let floor_power = 1usize << (usize::BITS - 1 - len.leading_zeros());
    let step = floor_power / 4;
    len.checked_next_multiple_of(step).unwrap_or(len)
}

/// Counters describing how well the pool is working.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Requests served from the cache.
    pub hits: u64,
    /// Requests that had to allocate from the driver.
    pub misses: u64,
    /// Bytes currently held in the cache, waiting to be reused.
    pub cached_bytes: usize,
    /// Bytes currently handed out to callers (counted at the size-class size).
    pub in_use_bytes: usize,
}

/// A pool of reusable buffers on one GPU.
///
/// Cloning a `BufferPool` gives another handle to the same pool, so it can be shared between threads.
#[derive(Clone)]
pub struct BufferPool {
    inner: Arc<PoolInner>,
}

struct PoolInner {
    device: Device,
    /// The most bytes the cache keeps. Buffers freed beyond this go back to the device.
    max_cached_bytes: usize,
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    /// Free buffers, keyed by size class. Every buffer in a list has exactly that length.
    free: BTreeMap<usize, Vec<GpuBuffer>>,
    stats: PoolStats,
}

impl PoolInner {
    fn lock(&self) -> MutexGuard<'_, PoolState> {
        // A panic while the lock was held cannot leave the free lists inconsistent: each update is a
        // single push or pop. So a poisoned lock is safe to keep using.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl BufferPool {
    /// Creates an empty pool that allocates from `device` and keeps at most `max_cached_bytes` of
    /// freed buffers for reuse.
    pub fn new(device: Device, max_cached_bytes: usize) -> Self {
        BufferPool { inner: Arc::new(PoolInner { device, max_cached_bytes, state: Mutex::new(PoolState::default()) }) }
    }

    /// Returns a buffer of at least `len` bytes, reusing a cached one when possible.
    ///
    /// # Errors
    ///
    /// Whatever [`Device::allocate`] returns when the cache cannot serve the request.
    pub fn take(&self, len: usize) -> Result<PooledBuffer> {
        let class = size_class(len);
        let reused = {
            let mut state = self.inner.lock();
            let reused = state.free.get_mut(&class).and_then(Vec::pop);
            match reused {
                Some(_) => {
                    state.stats.hits += 1;
                    state.stats.cached_bytes -= class;
                }
                None => state.stats.misses += 1,
            }
            state.stats.in_use_bytes += class;
            reused
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            // Allocate outside the lock: a GPU allocation can be slow, and other threads should be
            // able to use the cache meanwhile.
            None => self.inner.device.allocate(class).inspect_err(|_| {
                self.inner.lock().stats.in_use_bytes -= class;
            })?,
        };
        Ok(PooledBuffer { buffer: Some(buffer), len, pool: Arc::clone(&self.inner) })
    }

    /// Frees every cached buffer back to the driver. Buffers in use are not affected.
    pub fn trim(&self) {
        let freed = {
            let mut state = self.inner.lock();
            state.stats.cached_bytes = 0;
            std::mem::take(&mut state.free)
        };
        // Drop the buffers after releasing the lock, for the same reason `take` allocates outside it.
        drop(freed);
    }

    /// Current counters.
    pub fn stats(&self) -> PoolStats {
        self.inner.lock().stats
    }
}

impl fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferPool")
            .field("ordinal", &self.inner.device.ordinal())
            .field("max_cached_bytes", &self.inner.max_cached_bytes)
            .field("stats", &self.stats())
            .finish()
    }
}

/// A buffer borrowed from a [`BufferPool`]. It goes back to the pool when dropped.
pub struct PooledBuffer {
    /// Always `Some` until `drop` takes it.
    buffer: Option<GpuBuffer>,
    /// The length the caller asked for. The buffer itself may be longer (its size class).
    len: usize,
    pool: Arc<PoolInner>,
}

impl PooledBuffer {
    /// The length asked for, in bytes. Use this rather than `buffer().len()`.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if the length asked for was 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The underlying buffer, which may be longer than [`len`](PooledBuffer::len).
    ///
    /// # Panics
    ///
    /// Never in practice: the buffer is only taken out in `drop`, after which this cannot be called.
    pub fn buffer(&self) -> &GpuBuffer {
        self.buffer.as_ref().expect("buffer is present until drop")
    }

    /// The underlying buffer, mutably.
    ///
    /// # Panics
    ///
    /// Never in practice: the buffer is only taken out in `drop`, after which this cannot be called.
    pub fn buffer_mut(&mut self) -> &mut GpuBuffer {
        self.buffer.as_mut().expect("buffer is present until drop")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let class = buffer.len();
        let mut state = self.pool.lock();
        state.stats.in_use_bytes -= class;
        if class > self.pool.max_cached_bytes {
            // Larger than the whole cache: release the lock first, then let `buffer` drop, freeing the memory.
            drop(state);
            drop(buffer);
            return;
        }
        // The cache full: the largest cached buffers go back to the device to make room, and this one is kept. A
        // buffer just used is the likeliest to be asked for again; dropping it instead made a phase that misses (the
        // buffers of one generated token, after a long prompt had filled the cache with its own sizes) allocate and
        // free on every step, and each free waits for the GPU (Spark-X2.5-4B after 8,000 tokens: about
        // 14 frees a token, a GPU idle 1.2 ms of each 9.5).
        let mut evicted = Vec::new();
        while state.stats.cached_bytes + class > self.pool.max_cached_bytes {
            let Some((&largest, list)) = state.free.iter_mut().next_back() else { break };
            let Some(old) = list.pop() else { break };
            if list.is_empty() {
                state.free.remove(&largest);
            }
            state.stats.cached_bytes -= largest;
            evicted.push(old);
        }
        state.stats.cached_bytes += class;
        state.free.entry(class).or_default().push(buffer);
        // Release the lock first, then free the evicted buffers.
        drop(state);
        drop(evicted);
    }
}

impl fmt::Debug for PooledBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledBuffer").field("len", &self.len).field("buffer", &self.buffer).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(0), 256);
        assert_eq!(size_class(257), 512);
        assert_eq!(size_class(4096), 4096);
        assert_eq!(size_class(4097), 5120);
        assert_eq!(size_class(5000), 5120);
        assert_eq!(size_class(1 << 30), 1 << 30);
        assert_eq!(size_class((1 << 30) + 1), (1 << 30) + (1 << 28));
        for len in [1usize, 300, 5000, 123_456, 9_999_999] {
            let class = size_class(len);
            assert!(class >= len);
            assert!(class <= (len * 2).max(MIN_CLASS), "waste bounded for {len}");
        }
    }

    /// The first GPU, or `None` (with a note) on a machine without one.
    fn gpu() -> Option<Device> {
        Device::open(0).inspect_err(|error| eprintln!("skipped, no GPU: {error}")).ok()
    }

    #[test]
    fn freed_buffers_are_reused() {
        let Some(gpu) = gpu() else { return };
        let pool = BufferPool::new(gpu, 1 << 20);
        let first = pool.take(1000).unwrap();
        assert_eq!(first.len(), 1000);
        assert_eq!(first.buffer().len(), 1024);
        drop(first);
        let second = pool.take(1020).unwrap();
        let stats = pool.stats();
        assert_eq!((stats.hits, stats.misses), (1, 1));
        assert_eq!(stats.in_use_bytes, 1024);
        assert_eq!(stats.cached_bytes, 0);
        drop(second);
        assert_eq!(pool.stats().cached_bytes, 1024);
        pool.trim();
        assert_eq!(pool.stats().cached_bytes, 0);
    }

    /// A full cache makes room for the buffer just returned by giving back its largest buffers: after a phase that
    /// filled it with large buffers, the small ones of the next phase are still kept and reused.
    #[test]
    fn a_full_cache_gives_back_its_largest_buffers() {
        let Some(gpu) = gpu() else { return };
        let pool = BufferPool::new(gpu, 8192);
        let big = pool.take(8192).unwrap();
        drop(big);
        assert_eq!(pool.stats().cached_bytes, 8192);
        let small = pool.take(1000).unwrap();
        drop(small);
        assert_eq!(pool.stats().cached_bytes, 1024, "the large buffer went back, the small one stayed");
        let again = pool.take(1000).unwrap();
        assert_eq!((pool.stats().hits, pool.stats().misses), (1, 2));
        drop(again);
        // A buffer larger than the whole cache is not kept.
        drop(pool.take(16384).unwrap());
        assert_eq!(pool.stats().cached_bytes, 1024);
    }

    #[test]
    fn cache_limit_is_respected() {
        let Some(gpu) = gpu() else { return };
        let pool = BufferPool::new(gpu, 512);
        let a = pool.take(512).unwrap();
        let b = pool.take(512).unwrap();
        drop(a);
        drop(b);
        assert_eq!(pool.stats().cached_bytes, 512);
        assert_eq!(pool.stats().in_use_bytes, 0);
    }
}
