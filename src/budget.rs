//! # Memory budgets
//!
//! A [`Budget`] is a limit on how much of a GPU's memory may be used. It is enforced by taking a
//! [`Reservation`] before allocating.
//!
//! The device's own "free memory" figure is not enough to plan with. Another program can take memory
//! at any moment. Some memory must stay free for the driver and for scratch space. And when planning
//! where a model's layers go, we want to know whether everything will fit *before* allocating any of
//! it. A budget answers "can I still have N bytes?" from our own bookkeeping, which is exact and
//! instant.
//!
//! [`crate::Gpu`] makes one from the GPU's free memory less what it keeps for working memory, and reserves
//! what each weight matrix takes ([`crate::GpuWeights::upload`]). A caller placing a model's layers can then
//! reserve each layer's weights in turn until the budget is used up, and put the remaining layers on the CPU
//! (llama.cpp's `--n-gpu-layers` does the same thing by hand).
//!
//! A budget does not allocate or free anything itself. It only counts.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};

/// A limit on bytes in use on one GPU, shared between everything that allocates there.
#[derive(Debug)]
pub struct Budget {
    ordinal: u32,
    limit: u64,
    reserved: AtomicU64,
}

impl Budget {
    /// Creates a budget of `limit` bytes for GPU `ordinal`, with nothing reserved yet.
    ///
    /// Returned in an `Arc` because every [`Reservation`] keeps a handle to its budget.
    pub fn new(ordinal: u32, limit: u64) -> Arc<Self> {
        Arc::new(Budget { ordinal, limit, reserved: AtomicU64::new(0) })
    }

    /// The GPU this budget is for: `cuda:<ordinal>`.
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// The limit, in bytes.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Bytes reserved now.
    pub fn reserved(&self) -> u64 {
        self.reserved.load(Ordering::Acquire)
    }

    /// Bytes that can still be reserved.
    pub fn available(&self) -> u64 {
        self.limit.saturating_sub(self.reserved())
    }

    /// Reserves `bytes`, or fails without reserving anything.
    ///
    /// The reservation lasts until the returned [`Reservation`] is dropped.
    ///
    /// # Errors
    ///
    /// [`Error::BudgetExceeded`] if fewer than `bytes` are available.
    pub fn try_reserve(self: &Arc<Self>, bytes: u64) -> Result<Reservation> {
        // Several threads may reserve at once, so the check and the update must be one atomic step:
        // a compare-and-swap loop that retries if another thread changed the count in between.
        let mut current = self.reserved.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes).filter(|&next| next <= self.limit).ok_or(Error::BudgetExceeded {
                ordinal: self.ordinal,
                requested: bytes,
                available: self.limit.saturating_sub(current),
            })?;
            match self.reserved.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Reservation { budget: Arc::clone(self), bytes }),
                Err(actual) => current = actual,
            }
        }
    }
}

/// Bytes held against a [`Budget`]. Dropping it gives them back.
#[derive(Debug)]
pub struct Reservation {
    budget: Arc<Budget>,
    bytes: u64,
}

impl Reservation {
    /// How many bytes this reservation holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_count_and_release() {
        let budget = Budget::new(0, 100);
        let a = budget.try_reserve(60).unwrap();
        assert_eq!(budget.available(), 40);
        let err = budget.try_reserve(41).unwrap_err();
        assert!(matches!(err, Error::BudgetExceeded { requested: 41, available: 40, .. }));
        let b = budget.try_reserve(40).unwrap();
        assert_eq!(budget.available(), 0);
        drop(a);
        drop(b);
        assert_eq!(budget.reserved(), 0);
        assert!(budget.try_reserve(u64::MAX).is_err());
    }
}
