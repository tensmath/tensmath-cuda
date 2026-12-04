//! # Errors
//!
//! Everything a GPU operation of this library can fail with: the driver (no such GPU, out of memory, a kernel it
//! refused), a range or buffer that does not fit the call, or a call the kernels do not take.

/// What an operation on the GPU failed with. Each variant names the GPU where that helps (`cuda:<ordinal>`), so
/// that "out of memory" says which memory ran out.
///
/// The enum is `#[non_exhaustive]`: match the variants you handle and keep a `_` arm.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The GPU cannot be used: the driver's library is missing or did not start, or it has no such GPU.
    #[error("cuda:{ordinal} is not available: {reason}")]
    Unavailable {
        /// The GPU asked for.
        ordinal: u32,
        /// Why it cannot be used, in words a user can act on.
        reason: String,
    },

    /// The GPU could not provide `requested` bytes.
    #[error("out of memory on cuda:{ordinal}: could not allocate {requested} bytes")]
    OutOfMemory {
        /// The GPU the allocation was made on.
        ordinal: u32,
        /// The size asked for, in bytes.
        requested: usize,
    },

    /// A [`Budget`](crate::budget::Budget) would be exceeded.
    #[error("memory budget on cuda:{ordinal} exceeded: {requested} bytes requested, {available} available")]
    BudgetExceeded {
        /// The GPU the budget belongs to.
        ordinal: u32,
        /// The size of the reservation asked for, in bytes.
        requested: u64,
        /// What was still unreserved, in bytes.
        available: u64,
    },

    /// A byte range lies outside the buffer it was asked of.
    #[error("range {offset}..{offset}+{len} is outside a buffer of {size} bytes")]
    OutOfBounds {
        /// Start of the requested range, in bytes from the start of the buffer.
        offset: usize,
        /// Length of the requested range, in bytes.
        len: usize,
        /// Size of the buffer, in bytes.
        size: usize,
    },

    /// A buffer of one GPU was given to another.
    #[error("a buffer of cuda:{found} was given to cuda:{expected}")]
    WrongDevice {
        /// The GPU the operation runs on.
        expected: u32,
        /// The GPU the buffer is on.
        found: u32,
    },

    /// The driver reported a failure that is none of the above.
    #[error("cuda:{ordinal}: {call} failed: {message}")]
    Driver {
        /// The GPU the driver was working on.
        ordinal: u32,
        /// What was being done, in words: "copying to the GPU".
        call: &'static str,
        /// The driver's own description of the error, with its code.
        message: String,
    },

    /// A call the kernels do not take: a format without a kernel, shapes that do not fit, more values than a launch
    /// counts.
    #[error("{detail}")]
    Unsupported {
        /// What was asked for and why it is not done.
        detail: String,
    },
}

/// tensmath's one error, for arithmetic it does not have, is [`Error::Unsupported`] here: the same message.
impl From<tensmath::Error> for Error {
    fn from(error: tensmath::Error) -> Self {
        Error::Unsupported { detail: error.to_string() }
    }
}

/// The result of an operation on the GPU.
pub type Result<T> = std::result::Result<T, Error>;
