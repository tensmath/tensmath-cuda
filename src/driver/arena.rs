//! Many buffers packed into one range of GPU addresses ([`Arena`]), for memory that is kept for a long time:
//! a model's weights.
//!
//! `cuMemAlloc` gives each allocation over 1 MiB whole pages of 2 MiB (measured on an RTX 5060 Ti: 1 MiB and one
//! byte takes 2 MiB, 5 MiB and 1 KiB takes 6 MiB), so a model's few hundred matrices, each its own allocation,
//! lose about 1 MiB apiece: 200 to 470 MiB for a language model's weights, memory that holds no weights and that
//! a budget counting bytes does not see. An arena reserves a range of addresses as large as the GPU's memory
//! and maps physical memory into it, page by page, as buffers are taken from its top; the buffers lie one after
//! another, [`ALIGN`] bytes apart at most, and only the last page is partly empty.
//!
//! A buffer given back is reused when it is at the top (the buffers above it given back too); otherwise its
//! bytes wait until those above it are given back. So every byte returns once all the buffers taken after it
//! have, in whatever order: the arena suits memory given back all together, not memory freed and taken
//! again one buffer at a time (use the device's `allocate` or a pool for that).
//!
//! Built on the driver's virtual memory functions (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`,
//! `cuMemSetAccess`), which GPUs report through `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`;
//! [`Device::new_arena`] returns `None` where they are missing.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{CUDA_ERROR_OUT_OF_MEMORY, CuDevicePtr, Device, GpuBuffer, Shared};
use crate::error::{Error, Result};

/// Where each buffer of an arena starts, in bytes from the one before: what `cuMemAlloc` gives (and more than
/// any kernel's widest read, 16 bytes, needs).
pub const ALIGN: usize = 256;

/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
const ATTRIBUTE_VIRTUAL_MEMORY: c_int = 102;
/// `CU_MEM_ALLOCATION_TYPE_PINNED`: memory of the device, which stays where it is.
const ALLOCATION_PINNED: c_int = 1;
/// `CU_MEM_LOCATION_TYPE_DEVICE`.
const LOCATION_DEVICE: c_int = 1;
/// `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`.
const ACCESS_READ_WRITE: c_int = 3;
/// `CU_MEM_ALLOC_GRANULARITY_MINIMUM`.
const GRANULARITY_MINIMUM: u32 = 0;

/// `CUmemLocation`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    kind: c_int,
    id: c_int,
}

/// `CUmemAllocationProp`: the type, the handle types to export (none), where, a Windows-only pointer, and
/// the allocation flags (none).
#[repr(C)]
struct AllocationProp {
    kind: c_int,
    handle_types: c_int,
    location: Location,
    win32: *mut c_void,
    flags: [u8; 8],
}

/// `CUmemAccessDesc`.
#[repr(C)]
struct AccessDesc {
    location: Location,
    flags: c_int,
}

/// Buffers packed into one range of GPU addresses (the module header). Buffers taken from it are ordinary
/// buffers of the device; the arena's memory lasts as long as the arena or any of them.
#[derive(Debug)]
pub struct Arena {
    inner: Arc<ArenaInner>,
}

/// What an arena and its buffers share.
#[derive(Debug)]
pub(super) struct ArenaInner {
    shared: Arc<Shared>,
    /// The start of the reserved addresses.
    base: CuDevicePtr,
    /// How many bytes of addresses are reserved.
    capacity: usize,
    /// The size of a page of physical memory: what is mapped at a time.
    granularity: usize,
    state: Mutex<ArenaState>,
}

#[derive(Debug, Default)]
struct ArenaState {
    /// The end of the buffers in use, in bytes from `base`: the next buffer starts here. A multiple of [`ALIGN`].
    top: usize,
    /// The physical memory mapped from `base`, in order: offset, size and the driver's handle.
    pages: Vec<(usize, usize, u64)>,
    /// Buffers given back below `top`: start and end, in bytes from `base`.
    freed: BTreeMap<usize, usize>,
}

impl Device {
    /// A new, empty [`Arena`] whose buffers may together take up to all of this GPU's memory. `None` where the
    /// GPU or its driver has no virtual memory functions (then take buffers with `allocate`).
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses to reserve the addresses.
    pub fn new_arena(&self) -> Result<Option<Arena>> {
        let shared = &self.shared;
        shared.current()?;
        let mut supported: c_int = 0;
        // SAFETY: cuDeviceGetAttribute writes one int; `handle` is this backend's device.
        let code = unsafe { (shared.driver.device_attribute)(&mut supported, ATTRIBUTE_VIRTUAL_MEMORY, shared.handle) };
        if code != 0 || supported == 0 {
            return Ok(None);
        }
        let prop = self.allocation_prop();
        let mut granularity = 0usize;
        // SAFETY: `prop` is a valid CUmemAllocationProp that lives across the call, which writes one size.
        let code = unsafe {
            (shared.driver.mem_granularity)(&mut granularity, std::ptr::from_ref(&prop).cast(), GRANULARITY_MINIMUM)
        };
        shared.check("asking the GPU's page size", code)?;
        let granularity = granularity.max(ALIGN);
        let mut total = 0usize;
        // SAFETY: cuDeviceTotalMem_v2 writes one size.
        let code = unsafe { (shared.driver.device_total_mem)(&mut total, shared.handle) };
        shared.check("reading the GPU's memory size", code)?;
        let capacity = total.div_ceil(granularity) * granularity;
        let mut base: CuDevicePtr = 0;
        // SAFETY: cuMemAddressReserve writes one address; the size is a multiple of the page size.
        let code = unsafe { (shared.driver.mem_address_reserve)(&mut base, capacity, granularity, 0, 0) };
        shared.check("reserving GPU addresses", code)?;
        let inner = ArenaInner {
            shared: Arc::clone(shared),
            base,
            capacity,
            granularity,
            state: Mutex::new(ArenaState::default()),
        };
        Ok(Some(Arena { inner: Arc::new(inner) }))
    }

    /// Memory of this device, unshared.
    fn allocation_prop(&self) -> AllocationProp {
        AllocationProp {
            kind: ALLOCATION_PINNED,
            handle_types: 0,
            location: Location { kind: LOCATION_DEVICE, id: self.shared.handle },
            win32: std::ptr::null_mut(),
            flags: [0; 8],
        }
    }
}

impl Arena {
    /// A buffer of `len` bytes at the top of the arena, mapping the pages it needs.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU has no memory for the pages; [`Error::Driver`] if the driver
    /// fails otherwise.
    pub fn allocate(&self, len: usize) -> Result<GpuBuffer> {
        let inner = &self.inner;
        let shared = &inner.shared;
        if len == 0 {
            return Ok(GpuBuffer::empty(Arc::clone(shared)));
        }
        let out_of_memory = Error::OutOfMemory { ordinal: shared.ordinal, requested: len };
        shared.current()?;
        let mut state = inner.lock();
        let start = state.top;
        let end =
            start.checked_add(len.div_ceil(ALIGN) * ALIGN).filter(|&e| e <= inner.capacity).ok_or(out_of_memory)?;
        let mapped = state.pages.last().map_or(0, |&(at, size, _)| at + size);
        if end > mapped {
            let size = (end - mapped).div_ceil(inner.granularity) * inner.granularity;
            let handle = inner.map(mapped, size, len)?;
            state.pages.push((mapped, size, handle));
        }
        state.top = end;
        Ok(GpuBuffer {
            shared: Arc::clone(shared),
            address: inner.base + start as u64,
            len,
            arena: Some(Arc::clone(inner)),
        })
    }

    /// The physical memory the arena holds now, in bytes: whole pages.
    pub fn mapped_bytes(&self) -> usize {
        self.inner.lock().pages.iter().map(|&(_, size, _)| size).sum()
    }

    /// The bytes from the arena's start to the end of its buffers in use, gaps included.
    pub fn used_bytes(&self) -> usize {
        self.inner.lock().top
    }
}

impl ArenaInner {
    fn lock(&self) -> MutexGuard<'_, ArenaState> {
        // Each update leaves the state whole before the next driver call, so a poisoned lock is safe to use.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Maps `size` bytes of new physical memory at `at`, readable and writable by this device; `requested` is
    /// the buffer's length, for the error.
    fn map(&self, at: usize, size: usize, requested: usize) -> Result<u64> {
        let shared = &self.shared;
        let prop = Device { shared: Arc::clone(shared) }.allocation_prop();
        let mut handle = 0u64;
        // SAFETY: `prop` lives across the call, which writes one handle; `size` is a multiple of the page size.
        let code = unsafe { (shared.driver.mem_create)(&mut handle, size, std::ptr::from_ref(&prop).cast(), 0) };
        if code == CUDA_ERROR_OUT_OF_MEMORY {
            return Err(Error::OutOfMemory { ordinal: shared.ordinal, requested });
        }
        shared.check("taking GPU memory for an arena", code)?;
        let address = self.base + at as u64;
        // SAFETY: `address .. address + size` lies in the reserved range, page-aligned, and nothing is mapped
        // there (the pages are mapped in order from `base`); `handle` holds `size` bytes.
        let code = unsafe { (shared.driver.mem_map)(address, size, 0, handle, 0) };
        let access = AccessDesc { location: prop.location, flags: ACCESS_READ_WRITE };
        let code = if code == 0 {
            // SAFETY: the range was mapped just now; `access` lives across the call.
            unsafe { (shared.driver.mem_set_access)(address, size, std::ptr::from_ref(&access).cast(), 1) }
        } else {
            code
        };
        if code != 0 {
            // SAFETY: unmapping what may have been mapped above, then releasing the handle made above; failures
            // leave nothing more to undo.
            unsafe {
                let _ = (shared.driver.mem_unmap)(address, size);
                let _ = (shared.driver.mem_release)(handle);
            }
            return Err(if code == CUDA_ERROR_OUT_OF_MEMORY {
                Error::OutOfMemory { ordinal: shared.ordinal, requested }
            } else {
                shared
                    .check("mapping GPU memory for an arena", code)
                    .err()
                    .unwrap_or(Error::OutOfMemory { ordinal: shared.ordinal, requested })
            });
        }
        Ok(handle)
    }

    /// Takes back the buffer at `address` of `len` bytes (`GpuBuffer`'s drop): lowers the top past it and
    /// the buffers given back below it, and unmaps the pages wholly above the new top.
    pub(super) fn give_back(&self, address: CuDevicePtr, len: usize) {
        let start = (address - self.base) as usize;
        let end = start + len.div_ceil(ALIGN) * ALIGN;
        let mut state = self.lock();
        if end != state.top {
            state.freed.insert(start, end);
            return;
        }
        state.top = start;
        while let Some((&from, &to)) = state.freed.last_key_value() {
            if to != state.top {
                break;
            }
            state.freed.remove(&from);
            state.top = from;
        }
        if state.pages.last().is_none_or(|&(at, _, _)| at < state.top) || self.shared.current().is_err() {
            return;
        }
        // The pages' last readers may still be queued: wait for them, as cuMemFree does. A failure leaves the
        // pages mapped, to be unmapped with the arena.
        // SAFETY: the context is current.
        if unsafe { (self.shared.driver.ctx_synchronize)() } != 0 {
            return;
        }
        while let Some(&(at, size, handle)) = state.pages.last() {
            if at < state.top {
                break;
            }
            // SAFETY: `at .. at + size` was mapped to `handle` by `map`, and no buffer in use lies there.
            unsafe {
                let _ = (self.shared.driver.mem_unmap)(self.base + at as u64, size);
                let _ = (self.shared.driver.mem_release)(handle);
            }
            state.pages.pop();
        }
    }
}

impl Drop for ArenaInner {
    fn drop(&mut self) {
        // Every buffer is gone (each holds the arena): unmap what is left and give the addresses back.
        if self.shared.current().is_err() {
            return;
        }
        let state = self.state.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: as in `give_back`: each page was mapped by `map` and no buffer uses it; the addresses were
        // reserved by `new_arena` with this capacity. Failures leave nothing more to do.
        unsafe {
            let _ = (self.shared.driver.ctx_synchronize)();
            for &(at, size, handle) in state.pages.iter().rev() {
                let _ = (self.shared.driver.mem_unmap)(self.base + at as u64, size);
                let _ = (self.shared.driver.mem_release)(handle);
            }
            let _ = (self.shared.driver.mem_address_free)(self.base, self.capacity);
        }
    }
}
