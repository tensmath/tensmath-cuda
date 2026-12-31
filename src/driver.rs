//! # The driver: GPU memory, copies, queues and kernel launches
//!
//! The NVIDIA GPUs, through the CUDA *driver API*: the C interface of `libcuda`, the library that every NVIDIA
//! driver installation brings. Everything else in this library runs on what this module gives: memory on a GPU,
//! copies to and from it, and kernels launched on that memory.
//!
//! ```text
//!   Device::open(0)  --> libcuda loaded at run time --> cuInit --> the device's primary context
//!        |
//!        +- allocate / upload / download / copy / fill_zero        (GPU memory as GpuBuffers)
//!        +- new_arena --> Arena::allocate                          (many buffers packed together)
//!        +- load_module(PTX text) --> Module --> Function --> launch(grid, block, arguments)
//! ```
//!
//! ## No CUDA toolkit, and no GPU, is needed to build
//!
//! DECISION: `libcuda` is opened at run time (`dlopen`), not linked at build time.
//!
//! - A program built with this library starts and runs on a machine without an NVIDIA driver.
//!   [`Device::open`] then returns [`Error::Unavailable`] with the reason, and [`list`] returns no devices.
//! - Building needs no CUDA toolkit, headers or `nvcc`: the few driver functions used are declared
//!   in this file.
//! - The alternative, linking `libcuda` or the toolkit's runtime at build time, was rejected: the
//!   program would not start where the library is missing, and every build machine would need the
//!   toolkit.
//!
//! ## Kernels
//!
//! A kernel can only run in the driver context that owns the memory it works on, and that context is here. So
//! [`Device::load_module`] takes compiled kernel code as PTX text (the portable assembly the driver compiles for
//! whichever GPU it finds), and [`Function::launch`] runs one function of it on buffers of this device. This
//! library's own kernels are loaded that way ([`crate::Gpu`]), and so are those of a library built on it.
//!
//! ## One context per GPU, for the life of the process
//!
//! Each GPU has one *primary context* in the driver, shared by everything in the process that uses
//! the primary context. The first [`Device::open`] of a GPU retains it, and it is kept until
//! the process ends: a device that some `Arc` still points at must never find its context gone.
//!
//! A context has to be *current* on the calling thread before the driver will act on it. Every
//! method here makes it current first, so a device may be used from any thread.
//!
//! ## Copies that overlap with kernels
//!
//! [`Device::upload`] and the other copies have finished when they return, and kernels run on the *default
//! stream*, in the order they were queued. For copying while kernels run (streaming weights that do not fit),
//! the device also offers:
//!
//! ```text
//!   register_host(host bytes)      page-locks memory that exists already (a mapped file too), so that
//!                                  the GPU can copy from it on its own
//!   new_stream()                   a second queue, which does not wait for the default one
//!   upload_async(.., &stream)      a copy queued there; returns at once
//!   new_event(), stream.record(e)  a mark in a queue, and stream.wait(e): later work waits for it
//! ```
//!
//! The default stream is [`Device::default_stream`]. Ordering between the two queues is the caller's,
//! through events: a kernel that reads copied bytes waits for the copy's event, and a copy that overwrites
//! bytes a kernel reads waits for the kernel's.
//!
//! ## Not covered
//!
//! - Allocating page-locked host memory (`cuMemHostAlloc`); only registering memory that exists.
//! - Unified memory, and sharing a buffer between GPUs.
//! - Windows is expected to work (`nvcuda.dll`) and has not been run.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock};

mod arena;

pub use arena::{ALIGN as ARENA_ALIGN, Arena};

use crate::error::{Error, Result};

/// `CUresult`: 0 is success.
type CuResult = c_int;
/// `CUdevice`: a device ordinal handle.
type CuDevice = c_int;
/// `CUcontext`, `CUmodule`, `CUfunction`: opaque pointers owned by the driver.
type CuHandle = *mut c_void;
/// `CUdeviceptr`: an address in GPU memory.
type CuDevicePtr = u64;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` and `_MINOR`.
const ATTRIBUTE_COMPUTE_MAJOR: c_int = 75;
const ATTRIBUTE_COMPUTE_MINOR: c_int = 76;
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
const ATTRIBUTE_MULTIPROCESSORS: c_int = 16;
/// `CU_DEVICE_ATTRIBUTE_CLOCK_RATE` (kHz), `_MEMORY_CLOCK_RATE` (kHz) and `_GLOBAL_MEMORY_BUS_WIDTH` (bits).
const ATTRIBUTE_CLOCK: c_int = 13;
const ATTRIBUTE_MEMORY_CLOCK: c_int = 36;
const ATTRIBUTE_MEMORY_BUS_WIDTH: c_int = 37;
/// `CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED`.
const ATTRIBUTE_READ_ONLY_HOST_REGISTER: c_int = 113;
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
const FUNCTION_MAX_DYNAMIC_SHARED: c_int = 8;

/// cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void** kernelParams, void** extra).
type LaunchKernelEx =
    unsafe extern "C" fn(*const LaunchConfig, CuHandle, *mut *mut c_void, *mut *mut c_void) -> CuResult;

/// CUlaunchAttribute (cuda.h): an attribute's id, padding to 8 bytes, and its value, a union of 64 bytes.
#[repr(C)]
struct LaunchAttribute {
    id: c_uint,
    pad: [u8; 4],
    value: [u64; 8],
}

/// CUlaunchConfig (cuda.h).
#[repr(C)]
struct LaunchConfig {
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_bytes: c_uint,
    stream: CuHandle,
    attributes: *mut LaunchAttribute,
    attribute_count: c_uint,
}

/// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: the launch may start before the kernel queued before
/// it ends; it waits for that kernel where it says so (griddepcontrol.wait).
const LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;

/// The markers a kernel source writes (tensmath-cuda's kernels/griddep.cuh) and what they become on a GPU that
/// takes dependent launches: PTX comments elsewhere.
const MARK_WAIT: &str = "// tens:griddepcontrol.wait";
const MARK_LAUNCH: &str = "// tens:griddepcontrol.launch_dependents";

/// The names `libcuda` goes by, tried in order.
#[cfg(not(windows))]
const LIBRARY_NAMES: [&str; 2] = ["libcuda.so.1", "libcuda.so"];
#[cfg(windows)]
const LIBRARY_NAMES: [&str; 1] = ["nvcuda.dll"];

/// Declares the [`Driver`] struct: one field per driver function, and a `load` that looks each one
/// up by its C name.
macro_rules! driver_functions {
    ($( $field:ident = $symbol:literal : fn($($arg:ty),*) ; )*) => {
        /// The driver functions this backend calls, looked up once in the loaded library.
        struct Driver {
            $( $field: unsafe extern "C" fn($($arg),*) -> CuResult, )*
            /// cuLaunchKernelEx (drivers of CUDA 11.8 on), for launches with attributes; None if the driver
            /// lacks it (`dependent launches` in the module header).
            launch_kernel_ex: Option<LaunchKernelEx>,
            /// Keeps the library loaded for as long as the function pointers above are used.
            _library: libloading::Library,
        }

        impl Driver {
            /// Looks up every function in `library`.
            fn load(library: libloading::Library) -> std::result::Result<Self, String> {
                $(
                    // SAFETY: the symbol is a function of the CUDA driver API whose C signature is
                    // the one written in `driver_functions!` below (cuda.h); the pointer is copied
                    // out and stays valid because `_library` keeps the library loaded.
                    let $field = unsafe {
                        *library
                            .get::<unsafe extern "C" fn($($arg),*) -> CuResult>($symbol.as_bytes())
                            .map_err(|error| format!("the driver library lacks {}: {error}", $symbol))?
                    };
                )*
                // Its absence is not an error: launches then go without attributes.
                let launch_kernel_ex: Option<LaunchKernelEx> =
                    // SAFETY: as above; cuLaunchKernelEx's C signature is `LaunchKernelEx`'s (cuda.h).
                    unsafe { library.get::<LaunchKernelEx>(b"cuLaunchKernelEx").ok().map(|f| *f) };
                Ok(Driver { $( $field, )* launch_kernel_ex, _library: library })
            }
        }
    };
}

// The signatures are those of cuda.h. The `_v2` names are the 64-bit forms every current driver
// exports; the unsuffixed memory functions are 32-bit leftovers and must not be used.
driver_functions! {
    init = "cuInit": fn(c_uint);
    device_count = "cuDeviceGetCount": fn(*mut c_int);
    device_get = "cuDeviceGet": fn(*mut CuDevice, c_int);
    device_name = "cuDeviceGetName": fn(*mut c_char, c_int, CuDevice);
    device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, CuDevice);
    device_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CuDevice);
    primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut CuHandle, CuDevice);
    ctx_set_current = "cuCtxSetCurrent": fn(CuHandle);
    ctx_synchronize = "cuCtxSynchronize": fn();
    mem_info = "cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    mem_alloc = "cuMemAlloc_v2": fn(*mut CuDevicePtr, usize);
    mem_free = "cuMemFree_v2": fn(CuDevicePtr);
    memcpy_host_to_device = "cuMemcpyHtoD_v2": fn(CuDevicePtr, *const c_void, usize);
    memcpy_device_to_host = "cuMemcpyDtoH_v2": fn(*mut c_void, CuDevicePtr, usize);
    memcpy_device_to_device = "cuMemcpyDtoD_v2": fn(CuDevicePtr, CuDevicePtr, usize);
    memset_bytes = "cuMemsetD8_v2": fn(CuDevicePtr, u8, usize);
    module_load_data = "cuModuleLoadData": fn(*mut CuHandle, *const c_void);
    module_get_function = "cuModuleGetFunction": fn(*mut CuHandle, CuHandle, *const c_char);
    module_unload = "cuModuleUnload": fn(CuHandle);
    launch_kernel = "cuLaunchKernel": fn(CuHandle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuHandle, *mut *mut c_void, *mut *mut c_void);
    func_set_attribute = "cuFuncSetAttribute": fn(CuHandle, c_int, c_int);
    stream_create = "cuStreamCreate": fn(*mut CuHandle, c_uint);
    stream_destroy = "cuStreamDestroy_v2": fn(CuHandle);
    stream_wait_event = "cuStreamWaitEvent": fn(CuHandle, CuHandle, c_uint);
    stream_synchronize = "cuStreamSynchronize": fn(CuHandle);
    event_create = "cuEventCreate": fn(*mut CuHandle, c_uint);
    event_record = "cuEventRecord": fn(CuHandle, CuHandle);
    event_destroy = "cuEventDestroy_v2": fn(CuHandle);
    memcpy_host_to_device_async = "cuMemcpyHtoDAsync_v2": fn(CuDevicePtr, *const c_void, usize, CuHandle);
    host_register = "cuMemHostRegister_v2": fn(*mut c_void, usize, c_uint);
    host_unregister = "cuMemHostUnregister": fn(*mut c_void);
    error_string = "cuGetErrorString": fn(CuResult, *mut *const c_char);
    // The virtual memory functions, for `arena`.
    mem_granularity = "cuMemGetAllocationGranularity": fn(*mut usize, *const c_void, c_uint);
    mem_address_reserve = "cuMemAddressReserve": fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64);
    mem_address_free = "cuMemAddressFree": fn(CuDevicePtr, usize);
    mem_create = "cuMemCreate": fn(*mut u64, usize, *const c_void, u64);
    mem_release = "cuMemRelease": fn(u64);
    mem_map = "cuMemMap": fn(CuDevicePtr, usize, usize, u64, u64);
    mem_unmap = "cuMemUnmap": fn(CuDevicePtr, usize);
    mem_set_access = "cuMemSetAccess": fn(CuDevicePtr, usize, *const c_void, usize);
}

/// The driver, loaded and initialised on first use; or the reason it could not be, in words for a
/// user. Either answer is kept for the life of the process.
fn driver() -> std::result::Result<&'static Driver, &'static str> {
    static DRIVER: OnceLock<std::result::Result<Driver, String>> = OnceLock::new();
    DRIVER
        .get_or_init(|| {
            let mut last_error = String::new();
            for name in LIBRARY_NAMES {
                // SAFETY: loading a library runs its initialisers. This is the NVIDIA driver's own
                // library, found by its fixed name on the system's library path, which a program
                // that asks for a GPU must trust anyway.
                match unsafe { libloading::Library::new(name) } {
                    Ok(library) => {
                        let driver = Driver::load(library)?;
                        // SAFETY: cuInit takes flags, which must be 0, and may be called once before
                        // any other driver function, which is here.
                        let code = unsafe { (driver.init)(0) };
                        if code != 0 {
                            return Err(format!(
                                "the NVIDIA driver did not start (cuInit: {}); is there an NVIDIA GPU, and does \
                                 its kernel driver match the installed libraries?",
                                describe(&driver, code)
                            ));
                        }
                        return Ok(driver);
                    }
                    Err(error) => last_error = error.to_string(),
                }
            }
            Err(format!("the NVIDIA driver library ({}) could not be loaded: {last_error}", LIBRARY_NAMES.join(" or ")))
        })
        .as_ref()
        .map_err(String::as_str)
}

/// The driver's own words for an error code, with the code.
fn describe(driver: &Driver, code: CuResult) -> String {
    let mut text: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorString writes a pointer to a static, NUL-terminated string, or leaves null
    // for a code it does not know; `text` is a valid place to write it.
    let known = unsafe { (driver.error_string)(code, &mut text) } == 0 && !text.is_null();
    if known {
        // SAFETY: checked non-null just above; the driver documents it as a NUL-terminated string
        // that lives as long as the library.
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        format!("{text} (CUDA error {code})")
    } else {
        format!("CUDA error {code}")
    }
}

/// What a device and everything made from it share: the driver, the GPU and its context.
struct Shared {
    driver: &'static Driver,
    /// The GPU's number: `cuda:<ordinal>`.
    ordinal: u32,
    /// The driver's handle of the device.
    handle: CuDevice,
    /// The device's primary context, retained once and never released (see the module header).
    context: CuHandle,
    /// Whether kernels with a dependent-launch marker are launched as dependent launches: compute capability 9.0 or
    /// later, a driver with cuLaunchKernelEx, and TENSMATH_CUDA_PDL not "0".
    dependent_launch: bool,
}

// SAFETY: `context` is an opaque handle. The CUDA driver API is thread-safe, and a context may be
// used from any thread that has made it current, which every method here does first
// (`Shared::current`). Nothing else in `Shared` is tied to a thread.
unsafe impl Send for Shared {}
// SAFETY: as for `Send`: all access to the context goes through the driver, which serialises it.
unsafe impl Sync for Shared {}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared").field("ordinal", &self.ordinal).finish_non_exhaustive()
    }
}

impl Shared {
    /// Turns a driver result into ours. `call` names what was being done, for the message.
    fn check(&self, call: &'static str, code: CuResult) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver { ordinal: self.ordinal, call, message: describe(self.driver, code) })
        }
    }

    /// Checks that `buffer` is memory of this GPU.
    fn expect_own(&self, buffer: &GpuBuffer) -> Result<()> {
        if buffer.shared.ordinal == self.ordinal {
            Ok(())
        } else {
            Err(Error::WrongDevice { expected: self.ordinal, found: buffer.shared.ordinal })
        }
    }

    /// Makes this device's context current on the calling thread. Every method that calls the driver
    /// starts with this.
    fn current(&self) -> Result<()> {
        // SAFETY: `context` is the primary context retained in `Device::open`, never released.
        let code = unsafe { (self.driver.ctx_set_current)(self.context) };
        self.check("making the GPU context current", code)
    }
}

/// One NVIDIA GPU: its memory, its queues, and the kernels loaded onto it.
///
/// Cloning is cheap and gives another handle on the same GPU and context.
#[derive(Debug, Clone)]
pub struct Device {
    shared: Arc<Shared>,
}

impl Device {
    /// GPU `ordinal` (`cuda:<ordinal>`). The first call for a GPU loads the driver if need be and retains
    /// the GPU's context; later calls return the same device.
    ///
    /// # Errors
    ///
    /// [`Error::Unavailable`], with the reason, if the driver library cannot be loaded, does
    /// not start, or has no such device.
    pub fn open(ordinal: u32) -> Result<Device> {
        static OPEN: OnceLock<Mutex<HashMap<u32, Device>>> = OnceLock::new();
        let unavailable = |reason: String| Error::Unavailable { ordinal, reason };
        let driver = driver().map_err(|reason| unavailable(reason.to_string()))?;

        // A panic while the lock was held leaves the map as it was: every entry in it is complete.
        let mut open = OPEN.get_or_init(Default::default).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(device) = open.get(&ordinal) {
            return Ok(device.clone());
        }
        let mut count: c_int = 0;
        // SAFETY: cuDeviceGetCount writes one int; `count` is a valid place for it.
        let code = unsafe { (driver.device_count)(&mut count) };
        if code != 0 {
            return Err(unavailable(format!("the driver could not count its devices: {}", describe(driver, code))));
        }
        if i64::from(ordinal) >= i64::from(count) {
            return Err(unavailable(match count {
                0 => "the NVIDIA driver reports no GPU".to_string(),
                1 => "the NVIDIA driver reports one GPU, cuda:0".to_string(),
                n => format!("the NVIDIA driver reports {n} GPUs, cuda:0 to cuda:{}", n - 1),
            }));
        }
        let mut handle: CuDevice = 0;
        // SAFETY: `ordinal` was checked against the device count; cuDeviceGet writes one handle.
        let code = unsafe { (driver.device_get)(&mut handle, ordinal as c_int) };
        if code != 0 {
            return Err(unavailable(format!("the driver could not open the device: {}", describe(driver, code))));
        }
        let mut context: CuHandle = std::ptr::null_mut();
        // SAFETY: `handle` is the device handle just obtained; cuDevicePrimaryCtxRetain writes the
        // context handle, creating the context if this is its first use in the process.
        let code = unsafe { (driver.primary_ctx_retain)(&mut context, handle) };
        if code != 0 {
            return Err(unavailable(format!(
                "the driver could not create a context on the GPU: {}",
                describe(driver, code)
            )));
        }
        let mut major: c_int = 0;
        // SAFETY: cuDeviceGetAttribute writes one int for a valid attribute number and device handle.
        let known = unsafe { (driver.device_attribute)(&mut major, ATTRIBUTE_COMPUTE_MAJOR, handle) } == 0;
        let dependent_launch = known
            && major >= 9
            && driver.launch_kernel_ex.is_some()
            && std::env::var_os("TENSMATH_CUDA_PDL").is_none_or(|v| v != "0");
        let device = Device { shared: Arc::new(Shared { driver, ordinal, handle, context, dependent_launch }) };
        open.insert(ordinal, device.clone());
        Ok(device)
    }

    /// The GPU's number: `cuda:<ordinal>`.
    pub fn ordinal(&self) -> u32 {
        self.shared.ordinal
    }

    /// Checks `offset .. offset + len` against `buffer` and returns the GPU address of `offset`.
    fn address(&self, buffer: &GpuBuffer, offset: usize, len: usize) -> Result<CuDevicePtr> {
        self.shared.expect_own(buffer)?;
        buffer.check_range(offset, len)?;
        Ok(buffer.address + offset as u64)
    }

    /// Compiles kernel code for this GPU. `ptx` is the text of a PTX module, as `nvcc -ptx` writes.
    ///
    /// The driver compiles the text for the GPU it runs on, which takes from a few milliseconds to
    /// a second; load a module once and keep it.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver rejects the text. The usual cause is a driver older than
    /// the compiler that wrote it: the message then says the PTX version is not supported.
    pub fn load_module(&self, ptx: &str) -> Result<Module> {
        let (ptx, waits) = if self.shared.dependent_launch && ptx.contains(MARK_WAIT) {
            dependent_ptx(ptx)
        } else {
            (std::borrow::Cow::Borrowed(ptx), HashSet::new())
        };
        let text = CString::new(ptx.as_ref())
            .map_err(|_| Error::Unsupported { detail: "kernel code (PTX) must not contain a NUL byte".to_string() })?;
        self.shared.current()?;
        // Counted for [`compiling`] until the driver has answered.
        let _compiling = CompileGuard::start();
        let mut handle: CuHandle = std::ptr::null_mut();
        // SAFETY: `text` is a NUL-terminated buffer that lives across the call, which is what
        // cuModuleLoadData reads; it writes one module handle. The context is current.
        let code = unsafe { (self.shared.driver.module_load_data)(&mut handle, text.as_ptr().cast()) };
        self.shared.check("compiling kernel code for the GPU", code)?;
        Ok(Module { inner: Arc::new(ModuleHandle { shared: Arc::clone(&self.shared), handle, waits }) })
    }

    /// The GPU's name, memory and properties, as the driver reports them now.
    pub fn info(&self) -> GpuInfo {
        let shared = &self.shared;
        let mut name = [0 as c_char; 128];
        // SAFETY: cuDeviceGetName writes at most `len` bytes, NUL-terminated, into `name`.
        let named = unsafe { (shared.driver.device_name)(name.as_mut_ptr(), name.len() as c_int, shared.handle) } == 0;
        let name = if named {
            // The driver NUL-terminates what it writes; forcing the last byte makes that certain.
            name[name.len() - 1] = 0;
            // SAFETY: `name` is a live array that holds a NUL (its last byte at the latest), so the
            // string read from its start ends inside it.
            unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned()
        } else {
            "NVIDIA GPU".to_string()
        };
        let mut total: usize = 0;
        // SAFETY: cuDeviceTotalMem_v2 writes one size.
        let total_known = unsafe { (shared.driver.device_total_mem)(&mut total, shared.handle) } == 0;
        let (mut free, mut context_total): (usize, usize) = (0, 0);
        // SAFETY: cuMemGetInfo_v2 writes two sizes, for the current context, made current first.
        let free_known =
            shared.current().is_ok() && unsafe { (shared.driver.mem_info)(&mut free, &mut context_total) } == 0;
        let attribute = |which: c_int| -> Option<u32> {
            let mut value: c_int = 0;
            // SAFETY: cuDeviceGetAttribute writes one int for a valid attribute number.
            let code = unsafe { (shared.driver.device_attribute)(&mut value, which, shared.handle) };
            (code == 0).then_some(value as u32)
        };
        GpuInfo {
            ordinal: shared.ordinal,
            name,
            total_bytes: total_known.then_some(total as u64),
            free_bytes: free_known.then_some(free as u64),
            compute_capability: attribute(ATTRIBUTE_COMPUTE_MAJOR).zip(attribute(ATTRIBUTE_COMPUTE_MINOR)),
            multiprocessors: attribute(ATTRIBUTE_MULTIPROCESSORS),
            clock_khz: attribute(ATTRIBUTE_CLOCK),
            memory_bandwidth: attribute(ATTRIBUTE_MEMORY_CLOCK)
                .zip(attribute(ATTRIBUTE_MEMORY_BUS_WIDTH))
                .map(|(khz, bits)| 2 * u64::from(khz) * 1000 * u64::from(bits) / 8),
        }
    }

    /// A buffer of `len` bytes of this GPU's memory, an allocation of its own (`cuMemAlloc`). Its contents
    /// are undefined.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU has no room; [`Error::Driver`] if the driver fails otherwise.
    pub fn allocate(&self, len: usize) -> Result<GpuBuffer> {
        let shared = Arc::clone(&self.shared);
        if len == 0 {
            // The driver refuses a size of 0; an empty buffer needs no memory.
            return Ok(GpuBuffer::empty(shared));
        }
        shared.current()?;
        let mut address: CuDevicePtr = 0;
        // SAFETY: cuMemAlloc_v2 writes one address; `len` is not 0. The context is current.
        let code = unsafe { (shared.driver.mem_alloc)(&mut address, len) };
        if code == CUDA_ERROR_OUT_OF_MEMORY {
            return Err(Error::OutOfMemory { ordinal: shared.ordinal, requested: len });
        }
        shared.check("allocating GPU memory", code)?;
        Ok(GpuBuffer { shared, address, len, arena: None })
    }

    /// [`Device::allocate`], with every byte 0.
    ///
    /// # Errors
    ///
    /// As for [`Device::allocate`].
    pub fn allocate_zeroed(&self, len: usize) -> Result<GpuBuffer> {
        let mut buffer = self.allocate(len)?;
        self.fill_zero(&mut buffer, 0, len)?;
        Ok(buffer)
    }

    /// Copies `src` into `dst` from byte `dst_offset`. The copy has finished when this returns.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if the bytes do not fit inside `dst` there, [`Error::WrongDevice`] if `dst`
    /// is another GPU's, [`Error::Driver`] if the driver fails.
    pub fn upload(&self, src: &[u8], dst: &mut GpuBuffer, dst_offset: usize) -> Result<()> {
        let address = self.address(dst, dst_offset, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: `address .. address + src.len()` lies inside `dst`'s memory (checked by `address`), and
        // `src` is readable for its length. The copy has finished on return.
        let code = unsafe { (self.shared.driver.memcpy_host_to_device)(address, src.as_ptr().cast(), src.len()) };
        self.shared.check("copying to the GPU", code)
    }

    /// Copies `dst.len()` bytes of `src` from byte `src_offset` into `dst`. Work queued on the default stream
    /// before this call is waited for, and the copy has finished when this returns.
    ///
    /// # Errors
    ///
    /// As for [`Device::upload`], for `src`; and an error of a kernel queued before, reported here.
    pub fn download(&self, src: &GpuBuffer, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        let address = self.address(src, src_offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: the source range lies inside `src`'s memory (checked by `address`), and `dst` is writable
        // for its length. The driver waits for kernels queued before this call, and the copy has finished on
        // return.
        let code = unsafe { (self.shared.driver.memcpy_device_to_host)(dst.as_mut_ptr().cast(), address, dst.len()) };
        self.shared.check("copying from the GPU", code)
    }

    /// Copies `len` bytes from `src` at `src_offset` to `dst` at `dst_offset`, within this GPU.
    ///
    /// # Errors
    ///
    /// As for [`Device::upload`], for both buffers.
    pub fn copy(
        &self,
        src: &GpuBuffer,
        src_offset: usize,
        dst: &mut GpuBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        let from = self.address(src, src_offset, len)?;
        let to = self.address(dst, dst_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: both ranges lie inside their buffers (checked by `address`), and the two buffers are
        // distinct, because `dst` is borrowed mutably and `src` is not.
        let code = unsafe { (self.shared.driver.memcpy_device_to_device)(to, from, len) };
        self.shared.check("copying within the GPU", code)
    }

    /// Copies `len` bytes of `buffer` from byte `from` to byte `to` of the same buffer, in order with the default stream's
    /// work.
    ///
    /// # Errors
    ///
    /// As for [`Device::copy`].
    ///
    /// # Panics
    ///
    /// If the two ranges overlap, whose result the driver does not define (a caller's error).
    pub fn copy_within(&self, buffer: &mut GpuBuffer, from: usize, to: usize, len: usize) -> Result<()> {
        assert!(len == 0 || from.abs_diff(to) >= len, "a copy between ranges that overlap");
        let (source, target) = (self.address(buffer, from, len)?, self.address(buffer, to, len)?);
        if len == 0 {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: both ranges lie inside `buffer`'s memory (checked by `address`) and do not overlap (asserted).
        let code = unsafe { (self.shared.driver.memcpy_device_to_device)(target, source, len) };
        self.shared.check("copying between GPU buffers", code)
    }

    /// Sets bytes `offset .. offset + len` of `dst` to 0.
    ///
    /// # Errors
    ///
    /// As for [`Device::upload`].
    pub fn fill_zero(&self, dst: &mut GpuBuffer, offset: usize, len: usize) -> Result<()> {
        let address = self.address(dst, offset, len)?;
        if len == 0 {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: the range lies inside `dst`'s memory (checked by `address`).
        let code = unsafe { (self.shared.driver.memset_bytes)(address, 0, len) };
        self.shared.check("clearing GPU memory", code)
    }

    /// Waits until all work queued on this GPU has finished.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if queued work failed.
    pub fn synchronize(&self) -> Result<()> {
        self.shared.current()?;
        // SAFETY: cuCtxSynchronize takes no arguments and waits for the current context's work.
        let code = unsafe { (self.shared.driver.ctx_synchronize)() };
        self.shared.check("waiting for the GPU", code)
    }
}

/// Lists the NVIDIA GPUs the driver reports, in ordinal order. Empty when the driver cannot be
/// loaded or has no device: "no GPU" is an answer here, not an error.
pub fn list() -> Vec<GpuInfo> {
    let Ok(driver) = driver() else { return Vec::new() };
    let mut count: c_int = 0;
    // SAFETY: cuDeviceGetCount writes one int; `count` is a valid place for it.
    if unsafe { (driver.device_count)(&mut count) } != 0 {
        return Vec::new();
    }
    (0..count.max(0) as u32).filter_map(|ordinal| Device::open(ordinal).ok()).map(|device| device.info()).collect()
}

/// How the driver's compiling of kernel code is going in this process ([`compiling`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Compiling {
    /// Whether a compile ([`Device::load_module`]) is under way now.
    pub under_way: bool,
    /// The time spent compiling so far in this process, the compile under way included.
    pub total: std::time::Duration,
}

/// The compiles under way, since when the first of them has run, and the time of those that have ended.
struct CompileClock {
    under_way: usize,
    since: Option<std::time::Instant>,
    ended: std::time::Duration,
}

static COMPILE_CLOCK: Mutex<CompileClock> =
    Mutex::new(CompileClock { under_way: 0, since: None, ended: std::time::Duration::ZERO });

/// Counts one compile on [`COMPILE_CLOCK`] from its start until it is dropped.
struct CompileGuard;

impl CompileGuard {
    fn start() -> CompileGuard {
        let mut clock = COMPILE_CLOCK.lock().unwrap_or_else(|e| e.into_inner());
        if clock.under_way == 0 {
            clock.since = Some(std::time::Instant::now());
        }
        clock.under_way += 1;
        CompileGuard
    }
}

impl Drop for CompileGuard {
    fn drop(&mut self) {
        let mut clock = COMPILE_CLOCK.lock().unwrap_or_else(|e| e.into_inner());
        clock.under_way -= 1;
        if clock.under_way == 0
            && let Some(since) = clock.since.take()
        {
            clock.ended += since.elapsed();
        }
    }
}

/// How the driver's compiling of kernel code is going in this process: whether a compile is under way, and the time
/// spent compiling so far. A program can tell its user why it is waiting: the driver compiles a module for the GPU the
/// first time it meets it (on a GPU new to this user, or after a driver update), which can take tens of seconds over
/// all of a model's formats, and keeps the result, so later runs take milliseconds. Overlapping compiles (on several
/// threads or GPUs) count once, as the time any was under way.
pub fn compiling() -> Compiling {
    let clock = COMPILE_CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    let current = clock.since.map_or(std::time::Duration::ZERO, |since| since.elapsed());
    Compiling { under_way: clock.under_way > 0, total: clock.ended + current }
}

/// Why no GPU can be used, if that is so: the driver library is missing, or did not start. `None` when the
/// driver is running (it may still report zero devices).
pub fn unavailable_reason() -> Option<&'static str> {
    driver().err()
}

/// What the driver reports of one GPU ([`Device::info`]). A field is `None` where the driver did not say.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GpuInfo {
    /// The GPU's number: `cuda:<ordinal>`.
    pub ordinal: u32,
    /// The GPU's model, as the driver names it.
    pub name: String,
    /// Its memory, in bytes.
    pub total_bytes: Option<u64>,
    /// Its memory free now, in bytes: other programs change it at any moment, so it is a hint.
    pub free_bytes: Option<u64>,
    /// The compute capability as (major, minor), for example (8, 9) for an RTX 4090: which instructions the
    /// kernels may use.
    pub compute_capability: Option<(u32, u32)>,
    /// The number of multiprocessors (SMs), which run blocks of threads side by side: a launch needs a few
    /// blocks per multiprocessor to keep the GPU busy.
    pub multiprocessors: Option<u32>,
    /// The multiprocessors' highest clock, in kHz.
    pub clock_khz: Option<u32>,
    /// The memory's theoretical bandwidth in bytes a second: the memory clock the driver reports, twice a cycle
    /// (double data rate), times the bus width. What kernels reach is less; it is a fact to scale measured
    /// rates by, not a measurement.
    pub memory_bandwidth: Option<u64>,
}

/// A block of one GPU's memory. Freed when dropped, or given back to its arena ([`Arena`]).
///
/// Make one with [`Device::allocate`], [`Arena::allocate`] or a pool; move bytes in and out with
/// [`Device::upload`] and [`Device::download`], and hand it to kernels as a [`KernelArg`].
pub struct GpuBuffer {
    shared: Arc<Shared>,
    /// The GPU address; 0 for an empty buffer, which owns nothing.
    address: CuDevicePtr,
    len: usize,
    /// The arena the block is part of ([`Arena`]); None for a block of its own (`cuMemAlloc`).
    arena: Option<Arc<arena::ArenaInner>>,
}

impl GpuBuffer {
    /// A buffer of no bytes, which owns nothing.
    fn empty(shared: Arc<Shared>) -> Self {
        GpuBuffer { shared, address: 0, len: 0, arena: None }
    }

    /// The GPU the memory is on: `cuda:<ordinal>`.
    pub fn ordinal(&self) -> u32 {
        self.shared.ordinal
    }

    /// The size, in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Checks that `offset .. offset + len` lies inside the buffer, without overflowing.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if it does not.
    pub fn check_range(&self, offset: usize, len: usize) -> Result<()> {
        let size = self.len;
        match offset.checked_add(len) {
            Some(end) if end <= size => Ok(()),
            _ => Err(Error::OutOfBounds { offset, len, size }),
        }
    }
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Where the buffer is and how big, never its contents: buffers are often gigabytes.
        f.debug_struct("GpuBuffer").field("ordinal", &self.shared.ordinal).field("len", &self.len).finish()
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.address == 0 {
            return;
        }
        if let Some(arena) = &self.arena {
            arena.give_back(self.address, self.len);
            return;
        }
        // A failure here cannot be reported and leaks at most this block, so it is ignored.
        if self.shared.current().is_ok() {
            // SAFETY: `address` came from cuMemAlloc_v2 in this context and is freed exactly once,
            // here. Kernels still running on it are waited for by the driver before it frees.
            let _ = unsafe { (self.shared.driver.mem_free)(self.address) };
        }
    }
}

/// A queue of GPU work: kernels and copies run in the order they were queued on it. See the module
/// header, "Copies that overlap with kernels".
#[derive(Debug)]
pub struct Stream {
    shared: Arc<Shared>,
    handle: CuHandle,
    /// Destroyed with this value; false for the default stream, which the driver owns.
    owned: bool,
}

// SAFETY: the handle is opaque, and the driver API that takes it is thread-safe; every call makes the
// context current first (`Shared::current`).
unsafe impl Send for Stream {}
// SAFETY: as for `Send`: all access goes through the driver.
unsafe impl Sync for Stream {}

impl Stream {
    /// Marks this point of the queue: `event` completes when the work queued before it has finished.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses.
    pub fn record(&self, event: &Event) -> Result<()> {
        self.shared.current()?;
        // SAFETY: both handles are live (owned by `self` and `event`, or the default stream's null).
        let code = unsafe { (self.shared.driver.event_record)(event.handle, self.handle) };
        self.shared.check("marking a point of a GPU queue", code)
    }

    /// Makes the work queued on this stream from now on wait until `event` completes. Returns at once.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses.
    pub fn wait(&self, event: &Event) -> Result<()> {
        self.shared.current()?;
        // SAFETY: both handles are live; the flags must be 0.
        let code = unsafe { (self.shared.driver.stream_wait_event)(self.handle, event.handle, 0) };
        self.shared.check("ordering two GPU queues", code)
    }

    /// Waits until everything queued on this stream has finished.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if queued work failed.
    pub fn synchronize(&self) -> Result<()> {
        self.shared.current()?;
        // SAFETY: the handle is live.
        let code = unsafe { (self.shared.driver.stream_synchronize)(self.handle) };
        self.shared.check("waiting for a GPU queue", code)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.owned && self.shared.current().is_ok() {
            // SAFETY: the stream was created by `new_stream` and is destroyed once; the driver lets queued
            // work finish first. A failure leaves nothing to do here.
            let _ = unsafe { (self.shared.driver.stream_destroy)(self.handle) };
        }
    }
}

/// A point in a [`Stream`]'s queue that another stream can wait for ([`Stream::record`], [`Stream::wait`]).
#[derive(Debug)]
pub struct Event {
    shared: Arc<Shared>,
    handle: CuHandle,
}

// SAFETY: as for `Stream`.
unsafe impl Send for Event {}
// SAFETY: as for `Stream`.
unsafe impl Sync for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        if self.shared.current().is_ok() {
            // SAFETY: created by `new_event`, destroyed once. A failure leaves nothing to do here.
            let _ = unsafe { (self.shared.driver.event_destroy)(self.handle) };
        }
    }
}

/// Host memory page-locked for the GPU ([`Device::register_host`]); unlocked when dropped.
#[derive(Debug)]
pub struct HostRegistration {
    shared: Arc<Shared>,
    start: *mut c_void,
    len: usize,
}

// SAFETY: the pointer is only handed back to the driver, which is thread-safe.
unsafe impl Send for HostRegistration {}
// SAFETY: as for `Send`.
unsafe impl Sync for HostRegistration {}

impl HostRegistration {
    /// Whether `bytes` lie inside the registered memory.
    pub fn covers(&self, bytes: &[u8]) -> bool {
        let (start, end) = (self.start as usize, self.start as usize + self.len);
        let (from, to) = (bytes.as_ptr() as usize, bytes.as_ptr() as usize + bytes.len());
        start <= from && to <= end
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        if self.shared.current().is_ok() {
            // SAFETY: `start` was registered by `register_host` and is unregistered once. A failure leaves
            // nothing to do here.
            let _ = unsafe { (self.shared.driver.host_unregister)(self.start) };
        }
    }
}

/// `CU_STREAM_NON_BLOCKING`: a stream that does not wait for the default stream's work.
const STREAM_NON_BLOCKING: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`: an event used for ordering only, which is cheaper.
const EVENT_DISABLE_TIMING: c_uint = 2;
/// `CU_MEMHOSTREGISTER_READ_ONLY`: the GPU only reads the memory (needed for a read-only mapping).
const HOST_REGISTER_READ_ONLY: c_uint = 8;

impl Device {
    /// The queue this device's copies and every kernel launched through it run on.
    pub fn default_stream(&self) -> Stream {
        Stream { shared: Arc::clone(&self.shared), handle: std::ptr::null_mut(), owned: false }
    }

    /// A new queue that does not wait for the default stream (see the module header).
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses.
    pub fn new_stream(&self) -> Result<Stream> {
        self.shared.current()?;
        let mut handle: CuHandle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid place for the new stream's handle.
        let code = unsafe { (self.shared.driver.stream_create)(&mut handle, STREAM_NON_BLOCKING) };
        self.shared.check("making a GPU queue", code)?;
        Ok(Stream { shared: Arc::clone(&self.shared), handle, owned: true })
    }

    /// A new event, for ordering only.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses.
    pub fn new_event(&self) -> Result<Event> {
        self.shared.current()?;
        let mut handle: CuHandle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid place for the new event's handle.
        let code = unsafe { (self.shared.driver.event_create)(&mut handle, EVENT_DISABLE_TIMING) };
        self.shared.check("making a GPU event", code)?;
        Ok(Event { shared: Arc::clone(&self.shared), handle })
    }

    /// Whether this GPU and driver can page-lock memory the process may not write
    /// ([`Device::register_host`] with `read_only`). Some cannot: an NVIDIA L4 in a Google Cloud virtual
    /// machine (driver 580) answers no, and its registration fails.
    pub fn supports_read_only_registration(&self) -> bool {
        let mut value: c_int = 0;
        // SAFETY: cuDeviceGetAttribute writes one int for a valid attribute number.
        let code = unsafe {
            (self.shared.driver.device_attribute)(&mut value, ATTRIBUTE_READ_ONLY_HOST_REGISTER, self.shared.handle)
        };
        code == 0 && value != 0
    }

    /// Page-locks `memory` for this GPU, so that copies from it can run while kernels do
    /// ([`Device::upload_async`]). `read_only` is needed for memory the process may not write, such as
    /// a file mapped read-only. The pages stay in RAM until the registration is dropped.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses (for example a range already registered, or a driver or
    /// system without read-only registration: [`Device::supports_read_only_registration`]).
    ///
    /// # Safety
    ///
    /// `memory` must stay mapped until the returned registration is dropped.
    pub unsafe fn register_host(&self, memory: &[u8], read_only: bool) -> Result<HostRegistration> {
        self.shared.current()?;
        let start = memory.as_ptr().cast_mut().cast::<c_void>();
        let flags = if read_only { HOST_REGISTER_READ_ONLY } else { 0 };
        // SAFETY: the range is readable for its length (it is a slice); the caller keeps it mapped until the
        // registration is dropped, which unregisters it.
        let code = unsafe { (self.shared.driver.host_register)(start, memory.len(), flags) };
        self.shared.check("page-locking host memory", code)?;
        Ok(HostRegistration { shared: Arc::clone(&self.shared), start, len: memory.len() })
    }

    /// Queues a copy of `src` into `dst` from byte `dst_offset` on `stream`, and returns at once. From
    /// registered memory ([`Device::register_host`]) the copy runs while kernels do; from other memory
    /// the driver stages it first, and it does not.
    ///
    /// # Errors
    ///
    /// Range and device errors as for [`Device::upload`], and [`Error::Driver`].
    ///
    /// # Safety
    ///
    /// `src` must stay valid and unchanged until the copy has run: until an event recorded on `stream` after
    /// this call has completed, or the stream has been synchronised.
    pub unsafe fn upload_async(
        &self,
        src: &[u8],
        dst: &mut GpuBuffer,
        dst_offset: usize,
        stream: &Stream,
    ) -> Result<()> {
        let address = self.address(dst, dst_offset, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        self.shared.current()?;
        // SAFETY: the destination range lies inside `dst` (checked by `address`); `src` is readable for its
        // length now, and the caller keeps it so until the copy has run.
        let code = unsafe {
            (self.shared.driver.memcpy_host_to_device_async)(address, src.as_ptr().cast(), src.len(), stream.handle)
        };
        self.shared.check("queueing a copy to the GPU", code)
    }
}

/// The driver's handle of a loaded module. Unloaded when the last [`Module`] or [`Function`] that
/// refers to it is dropped.
struct ModuleHandle {
    shared: Arc<Shared>,
    handle: CuHandle,
    /// The kernels whose code waits for the kernel before them (`dependent_ptx`): launched as dependent launches.
    waits: HashSet<String>,
}

// SAFETY: as for `Shared`: an opaque driver handle, used only through the thread-safe driver API
// with the context made current.
unsafe impl Send for ModuleHandle {}
// SAFETY: as for `Send`.
unsafe impl Sync for ModuleHandle {}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        if self.shared.current().is_ok() {
            // SAFETY: `handle` came from cuModuleLoadData in this context and is unloaded once, here,
            // when no `Function` of it is left.
            let _ = unsafe { (self.shared.driver.module_unload)(self.handle) };
        }
    }
}

/// Kernel code loaded onto one GPU: a set of named functions. See [`Device::load_module`].
#[derive(Clone)]
pub struct Module {
    inner: Arc<ModuleHandle>,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Module").field("ordinal", &self.inner.shared.ordinal).finish_non_exhaustive()
    }
}

impl Module {
    /// The function called `name` in this module (the name of a `__global__` function in the kernel
    /// source, declared `extern "C"` so that the name is not mangled).
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the module has no such function.
    pub fn function(&self, name: &str) -> Result<Function> {
        let shared = &self.inner.shared;
        let c_name = CString::new(name)
            .map_err(|_| Error::Unsupported { detail: "a kernel name must not contain a NUL byte".to_string() })?;
        shared.current()?;
        let mut handle: CuHandle = std::ptr::null_mut();
        // SAFETY: the module handle is alive (held by `self`), `c_name` is NUL-terminated, and the
        // call writes one function handle.
        let code = unsafe { (shared.driver.module_get_function)(&mut handle, self.inner.handle, c_name.as_ptr()) };
        shared.check("looking up a kernel by name", code)?;
        let dependent = self.inner.waits.contains(name);
        Ok(Function { module: Arc::clone(&self.inner), handle, dependent })
    }
}

/// One argument of a kernel launch.
#[derive(Debug)]
pub enum KernelArg<'a> {
    /// A buffer the kernel reads: passed as the GPU address of its first byte.
    In(&'a GpuBuffer),
    /// A buffer the kernel writes: passed as the GPU address of its first byte.
    Out(&'a mut GpuBuffer),
    /// Part of a buffer the kernel reads: the GPU address of the byte at the offset, which must lie
    /// inside the buffer (it may equal its length, for an empty part at the end).
    InAt(&'a GpuBuffer, usize),
    /// Part of a buffer the kernel writes, as [`KernelArg::InAt`].
    OutAt(&'a mut GpuBuffer, usize),
    /// A 32-bit unsigned integer (`unsigned int`).
    U32(u32),
    /// A 64-bit unsigned integer (`unsigned long long`).
    U64(u64),
    /// A single-precision float.
    F32(f32),
}

/// One kernel of a [`Module`], ready to launch. It keeps its module loaded.
#[derive(Clone)]
pub struct Function {
    module: Arc<ModuleHandle>,
    handle: CuHandle,
    /// Launched as a dependent launch (its code waits for the kernel before it: `dependent_ptx`).
    dependent: bool,
}

// SAFETY: as for `Shared`: an opaque driver handle, used only through the thread-safe driver API
// with the context made current.
unsafe impl Send for Function {}
// SAFETY: as for `Send`.
unsafe impl Sync for Function {}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Function").field("ordinal", &self.module.shared.ordinal).finish_non_exhaustive()
    }
}

impl Function {
    /// Queues one run of the kernel: `grid[0] * grid[1] * grid[2]` blocks of
    /// `block[0] * block[1] * block[2]` threads each.
    ///
    /// The call returns once the run is queued. Results are complete after
    /// [`Device::synchronize`], or when a [`Device::download`] of an output returns;
    /// an error inside the kernel is reported by whichever of those comes first.
    ///
    /// # Errors
    ///
    /// - [`Error::WrongDevice`] if a buffer argument is not on this function's GPU, and
    ///   [`Error::OutOfBounds`] if an offset lies beyond its buffer.
    /// - [`Error::Driver`] if the driver refuses the launch (for example a block of more than
    ///   1024 threads, or a grid dimension of 0).
    ///
    /// # Safety
    ///
    /// The caller must make sure that
    ///
    /// - `arguments` matches the kernel's parameter list in number, order and type (a buffer for
    ///   each pointer parameter); the driver cannot check this, and a mismatch makes the kernel read
    ///   its parameters from the wrong places;
    /// - the kernel, given these arguments, reads and writes only inside the buffers passed (from the
    ///   offset on, for a part), and writes only to those passed as [`KernelArg::Out`] or
    ///   [`KernelArg::OutAt`].
    ///
    /// A kernel that breaks the second rule corrupts or crashes this process's GPU context. It
    /// cannot touch CPU memory.
    pub unsafe fn launch(&self, grid: [u32; 3], block: [u32; 3], arguments: &mut [KernelArg<'_>]) -> Result<()> {
        // SAFETY: the caller's promises, as documented above, are those of `launch_with_shared`.
        unsafe { self.launch_with_shared(grid, block, 0, arguments) }
    }

    /// [`Function::launch`], giving each block `shared_bytes` of dynamic shared memory: the kernel's
    /// `extern __shared__` array, whose size is set at launch. More than 48 KiB needs
    /// [`Function::allow_shared`] first.
    ///
    /// # Errors
    ///
    /// As for [`Function::launch`]; the driver refuses a size beyond what the kernel is allowed.
    ///
    /// # Safety
    ///
    /// As for [`Function::launch`]; and the kernel must use no more dynamic shared memory than
    /// `shared_bytes`.
    pub unsafe fn launch_with_shared(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        arguments: &mut [KernelArg<'_>],
    ) -> Result<()> {
        let shared = &self.module.shared;
        // The driver takes an array of pointers, each to one argument's value. `values` holds the
        // values, all as 8 bytes (the driver reads only as many bytes as the parameter has, from the
        // start, which on a little-endian machine is the low part).
        let mut values: Vec<u64> = Vec::with_capacity(arguments.len());
        for argument in arguments.iter() {
            values.push(match argument {
                KernelArg::In(buffer) => self.buffer_address(buffer, 0)?,
                KernelArg::Out(buffer) => self.buffer_address(buffer, 0)?,
                KernelArg::InAt(buffer, offset) => self.buffer_address(buffer, *offset)?,
                KernelArg::OutAt(buffer, offset) => self.buffer_address(buffer, *offset)?,
                KernelArg::U32(value) => u64::from(*value),
                KernelArg::U64(value) => *value,
                KernelArg::F32(value) => u64::from(value.to_bits()),
            });
        }
        let mut pointers: Vec<*mut c_void> = values.iter_mut().map(|value| std::ptr::from_mut(value).cast()).collect();
        shared.current()?;
        if let (true, Some(launch_ex)) = (self.dependent, shared.driver.launch_kernel_ex) {
            let mut attribute = LaunchAttribute {
                id: LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                // programmaticStreamSerializationAllowed, an int at the start of the value: 1.
                value: [1, 0, 0, 0, 0, 0, 0, 0],
            };
            let config = LaunchConfig {
                grid,
                block,
                shared_bytes,
                stream: std::ptr::null_mut(),
                attributes: &mut attribute,
                attribute_count: 1,
            };
            // SAFETY: as cuLaunchKernel below, the configuration giving the same grid, block, shared memory and
            // (default) stream, and one attribute that lives across the call. The kernel's code waits
            // (griddepcontrol.wait) before it touches memory the kernels before it write, which is what the
            // attribute needs (`dependent_ptx`).
            let code = unsafe { launch_ex(&config, self.handle, pointers.as_mut_ptr(), std::ptr::null_mut()) };
            return shared.check("starting a kernel on the GPU", code);
        }
        // SAFETY: the function handle is alive (its module is held by `self`); `pointers` has one
        // valid pointer per argument and lives across the call, as do the values behind them; the
        // stream is null (the default stream) and there are no extra options. That the arguments
        // suit the kernel is the caller's promise.
        let code = unsafe {
            (shared.driver.launch_kernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                std::ptr::null_mut(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        shared.check("starting a kernel on the GPU", code)
    }

    /// Lets launches of this kernel give each block up to `bytes` of dynamic shared memory
    /// ([`Function::launch_with_shared`]). Without it the limit is 48 KiB; the most a block can have
    /// depends on the GPU (99 KiB on the RTX 30 to 50 series consumer cards, 227 KiB on an H100), and
    /// the kernel's static shared memory counts against it.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses, for example for more than the GPU has.
    pub fn allow_shared(&self, bytes: u32) -> Result<()> {
        let shared = &self.module.shared;
        let Ok(value) = c_int::try_from(bytes) else {
            return Err(Error::Unsupported { detail: format!("{bytes} bytes of shared memory") });
        };
        shared.current()?;
        // SAFETY: the function handle is alive (its module is held by `self`), and the attribute takes
        // an int.
        let code = unsafe { (shared.driver.func_set_attribute)(self.handle, FUNCTION_MAX_DYNAMIC_SHARED, value) };
        shared.check("allowing a kernel more shared memory", code)
    }

    /// The GPU address of byte `offset` of a buffer argument, which must be on this function's device.
    fn buffer_address(&self, buffer: &GpuBuffer, offset: usize) -> Result<u64> {
        self.module.shared.expect_own(buffer)?;
        buffer.check_range(offset, 0)?;
        Ok(buffer.address + offset as u64)
    }
}

/// PTX whose dependent-launch markers (kernels/griddep.cuh) are made instructions, for a GPU that takes dependent
/// launches (compute capability 9.0 on), and the kernels that then wait. The markers are PTX comments, which the PTX
/// written for older GPUs (sm_75, sm_80) keeps as they are; here each becomes griddepcontrol.wait or
/// griddepcontrol.launch_dependents, and the target sm_90 (PTX ISA 7.8 on, which the kernels' 8.0 is), so the
/// same text serves every GPU. A kernel launched as a dependent launch may start while the kernel before it still
/// runs: each marked kernel waits as its first step, before it reads or writes memory, so what overlaps is the
/// launch itself and the start of its blocks. Kernels without the marker launch as before.
fn dependent_ptx(ptx: &str) -> (std::borrow::Cow<'_, str>, HashSet<String>) {
    let mut text =
        ptx.replace(MARK_WAIT, "griddepcontrol.wait;").replace(MARK_LAUNCH, "griddepcontrol.launch_dependents;");
    for old in [".target sm_75", ".target sm_80", ".target sm_86", ".target sm_89"] {
        if text.contains(old) {
            text = text.replacen(old, ".target sm_90", 1);
        }
    }
    // Each kernel's code runs from its `.entry` to the next one's.
    let mut waits = HashSet::new();
    let starts: Vec<usize> = text.match_indices(".entry ").map(|(i, _)| i).collect();
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(text.len());
        let body = &text[start..end];
        let name = body[".entry ".len()..].split(|c: char| c == '(' || c.is_whitespace()).next().unwrap_or("");
        if body.contains("griddepcontrol.wait;") && !name.is_empty() {
            waits.insert(name.to_string());
        }
    }
    (std::borrow::Cow::Owned(text), waits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The backend of the first GPU, or `None` (with a note) on a machine without one, where these
    /// tests have nothing to run on.
    fn gpu() -> Option<Device> {
        match Device::open(0) {
            Ok(backend) => Some(backend),
            Err(error) => {
                eprintln!("skipped, no GPU: {error}");
                None
            }
        }
    }

    /// `y[i] = fma(a, x[i], y[i])` for `i < n`, one thread per element: the output of
    /// NVRTC 12.0 (`--gpu-architecture=compute_75 --fmad=false`, as tools/compile_ptx.py runs it) for
    ///
    /// ```c
    /// extern "C" __global__ void axpy(float a, const float* x, float* y, unsigned n) {
    ///     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    ///     if (i < n) y[i] = fmaf(a, x[i], y[i]);
    /// }
    /// ```
    const AXPY_PTX: &str = include_str!("driver/test_axpy.ptx");

    #[test]
    fn bytes_go_to_the_gpu_and_come_back() {
        let Some(gpu) = gpu() else { return };
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut buffer = gpu.allocate(bytes.len()).unwrap();
        assert_eq!((buffer.ordinal(), buffer.len()), (gpu.ordinal(), 1000));
        gpu.upload(&bytes, &mut buffer, 0).unwrap();
        let mut back = vec![0u8; 1000];
        gpu.download(&buffer, 0, &mut back).unwrap();
        assert_eq!(back, bytes);
        // A part, at an offset, in both directions.
        gpu.upload(&[9, 8, 7], &mut buffer, 10).unwrap();
        let mut part = [0u8; 5];
        gpu.download(&buffer, 9, &mut part).unwrap();
        assert_eq!(part, [bytes[9], 9, 8, 7, bytes[13]]);
    }

    #[test]
    fn zeroing_and_copying_within_the_gpu() {
        let Some(gpu) = gpu() else { return };
        let zeroed = gpu.allocate_zeroed(64).unwrap();
        let mut back = [1u8; 64];
        gpu.download(&zeroed, 0, &mut back).unwrap();
        assert_eq!(back, [0u8; 64]);

        let mut a = gpu.allocate(8).unwrap();
        let mut b = gpu.allocate_zeroed(8).unwrap();
        gpu.upload(&[1, 2, 3, 4, 5, 6, 7, 8], &mut a, 0).unwrap();
        gpu.copy(&a, 2, &mut b, 4, 3).unwrap();
        gpu.fill_zero(&mut a, 0, 2).unwrap();
        let (mut got_a, mut got_b) = ([0u8; 8], [0u8; 8]);
        gpu.download(&a, 0, &mut got_a).unwrap();
        gpu.download(&b, 0, &mut got_b).unwrap();
        assert_eq!(got_a, [0, 0, 3, 4, 5, 6, 7, 8]);
        assert_eq!(got_b, [0, 0, 0, 0, 3, 4, 5, 0]);
        gpu.copy_within(&mut b, 4, 1, 3).unwrap();
        gpu.download(&b, 0, &mut got_b).unwrap();
        assert_eq!(got_b, [0, 3, 4, 5, 3, 4, 5, 0]);
        gpu.synchronize().unwrap();
    }

    #[test]
    fn ranges_devices_and_sizes_are_checked() {
        let Some(gpu) = gpu() else { return };
        let mut buffer = gpu.allocate(16).unwrap();
        assert!(matches!(gpu.upload(&[0; 17], &mut buffer, 0), Err(Error::OutOfBounds { .. })));
        assert!(matches!(gpu.download(&buffer, 10, &mut [0; 7]), Err(Error::OutOfBounds { .. })));
        // An empty buffer is allowed and owns nothing.
        let empty = gpu.allocate(0).unwrap();
        assert!(empty.is_empty());
        gpu.download(&empty, 0, &mut []).unwrap();
        // More memory than any GPU has is "out of memory", not a crash.
        assert!(matches!(gpu.allocate(1 << 46), Err(Error::OutOfMemory { requested, .. }) if requested == 1 << 46));
    }

    #[test]
    fn the_device_is_described_and_listed() {
        let Some(gpu) = gpu() else { return };
        let info = gpu.info();
        assert_eq!(info.ordinal, 0);
        assert!(!info.name.is_empty());
        let (total, free) = (info.total_bytes.unwrap(), info.free_bytes.unwrap());
        assert!(free <= total && total > 0, "{free} free of {total}");
        assert!(info.compute_capability.is_some());
        assert!(info.multiprocessors.is_some_and(|m| m > 0));
        assert_eq!(list()[0].ordinal, info.ordinal);
        assert!(unavailable_reason().is_none());
        // A device the driver does not have is unavailable, with the count in the reason.
        let error = Device::open(4096).unwrap_err();
        assert!(matches!(error, Error::Unavailable { .. }), "{error}");
        assert!(error.to_string().contains("cuda:0"), "{error}");
        // Opening again gives the same context.
        assert!(Arc::ptr_eq(&gpu.shared, &Device::open(0).unwrap().shared));
    }

    /// A copy queued on a second stream from registered memory reaches a kernel on the default stream that
    /// waits for its event. (Memory registered read-only, a mapped file, is tested in the memory library that maps
    /// files.)
    #[test]
    fn copies_on_another_stream_reach_kernels_that_wait_for_them() {
        let Some(gpu) = gpu() else { return };
        let module = gpu.load_module(AXPY_PTX).unwrap();
        let axpy = module.function("axpy").unwrap();
        const N: usize = 1 << 20;
        let floats = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let host = floats(&(0..N).map(|i| (i % 1000) as f32).collect::<Vec<_>>());
        // SAFETY: `host` outlives the registration, dropped at the end of this test before it.
        let registration = unsafe { gpu.register_host(&host, false) }.unwrap();
        assert!(registration.covers(&host[8..64]) && !registration.covers(&floats(&[1.0])));
        let (copies, ready) = (gpu.new_stream().unwrap(), gpu.new_event().unwrap());
        let mut x_gpu = gpu.allocate(4 * N).unwrap();
        let mut y_gpu = gpu.allocate_zeroed(4 * N).unwrap();
        // SAFETY: `host` stays unchanged until `copies` is synchronised below.
        unsafe { gpu.upload_async(&host, &mut x_gpu, 0, &copies) }.unwrap();
        copies.record(&ready).unwrap();
        gpu.default_stream().wait(&ready).unwrap();
        let mut arguments =
            [KernelArg::F32(1.0), KernelArg::In(&x_gpu), KernelArg::Out(&mut y_gpu), KernelArg::U32(N as u32)];
        // SAFETY: axpy's arguments; both buffers have N elements.
        unsafe { axpy.launch([(N / 256) as u32, 1, 1], [256, 1, 1], &mut arguments) }.unwrap();
        let mut bytes = vec![0u8; 4 * N];
        gpu.download(&y_gpu, 0, &mut bytes).unwrap();
        assert_eq!(bytes, host);
        copies.synchronize().unwrap();
        drop(registration);
    }

    #[test]
    fn a_kernel_runs_on_buffers() {
        let Some(gpu) = gpu() else { return };
        let module = gpu.load_module(AXPY_PTX).unwrap();
        let axpy = module.function("axpy").unwrap();
        assert!(module.function("no_such_kernel").is_err());
        assert!(gpu.load_module("this is not PTX").is_err());

        const N: usize = 1000;
        let floats = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let x: Vec<f32> = (0..N).map(|i| i as f32).collect();
        let mut x_gpu = gpu.allocate(4 * N).unwrap();
        let mut y_gpu = gpu.allocate(4 * N).unwrap();
        gpu.upload(&floats(&x), &mut x_gpu, 0).unwrap();
        gpu.upload(&floats(&vec![1.0; N]), &mut y_gpu, 0).unwrap();
        // Four blocks of 256 threads cover 1,000 elements; the kernel ignores the 24 beyond them.
        let mut arguments =
            [KernelArg::F32(2.0), KernelArg::In(&x_gpu), KernelArg::Out(&mut y_gpu), KernelArg::U32(N as u32)];
        // SAFETY: the arguments are axpy's (float, const float*, float*, unsigned), and the kernel
        // touches only elements below `n`, which both buffers have.
        unsafe { axpy.launch([4, 1, 1], [256, 1, 1], &mut arguments) }.unwrap();
        let mut bytes = vec![0u8; 4 * N];
        gpu.download(&y_gpu, 0, &mut bytes).unwrap();
        let y: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert!(y.iter().enumerate().all(|(i, &v)| v == 2.0 * i as f32 + 1.0), "{:?}", &y[..4]);
        // Dynamic shared memory, which axpy does not use: 64 KiB is refused until allowed (every GPU
        // since the Volta generation has that much).
        let mut arguments =
            [KernelArg::F32(2.0), KernelArg::In(&x_gpu), KernelArg::Out(&mut y_gpu), KernelArg::U32(N as u32)];
        // SAFETY: as above; axpy declares no shared memory, so it uses none of what it is given.
        assert!(unsafe { axpy.launch_with_shared([4, 1, 1], [256, 1, 1], 65_536, &mut arguments) }.is_err());
        axpy.allow_shared(65_536).unwrap();
        // SAFETY: as above.
        unsafe { axpy.launch_with_shared([4, 1, 1], [256, 1, 1], 65_536, &mut arguments) }.unwrap();
        gpu.download(&y_gpu, 0, &mut bytes).unwrap();
        let y: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert!(y.iter().enumerate().all(|(i, &v)| v == 4.0 * i as f32 + 1.0), "{:?}", &y[..4]);
        // Back to y = 2x + 1 for the checks below.
        let y: Vec<f32> = (0..N).map(|i| 2.0 * i as f32 + 1.0).collect();
        gpu.upload(&floats(&y), &mut y_gpu, 0).unwrap();

        // Part of a buffer: y[500..] += 3 * x[0..500], through the address of element 500 of y.
        let mut arguments = [
            KernelArg::F32(3.0),
            KernelArg::InAt(&x_gpu, 0),
            KernelArg::OutAt(&mut y_gpu, 4 * 500),
            KernelArg::U32(500),
        ];
        // SAFETY: as above, with n = 500: the kernel touches elements 0..500 from each address given,
        // which are elements 0..500 of x and 500..1000 of y.
        unsafe { axpy.launch([2, 1, 1], [256, 1, 1], &mut arguments) }.unwrap();
        gpu.download(&y_gpu, 0, &mut bytes).unwrap();
        let y: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(
            (y[499], y[500], y[999]),
            (2.0 * 499.0 + 1.0, 3.0 * 0.0 + 2.0 * 500.0 + 1.0, 3.0 * 499.0 + 2.0 * 999.0 + 1.0)
        );
        // An offset beyond the buffer is refused.
        let mut arguments =
            [KernelArg::F32(1.0), KernelArg::InAt(&x_gpu, 4 * N + 4), KernelArg::Out(&mut y_gpu), KernelArg::U32(0)];
        // SAFETY: the launch is refused before anything runs.
        let refused = unsafe { axpy.launch([1, 1, 1], [1, 1, 1], &mut arguments) };
        assert!(matches!(refused, Err(Error::OutOfBounds { .. })));
    }

    /// An arena's buffers lie one after another, hold what is written to them, serve kernels, and take whole
    /// pages only for their total; given back in any order, every page returns. (The GPU's free memory is not
    /// compared: the other tests take and free memory at the same time. It was measured with a whole model's
    /// weights, 2026-11-16.)
    #[test]
    fn arena_buffers_are_packed_and_all_pages_return() {
        let Some(gpu) = gpu() else { return };
        let Some(arena) = gpu.new_arena().unwrap() else {
            eprintln!("skipped, no virtual memory functions");
            return;
        };
        // Ten buffers just over 1 MiB, which `allocate` would give 2 MiB each.
        let len = (1 << 20) + 1;
        let mut buffers: Vec<GpuBuffer> = (0..10).map(|_| arena.allocate(len).unwrap()).collect();
        let step = len.div_ceil(ARENA_ALIGN) * ARENA_ALIGN;
        let address = |b: &GpuBuffer| gpu.address(b, 0, 0).unwrap();
        for pair in buffers.windows(2) {
            assert_eq!(address(&pair[1]) - address(&pair[0]), step as u64);
        }
        assert_eq!(arena.used_bytes(), 10 * step);
        let page = arena.mapped_bytes() - arena.used_bytes();
        assert!(arena.mapped_bytes() <= 12 << 20 && page < 2 << 20, "{} bytes mapped", arena.mapped_bytes());
        // Contents, and a kernel over two of them.
        for (i, b) in buffers.iter_mut().enumerate() {
            gpu.upload(&vec![i as u8; len], b, 0).unwrap();
        }
        for (i, b) in buffers.iter().enumerate() {
            let mut back = vec![0u8; len];
            gpu.download(b, 0, &mut back).unwrap();
            assert!(back.iter().all(|&v| v == i as u8));
        }
        let module = gpu.load_module(AXPY_PTX).unwrap();
        let axpy = module.function("axpy").unwrap();
        const N: usize = 1 << 16;
        let floats = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let (mut x, mut y) = (arena.allocate(4 * N).unwrap(), arena.allocate(4 * N).unwrap());
        gpu.upload(&floats(&vec![2.0; N]), &mut x, 0).unwrap();
        gpu.upload(&floats(&vec![1.0; N]), &mut y, 0).unwrap();
        let mut arguments = [KernelArg::F32(3.0), KernelArg::In(&x), KernelArg::Out(&mut y), KernelArg::U32(N as u32)];
        // SAFETY: axpy's arguments; both buffers have N elements.
        unsafe { axpy.launch([(N / 256) as u32, 1, 1], [256, 1, 1], &mut arguments) }.unwrap();
        let mut bytes = vec![0u8; 4 * N];
        gpu.download(&y, 0, &mut bytes).unwrap();
        assert_eq!(bytes, floats(&vec![7.0; N]));
        // Given back below the top, nothing returns; the top falls past those given back below it.
        let mut upper: Vec<GpuBuffer> = buffers.drain(7..).collect();
        drop(buffers.drain(3..).collect::<Vec<_>>());
        drop(x);
        let held = arena.mapped_bytes();
        assert_eq!(arena.used_bytes(), 10 * step + 2 * (4 * N).div_ceil(ARENA_ALIGN) * ARENA_ALIGN);
        drop(y);
        assert_eq!(arena.used_bytes(), 10 * step);
        drop(upper.remove(0));
        drop(upper.remove(0));
        assert_eq!(arena.used_bytes(), 10 * step);
        drop(upper);
        assert_eq!(arena.used_bytes(), 3 * step, "the top falls past every buffer given back below it");
        assert!(arena.mapped_bytes() < held && arena.mapped_bytes() <= 4 << 20);
        // The rest, first to last: everything returns with the last.
        for b in buffers.drain(..) {
            drop(b);
        }
        assert_eq!((arena.used_bytes(), arena.mapped_bytes()), (0, 0));
        // A buffer taken again starts at the bottom.
        let again = arena.allocate(100).unwrap();
        assert_eq!(arena.used_bytes(), ARENA_ALIGN);
        drop((again, arena));
    }
}

#[cfg(test)]
mod compile_clock_tests {
    use super::*;
    use std::time::Duration;

    /// A compile under way is seen, and its time is added to the total; other tests may compile meanwhile (on a
    /// machine with a GPU), so only what holds whatever they do is checked.
    #[test]
    fn the_time_a_compile_takes_is_counted() {
        let before = compiling();
        {
            let _compiling = CompileGuard::start();
            std::thread::sleep(Duration::from_millis(30));
            let during = compiling();
            assert!(during.under_way);
            assert!(during.total >= before.total + Duration::from_millis(30), "{before:?} {during:?}");
        }
        assert!(compiling().total >= before.total + Duration::from_millis(30));
    }
}
