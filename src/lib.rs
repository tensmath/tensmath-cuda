//! # tensmath on an NVIDIA GPU
//!
//! tensmath defines the arithmetic of running a language model on the CPU, every result to the bit. This library
//! computes the same results on an NVIDIA GPU: a weight matrix lives in the GPU's memory in the format it has in its
//! model file, its products with rows of activations are computed there in either of tensmath's modes, and so are
//! the operations on rows between the products (norms, rotary positions, the activations, sums and scales).
//!
//! ```text
//!   Gpu::open(0) --> the driver (`driver`: the GPU's memory, queues, launches) --> the kernels loaded (kernels/*.ptx)
//!
//!   GpuWeights::upload(matrix bytes) --> VRAM, counted against the GPU's budget
//!
//!   one product:      activations --upload--> linear_<format> --download--> x @ W.T
//!   a caller's pass:  values stay on the GPU: rms_norm -> products -> finish -> rope -> ...
//! ```
//!
//! The library has two layers. [`driver`] is the GPU itself, through NVIDIA's driver: memory ([`GpuBuffer`]),
//! copies, queues, and kernels loaded and launched; with a [`pool`] of reused buffers and a [`budget`] that weights
//! are counted against. [`Gpu`] is that GPU with this library's kernels loaded, and computes.
//!
//! ## The results are the CPU's, bit for bit
//!
//! DECISION: the GPU kernels compute the same value as the CPU code, to the last bit: the weights of
//! the reference decoders (tensmath's `src/quant/`), the dot product and sum defined in tensmath's `dot.rs` (lanes
//! and order of additions included), and `exp` and `tanh` as tensmath's `math.rs` defines them. The
//! tests of this file and of `ops.rs` demand it for every format and every operation.
//!
//! - It keeps one definition of a model's output. A reply does not depend on where the weights
//!   were, and a user can move between CPU and GPU, or put only part of a model on the GPU, without
//!   a change in results.
//! - It makes the GPU code checkable without a second reference: every kernel has the CPU as its
//!   oracle.
//! - One exception, which no usable model meets: a result that is a NaN. The CPU carries the bits of
//!   the NaN it was computed from, and an NVIDIA GPU returns one fixed NaN for every such result.
//!   Both are NaN; a weight file with a NaN scale in it has no meaningful output on either.
//! - It costs speed. A GPU library's own matrix product (cuBLAS) adds in whatever order is fastest
//!   and works on f32 or f16 weights only; it would be several times faster for a prompt, would
//!   need the weights dequantised (four to eight times the memory), and would give other bits.
//!
//! The fast mode's products (`fast.rs`) are tensmath's fast products: the same packing of the activations and the
//! same integer products per block; from 16 tokens on, on the tensor cores, its bits too.
//!
//! ## What is here, and what is not
//!
//! - Matrix products for the formats with a kernel (the 27 that the crate's `FORMATS` lists: the floats, and
//!   ggml's block formats but the Q4_1 and Q5_1 pair, K2 and the fork-only ones); weights of another format are
//!   refused by [`GpuWeights::upload`], and their products stay with tensmath on the CPU.
//! - The operations on rows of values (`ops.rs`): RMS norms, RoPE, the gated activations, soft cap, sums, scales,
//!   the Hadamard rotation, the store of half precision values.
//! - Not here: anything a model's graph alone has (a KV cache, attention, the routing of a mixture of experts).
//!   A library built on this one loads its own kernels beside these ([`Gpu::extension`]), includes the
//!   definitions they share ([`HEADERS`]) and launches them on the same buffers.
//! - Hidden from these docs but public: the handles of this library's kernels, the exact kernels' tiling and the
//!   launch helpers, which a library built on this one uses for steps of its own beside these. They follow the
//!   kernels as they change, and may change in any release.
//! - Not here either: RoPE's cos and sin (a small table per call, computed by tensmath on the CPU: the CPU's `cos`
//!   and `sin` are not the GPU's).
//!
//! ## The kernels are in the repository, compiled
//!
//! `kernels/linear.cu` is the source and `kernels/linear/<format>.ptx` what `tools/build_cuda_kernels.sh` makes
//! of it, a file for each format: PTX, a text form that the NVIDIA driver compiles for the GPU it finds. The
//! library embeds the PTX, so neither building nor running needs a CUDA toolkit. The first line of each PTX file
//! records the hash of its source, and a test here compares the two.
//!
//! The driver compiles a file the first time it loads it on a machine, and keeps the result in a cache of its own.
//! So a format's kernels are loaded when weights of that format first arrive, not all when the GPU is opened: a
//! program's first run waits one to three seconds for each format it uses (said at the `info` log level), and
//! later runs a few milliseconds.
//!
//! ## Not covered
//!
//! - A driver older than the compiler that made the PTX refuses to load it. That compiler is
//!   CUDA 12.0 on purpose (`tools/setup_cuda_compiler.sh` says why), so drivers from 525.60
//!   (December 2022) on are fine; with an older one [`Gpu::open`] says what the driver reported.
//!   GPUs older than the RTX 20 series are not supported.
//! - More than one GPU for one matrix.
//! - A prompt's exact products reach about half of what the GPU's multiply-adds could do
//!   (`kernels/exact.cu` says what holds them), and a third of that on a GPU older than the RTX 30 series or
//!   for rows that are not whole groups of 128 values, which keep the tiled kernel of `linear.cu`.

// The README's example compiles as a doc test, so that it cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub mod budget;
pub mod driver;
mod error;
pub mod pool;

pub use budget::{Budget, Reservation};
pub use driver::{
    Compiling, Device, Event, Function, GpuBuffer, GpuInfo, HostRegistration, KernelArg, Module, Stream, compiling,
};
pub use error::{Error, Result};
use pool::{BufferPool, PooledBuffer};
use tensmath::DTypeId;
use tensmath::linear::Precision;

mod fast;
mod fp4;
mod ops;

pub use fast::Rewrite;
pub use fast::launch_products_fast;
pub use fast::{FAST_TOKENS, Packed, Packing, TILES_FROM_TOKENS};
pub use fp4::PackedFp4;
pub use ops::GpuVec;
#[doc(hidden)]
pub use ops::{BLOCK, OpsKernels, grid, need, u32_of};

/// The compiled kernels of the directory `kernels/<dir>/`, a file for each name, as a function from the name:
/// `tools/build_cuda_kernels.sh` compiles `<dir>.cu` once for each format (linear.cu's header says why).
macro_rules! ptx_by_name {
    ($dir:literal: $($name:literal),* $(,)?) => {
        |name: &str| -> Option<&'static str> {
            match name {
                $($name => Some(include_str!(concat!("../kernels/", $dir, "/", $name, ".ptx"))),)*
                _ => None,
            }
        }
    };
}

/// linear.cu's kernels of no format (the fast mode's packing kernels).
const COMMON_PTX: &str = include_str!("../kernels/linear/common.ptx");

/// The compiled kernels of the format linear.cu calls `name` (`kernels/linear/<name>.ptx`).
fn linear_ptx(name: &str) -> Option<&'static str> {
    (ptx_by_name!("linear":
        "f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "mxfp4", "q4_1", "q5_1",
        "iq4_nl", "q2_k", "q3_k", "iq4_xs", "iq3_xxs", "iq3_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m",
        "tq1_0", "tq2_0", "nvfp4", "f8", "q2_0", "q1_0"
    ))(name)
}

/// The headers the kernel sources include by name (`kernels/*.cuh`), each with its text: the definitions of the math
/// functions, half precision and the sums as tensmath defines them (`defined.cuh`), and ggml's lookup tables with
/// the decoders of the IQ formats (`iq.cuh`), and the markers of dependent launches (`griddep.cuh`, which
/// `defined.cuh` includes). A library built on this one compiles its own kernels with them, so that its sums and
/// functions are these, and counts them in the hash its compiled kernels record. In name order.
pub const HEADERS: [(&str, &str); 3] = [
    ("defined.cuh", include_str!("../kernels/defined.cuh")),
    ("griddep.cuh", include_str!("../kernels/griddep.cuh")),
    ("iq.cuh", include_str!("../kernels/iq.cuh")),
];

/// The fast mode's tensor-core products of the format `name` (`kernels/mma/<name>.ptx`, from `kernels/mma.cu`), for
/// the formats that have them, compiled for compute_80: loaded where the driver accepts them (RTX 30 series and
/// later).
fn mma_ptx(name: &str) -> Option<&'static str> {
    (ptx_by_name!("mma":
        "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "q3_k", "iq4_xs", "iq4_nl", "q2_k", "iq2_xxs", "iq2_xs",
        "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "q4_1", "q5_1", "q2_0"
    ))(name)
}

/// The fast mode's products of BF16 weights for many tokens on the tensor cores (`kernels/bf16.cu`), compiled for
/// compute_80: loaded where the driver accepts it (RTX 30 series and later).
const BF16_PTX: &str = include_str!("../kernels/bf16.ptx");

/// The exact mode's products for many tokens with float32 weights (`kernels/exact.cu`), compiled for compute_80:
/// loaded where the driver accepts them (RTX 30 series and later).
const EXACT_PTX: &str = include_str!("../kernels/exact.ptx");

/// The formats with a kernel, and the name each goes by in `linear.cu`.
const FORMATS: [(DTypeId, &str); 29] = [
    (DTypeId::Float32, "f32"),
    (DTypeId::Float16, "f16"),
    (DTypeId::Bfloat16, "bf16"),
    (DTypeId::GgmlQ4_0, "q4_0"),
    (DTypeId::GgmlQ5_0, "q5_0"),
    (DTypeId::GgmlQ8_0, "q8_0"),
    (DTypeId::GgmlQ4K, "q4_k"),
    (DTypeId::GgmlQ5K, "q5_k"),
    (DTypeId::GgmlQ6K, "q6_k"),
    (DTypeId::GgmlMxfp4, "mxfp4"),
    // Since 2026-11-17 (linear.cu, "the formats with GPU kernels since 2026-11-17"): the exact product; in the fast mode the
    // packed activations, dequantised, and the exact product, as on the CPU (tensmath's `FastCpu::Dequantised`).
    (DTypeId::GgmlQ4_1, "q4_1"),
    (DTypeId::GgmlQ5_1, "q5_1"),
    (DTypeId::GgmlIq4Nl, "iq4_nl"),
    (DTypeId::GgmlQ2K, "q2_k"),
    (DTypeId::GgmlQ3K, "q3_k"),
    (DTypeId::GgmlIq4Xs, "iq4_xs"),
    (DTypeId::GgmlIq3Xxs, "iq3_xxs"),
    (DTypeId::GgmlIq3S, "iq3_s"),
    (DTypeId::GgmlIq2Xxs, "iq2_xxs"),
    (DTypeId::GgmlIq2Xs, "iq2_xs"),
    (DTypeId::GgmlIq2S, "iq2_s"),
    (DTypeId::GgmlIq1S, "iq1_s"),
    (DTypeId::GgmlIq1M, "iq1_m"),
    (DTypeId::GgmlTq1_0, "tq1_0"),
    (DTypeId::GgmlTq2_0, "tq2_0"),
    // Since 2026-12-01 (linear.cu, `weight_nvfp4`), as the formats since 2026-11-17: Inkling-2's experts.
    (DTypeId::GgmlNvfp4, "nvfp4"),
    // Since 2026-12-04 (linear.cu, `weight_f8`): FP8 checkpoints converted with `--outtype auto` (ggml-org's
    // Qwen3.8-27B NVFP4 file holds 208 F8_E4M3 matrices beside its NVFP4 ones).
    (DTypeId::Float8E4m3fn, "f8"),
    // Since 2026-12-07 (linear.cu, `weight_q2_0`, `weight_q1_0`), as the formats since 2026-11-17: PrismML's Bonsai files.
    (DTypeId::GgmlQ2_0, "q2_0"),
    (DTypeId::GgmlQ1_0, "q1_0"),
];

/// GPU memory that is never given to weights: room for the working memory of the forward pass, and for what
/// the driver itself needs to run kernels.
///
/// DECISION: the most working memory a prompt's call is planned to take ([`WORKING_BYTES`], 384 MiB), and 128
/// MiB more. Measured at the peak of 500- and 2,000-token prompts on eight models (2026-11-16):
/// at most 301 MiB of working memory in use (the plan's estimate is 10% under it on some mixtures, more over
/// it on others), and 1 to 20 MiB taken by the driver beyond our buffers once weights are packed into the
/// arena (`Gpu::lasting`; it was 86 to 510 MiB of pages half used). The rest is margin; kept buffers that do
/// not fit are freed when needed (`Gpu::scratch`). It was 768 MiB before the arena. With 64 MiB more instead
/// (2026-11-21), GLM-4.7-Flash placed one more block's experts and its working memory could no longer be held
/// (about 100 MiB less was free than the budget counted): the exact mode generated 58 -> 45 tokens/s.
const RESERVED_BYTES: u64 = WORKING_BYTES as u64 + (128 << 20);

/// The working memory a caller's steps may take at a time, about, beside the weights: what [`Gpu::open`] keeps free
/// of weights (with a margin) and [`Gpu::hold_working_memory`] holds. A caller plans its largest calls within it.
pub const WORKING_BYTES: usize = 384 << 20;

/// Bytes kept after a matrix's weights in GPU memory, never read as weights: a kernel that reads rows 16
/// bytes at a time may read this far past the last row.
const WEIGHTS_SPARE: usize = 16;

/// How many bytes of freed staging memory the GPU keeps for the next streamed matrix: enough for the
/// largest matrices of a model, so that streaming does not allocate on every use.
const STAGING_CACHE_BYTES: usize = 2 << 30;

/// The most scratch memory kept between products for reuse.
const SCRATCH_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// `TOKENS` of linear.cu: how many rows of activations one warp multiplies a weight row with.
const TOKENS_PER_TASK: usize = 8;

/// Warps (groups of 32 threads) in one block of a launch: 8, so a block is 256 threads.
const WARPS_PER_BLOCK: usize = 8;

/// The same for `linear_quad_<format>`, whose warps take four rows each: 2, so that a block is 8 rows as
/// with the other one-token kernels. With 8 warps a small matrix (512 rows: 16 blocks) left most of the
/// GPU's multiprocessors without a block, and a forward step was slower than with `linear_one_<format>`.
const QUAD_WARPS_PER_BLOCK: usize = 2;

/// `linear_one_staged_f32` serves F32 matrices of fewer rows than this many per multiprocessor (a mixture's
/// router), whose one-token products otherwise leave each multiprocessor a warp or two waiting on loads.
const STAGED_BELOW_ROWS: usize = 8;
/// Its blocks: 128 threads, which copy a row and x into shared memory before one warp sums them.
const STAGED_THREADS: u32 = 128;
/// The most shared memory it takes (8 bytes a column: the row and x), within what every block may have.
const STAGED_MAX_BYTES: usize = 48 * 1024;

/// `linear_octo_<format>` takes eight rows to a warp, so a matrix of few rows gives the GPU too few warps
/// to keep memory busy: 1536 rows of 12,288 values took 72 us where `linear_one_q4_0` takes 55, and a
/// forward step of Qwen2.5-0.5B was 2.30 ms with it for every matrix, 2.09 from this many rows on (2.25
/// without it).
const OCTO_FROM_ROWS: usize = 2048;

/// From how many rows a one-token product of `dtype` takes `linear_quad_<format>` (four rows to a warp, a thread
/// keeping four of the 32 sums and reading whole words) rather than `linear_one_<format>` (a warp a row): with few
/// rows the first gives the GPU too few warps, as [`OCTO_FROM_ROWS`] says of the eight-row kernel.
///
/// DECISION: between the last row count where `linear_one` read as fast and the first where `linear_quad` read
/// faster, in a sweep on an RTX 5060 Ti (2026-11-19, `time_one_token_rows`, weights from memory, 512 to 4096 rows
/// of 2048 and 8192 columns). With few rows the quad kernel lost by up to two thirds (MXFP4 at 512 rows: 43 GB/s
/// against 115); from these counts on it read faster, by 18% for Q4_K at 3072 rows (283 against 240) and up to 78%
/// for IQ1_M at 4096 (119 against 67). IQ4_XS's quad kernel was faster at every size. One threshold for all formats
/// was rejected: the crossings range from under 512 rows to about 2560. The sweep's full tables are kept with the
/// project's measurements.
///
/// NVFP4's quad kernel (2026-12-12) was faster at every size, as IQ4_XS's.
///
/// Until 2026-11-19 Q4_K and Q5_K took `linear_quad` at every size. For a mixture's experts the rows are those of all
/// the chosen experts together (gpt-oss's MXFP4 experts: 11,520 and more).
fn quad_from_rows(dtype: DTypeId) -> usize {
    match dtype {
        DTypeId::GgmlIq4Xs => 0,
        DTypeId::GgmlQ4K => 768,
        DTypeId::GgmlQ5K | DTypeId::GgmlQ3K | DTypeId::GgmlIq2S => 1280,
        DTypeId::GgmlQ2K => 1536,
        DTypeId::GgmlIq3S | DTypeId::GgmlIq3Xxs | DTypeId::GgmlIq2Xs => 1792,
        DTypeId::GgmlIq2Xxs | DTypeId::GgmlMxfp4 => 2560,
        DTypeId::GgmlIq1M => 1280,
        DTypeId::GgmlIq1S | DTypeId::GgmlTq1_0 => 1536,
        DTypeId::GgmlTq2_0 => 1792,
        _ => 0,
    }
}

/// [`quad_from_rows`] for `linear_octo_<format>` (eight sums a thread, two blocks of 32 at a time): from how many
/// rows it takes over from `linear_one_<format>`.
///
/// DECISION: Q4_0's and Q5_0's [`OCTO_FROM_ROWS`]; for the formats with eight-sum kernels since 2026-11-19, measured on
/// an RTX 5060 Ti (2026-11-19, weights from memory, 2048 and 4096 rows): Q4_1 read faster with the eight-sum kernel
/// from 2048 rows (226 GB/s against 205), Q5_1 and IQ4_NL only from 4096 (Q5_1 at 2048: 196 against 230), so they
/// take it from 3072.
fn octo_from_rows(dtype: DTypeId) -> usize {
    match dtype {
        DTypeId::GgmlQ5_1 | DTypeId::GgmlIq4Nl => 3072,
        _ => OCTO_FROM_ROWS,
    }
}

/// About how many warps a large product is shared out among. A GPU of this class runs a few
/// thousand warps at a time; several times that keeps all of it busy to the end of the launch,
/// when the last tasks are being finished.
const WARPS: usize = 16_384;

/// `TILE_ROWS`, `TILE_TOKENS` and `WARPS_TILED` of linear.cu: the pairs one block of the tiled kernel
/// computes, and its warps.
const TILE_ROWS: usize = 32;
const TILE_TOKENS: usize = 16;
const WARPS_TILED: usize = 8;
/// The rows of the tiles of a mixture's runs of a few tokens (`linear_tiled_moe2_<format>`, `4`, `8`): SMALL_TILE_ROWS
/// in linear.cu.
const SMALL_TILE_ROWS: usize = 16;

/// One token uses `linear_one_<format>`, which is built for reading weights as fast as the card allows.
/// From this many tokens on, products use the tiled kernel (`linear_tiled_<format>`), which reuses
/// each decoded weight and each activation across a tile; below it, `linear_<format>`. Both give the
/// same bits. Chosen by measurement (`time_the_matrix_kernel`).
const TILED_FROM_TOKENS: usize = 4;

/// Below this many tokens (from 2), and where `linear_exact_f32` does not take them, exact products use
/// `linear_few<k>_<format>`: `linear_one_<format>`'s walk over a row with k running sums a thread, one per token,
/// k fixed when it is compiled (2, 4 or 8, the smallest that holds the tokens; more go to further warps, 8 to
/// each). `linear_<format>` kept its sums in an array indexed at run time, and `linear_tiled_<format>` stages
/// tiles for many tokens: for the 2 to 9 tokens that speculative decoding checks at once (`Session`), Llama-3.1-8B's
/// call took 58 to 67 ms against 14 for one token. The same bits: each token's sum takes the same values in
/// the same order as alone.
const FEW_TOKENS: usize = 16;

/// Columns of activations `linear_few_staged<k>_` and `linear_few_quad<k>_` stage at a time (`FEW_COLS` in
/// linear.cu): their shared memory is k times this many floats.
const FEW_COLS: usize = 1024;

/// Warps to a block of `linear_few_quad<k>_<format>` (four rows each) and of `linear_few_staged<k>_<format>` (a row
/// each): the rows that share a staging of the activations.
const FEW_QUAD_WARPS: usize = 4;
const FEW_STAGED_WARPS: usize = 8;

/// From this many tokens on, on a GPU that has `linear_exact_f32` (`exact.cu`), an exact product decodes
/// its weights to float32 once, a slab of rows at a time, and multiplies them there: the same bits as the
/// tiled kernel, which decodes each weight again for every tile of tokens. Chosen by measurement
/// (`time_the_exact_kernel`): 1.2 to 2.6 times faster from 32 tokens on, for every shape measured.
const EXACT_FROM_TOKENS: usize = 32;

/// Below EXACT_FROM_TOKENS, from 16 tokens on, `linear_exact_f32` is still faster for rows shorter than
/// this (8192 x 2048 Q4_K, 16 tokens: 173 to 130 us), and slower for rows this long, of which a slab holds
/// too few to keep the GPU busy (2048 x 8192: 155 to 203 us).
const EXACT_SHORT_ROWS: usize = 8192;

/// How many weights `linear_exact_f32` takes decoded at a time, at least: 8 MB of float32, which stays in
/// the L2 cache of the cards measured (32 MB and more) from the decoding to the products, where decoding
/// runs about twice as fast as into memory (`time_the_lane_decoders`).
const SLAB_VALUES: usize = 2 << 20;

/// At most: 16 MB, so that a slab stays in the L2 cache of the cards measured (32 MB), though rows of
/// 8,192 values then fill only 16 tiles (64 MB slabs made products of up to 64 tokens up to 2 times slower).
const SLAB_MAX_VALUES: usize = 4 << 20;

/// The fewest blocks a launch of `linear_exact_f32` should have, where the matrix has them, in rounds of the
/// blocks the GPU runs at once: four, so that the multiprocessors left idle by the last round cost little.
/// A slab takes more rows than SLAB_VALUES where it needs them for this: rows of 8,192 values and 64 tokens
/// took 3.5 times longer with 8 blocks per launch.
const EXACT_MIN_ROUNDS: usize = 4;

/// One shape of the work of `linear_exact_f32` (exact.cu): weight rows and tokens per block, threads per
/// block, stages of 128 columns in shared memory, and how many blocks a multiprocessor runs at once (by
/// their registers and shared memory, on the RTX 30 to 50 series).
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct ExactTiles {
    /// How many rows are multiplied.
    pub rows: usize,
    /// Tokens of a block.
    pub tokens: usize,
    /// Threads of a block.
    pub threads: u32,
    stages: usize,
    per_multiprocessor: usize,
}

impl ExactTiles {
    /// The dynamic shared memory of a block: `stages` stages of `rows + tokens` rows of 128 floats.
    pub fn shared_bytes(self) -> u32 {
        (4 * (self.rows + self.tokens) * 128 * self.stages) as u32
    }
}

/// `linear_exact_f32`: 32 rows by 16 tokens, 128 threads, two stages, two blocks per multiprocessor.
const EXACT_SMALL: ExactTiles = ExactTiles { rows: 32, tokens: 16, threads: 128, stages: 2, per_multiprocessor: 2 };

/// `linear_exact_f32_wide`: 32 rows by 32 tokens, 256 threads, three stages, one block per multiprocessor.
#[doc(hidden)]
pub const EXACT_WIDE: ExactTiles = ExactTiles { rows: 32, tokens: 32, threads: 256, stages: 3, per_multiprocessor: 1 };

/// The dynamic shared memory of `attention_scores_stream` (exact.cu): a tile of 32 query units and three of 16
/// keys, 128 floats each.
#[doc(hidden)]
pub const STREAM_SHARED_BYTES: u32 = 4 * (32 + 3 * 16) * 128;

/// The keys one block of `attention_scores_stream` runs through at most (`KEY_SPAN` of exact.cu).
#[doc(hidden)]
pub const STREAM_KEY_SPAN: usize = 256;

/// From this many tokens on, the wide tiles: about 10% faster (`time_the_exact_variants`), and fewer tokens
/// would leave much of a 32-token tile empty.
const EXACT_WIDE_FROM_TOKENS: usize = 128;

/// The exact products of many tokens on a GPU that takes exact.cu: its two kernels, and the GPU's
/// multiprocessors, by which launches are sized.
#[derive(Debug)]
#[doc(hidden)]
pub struct ExactKernels {
    small: Function,
    wide: Function,
    /// The scores of a prompt's attention (`attention_scores_exact`), in the shape of `wide`.
    pub attention: Function,
    /// The same for heads of at most 128 values, streamed (`attention_scores_stream`).
    pub attention_stream: Function,
    /// The GPU's multiprocessors, by which the blocks of a launch are counted.
    pub multiprocessors: usize,
}

/// The kernels of one format.
#[derive(Debug, Clone)]
struct FormatKernels {
    linear: Function,
    /// The same products for many tokens (see [`TILED_FROM_TOKENS`]).
    tiled: Function,
    /// The tiled products of a mixture's experts for many tokens, all in one launch (`linear_tiled_moe_<format>`).
    tiled_moe: Function,
    /// The same on tiles of [`SMALL_TILE_ROWS`] rows by 2, 4 and 8 tokens (`linear_tiled_moe2_<format>`, `4` and
    /// `8`), for runs of at most that many tokens.
    tiled_moe_small: [Function; 3],
    /// The same products for one token.
    one: Function,
    /// The same with four running sums to a thread (`linear_quad_<format>`), for the formats that have it
    /// (Q4_K and Q5_K).
    quad: Option<Function>,
    /// The same with eight running sums to a thread (`linear_octo_<format>`: Q4_0 and Q5_0), for rows of an
    /// even number of blocks.
    octo: Option<Function>,
    /// The same for F32 weights of few rows, through shared memory (`linear_one_staged_f32`; F32 only).
    staged: Option<Function>,
    /// One token's products with the experts it chose, all in one launch (`linear_one_moe_<format>`).
    one_moe: Function,
    /// One token's products with two or three matrices in one launch: `linear_one3_<format>`, and for the
    /// formats that have them `linear_quad3_<format>`, `linear_octo3_<format>` and `linear_fast3_<format>`
    /// (`Gpu::product_one_parts`, `Gpu::product_fast_parts`).
    one3: Function,
    quad3: Option<Function>,
    octo3: Option<Function>,
    fast3: Option<Function>,
    /// The same with four or eight running sums to a thread (`linear_quad_moe_<format>`,
    /// `linear_octo_moe_<format>`), for the formats that have them.
    quad_moe: Option<Function>,
    octo_moe: Option<Function>,
    /// The fast mode's product for one token (`linear_fast_<format>`), for the formats that have one.
    fast: Option<Function>,
    /// The same for 2 to `FAST_TOKENS - 1` tokens (`linear_fast_many_<format>`).
    fast_many: Option<Function>,
    /// The same with 2, 4 and 8 running sums to a warp (`linear_fast_few<k>_<format>`), for up to that many tokens.
    fast_few: Option<[Function; 3]>,
    /// The exact products of 2 to `FEW_TOKENS - 1` tokens, up to 2, 4 and 8 of them to a warp
    /// (`linear_few<k>_<format>`).
    few: [Function; 3],
    /// The same with the activations staged in shared memory (`linear_few_staged<k>_<format>`), where they are
    /// 16-byte aligned.
    few_staged: [Function; 3],
    /// The same read as `quad` reads, for the formats that have it (`linear_few_quad<k>_<format>`; staged too).
    few_quad: Option<[Function; 3]>,
    /// The fast product of one token with the experts it chose (`linear_fast_moe_<format>`).
    fast_moe: Option<Function>,
    /// The fast mode's tensor-core product for many tokens (`linear_mma_<format>`), where the GPU has
    /// tensor cores for 8-bit integers and the format a kernel.
    mma: Option<Function>,
    /// The same in blocks of 128 tokens, for long inputs (`linear_mma_wide_<format>`, `fast::MMA_WIDE_FROM`).
    mma_wide: Option<Function>,
    /// The same for a mixture's experts, all in one launch (`linear_mma_moe_<format>`).
    mma_moe: Option<Function>,
    /// The decoder alone: a prompt's embedding rows (`Gpu::decode_rows`), and the tests.
    decode: Function,
    /// The decoder writing whole rows in the order `linear_exact_f32` reads them (`decode_lanes_<format>`).
    decode_lanes: Function,
    /// The same row by row, each padded to whole groups of 128 values (`decode_lanes_rows_<format>`).
    decode_lanes_rows: Function,
    /// Whether `decode_lanes` takes whole blocks of 256 values per warp (the K formats) rather than 128.
    lanes_unit_is_block: bool,
}

/// The kernels of each format, loaded when the format is first asked for.
///
/// The driver compiles a file of PTX for its GPU the first time it sees it (and keeps the result in a cache of its
/// own for later runs). All the formats in one file took it a minute, which a program met as a silent wait the first
/// time it ran on a machine; a format's own files take one to three seconds, and a model holds a few formats.
///
/// DECISION: a file for each format, loaded at its first use, and not all the formats in one file loaded at
/// [`Gpu::open`]. RTX 5060 Ti, no driver cache (`CUDA_CACHE_DISABLE=1`, `tests::time_the_module_loads`,
/// 2026-12-05): the one file of 695 kernels took 49 s and the tensor-core file 12 s (0.2 s and 0.06 s from the
/// cache). Split, a format's two files take 1.0 s (F32) to 2.5 s (Q4_K; Q6_K and Q8_0 1.7 and 1.8), and the files
/// of no format 1.2 s together. A model in Q4_K and Q6_K then waits 5.5 s for these kernels the first time, and
/// one in MXFP4, Q8_0 and F32 6 s, where every model waited 61 s. All 48 files one after another take 51 s.
#[derive(Debug)]
struct FormatTable {
    device: Device,
    loaded: Mutex<HashMap<DTypeId, Arc<FormatKernels>>>,
    /// Set once the driver has refused a format's tensor-core kernels (a GPU older than the RTX 30 series refuses
    /// them all), so that they are not offered to it again for each format.
    mma_refused: std::sync::atomic::AtomicBool,
}

impl FormatTable {
    /// The name linear.cu gives `dtype`, if it has kernels.
    fn name(dtype: DTypeId) -> Option<&'static str> {
        FORMATS.iter().find(|(d, _)| *d == dtype).map(|&(_, name)| name)
    }

    /// The kernels of `dtype`, loaded now if this is its first use; `None` for a format without kernels.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses the format's kernels.
    fn get(&self, dtype: DTypeId) -> Result<Option<Arc<FormatKernels>>> {
        let Some(name) = Self::name(dtype) else { return Ok(None) };
        // One format is loaded at a time; a panic while the lock was held leaves the map as it was.
        let mut loaded = self.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(kernels) = loaded.get(&dtype) {
            return Ok(Some(Arc::clone(kernels)));
        }
        let start = std::time::Instant::now();
        let kernels = Arc::new(self.load(dtype, name)?);
        let seconds = start.elapsed().as_secs_f64();
        // A load from the driver's cache takes a few milliseconds: longer, and the driver compiled.
        if seconds > 0.5 {
            log::info!(
                "cuda:{}: the driver compiled the {name} kernels for this GPU in {seconds:.1} s (it keeps them for later runs)",
                self.device.ordinal()
            );
        }
        loaded.insert(dtype, Arc::clone(&kernels));
        Ok(Some(kernels))
    }

    /// Loads the files of `dtype`'s kernels (`name` in linear.cu) and finds each kernel in them.
    fn load(&self, dtype: DTypeId, name: &str) -> Result<FormatKernels> {
        use std::sync::atomic::Ordering::Relaxed;
        let ptx = linear_ptx(name).expect("every format of FORMATS has a file of kernels");
        let module = self.device.load_module(ptx)?;
        // A GPU older than the RTX 30 series refuses these; its fast mode then computes products of many tokens
        // exactly.
        let mma_module = match mma_ptx(name).filter(|_| !self.mma_refused.load(Relaxed)) {
            Some(ptx) => {
                let module = self.device.load_module(ptx).ok();
                self.mma_refused.store(module.is_none(), Relaxed);
                module
            }
            None => None,
        };
        let linear = module.function(&format!("linear_{name}"))?;
        let tiled = module.function(&format!("linear_tiled_{name}"))?;
        let tiled_moe = module.function(&format!("linear_tiled_moe_{name}"))?;
        let tiled_moe_small = [
            module.function(&format!("linear_tiled_moe2_{name}"))?,
            module.function(&format!("linear_tiled_moe4_{name}"))?,
            module.function(&format!("linear_tiled_moe8_{name}"))?,
        ];
        let one = module.function(&format!("linear_one_{name}"))?;
        let quad = module.function(&format!("linear_quad_{name}")).ok();
        let octo = module.function(&format!("linear_octo_{name}")).ok();
        let quad_moe = module.function(&format!("linear_quad_moe_{name}")).ok();
        let octo_moe = module.function(&format!("linear_octo_moe_{name}")).ok();
        let one_moe = module.function(&format!("linear_one_moe_{name}"))?;
        let one3 = module.function(&format!("linear_one3_{name}"))?;
        let staged = module.function(&format!("linear_one_staged_{name}")).ok();
        let quad3 = module.function(&format!("linear_quad3_{name}")).ok();
        let octo3 = module.function(&format!("linear_octo3_{name}")).ok();
        let fast3 = module.function(&format!("linear_fast3_{name}")).ok();
        let decode = module.function(&format!("decode_{name}"))?;
        let decode_lanes = module.function(&format!("decode_lanes_{name}"))?;
        let decode_lanes_rows = module.function(&format!("decode_lanes_rows_{name}"))?;
        let (fast, fast_many, fast_moe) = match fast::packing_for(dtype) {
            Some(_) => (
                Some(module.function(&format!("linear_fast_{name}"))?),
                Some(module.function(&format!("linear_fast_many_{name}"))?),
                Some(module.function(&format!("linear_fast_moe_{name}"))?),
            ),
            None => (None, None, None),
        };
        let few_of = |prefix: &str| -> Result<[Function; 3]> {
            Ok([
                module.function(&format!("{prefix}2_{name}"))?,
                module.function(&format!("{prefix}4_{name}"))?,
                module.function(&format!("{prefix}8_{name}"))?,
            ])
        };
        let few = few_of("linear_few")?;
        let few_staged = few_of("linear_few_staged")?;
        let few_quad = few_of("linear_few_quad").ok();
        let fast_few = if fast.is_some() { Some(few_of("linear_fast_few")?) } else { None };
        let (mma, mma_wide, mma_moe) = match (&mma_module, fast::packing_for(dtype)) {
            (Some(m), Some(_)) => (
                Some(m.function(&format!("linear_mma_{name}"))?),
                Some(m.function(&format!("linear_mma_wide_{name}"))?),
                Some(m.function(&format!("linear_mma_moe_{name}"))?),
            ),
            _ => (None, None, None),
        };
        Ok(FormatKernels {
            linear,
            tiled,
            tiled_moe,
            tiled_moe_small,
            one,
            quad,
            octo,
            staged,
            one_moe,
            one3,
            quad3,
            octo3,
            fast3,
            quad_moe,
            octo_moe,
            fast,
            fast_many,
            fast_few,
            few,
            few_staged,
            few_quad,
            fast_moe,
            mma,
            mma_wide,
            mma_moe,
            decode,
            decode_lanes,
            decode_lanes_rows,
            // The formats of blocks of 256 values (linear.cu's LANES_UNIT_<format>).
            lanes_unit_is_block: dtype.info().block.is_some_and(|b| b.elements == 256),
        })
    }
}

/// One NVIDIA GPU, ready to compute: the device, the loaded kernels, scratch buffers, and the budget that
/// weights are counted against.
#[derive(Debug)]
pub struct Gpu {
    device: Device,
    /// The GPU's multiprocessors (1 where the driver does not say), by which small launches are spread.
    multiprocessors: usize,
    kernels: FormatTable,
    /// Reused buffers for the activations going in and the products coming out.
    scratch: BufferPool,
    /// Working memory for streamed weights ([`GpuWeights::stage`]).
    staging: BufferPool,
    /// The most bytes `staging` may hold, cached and in use together (0: no limit): the room the caller
    /// left for it ([`Gpu::set_staging_budget`]).
    staging_budget: std::sync::atomic::AtomicUsize,
    /// What weights may take: the memory that was free when the GPU was opened, less `RESERVED_BYTES`;
    /// measured again before a caller comes back to the GPU ([`Gpu::measure_again`]).
    budget: std::sync::RwLock<Arc<Budget>>,
    /// GPU memory held for the working memory a caller's placement left room for, so that another program
    /// cannot take it while the caller runs ([`Gpu::hold_working_memory`]); given up the moment our own
    /// working memory needs the room ([`Gpu::give_up_held`]).
    held: std::sync::Mutex<Option<GpuBuffer>>,
    /// Where the memory that lasts as long as a model (its weights and vectors, [`Gpu::lasting`]) is packed,
    /// where the GPU has virtual memory functions; else each piece is an allocation of its own.
    arena: Option<driver::Arena>,
    /// The kernels of `ops.cu`.
    ops: ops::OpsKernels,
    /// The fast mode's packing kernels (`pack_q8_0`, `pack_q8_k`).
    packers: fast::Packers,
    /// The exact products of many tokens (`exact.cu`), where the GPU takes them (RTX 30 series and later).
    exact: Option<ExactKernels>,
    /// The fast mode's products of BF16 weights for many tokens (`bf16.cu`), where the GPU takes them.
    bf16_mma: Option<Function>,
    /// `pack_bf16` of the same file: the input of `bf16_mma`.
    bf16_pack: Option<Function>,
    /// The 4-bit products of NVFP4 weights (`fp4.cu`), on a GPU of compute capability 12.x that took them.
    fp4: Option<fp4::Fp4Kernels>,
    /// The compute capability, (major, minor): llama.cpp takes its chunked gated delta rule on some only
    /// (`Gpu::gated_delta`).
    pub capability: Option<(u32, u32)>,
    /// What a library built on this one keeps with the GPU ([`Gpu::extension`]).
    extensions: Extensions,
}

/// One value per type, made the first time it is asked for: the kernels of a library built on this one, which are
/// loaded once per GPU as this library's own are.
#[derive(Default)]
struct Extensions(Mutex<HashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>);

impl std::fmt::Debug for Extensions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Extensions")
    }
}

impl Gpu {
    /// The GPU `cuda:<ordinal>`, ready to compute. The first call for a device does the work (the driver loads the
    /// kernels of no format, about a second the first time on a machine); later calls return the same `Gpu`. A
    /// format's kernels are loaded when weights of that format first arrive (`FormatTable`).
    ///
    /// # Errors
    ///
    /// [`Error::Unavailable`] if there is no such device or no usable driver (the message says which);
    /// [`Error::Driver`] if the driver refuses the kernels, which a driver older than CUDA 12.0 does.
    pub fn open(ordinal: u32) -> Result<Arc<Gpu>> {
        static OPEN: OnceLock<Mutex<HashMap<u32, Arc<Gpu>>>> = OnceLock::new();
        // A panic while the lock was held leaves the map as it was: every entry in it is complete.
        let mut open = OPEN.get_or_init(Default::default).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(gpu) = open.get(&ordinal) {
            return Ok(Arc::clone(gpu));
        }
        let device = Device::open(ordinal)?;
        // The kernels of no format (the fast mode's packing); each format's are loaded at its first use
        // (`FormatTable`).
        let module = device.load_module(COMMON_PTX)?;
        // A GPU older than the RTX 30 series refuses this module: its fast mode multiplies BF16 weights with the
        // exact kernels.
        let (bf16_mma, bf16_pack) = match device.load_module(BF16_PTX).ok() {
            Some(m) => (Some(m.function("linear_bf16_mma")?), Some(m.function("pack_bf16")?)),
            None => (None, None),
        };
        // The same for this one: an older GPU computes products of many tokens with the tiled kernel.
        let exact = match device.load_module(EXACT_PTX).ok() {
            Some(m) => {
                let (small, wide) = (m.function("linear_exact_f32")?, m.function("linear_exact_f32_wide")?);
                let attention = m.function("attention_scores_exact")?;
                small.allow_shared(EXACT_SMALL.shared_bytes())?;
                wide.allow_shared(EXACT_WIDE.shared_bytes())?;
                attention.allow_shared(EXACT_WIDE.shared_bytes())?;
                let attention_stream = m.function("attention_scores_stream")?;
                attention_stream.allow_shared(STREAM_SHARED_BYTES)?;
                let multiprocessors = device.info().multiprocessors.unwrap_or(1).max(1) as usize;
                Some(ExactKernels { small, wide, attention, attention_stream, multiprocessors })
            }
            None => None,
        };
        let free = device.info().free_bytes.unwrap_or(0);
        let budget = std::sync::RwLock::new(Budget::new(ordinal, free.saturating_sub(RESERVED_BYTES)));
        log::debug!(
            "cuda:{ordinal} ({}): {} MiB free, {} MiB of it for weights and the cache, {} MiB left for working memory",
            device.info().name,
            free >> 20,
            free.saturating_sub(RESERVED_BYTES) >> 20,
            RESERVED_BYTES.min(free) >> 20
        );
        // DECISION: weights in one arena (`driver::Arena`). `cuMemAlloc` gives each allocation over 1 MiB
        // whole pages of 2 MiB, so a matrix of its own lost about 1 MiB: 200 to 470 MiB a model, unseen by the
        // budget (it counts bytes). A GPU without the arena keeps the allocations of their own.
        let arena = device.new_arena().ok().flatten();
        let scratch = BufferPool::new(device.clone(), SCRATCH_CACHE_BYTES);
        let held = std::sync::Mutex::new(None);
        let staging = BufferPool::new(device.clone(), STAGING_CACHE_BYTES);
        let ops = ops::OpsKernels::load(&device)?;
        let packers = fast::Packers::load(&module)?;
        let multiprocessors = device.info().multiprocessors.unwrap_or(1).max(1) as usize;
        let capability = device.info().compute_capability;
        let fp4 = fp4::Fp4Kernels::load(|| device.load_module(fp4::FP4_PTX), capability);
        let kernels =
            FormatTable { device: device.clone(), loaded: Default::default(), mma_refused: Default::default() };
        let gpu = Arc::new(Gpu {
            device,
            multiprocessors,
            kernels,
            scratch,
            staging,
            staging_budget: Default::default(),
            budget,
            held,
            arena,
            ops,
            packers,
            exact,
            bf16_mma,
            bf16_pack,
            fp4,
            capability,
            extensions: Extensions::default(),
        });
        open.insert(ordinal, Arc::clone(&gpu));
        Ok(gpu)
    }

    /// What a library built on this one keeps with this GPU, one value per type: the value made before, or the one
    /// `make` makes now (the library's own kernels, loaded with [`Device::load_module`]).
    ///
    /// # Errors
    ///
    /// Those of `make`.
    ///
    /// # Panics
    ///
    /// Never: a value is kept under its own type, so it is of that type when found.
    pub fn extension<T: Send + Sync + 'static>(&self, make: impl FnOnce(&Gpu) -> Result<T>) -> Result<Arc<T>> {
        // A panic in `make` leaves the map as it was: every entry in it is complete.
        let mut held = self.extensions.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = std::any::TypeId::of::<T>();
        if let Some(value) = held.get(&key) {
            return Ok(Arc::clone(value).downcast::<T>().expect("an extension is kept under its own type"));
        }
        let made = Arc::new(make(self)?);
        held.insert(key, Arc::clone(&made) as Arc<dyn std::any::Any + Send + Sync>);
        Ok(made)
    }

    /// The kernels of `ops.cu`, for a step that launches one of them in a shape of its own.
    #[doc(hidden)]
    pub fn ops(&self) -> &OpsKernels {
        &self.ops
    }

    /// The exact products' kernels of many tokens (`exact.cu`), where the GPU takes them: a prompt's attention scores
    /// are two of them.
    #[doc(hidden)]
    pub fn exact(&self) -> Option<&ExactKernels> {
        self.exact.as_ref()
    }

    /// The GPU's multiprocessors (1 where the driver does not say).
    pub fn multiprocessors(&self) -> usize {
        self.multiprocessors
    }

    /// Gives the buffers kept for reuse (working memory and staging) back to the driver.
    pub fn trim_pools(&self) {
        self.scratch.trim();
        self.staging.trim();
    }

    /// The GPU's number: `cuda:<ordinal>`.
    pub fn ordinal(&self) -> u32 {
        self.device.ordinal()
    }

    /// The GPU's name and memory as the driver reports them now.
    pub fn info(&self) -> GpuInfo {
        self.device.info()
    }

    /// What this program holds on the GPU now, in bytes: the lasting memory counted against its budget (weights,
    /// caches and the GPU pass's small tensors, of every caller on it), the working memory held for later
    /// ([`Gpu::hold_working_memory`]), and the scratch and staging pools' buffers, in use and kept for reuse.
    pub fn usage(&self) -> (u64, u64, u64) {
        let lasting = self.budget().reserved();
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |b| b.len() as u64);
        let pools: usize =
            [self.scratch.stats(), self.staging.stats()].iter().map(|s| s.cached_bytes + s.in_use_bytes).sum();
        (lasting, held, pools as u64)
    }

    /// Gives the memory the scratch and staging pools keep for reuse back to the driver; buffers in use are not
    /// touched. A `Gpu` lives as long as the process (`Gpu::open` shares one), so without this a caller's
    /// working memory, up to 256 MiB of scratch and 2 GiB of streamed copies, stayed held after it was dropped,
    /// and the next caller was placed by a driver that had that much less free. A caller calls it
    /// when it is dropped.
    pub fn release_cached(&self) {
        self.staging.trim();
        self.scratch.trim();
        self.give_up_held();
    }

    /// Holds the GPU memory the caller's working memory is planned to take
    /// ([`WORKING_BYTES`], and the room left for streamed copies, [`Gpu::set_staging_budget`]),
    /// less what the pools already keep for it, so that another program cannot take that memory while the
    /// caller runs. Our own working memory gets it back the moment it needs the room (`Gpu::scratch` and the
    /// staging copies give it up before asking the driver again). A caller holds it when it starts and again
    /// after each piece of work; where the memory is no longer free, it holds what it can, and says so at info level.
    /// A caller sharing the GPU with programs that should get that memory does not call it.
    ///
    /// DECISION: held as one allocation beside the pools rather than by allocating the pools' buffers in
    /// advance: the buffers a prompt needs depend on the prompt, and the pools keep what they use anyway.
    pub fn hold_working_memory(&self) {
        let planned = WORKING_BYTES + self.staging_budget.load(std::sync::atomic::Ordering::Relaxed);
        let kept = self.scratch.stats().cached_bytes + self.staging.stats().cached_bytes;
        let want = planned.saturating_sub(kept);
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_some_and(|b| b.len() >= want) || want < (16 << 20) {
            return;
        }
        *held = None;
        match self.device.allocate(want) {
            Ok(buffer) => {
                log::debug!("holding {} MiB of cuda:{} for working memory", want >> 20, self.ordinal());
                *held = Some(buffer);
            }
            Err(error) => log::info!(
                "could not hold {} MiB of cuda:{} for working memory ({error}): another program may be using the \
                 GPU's memory; working memory is asked for as it is needed",
                want >> 20,
                self.ordinal()
            ),
        }
    }

    /// Gives up the memory [`Gpu::hold_working_memory`] held, for our own working memory to take; whether there
    /// was any.
    pub fn give_up_held(&self) -> bool {
        let given = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(buffer) = &given {
            log::debug!("gave up the {} MiB held for working memory, for working memory", buffer.len() >> 20);
        }
        given.is_some()
    }

    /// Keeps the staging pool, its kept copies and those in use together, within `bytes`: the room the caller
    /// left for streamed matrices' copies. 0 lifts the limit.
    pub fn set_staging_budget(&self, bytes: u64) {
        self.staging_budget.store(bytes as usize, std::sync::atomic::Ordering::Relaxed);
    }

    /// Working memory for a streamed matrix's copy. The staging pool keeps freed copies by size class, and
    /// the copies of a model's matrices are of a few sizes: kept, they could fill the room the caller left
    /// for staging before another size needs it. So a request that would take the pool past its budget
    /// ([`Gpu::set_staging_budget`]) first frees the kept copies; and when the GPU is out of memory all the
    /// same (another program took memory, or no budget was set), the request is made once more after that.
    /// Freeing waits for the GPU's queued work, so no kernel still reads them.
    fn take_staging(&self, len: usize) -> Result<PooledBuffer> {
        let budget = self.staging_budget.load(std::sync::atomic::Ordering::Relaxed);
        let stats = self.staging.stats();
        if budget > 0 && stats.cached_bytes + stats.in_use_bytes + pool::size_class(len) > budget {
            self.staging.trim();
        }
        match self.staging.take(len) {
            Err(Error::OutOfMemory { .. }) => {
                // The memory held for working memory is ours to take first, then the kept copies'.
                if self.give_up_held()
                    && let Ok(buffer) = self.staging.take(len)
                {
                    return Ok(buffer);
                }
                log::debug!("out of GPU memory for a streamed copy of {} MiB: freeing the kept copies", len >> 20);
                self.staging.trim();
                self.staging.take(len)
            }
            other => other,
        }
    }

    /// The device: memory of its own, streams, events, page-locking host memory, and loading kernels.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// GPU memory for something that lasts as long as the model: weights, vectors. Packed into the arena where
    /// there is one; the budget counts [`Gpu::lasting_bytes`] for it.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU has no room left, [`Error::Driver`] if the driver fails.
    pub fn lasting(&self, len: usize) -> Result<GpuBuffer> {
        match &self.arena {
            Some(arena) => arena.allocate(len),
            None => self.device.allocate(len),
        }
    }

    /// The GPU memory [`Gpu::lasting`] takes for `len` bytes: `len` up to the arena's alignment; without the
    /// arena, the driver's own rounding (whole pages of 2 MiB over 1 MiB, measured; smaller ones share pages).
    pub fn lasting_bytes(&self, len: usize) -> u64 {
        let align = driver::ARENA_ALIGN;
        let bytes = if self.arena.is_some() || len <= 1 << 20 {
            len.div_ceil(align) * align
        } else {
            len.div_ceil(2 << 20) * (2 << 20)
        };
        bytes as u64
    }

    /// How many bytes of weights can still be placed on this GPU.
    pub fn available_for_weights(&self) -> u64 {
        self.budget().available()
    }

    /// The budget weights are counted against now.
    pub fn budget(&self) -> Arc<Budget> {
        Arc::clone(&self.budget.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Measures the free memory again, for a caller coming back to the GPU after another program took its memory:
    /// weights may then take what is free now less `RESERVED_BYTES` and `margin`. What is already placed keeps its
    /// reservations (it is not in the free memory either).
    pub fn measure_again(&self, margin: u64) -> u64 {
        let free = self.device.info().free_bytes.unwrap_or(0);
        let limit = free.saturating_sub(RESERVED_BYTES).saturating_sub(margin);
        *self.budget.write().unwrap_or_else(|e| e.into_inner()) = Budget::new(self.ordinal(), limit);
        log::debug!(
            "cuda:{}: {} MiB free now; {} MiB of it for weights and the cache (a margin of {} MiB kept free)",
            self.ordinal(),
            free >> 20,
            limit >> 20,
            margin >> 20
        );
        free
    }

    /// Whether weights of `dtype` have a kernel here.
    pub fn supports(&self, dtype: DTypeId) -> bool {
        FormatTable::name(dtype).is_some()
    }
}

/// The bytes of f32 values, as they are in memory. The kernels read little-endian floats, which is
/// what every machine with an NVIDIA GPU has; the build refuses any other.
#[doc(hidden)]
pub fn f32_bytes(values: &[f32]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little"), "the GPU kernels exchange little-endian f32 with the host") };
    // SAFETY: f32 has no padding and every byte of it may be read as u8; the slice covers exactly
    // the memory of `values`, for the same lifetime, and u8 has no alignment requirement.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

/// The same view for writing: any bytes written are valid f32 values.
#[doc(hidden)]
pub fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: as for `f32_bytes`; and every bit pattern is a valid f32, so writing arbitrary bytes
    // through the view leaves `values` valid.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

/// A weight matrix in GPU memory, in its stored format: resident (placed when the model was loaded,
/// [`GpuWeights::upload`]) or staged (copied in for one use from CPU memory, [`GpuWeights::stage`]). The
/// kernels read both the same way.
#[derive(Debug)]
pub struct GpuWeights {
    gpu: Arc<Gpu>,
    buffer: WeightsMemory,
    kernels: Arc<FormatKernels>,
    /// The format of the weights.
    dtype: DTypeId,
    /// Bytes of the weights: the buffer holds WEIGHTS_SPARE more.
    len: usize,
    /// Bytes of one row.
    row_bytes: usize,
    /// Values of one row.
    cols: usize,
    /// Holds resident bytes against the GPU's budget until these weights are dropped; staged weights
    /// borrow working memory instead, which goes back to [`Gpu`]'s staging pool when they are dropped.
    _reservation: Option<Reservation>,
}

/// One matrix of a one-token product of several matrices in one launch ([`Gpu::product_one_parts`],
/// [`Gpu::product_fast_parts`]): rows `first_row ..` of `weights`, written to `dst` from element `dst_at`
/// with, when `affine`, `v * scale + b` (b the bias of the row, 0 without one), as a single launch writes them.
pub struct OnePart<'a> {
    /// The matrix.
    pub weights: &'a GpuWeights,
    /// The first of its rows multiplied.
    pub first_row: usize,
    /// How many rows are multiplied.
    pub rows: usize,
    /// Where the products go.
    pub dst: &'a mut GpuBuffer,
    /// The element of `dst` the first product goes to.
    pub dst_at: usize,
    /// The bias of each row, added when `affine`.
    pub bias: Option<&'a ops::GpuVec>,
    /// Whether each product becomes `v * scale + b`.
    pub affine: bool,
    /// The scale of the affine step.
    pub scale: f32,
}

impl OnePart<'_> {
    /// Checks the ranges as the single launches do; the arguments of this part in the merged kernels
    /// (`w, first_row, y, rows, bias, affine, has_bias, scale`), `fallback` standing in for an absent bias.
    fn arguments<'b>(&'b mut self, fallback: &'b GpuBuffer) -> Result<[KernelArg<'b>; 8]> {
        let total_rows = self.weights.total_rows();
        if self.first_row + self.rows > total_rows {
            return Err(Error::Unsupported {
                detail: format!("rows {}..{} of a matrix of {total_rows}", self.first_row, self.first_row + self.rows),
            });
        }
        self.dst.check_range(4 * self.dst_at, 4 * self.rows)?;
        if let Some(bias) = self.bias {
            assert!(bias.len() >= self.first_row + self.rows, "a bias value per output");
        }
        Ok([
            KernelArg::In(self.weights.memory()),
            KernelArg::U64(self.first_row as u64),
            KernelArg::OutAt(self.dst, 4 * self.dst_at),
            KernelArg::U32(ops::u32_of(self.rows)?),
            KernelArg::In(self.bias.map_or(fallback, |b| b.buffer())),
            KernelArg::U32(u32::from(self.affine)),
            KernelArg::U32(u32::from(self.bias.is_some())),
            KernelArg::F32(self.scale),
        ])
    }
}

/// The arguments of the merged kernels for `parts` (two or three), the third repeated as a part of no rows
/// when there are two: the grid has a block row per given part only, so it never runs.
fn parts_arguments<'b>(parts: &'b mut [OnePart<'_>], fallback: &'b GpuBuffer) -> Result<Vec<KernelArg<'b>>> {
    let mut all = Vec::with_capacity(24);
    for part in parts.iter_mut() {
        all.extend(part.arguments(fallback)?);
    }
    while all.len() < 24 {
        all.extend([
            KernelArg::In(fallback),
            KernelArg::U64(0),
            KernelArg::In(fallback),
            KernelArg::U32(0),
            KernelArg::In(fallback),
            KernelArg::U32(0),
            KernelArg::U32(0),
            KernelArg::F32(1.0),
        ]);
    }
    Ok(all)
}

/// Whether `parts` can share a merged launch: two or three, of one format and width.
fn parts_mergeable(parts: &[OnePart<'_>]) -> bool {
    let first = parts.first().map(|p| p.weights);
    (2..=3).contains(&parts.len())
        && first.is_some_and(|f| parts.iter().all(|p| p.weights.dtype == f.dtype && p.weights.cols == f.cols))
        && parts.iter().all(|p| p.rows > 0)
}

/// Weights on the GPU for one use: borrowed when resident, owned when
/// copied in for this use. Either reads as [`GpuWeights`].
#[derive(Debug)]
pub enum OnGpu<'a> {
    /// The copy placed when the model was loaded.
    Resident(&'a GpuWeights),
    /// A copy made for this use, freed when dropped.
    Staged(GpuWeights),
    /// A copy queued ahead of this use on a second stream; see [`Prefetched`].
    Prefetched(Prefetched),
}

/// Streamed weights copied in ahead of their use on a second stream (`copies`). Their GPU memory goes back
/// to the staging pool when this is dropped, where the next copy on `copies` may take it: so the drop first
/// makes `copies` wait for the kernels queued so far, the ones that read these weights among them.
#[derive(Debug)]
pub struct Prefetched {
    /// The weights, in working memory.
    pub weights: GpuWeights,
    /// The stream their copy was queued on.
    pub copies: Arc<Stream>,
}

impl Drop for Prefetched {
    fn drop(&mut self) {
        let device = &self.weights.gpu.device;
        let ordered = device.new_event().and_then(|done| {
            device.default_stream().record(&done)?;
            self.copies.wait(&done)
        });
        if ordered.is_err() {
            // Without an event, waiting for everything queued gives the same guarantee.
            let _ = device.synchronize();
        }
    }
}

impl std::ops::Deref for OnGpu<'_> {
    type Target = GpuWeights;
    fn deref(&self) -> &GpuWeights {
        match self {
            OnGpu::Resident(weights) => weights,
            OnGpu::Staged(weights) => weights,
            OnGpu::Prefetched(prefetched) => &prefetched.weights,
        }
    }
}

/// Where the bytes of [`GpuWeights`] are.
#[derive(Debug)]
enum WeightsMemory {
    /// GPU memory of their own, for the life of the model.
    Resident(GpuBuffer),
    /// Working memory of the staging pool, for one use.
    Staged(PooledBuffer),
}

impl WeightsMemory {
    fn get(&self) -> &GpuBuffer {
        match self {
            WeightsMemory::Resident(buffer) => buffer,
            WeightsMemory::Staged(pooled) => pooled.buffer(),
        }
    }
}

impl GpuWeights {
    /// Copies a matrix to the GPU: `bytes` is whole rows of `row_bytes` bytes, each `cols` values of
    /// `dtype`.
    ///
    /// Returns `None`, and copies nothing, when the weights cannot go there and should stay on the
    /// CPU: the format has no kernel, or the GPU's budget for weights is used up.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver fails otherwise.
    pub fn upload(gpu: &Arc<Gpu>, dtype: DTypeId, bytes: &[u8], row_bytes: usize, cols: usize) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        // The kernels find weight i of a row by the format's block size alone, so a row must be
        // exactly its values: the same test the CPU's fast path makes.
        let whole_rows = row_bytes > 0 && bytes.len().is_multiple_of(row_bytes);
        if !whole_rows || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        // WEIGHTS_SPARE bytes more than the weights, so that a kernel may read whole 16-byte lines to the
        // end of the last row (`bytes_wide` in mma.cu).
        let Ok(reservation) = gpu.budget().try_reserve(gpu.lasting_bytes(bytes.len() + WEIGHTS_SPARE)) else {
            return Ok(None);
        };
        let mut buffer = match gpu.lasting(bytes.len() + WEIGHTS_SPARE) {
            Ok(buffer) => buffer,
            // The budget is an estimate made when the GPU was opened; another program may have
            // taken memory since. That is "does not fit", like the budget.
            Err(Error::OutOfMemory { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        gpu.device.upload(bytes, &mut buffer, 0)?;
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Resident(buffer),
            len: bytes.len(),
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: Some(reservation),
        }))
    }

    /// Resident weights of `rows` rows of `cols` values of `dtype` whose contents are not yet set: memory a caller
    /// fills a run of rows at a time ([`GpuWeights::fill_rows`], [`GpuWeights::fill_rows_async`]) and may fill again,
    /// for a store of a mixture's experts chosen as a reply goes (a slot an expert). Within the budget for weights,
    /// as [`GpuWeights::upload`]'s. A kernel may read rows before they are filled: what it computes from them is
    /// undefined values, never an error.
    ///
    /// Returns `None` where `upload` would: the format has no kernel here, its rows are not whole blocks, or the
    /// budget has no room.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver fails otherwise.
    pub fn reserve(gpu: &Arc<Gpu>, dtype: DTypeId, row_bytes: usize, cols: usize, rows: usize) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        if row_bytes == 0 || rows == 0 || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        let len = rows * row_bytes;
        let Ok(reservation) = gpu.budget().try_reserve(gpu.lasting_bytes(len + WEIGHTS_SPARE)) else {
            return Ok(None);
        };
        let buffer = match gpu.lasting(len + WEIGHTS_SPARE) {
            Ok(buffer) => buffer,
            Err(Error::OutOfMemory { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Resident(buffer),
            len,
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: Some(reservation),
        }))
    }

    /// Where `bytes` (whole rows) go when they become rows `first_row ..` of these resident weights.
    fn rows_range(&mut self, first_row: usize, bytes: &[u8]) -> Result<(&mut GpuBuffer, usize)> {
        let at = first_row * self.row_bytes;
        let fits = bytes.len().is_multiple_of(self.row_bytes) && at + bytes.len() <= self.len;
        match &mut self.buffer {
            WeightsMemory::Resident(buffer) if fits => Ok((buffer, at)),
            _ => Err(Error::OutOfBounds { offset: at, len: bytes.len(), size: self.len }),
        }
    }

    /// Copies `bytes` (whole rows) over rows `first_row ..` of resident weights; done when this returns.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if the rows are not whole or not inside the weights, or the weights are a staged copy;
    /// [`Error::Driver`] if the driver fails.
    pub fn fill_rows(&mut self, first_row: usize, bytes: &[u8]) -> Result<()> {
        let device = self.gpu.device.clone();
        let (buffer, at) = self.rows_range(first_row, bytes)?;
        device.upload(bytes, buffer, at)
    }

    /// [`GpuWeights::fill_rows`] with the copy queued on `stream`: a kernel that reads the rows must wait for an
    /// event recorded on `stream` after this call.
    ///
    /// # Errors
    ///
    /// As for `fill_rows`.
    ///
    /// # Safety
    ///
    /// `bytes` must stay valid and unchanged until the copy has run ([`Device::upload_async`]).
    pub unsafe fn fill_rows_async(&mut self, first_row: usize, bytes: &[u8], stream: &Stream) -> Result<()> {
        let device = self.gpu.device.clone();
        let (buffer, at) = self.rows_range(first_row, bytes)?;
        // SAFETY: the caller keeps `bytes` until the stream has run the copy.
        unsafe { device.upload_async(bytes, buffer, at, stream) }
    }

    /// Copies a matrix that stays in CPU memory to the GPU for one use (a streamed matrix): as [`GpuWeights::upload`], but into working memory of the GPU's
    /// staging pool, outside the budget for weights, which is given back when the result is dropped. The
    /// copy has finished when this returns.
    ///
    /// Returns `None` where `upload` would: the format has no kernel here, or its rows are not whole blocks.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU has no room for the copy; [`Error::Driver`] if the driver fails.
    pub fn stage(gpu: &Arc<Gpu>, dtype: DTypeId, bytes: &[u8], row_bytes: usize, cols: usize) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        let whole_rows = row_bytes > 0 && bytes.len().is_multiple_of(row_bytes);
        if !whole_rows || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        let mut pooled = gpu.take_staging(bytes.len() + WEIGHTS_SPARE)?;
        gpu.device.upload(bytes, pooled.buffer_mut(), 0)?;
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Staged(pooled),
            len: bytes.len(),
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: None,
        }))
    }

    /// [`GpuWeights::stage`] with the copy queued on `stream` instead of finished on return: the kernels that
    /// read the result must wait for an event recorded on `stream` after this call.
    ///
    /// # Errors
    ///
    /// As for `stage`.
    ///
    /// # Safety
    ///
    /// `bytes` must stay valid and unchanged until `stream` has run the copy.
    pub unsafe fn stage_async(
        gpu: &Arc<Gpu>,
        dtype: DTypeId,
        bytes: &[u8],
        row_bytes: usize,
        cols: usize,
        stream: &Stream,
    ) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        let whole_rows = row_bytes > 0 && bytes.len().is_multiple_of(row_bytes);
        if !whole_rows || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        let mut pooled = gpu.take_staging(bytes.len() + WEIGHTS_SPARE)?;
        // SAFETY: the caller keeps `bytes` until the stream has run the copy.
        unsafe { gpu.device.upload_async(bytes, pooled.buffer_mut(), 0, stream) }?;
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Staged(pooled),
            len: bytes.len(),
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: None,
        }))
    }

    /// [`GpuWeights::stage`] of several runs of rows, laid one after another: the weights are `runs`' rows in
    /// order, as if they were one matrix (the experts of a mixture that a store on the GPU does not hold, from
    /// wherever they lie in the tensor). The copies have finished when this returns.
    ///
    /// # Errors
    ///
    /// As for `stage`.
    pub fn stage_runs(
        gpu: &Arc<Gpu>,
        dtype: DTypeId,
        runs: &[&[u8]],
        row_bytes: usize,
        cols: usize,
    ) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        let whole_rows = row_bytes > 0 && runs.iter().all(|r| r.len().is_multiple_of(row_bytes));
        if !whole_rows || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        let len: usize = runs.iter().map(|r| r.len()).sum();
        let mut pooled = gpu.take_staging(len + WEIGHTS_SPARE)?;
        let mut at = 0;
        for run in runs {
            gpu.device.upload(run, pooled.buffer_mut(), at)?;
            at += run.len();
        }
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Staged(pooled),
            len,
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: None,
        }))
    }

    /// [`GpuWeights::stage_runs`] with the copies queued on `stream`: the kernels that read the result must wait for
    /// an event recorded on `stream` after this call.
    ///
    /// # Errors
    ///
    /// As for `stage`.
    ///
    /// # Safety
    ///
    /// Every run must stay valid and unchanged until `stream` has run its copy.
    pub unsafe fn stage_runs_async(
        gpu: &Arc<Gpu>,
        dtype: DTypeId,
        runs: &[&[u8]],
        row_bytes: usize,
        cols: usize,
        stream: &Stream,
    ) -> Result<Option<Self>> {
        let Some(kernels) = gpu.kernels.get(dtype)? else { return Ok(None) };
        let whole_rows = row_bytes > 0 && runs.iter().all(|r| r.len().is_multiple_of(row_bytes));
        if !whole_rows || tensmath::quant::value_count(dtype, row_bytes) != Some(cols) {
            return Ok(None);
        }
        let len: usize = runs.iter().map(|r| r.len()).sum();
        let mut pooled = gpu.take_staging(len + WEIGHTS_SPARE)?;
        let mut at = 0;
        for run in runs {
            // SAFETY: the caller keeps `run` until the stream has run the copy.
            unsafe { gpu.device.upload_async(run, pooled.buffer_mut(), at, stream) }?;
            at += run.len();
        }
        Ok(Some(GpuWeights {
            gpu: Arc::clone(gpu),
            buffer: WeightsMemory::Staged(pooled),
            len,
            kernels,
            dtype,
            row_bytes,
            cols,
            _reservation: None,
        }))
    }

    /// The GPU memory holding the weights, for a kernel's arguments.
    pub fn memory(&self) -> &GpuBuffer {
        self.buffer.get()
    }

    /// The GPU the weights are on: `cuda:<ordinal>`.
    pub fn ordinal(&self) -> u32 {
        self.gpu.ordinal()
    }

    /// The GPU the weights are on.
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// Values per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes of GPU memory these weights take.
    pub fn bytes(&self) -> usize {
        self.buffer.get().len()
    }

    /// `GpuWeights::one_token_kernel` for the experts a token chose (`slots` of them, `rows` rows each,
    /// their activations `x_step` floats apart from element `x_at`): the kernel, its blocks along the rows
    /// (the grid's other side is the slots) and their threads.
    #[doc(hidden)]
    pub fn one_token_moe_kernel(&self, x_at: usize, x_step: usize, rows: usize, slots: usize) -> (&Function, u32, u32) {
        let aligned = x_at.is_multiple_of(4) && x_step.is_multiple_of(4);
        match (&self.kernels.quad_moe, &self.kernels.octo_moe) {
            (Some(quad), _) if aligned && rows * slots >= quad_from_rows(self.dtype) => {
                (quad, rows.div_ceil(4 * QUAD_WARPS_PER_BLOCK) as u32, 32 * QUAD_WARPS_PER_BLOCK as u32)
            }
            (_, Some(octo))
                if aligned && self.cols.is_multiple_of(64) && rows * slots >= octo_from_rows(self.dtype) =>
            {
                (octo, rows.div_ceil(8 * QUAD_WARPS_PER_BLOCK) as u32, 32 * QUAD_WARPS_PER_BLOCK as u32)
            }
            _ => (&self.kernels.one_moe, rows.div_ceil(WARPS_PER_BLOCK) as u32, 32 * WARPS_PER_BLOCK as u32),
        }
    }

    /// The rows of the matrix.
    pub fn total_rows(&self) -> usize {
        self.len / self.row_bytes
    }

    /// The kernel for the products of `rows` rows with one token whose activations start at element `x_at`
    /// of a buffer, the blocks to launch it with and their threads: `linear_quad_<format>` (a warp for
    /// every four rows) or `linear_octo_<format>` (a warp for every eight rows, for rows of an even number of
    /// blocks and at least OCTO_FROM_ROWS of them) where the format has one and the activations are 16-byte
    /// aligned, as their loads of four need; `linear_one_<format>` (a warp for every row) otherwise. All
    /// take the same arguments and give the same bits.
    fn one_token_kernel(&self, x_at: usize, rows: usize) -> (&Function, u32, u32, u32) {
        let aligned = x_at.is_multiple_of(4);
        // F32 weights of fewer rows than STAGED_BELOW_ROWS warps' worth per multiprocessor: the staged kernel.
        let staged_bytes = 8 * self.cols;
        if let Some(staged) = &self.kernels.staged
            && rows < STAGED_BELOW_ROWS * self.gpu.multiprocessors
            && staged_bytes <= STAGED_MAX_BYTES
        {
            return (staged, rows as u32, STAGED_THREADS, staged_bytes as u32);
        }
        match (&self.kernels.quad, &self.kernels.octo) {
            (Some(quad), _) if aligned && rows >= quad_from_rows(self.dtype) => {
                (quad, rows.div_ceil(4 * QUAD_WARPS_PER_BLOCK) as u32, 32 * QUAD_WARPS_PER_BLOCK as u32, 0)
            }
            (_, Some(octo)) if aligned && self.cols.is_multiple_of(64) && rows >= octo_from_rows(self.dtype) => {
                (octo, rows.div_ceil(8 * QUAD_WARPS_PER_BLOCK) as u32, 32 * QUAD_WARPS_PER_BLOCK as u32, 0)
            }
            _ => (&self.kernels.one, rows.div_ceil(WARPS_PER_BLOCK) as u32, 32 * WARPS_PER_BLOCK as u32, 0),
        }
    }

    /// The products of rows `first_row .. first_row + rows` with each of the `n` rows of `x`, in the
    /// layout of the CPU's `products`: the `n` values of a weight row together, row after row. In the
    /// exact mode each value is the bits of [`tensmath::dot::dot`] of the dequantised row and the
    /// token row; in the fast mode it is tensmath's fast product (`fast::launch_products_fast`).
    ///
    /// # Errors
    ///
    /// As for [`products_of`].
    pub fn products(
        &self,
        first_row: usize,
        rows: usize,
        x: &[f32],
        n: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        products_of(&[(self, first_row, rows)], x, n, precision)
    }
}

/// The products of several matrices with the same `x`: for each `(weights, first_row, rows)` of
/// `parts` in turn, what [`GpuWeights::products`] returns, one after the other in one vector.
///
/// The parts must be on one GPU and have the same number of columns. Doing them together is for
/// speed only: the activations are copied to the GPU once and the results copied back once. Each
/// copy costs tens of microseconds whatever its size (most of all on a virtualised GPU), which for
/// one token is more than the product itself.
///
/// # Errors
///
/// [`Error::OutOfMemory`] if the GPU runs out of memory for the activations, [`Error::Driver`] if the driver
/// reports a failure, and [`Error::Unsupported`] for a call that does not fit the matrices.
pub fn products_of(
    parts: &[(&GpuWeights, usize, usize)],
    x: &[f32],
    n: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    let Some(&(first, _, _)) = parts.first() else { return Ok(Vec::new()) };
    let gpu = &first.gpu;
    let outputs: usize = parts.iter().map(|&(_, _, rows)| rows * n).sum();
    let mut products = vec![0.0f32; outputs];
    if outputs == 0 {
        check_parts(parts, x.len(), n)?;
        return Ok(products);
    }
    let mut x_gpu = gpu.scratch.take(4 * x.len())?;
    let mut y_gpu = gpu.scratch.take(4 * outputs)?;
    gpu.device.upload(f32_bytes(x), x_gpu.buffer_mut(), 0)?;
    match precision {
        Precision::Exact => launch_products(parts, x_gpu.buffer(), 0, x.len(), n, y_gpu.buffer_mut())?,
        Precision::Fast => launch_products_fast(parts, x_gpu.buffer(), 0, x.len(), n, y_gpu.buffer_mut())?,
    }
    // The download waits for the kernels and reports a failure inside them.
    gpu.device.download(y_gpu.buffer(), 0, f32_bytes_mut(&mut products))?;
    Ok(products)
}

/// Where a launch of `linear_exact_f32` or `linear_mma_<format>` writes its products, and the step it applies
/// to each on the way (their last seven arguments): row `r`, token `t` goes to element `first + r * row_step +
/// t * token_step` of the output buffer, as `v * scale + b` when `affine` (`b` the bias of row `r`, or 0).
#[derive(Debug, Clone, Copy)]
struct Place<'a> {
    first: usize,
    row_step: usize,
    token_step: usize,
    /// The buffer of biases and the element of it that belongs to row 0 of the launch.
    bias: Option<(&'a GpuBuffer, usize)>,
    affine: bool,
    scale: f32,
}

impl<'a> Place<'a> {
    /// The layout of [`products_of`] from element `first_output`: a row's `n` tokens together, each value as
    /// it is.
    fn by_rows(first_output: usize, n: usize) -> Self {
        Place { first: first_output, row_step: n, token_step: 1, bias: None, affine: false, scale: 1.0 }
    }

    /// This place for a launch that starts `rows` rows later.
    fn after(self, rows: usize) -> Self {
        let bias = self.bias.map(|(buffer, at)| (buffer, at + rows));
        Place { first: self.first + rows * self.row_step, bias, ..self }
    }

    /// The kernels' arguments after `y`: `(u64 first_output, u64 row_step, u64 token_step, const float* bias,
    /// u32 affine, u32 has_bias, float scale)`. Without a bias the pointer is `unused`'s, which is not read.
    fn arguments(self, unused: &'a GpuBuffer) -> [KernelArg<'a>; 7] {
        let bias = match self.bias {
            Some((buffer, at)) => KernelArg::InAt(buffer, 4 * at),
            None => KernelArg::In(unused),
        };
        [
            KernelArg::U64(self.first as u64),
            KernelArg::U64(self.row_step as u64),
            KernelArg::U64(self.token_step as u64),
            bias,
            KernelArg::U32(u32::from(self.affine)),
            KernelArg::U32(u32::from(self.bias.is_some())),
            KernelArg::F32(self.scale),
        ]
    }
}

/// Where the products of many tokens go when the product kernel lays them out itself, as `finish`
/// (ops.cu) would: token `t`'s values from element `at + t * stride` of the destination, each as `v *
/// scale + b` when `affine` (`b` from `bias`, indexed by the weight row, or 0 without one).
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct Laid<'a> {
    /// The element of the destination token 0's values start at.
    pub at: usize,
    /// Elements from one token's values to the next's.
    pub stride: usize,
    /// The bias of each weight row, added when `affine`.
    pub bias: Option<&'a GpuVec>,
    /// Whether each product becomes `v * scale + b`.
    pub affine: bool,
    /// The scale of the affine step.
    pub scale: f32,
}

impl<'a> Laid<'a> {
    /// Checks that `rows` rows from `first_row` of `weights`, for `n` tokens, lie inside the matrix, the bias
    /// and `dst`, and gives the kernels' [`Place`].
    fn place(
        self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        n: usize,
        dst: &GpuBuffer,
    ) -> Result<Place<'a>> {
        let total_rows = weights.total_rows();
        if first_row + rows > total_rows || rows > self.stride {
            return Err(Error::Unsupported {
                detail: format!(
                    "rows {first_row}..{} of a matrix of {total_rows}, laid out {} apart",
                    first_row + rows,
                    self.stride
                ),
            });
        }
        if n > 0 {
            dst.check_range(4 * self.at, 4 * ((n - 1) * self.stride + rows))?;
        }
        if let Some(bias) = self.bias {
            assert!(bias.len() >= first_row + rows, "a bias value per output");
        }
        Ok(Place {
            first: self.at,
            row_step: 1,
            token_step: self.stride,
            bias: self.bias.map(|b| (b.buffer(), first_row)),
            affine: self.affine,
            scale: self.scale,
        })
    }
}

/// Checks that `parts` are on one GPU, have one width, and fit `x_len` values of `n` rows; returns
/// that width.
fn check_parts(parts: &[(&GpuWeights, usize, usize)], x_len: usize, n: usize) -> Result<usize> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    let Some(&(first, _, _)) = parts.first() else { return Ok(0) };
    let (gpu, cols) = (&first.gpu, first.cols);
    for &(weights, first_row, rows) in parts {
        let total_rows = weights.total_rows();
        let fits = weights.cols == cols && x_len == n * cols && first_row + rows <= total_rows;
        if !fits || !Arc::ptr_eq(&weights.gpu, gpu) {
            return Err(unsupported(format!(
                "a GPU product of rows {first_row}..{} of {total_rows} with {x_len} values for {n} rows of {}",
                first_row + rows,
                weights.cols
            )));
        }
    }
    Ok(cols)
}

/// Queues the exact products of `parts` with the `n` rows of activations that start at element `x_at`
/// of `x` (`x_len` values), already on the GPU, writing them to `y` from its start in the layout of
/// [`products_of`]. Nothing is copied to or from the host, and nothing is waited for.
///
/// # Errors
///
/// As for [`products_of`]; and [`Error::OutOfBounds`] if `y` is too small.
pub fn launch_products(
    parts: &[(&GpuWeights, usize, usize)],
    x: &GpuBuffer,
    x_at: usize,
    x_len: usize,
    n: usize,
    y: &mut GpuBuffer,
) -> Result<()> {
    launch_products_at(parts, x, x_at, x_len, n, y, 0)
}

/// [`launch_products`], writing the outputs to `y` from element `y_at`.
fn launch_products_at(
    parts: &[(&GpuWeights, usize, usize)],
    x: &GpuBuffer,
    x_at: usize,
    x_len: usize,
    n: usize,
    y: &mut GpuBuffer,
    y_at: usize,
) -> Result<()> {
    let unsupported = |detail: String| Error::Unsupported { detail };
    let cols = check_parts(parts, x_len, n)?;
    let outputs: usize = parts.iter().map(|&(_, _, rows)| rows * n).sum();
    x.check_range(4 * x_at, 4 * x_len)?;
    y.check_range(4 * y_at, 4 * outputs)?;
    let (Ok(cols_u32), Ok(tokens)) = (u32::try_from(cols), u32::try_from(n)) else {
        return Err(unsupported("a GPU product with more than 2^32 columns or rows".into()));
    };
    let mut first_output = y_at;
    let Some(&(first, _, _)) = parts.first() else { return Ok(()) };
    // Many tokens on a GPU with `linear_exact_f32`, and rows of whole groups of 128 values: the activations
    // once in the order it reads them, for all the parts.
    let gpu = &first.gpu;
    let lanes = match exact_shape(gpu, n, cols) {
        Some(shape) => Some((shape, activations_in_lanes(gpu, x, 4 * x_at, n, cols)?)),
        None => None,
    };
    for &(weights, first_row, rows) in parts {
        if rows == 0 {
            continue;
        }
        // A task is one weight row with up to TOKENS_PER_TASK rows of `x`, and one warp (32 threads)
        // does `tasks_per_warp` of them in turn. Few tasks get a warp each; many are shared out among
        // about WARPS warps, so that a block of threads lives long enough to be worth starting.
        let Ok(rows_u32) = u32::try_from(rows) else {
            return Err(unsupported("a GPU product with more than 2^32 rows".into()));
        };
        if n == 1 {
            let mut arguments = [
                KernelArg::In(weights.memory()),
                KernelArg::U64(first_row as u64),
                KernelArg::U64(weights.row_bytes as u64),
                KernelArg::InAt(x, 4 * x_at),
                KernelArg::Out(y),
                KernelArg::U32(cols_u32),
                KernelArg::U32(rows_u32),
                KernelArg::U64(first_output as u64),
                KernelArg::InAt(x, 4 * x_at),
                KernelArg::U32(0),
                KernelArg::U32(0),
                KernelArg::F32(1.0),
            ];
            let (kernel, blocks, threads, shared) = weights.one_token_kernel(x_at, rows);
            // SAFETY: the arguments are those of `linear_one_<format>` in linear.cu, in its order:
            // (const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 rows,
            // u64 first_output, const float* bias, u32 affine, u32 has_bias, float scale), with blocks of
            // whole warps and a warp for every row. It reads and writes what `linear_<format>` does for
            // n = 1 (see below), all checked above; with affine 0 it reads no bias.
            // (linear_one_staged_f32 takes the same, and `shared` bytes for its copies.)
            unsafe { kernel.launch_with_shared([blocks, 1, 1], [threads, 1, 1], shared, &mut arguments) }?;
            first_output += rows;
            continue;
        }
        if let Some((shape, x_lanes)) = &lanes {
            let place = Place::by_rows(first_output, n);
            launch_exact(weights, *shape, first_row, rows, x_lanes.buffer(), n, y, place, SLAB_VALUES)?;
            first_output += rows * n;
            continue;
        }
        if n < FEW_TOKENS {
            let per = match n {
                0..=2 => 0,
                3..=4 => 1,
                _ => 2,
            };
            let mut arguments = [
                KernelArg::In(weights.memory()),
                KernelArg::U64(first_row as u64),
                KernelArg::U64(weights.row_bytes as u64),
                KernelArg::InAt(x, 4 * x_at),
                KernelArg::Out(y),
                KernelArg::U32(cols_u32),
                KernelArg::U32(tokens),
                KernelArg::U32(rows_u32),
                KernelArg::U64(first_output as u64),
            ];
            // Where x is 16-byte aligned (and rows a multiple of 4 floats), its tokens staged in shared memory, read
            // as `linear_quad_<format>` reads where the format has it (a warp for four rows), else a warp a row;
            // otherwise from global memory, a warp a row.
            let staged = x_at.is_multiple_of(4) && cols.is_multiple_of(4);
            let shared = 4 * (2 << per) * FEW_COLS as u32;
            let (kernel, rows_per_block, threads, shared) = match &weights.kernels.few_quad {
                Some(quad) if staged => (&quad[per], 4 * FEW_QUAD_WARPS, 32 * FEW_QUAD_WARPS as u32, shared),
                _ if staged => {
                    (&weights.kernels.few_staged[per], FEW_STAGED_WARPS, 32 * FEW_STAGED_WARPS as u32, shared)
                }
                _ => (&weights.kernels.few[per], WARPS_PER_BLOCK, 32 * WARPS_PER_BLOCK as u32, 0),
            };
            let grid = [rows.div_ceil(rows_per_block) as u32, n.div_ceil(2 << per) as u32, 1];
            // SAFETY: the arguments are those of `linear_few<k>_<format>`, `linear_few_staged<k>_<format>` and
            // `linear_few_quad<k>_<format>` in linear.cu, in their order: (const u8* w, u64 first_row, u64
            // row_bytes, const float* x, float* y, u32 cols, u32 n, u32 rows, u64 first_output), with blocks of
            // whole warps, a warp for every row (every four for the quad kernel), a grid row for every k tokens
            // (k = 2 << per), and for the staged ones k * FEW_COLS floats of shared memory and an x that is
            // 16-byte aligned with rows of a multiple of 4 floats (x_at a multiple of 4 floats in a buffer the
            // pool aligns; checked above). They read and write what
            // `linear_<format>` does (below): rows first_row .. first_row + rows of the weights, n rows of x from
            // x_at, and outputs first_output .. first_output + rows * n of y, all checked above; warps past the
            // last row or token end at once.
            unsafe { kernel.launch_with_shared(grid, [threads, 1, 1], shared, &mut arguments) }?;
            first_output += rows * n;
            continue;
        }
        if n >= TILED_FROM_TOKENS {
            let mut arguments = [
                KernelArg::In(weights.memory()),
                KernelArg::U64(first_row as u64),
                KernelArg::U64(weights.row_bytes as u64),
                KernelArg::InAt(x, 4 * x_at),
                KernelArg::Out(y),
                KernelArg::U32(cols_u32),
                KernelArg::U32(tokens),
                KernelArg::U32(rows_u32),
                KernelArg::U64(first_output as u64),
            ];
            let grid = [rows.div_ceil(TILE_ROWS) as u32, n.div_ceil(TILE_TOKENS) as u32, 1];
            // SAFETY: the arguments are those of `linear_tiled_<format>` in linear.cu, in its order:
            // (const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 n,
            // u32 rows, u64 first_output), with blocks of 32 * WARPS_TILED threads and the grid it asks
            // for. It reads and writes what `linear_<format>` does (see below): rows first_row ..
            // first_row + rows of the weights, n rows of x from x_at, and outputs first_output ..
            // first_output + rows * n of y, all checked above; it skips rows and tokens past the end.
            unsafe { weights.kernels.tiled.launch(grid, [32 * WARPS_TILED as u32, 1, 1], &mut arguments) }?;
            first_output += rows * n;
            continue;
        }
        let tasks = rows * n.div_ceil(TOKENS_PER_TASK);
        let tasks_per_warp = tasks.div_ceil(WARPS).max(1);
        let blocks = tasks.div_ceil(tasks_per_warp).div_ceil(WARPS_PER_BLOCK);
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(x, 4 * x_at),
            KernelArg::Out(y),
            KernelArg::U32(cols_u32),
            KernelArg::U32(tokens),
            KernelArg::U32(rows_u32),
            KernelArg::U32(tasks_per_warp as u32),
            KernelArg::U64(first_output as u64),
        ];
        // SAFETY: the arguments are those of `linear_<format>` in linear.cu, in its order:
        // (const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 n,
        // u32 rows, u32 tasks_per_warp, u64 first_output). The block is a whole number of warps, and
        // blocks * warps per block * tasks_per_warp covers every task (the kernel skips task numbers
        // beyond the last). The kernel reads weight rows first_row .. first_row + rows, all inside
        // the weights' buffer (checked in `check_parts` against its row count), each `row_bytes` long
        // and holding `cols` values (checked in `upload`); it reads `n` rows of `cols` floats of `x`
        // from element `x_at`, which `x` holds (checked above); and it writes outputs first_output ..
        // first_output + rows * n of `y`, which holds the sum of rows * n over the parts (checked
        // above).
        unsafe {
            weights.kernels.linear.launch([blocks as u32, 1, 1], [32 * WARPS_PER_BLOCK as u32, 1, 1], &mut arguments)
        }?;
        first_output += rows * n;
    }
    Ok(())
}

/// The kernel of exact.cu that takes the exact products of `n` tokens with rows of `cols` values on `gpu`,
/// with the shape of its work and the fewest blocks a launch of it should have; `None` where the kernels of
/// linear.cu take them (few tokens, rows that are not whole groups of 32 values, a GPU without exact.cu). Rows
/// that are not whole groups of 128 run padded to them ([`lanes_cols`]).
fn exact_shape(gpu: &Gpu, n: usize, cols: usize) -> Option<(&Function, ExactTiles, usize)> {
    #[cfg(test)]
    if tests::EXACT_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let exact = gpu.exact.as_ref()?;
    if !(n >= EXACT_FROM_TOKENS || (n >= 16 && cols < EXACT_SHORT_ROWS)) || !cols.is_multiple_of(32) {
        return None;
    }
    let (kernel, tiles) = match n >= EXACT_WIDE_FROM_TOKENS {
        true => (&exact.wide, EXACT_WIDE),
        false => (&exact.small, EXACT_SMALL),
    };
    Some((kernel, tiles, EXACT_MIN_ROUNDS * exact.multiprocessors * tiles.per_multiprocessor))
}

/// Whether [`launch_exact_laid`] takes the exact products of `n` tokens with rows of `cols` values on `gpu`:
/// where [`launch_products`] would run `linear_exact_f32`.
#[doc(hidden)]
pub fn exact_lays_out(gpu: &Gpu, n: usize, cols: usize) -> bool {
    exact_shape(gpu, n, cols).is_some()
}

/// The `n` rows of `cols` activations from element `x_at` of `x`, in new scratch memory in the order
/// `linear_exact_f32` reads them: the input of [`launch_exact_laid`], made once for all the products of it.
///
/// # Errors
///
/// [`Error::OutOfBounds`] if `x` is short; [`Error::Driver`] if the driver fails.
#[doc(hidden)]
pub fn in_lanes(gpu: &Gpu, x: &GpuBuffer, x_at: usize, n: usize, cols: usize) -> Result<PooledBuffer> {
    x.check_range(4 * x_at, 4 * n * cols)?;
    activations_in_lanes(gpu, x, 4 * x_at, n, cols)
}

/// The width `linear_exact_f32` runs rows of `cols` values at: `cols` rounded up to whole groups of 128.
///
/// The dot product's definition (tensmath's `dot.rs`): sum k takes
/// columns k, k + 32, ... with a fused multiply-add each, from +0. Rows of a multiple of 32 values are padded with
/// -0 in the weights and +0 in the activations (`decode_lanes_rows_<format>`): each padded step is fma(-0, +0, s),
/// whose product is exactly -0, and -0 + s is s for every s, +-0, infinities and NaN included, so every sum is the
/// definition's. (A pad of +0 in both would turn a sum of -0, which a product that underflows can leave, into +0.)
///
/// DECISION: rows of a multiple of 32 run padded rather than on the tiled kernels. gpt-oss-20b (rows of 2880), exact
/// prompts of about 500 tokens, back to back (2026-11-20): 390 -> 1,001 tokens/s.
#[doc(hidden)]
pub fn lanes_cols(cols: usize) -> usize {
    cols.next_multiple_of(128)
}

/// `n` rows of `cols` activations (float32) from byte `at` of `x`, in lane order: as [`in_lane_order`] for rows of
/// whole groups of 128, and otherwise padded with +0 to [`lanes_cols`].
fn activations_in_lanes(gpu: &Gpu, x: &GpuBuffer, at: usize, n: usize, cols: usize) -> Result<PooledBuffer> {
    let kernels = &gpu.kernels.get(DTypeId::Float32)?.expect("float32 has kernels");
    if cols.is_multiple_of(128) {
        return in_lane_order(gpu, kernels, x, at, n * cols);
    }
    // Through `Gpu::scratch`, which recovers from a full GPU (the held working memory, then the pools' kept buffers
    // of other sizes): gemma-4-26B's routers (F32) ran out of memory here on a 16 GB card, 3,807-token prompts.
    let mut out = gpu.scratch(n * lanes_cols(cols))?;
    decode_lanes_rows_into(kernels, x, at, n, cols, 4 * cols, 0.0, out.buffer_mut())?;
    Ok(out)
}

/// The exact products of rows `first_row .. first_row + rows` of `weights` with `n` tokens in lane order
/// (`x_lanes`, from [`in_lanes`]), written where `laid` says, with its affine step: what [`launch_products`]
/// and then `finish` write, in the product's own launches. Only where [`exact_lays_out`] holds.
///
/// # Errors
///
/// [`Error::Unsupported`] where [`exact_lays_out`] does not hold or the rows are not in the matrix;
/// [`Error::OutOfBounds`] if `x_lanes` or `dst` is short; [`Error::Driver`] if the driver fails.
#[doc(hidden)]
pub fn launch_exact_laid(
    weights: &GpuWeights,
    first_row: usize,
    rows: usize,
    x_lanes: &GpuBuffer,
    n: usize,
    dst: &mut GpuBuffer,
    laid: Laid,
) -> Result<()> {
    let Some(shape) = exact_shape(&weights.gpu, n, weights.cols) else {
        return Err(Error::Unsupported {
            detail: format!("no exact kernel for {n} tokens of {} values", weights.cols),
        });
    };
    let place = laid.place(weights, first_row, rows, n, dst)?;
    x_lanes.check_range(0, 4 * n * lanes_cols(weights.cols))?;
    if rows == 0 || n == 0 {
        return Ok(());
    }
    launch_exact(weights, shape, first_row, rows, x_lanes, n, dst, place, SLAB_VALUES)
}

/// `count` values of `w` from byte `at` (whole rows of a multiple of 128 values), decoded by `kernels`'
/// `decode_lanes_<format>` into new scratch memory in the order `linear_exact_f32` reads them.
fn in_lane_order(gpu: &Gpu, kernels: &FormatKernels, w: &GpuBuffer, at: usize, count: usize) -> Result<PooledBuffer> {
    let mut out = gpu.scratch(count)?;
    decode_lanes_into(kernels, w, at, count, out.buffer_mut())?;
    Ok(out)
}

/// `decode_lanes_rows_<format>` of `rows` rows of `cols` values (a multiple of 32; formats of blocks of 32 values)
/// from byte `at` of `w`, `row_bytes` apart, each padded with `pad` to [`lanes_cols`], into the start of `out`.
#[allow(clippy::too_many_arguments)]
fn decode_lanes_rows_into(
    kernels: &FormatKernels,
    w: &GpuBuffer,
    at: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    pad: f32,
    out: &mut GpuBuffer,
) -> Result<()> {
    assert!(!kernels.lanes_unit_is_block && cols.is_multiple_of(32), "rows of blocks of 32 values");
    let units_per_row = lanes_cols(cols) / 128;
    let tasks = rows * units_per_row;
    let (Ok(rows_u32), Ok(warps)) = (u32::try_from(rows), u32::try_from(tasks.div_ceil(WARPS_PER_BLOCK))) else {
        return Err(Error::Unsupported { detail: "2^32 rows decoded at once".into() });
    };
    if rows == 0 {
        return Ok(());
    }
    w.check_range(at, rows * row_bytes)?;
    out.check_range(0, 4 * tasks * 128)?;
    let mut arguments = [
        KernelArg::InAt(w, at),
        KernelArg::Out(out),
        KernelArg::U32(rows_u32),
        KernelArg::U32(units_per_row as u32),
        KernelArg::U32((cols / 32) as u32),
        KernelArg::U64(row_bytes as u64),
        KernelArg::F32(pad),
    ];
    // SAFETY: the arguments are those of `decode_lanes_rows_<format>` in linear.cu, (const u8* w, float* out, u32
    // rows, u32 units_per_row, u32 blocks_per_row, u64 row_bytes, float pad), with blocks of whole warps and a
    // warp for every unit of every row: it reads the cols / 32 blocks of each of `rows` rows from byte `at`,
    // row_bytes apart, which the callers keep inside `w`, and writes rows * units_per_row * 128 floats to `out`,
    // which holds them (checked above).
    unsafe { kernels.decode_lanes_rows.launch([warps, 1, 1], [32 * WARPS_PER_BLOCK as u32, 1, 1], &mut arguments) }?;
    Ok(())
}

/// `decode_lanes_<format>` of `count` values of `w` from byte `at` (whole rows of a multiple of 128 values)
/// into the start of `out`.
fn decode_lanes_into(
    kernels: &FormatKernels,
    w: &GpuBuffer,
    at: usize,
    count: usize,
    out: &mut GpuBuffer,
) -> Result<()> {
    // `LANES_UNIT_<format>` of linear.cu: 256 for the K formats, whose rows are whole blocks of 256.
    let unit = if kernels.lanes_unit_is_block { 256 } else { 128 };
    let Ok(units) = u32::try_from(count / unit) else {
        return Err(Error::Unsupported { detail: "2^32 values decoded at once".into() });
    };
    out.check_range(0, 4 * count)?;
    let mut arguments = [KernelArg::InAt(w, at), KernelArg::Out(out), KernelArg::U32(units)];
    let blocks = units.div_ceil(WARPS_PER_BLOCK as u32);
    // SAFETY: the arguments are those of `decode_lanes_<format>` in linear.cu, (const u8* w, float* out, u32
    // units), with blocks of whole warps and a warp for every unit. It reads the `count` values of the rows
    // that start at byte `at` (a unit lies within a row: rows are whole groups of 128 values, and K-format
    // rows whole blocks of 256), which the callers keep inside `w`, and writes `count` floats to `out`,
    // which holds them (checked above).
    unsafe { kernels.decode_lanes.launch([blocks, 1, 1], [32 * WARPS_PER_BLOCK as u32, 1, 1], &mut arguments) }?;
    Ok(())
}

/// The exact products of rows `first_row .. first_row + rows` of `weights` with `n` rows of activations
/// already in lane order (`x_lanes`, from [`in_lane_order`]), into `y` at `place`, by the kernel of
/// [`exact_shape`]: the weights decoded into scratch memory in lane order (`decode_lanes_<format>`, the
/// reference decoders' values), about `slab_values` at a time, then multiplied. The caller has checked the
/// ranges (as [`launch_products_at`] does) and that rows are whole groups of 128.
#[allow(clippy::too_many_arguments)]
fn launch_exact(
    weights: &GpuWeights,
    (exact, tiles, min_blocks): (&Function, ExactTiles, usize),
    first_row: usize,
    rows: usize,
    x_lanes: &GpuBuffer,
    n: usize,
    y: &mut GpuBuffer,
    place: Place,
    slab_values: usize,
) -> Result<()> {
    // The width the kernel runs at: rows of a multiple of 32 values padded to whole groups of 128 ([`lanes_cols`]).
    let (stored, cols) = (weights.cols, lanes_cols(weights.cols));
    // Enough rows for `min_blocks` blocks and at least slab_values, at most SLAB_MAX_VALUES (`wanted`, `most`);
    // then, from there up to SLAB_MAX_VALUES, the rows that fill the most whole rounds (below).
    let wanted = (min_blocks.div_ceil(n.div_ceil(tiles.tokens)) * tiles.rows).max(slab_values / cols);
    let most = (wanted.min(SLAB_MAX_VALUES / cols) / tiles.rows * tiles.rows).max(tiles.rows);
    // Within those bounds, the tiles of rows a slab takes so that its launches' blocks fill whole rounds of the
    // blocks the GPU runs at once: the fewest rounds over all the matrix's slabs. Each launch is a few rounds
    // (Llama-3.1-8B, 512 tokens: 256 blocks, 7.1 rounds of 36), and the last one, nearly empty, was a tenth
    // of the products' time. Which rows share a slab changes no value.
    let (token_tiles, row_tiles) = (n.div_ceil(tiles.tokens), rows.div_ceil(tiles.rows));
    let round = (min_blocks / EXACT_MIN_ROUNDS).max(1);
    let rounds = |per_slab: usize| -> usize {
        let full = row_tiles / per_slab * (token_tiles * per_slab).div_ceil(round);
        full + (token_tiles * (row_tiles % per_slab)).div_ceil(round)
    };
    let least = (wanted.min(most) / tiles.rows).max(1);
    let largest = (SLAB_MAX_VALUES / cols / tiles.rows).max(least);
    let per_slab = (least..=largest).min_by_key(|&t| (rounds(t), usize::MAX - t)).unwrap_or(largest);
    let slab_rows = (per_slab * tiles.rows).min(rows);
    let mut slab = weights.gpu.scratch(slab_rows * cols)?;
    for s0 in (0..rows).step_by(slab_rows) {
        let m = slab_rows.min(rows - s0);
        let at = (first_row + s0) * weights.row_bytes;
        if stored == cols {
            decode_lanes_into(&weights.kernels, weights.memory(), at, m * cols, slab.buffer_mut())?;
        } else {
            let (w, row_bytes) = (weights.memory(), weights.row_bytes);
            decode_lanes_rows_into(&weights.kernels, w, at, m, stored, row_bytes, -0.0, slab.buffer_mut())?;
        }
        launch_exact_tiles(exact, tiles, slab.buffer(), 0, cols, m, x_lanes, 0, n, y, place.after(s0))?;
    }
    Ok(())
}

/// A kernel of exact.cu whose work has the shape `tiles`, for `rows` rows of `cols` values in lane order from
/// element `w_at` of `w`, with the `n` rows of `x` in lane order from element `x_at`, into `y` at `place`.
#[allow(clippy::too_many_arguments)]
fn launch_exact_tiles(
    exact: &Function,
    tiles: ExactTiles,
    w: &GpuBuffer,
    w_at: usize,
    cols: usize,
    rows: usize,
    x: &GpuBuffer,
    x_at: usize,
    n: usize,
    y: &mut GpuBuffer,
    place: Place,
) -> Result<()> {
    let [first_output, row_step, token_step, bias, affine, has_bias, scale] = place.arguments(w);
    let mut arguments = [
        KernelArg::InAt(w, 4 * w_at),
        KernelArg::U64(cols as u64),
        KernelArg::InAt(x, 4 * x_at),
        KernelArg::U64(cols as u64),
        KernelArg::Out(y),
        KernelArg::U32(cols as u32),
        KernelArg::U32(n as u32),
        KernelArg::U32(rows as u32),
        first_output,
        row_step,
        token_step,
        bias,
        affine,
        has_bias,
        scale,
    ];
    let grid = [n.div_ceil(tiles.tokens) as u32, rows.div_ceil(tiles.rows) as u32, 1];
    // SAFETY: the arguments are those of `linear_exact_f32` in exact.cu, in its order: (const float* w, u64
    // w_stride, const float* x, u64 x_stride, float* y, u32 cols, u32 n, u32 rows, u64 first_output, u64
    // row_step, u64 token_step, const float* bias, u32 affine, u32 has_bias, float scale), with blocks of
    // `tiles.threads` threads, the grid it asks for, and the shared memory its stages take (allowed when it
    // was loaded). It reads `rows` rows of `cols` floats of `w` from w_at and `n` rows of `x` from x_at, and
    // writes y[first_output + r * row_step + t * token_step] for r < rows, t < n, all inside the buffers
    // (checked by the callers: `launch_products_at` for the steps (n, 1), `Laid::place` for (1, stride)); it
    // reads bias[r] only with has_bias, from a pointer at the launch's first row in a bias of at least a
    // value per row (`Laid::place`). Both strides are `cols`, a multiple of 128, and both start at a
    // multiple of 4 floats of a buffer the driver aligned, so its 16-byte copies are aligned.
    unsafe { exact.launch_with_shared(grid, [tiles.threads, 1, 1], tiles.shared_bytes(), &mut arguments) }?;
    Ok(())
}

/// For the tests of this library and of libraries built on it: the GPU to test on, one test at a time, and the
/// comparison of a GPU's values with the CPU's.
#[doc(hidden)]
pub mod testing {
    use std::sync::{Arc, Mutex};

    use super::Gpu;

    /// The first GPU, or `None` (with a note) on a machine without one, where these tests have
    /// nothing to run on. The guard keeps the GPU tests from running at the same time: they share
    /// one budget, and one of them checks its arithmetic.
    ///
    /// Only a missing GPU skips. A GPU that is there and cannot take the kernels fails the tests: a
    /// driver that refused the kernels once passed for "no GPU" here.
    ///
    /// # Panics
    ///
    /// If a GPU is there and its kernels do not load.
    pub fn gpu() -> Option<(Arc<Gpu>, std::sync::MutexGuard<'static, ()>)> {
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = crate::Device::open(0) {
            eprintln!("skipped, no GPU: {error}");
            return None;
        }
        Some((Gpu::open(0).expect("a GPU is there, so its kernels must load"), guard))
    }

    /// Panics at the first value whose bits differ. Two NaNs count as the same value whatever their
    /// bits (see the module header).
    ///
    /// # Panics
    ///
    /// At the first value whose bits differ, or when the two differ in length: that is what it is for.
    pub fn assert_same_bits(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}");
        let differs = |(g, w): (&f32, &f32)| g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan());
        if let Some(i) = got.iter().zip(want).position(differs) {
            panic!(
                "{what}: value {i} is {:#010x} on the GPU, {:#010x} on the CPU",
                got[i].to_bits(),
                want[i].to_bits()
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) use super::testing::{assert_same_bits, gpu};
    use sha2::{Digest, Sha256};

    use super::*;
    use tensmath::dot::dot_reference;
    use tensmath::quant::dequantize_into;

    /// Set by measurements to time the tiled kernel where `linear_exact_f32` would run.
    pub(super) static EXACT_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Makes the scales of every block of `bytes` ordinary numbers: no NaN, no infinity. Random
    /// bytes give such a scale to one block in 32, and a row with one has a NaN for its dot product,
    /// which compares nothing.
    fn tame_scales(dtype: DTypeId, bytes: &mut [u8]) {
        let (unit_bytes, _) = unit(dtype);
        // Where the half-precision scales of a block are; the high byte of each holds the exponent.
        let scales: &[usize] = match dtype {
            DTypeId::GgmlQ4_0 | DTypeId::GgmlQ5_0 | DTypeId::GgmlQ8_0 | DTypeId::GgmlQ2_0 | DTypeId::GgmlQ1_0 => &[0],
            DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => &[0, 2],
            DTypeId::GgmlQ6K => &[208],
            DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => &[0, 2],
            DTypeId::GgmlQ2K => &[80, 82],
            DTypeId::GgmlQ3K => &[108],
            DTypeId::GgmlIq4Nl
            | DTypeId::GgmlIq4Xs
            | DTypeId::GgmlIq3Xxs
            | DTypeId::GgmlIq3S
            | DTypeId::GgmlIq2Xxs
            | DTypeId::GgmlIq2Xs
            | DTypeId::GgmlIq2S
            | DTypeId::GgmlIq1S => &[0],
            DTypeId::GgmlTq1_0 => &[52],
            DTypeId::GgmlTq2_0 => &[64],
            DTypeId::GgmlIq1M => {
                // d is the top four bits of the four scale words (bytes 48..56): its exponent comes from the top
                // two bits of byte 53 and the high nibble of byte 55; 0b01110, a half and up.
                for block in bytes.chunks_exact_mut(unit_bytes) {
                    block[53] = (block[53] & 0x3F) | 0x80;
                    block[55] = (block[55] & 0x0F) | 0x30;
                }
                return;
            }
            // NVFP4's four UE4M3 scale bytes are at most 448: finite whatever they hold.
            DTypeId::GgmlNvfp4 => return,
            // F8_E4M3's NaN codes (0x7F, 0xFF) one below: every other byte is a finite value of at most 448.
            DTypeId::Float8E4m3fn => {
                bytes.iter_mut().filter(|b| **b & 0x7F == 0x7F).for_each(|b| *b -= 1);
                return;
            }
            DTypeId::GgmlMxfp4 => {
                // The E8M0 scale byte: 2^(e - 128) near 1, so that products stay finite.
                for block in bytes.chunks_exact_mut(unit_bytes) {
                    block[0] = 120 + block[0] % 16;
                }
                return;
            }
            // The float types: every value is its own "scale".
            _ => &[],
        };
        for block in bytes.chunks_exact_mut(unit_bytes) {
            if scales.is_empty() {
                block[unit_bytes - 1] = 0x3C + (block[unit_bytes - 1] & 0x83);
            }
            for &at in scales {
                block[at + 1] = 0x3C + (block[at + 1] & 0x83);
            }
        }
    }

    /// Bytes that exercise every bit position: an LCG, so the test repeats exactly.
    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// (bytes, values) of one unit of a format: an element or a block.
    fn unit(dtype: DTypeId) -> (usize, usize) {
        match (dtype, dtype.info().block) {
            (DTypeId::Float32, _) => (4, 1),
            (DTypeId::Float16 | DTypeId::Bfloat16, _) => (2, 1),
            (DTypeId::Float8E4m3fn, _) => (1, 1),
            (_, Some(b)) => (b.bytes as usize, b.elements as usize),
            _ => panic!("{dtype:?} is neither a float nor a block format"),
        }
    }

    /// The CPU's reference values of `bytes`: the plain decoders, never the AVX2 ones.
    fn reference(dtype: DTypeId, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        match dtype {
            DTypeId::Float32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
            DTypeId::Float16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| tensmath::dtype::f16_to_f32(*c))),
            DTypeId::Bfloat16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| tensmath::dtype::bf16_to_f32(*c))),
            DTypeId::Float8E4m3fn => tensmath::dtype::to_f32(dtype, bytes, &mut out).unwrap(),
            _ => dequantize_into(dtype, bytes, &mut out).unwrap(),
        }
        out
    }

    /// Runs `decode_<format>` on `bytes`.
    fn decode_on_gpu(gpu: &Gpu, dtype: DTypeId, bytes: &[u8], count: usize) -> Vec<f32> {
        let device = &gpu.device;
        let mut w = device.allocate(bytes.len()).unwrap();
        device.upload(bytes, &mut w, 0).unwrap();
        let mut out = device.allocate(4 * count).unwrap();
        let mut arguments = [KernelArg::In(&w), KernelArg::Out(&mut out), KernelArg::U32(count as u32)];
        // SAFETY: the arguments are decode_<format>'s (const u8* w, float* out, u32 count); it reads
        // the first `count` values of `w`, which `bytes` holds, and writes `count` floats to `out`.
        unsafe {
            gpu.kernels.get(dtype).unwrap().unwrap().decode.launch(
                [count.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                &mut arguments,
            )
        }
        .unwrap();
        let mut values = vec![0.0f32; count];
        device.download(&out, 0, f32_bytes_mut(&mut values)).unwrap();
        values
    }

    /// Runs on every machine: the PTX in the repository was made from the source in the repository.
    #[test]
    fn the_compiled_kernels_are_those_of_the_source() {
        let (linear, mma): (&[u8], &[u8]) =
            (include_bytes!("../kernels/linear.cu"), include_bytes!("../kernels/mma.cu"));
        let mut pairs: Vec<(&[u8], &str, String)> = vec![
            (linear, COMMON_PTX, "linear/common".into()),
            (include_bytes!("../kernels/exact.cu"), EXACT_PTX, "exact".into()),
            (include_bytes!("../kernels/bf16.cu"), BF16_PTX, "bf16".into()),
            (include_bytes!("../kernels/fp4.cu"), fp4::FP4_PTX, "fp4".into()),
            (include_bytes!("../kernels/ops.cu"), ops::OPS_PTX, "ops".into()),
        ];
        for (_, name) in FORMATS {
            pairs.push((
                linear,
                linear_ptx(name).unwrap_or_else(|| panic!("no linear/{name}.ptx")),
                format!("linear/{name}"),
            ));
            if let Some(ptx) = mma_ptx(name) {
                pairs.push((mma, ptx, format!("mma/{name}")));
            }
        }
        // The hash covers the source and then the headers in name order (tools/build_cuda_kernels.sh).
        for (source, ptx, name) in &pairs {
            let mut hasher = Sha256::new();
            hasher.update(source);
            for (_, header) in HEADERS {
                hasher.update(header.as_bytes());
            }
            let hash: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                ptx.lines().next().unwrap(),
                format!("// source sha256: {hash}"),
                "kernels/{name}.ptx is not of the source or the headers as they are; run tools/build_cuda_kernels.sh"
            );
        }
        // Each format's file holds that format's kernels and no other's, and the files in the repository are those
        // the library names (a format added to a source needs its line in `linear_ptx` or `mma_ptx`).
        let entries = |ptx: &str| -> Vec<String> {
            ptx.lines()
                .filter_map(|l| l.strip_prefix(".visible .entry "))
                .map(|l| l.split('(').next().unwrap().to_string())
                .collect()
        };
        for (_, name) in FORMATS {
            let ptx = linear_ptx(name).unwrap();
            for kernel in [
                "linear",
                "linear_tiled",
                "linear_tiled_moe",
                "linear_tiled_moe2",
                "linear_tiled_moe4",
                "linear_tiled_moe8",
                "linear_one",
                "decode",
            ] {
                assert!(ptx.contains(&format!(".visible .entry {kernel}_{name}(")), "{kernel}_{name}");
            }
            for ptx in [Some(ptx), mma_ptx(name)].into_iter().flatten() {
                for entry in entries(ptx) {
                    assert!(entry.ends_with(&format!("_{name}")), "{entry} in the kernels of {name}");
                }
            }
        }
        assert_eq!(entries(COMMON_PTX), ["pack_q8_0", "pack_q8_k", "pack_q8_1", "packed_values"]);
        let files = |dir: &str| -> Vec<String> {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels").join(dir);
            let mut names: Vec<String> = std::fs::read_dir(path)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().trim_end_matches(".ptx").to_string())
                .collect();
            names.sort();
            names
        };
        let mut named: Vec<String> = FORMATS.iter().map(|(_, n)| n.to_string()).chain(["common".to_string()]).collect();
        named.sort();
        assert_eq!(files("linear"), named, "kernels/linear/ and the formats of FORMATS (with common)");
        let mut named: Vec<String> =
            FORMATS.iter().filter(|(_, n)| mma_ptx(n).is_some()).map(|(_, n)| n.to_string()).collect();
        named.sort();
        assert_eq!(files("mma"), named, "kernels/mma/ and the formats `mma_ptx` names");
    }

    #[test]
    fn every_decoder_gives_the_bits_of_the_reference() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let (unit_bytes, unit_values) = unit(dtype);
            // About 16,000 values of random bytes: every code in every position, scales of every
            // kind (NaN and infinity included).
            let units = 16_384 / unit_values + 3;
            let bytes = noise(i as u64 + 1, units * unit_bytes);
            let got = decode_on_gpu(&gpu, dtype, &bytes, units * unit_values);
            assert_same_bits(name, &got, &reference(dtype, &bytes));
        }
    }

    #[test]
    fn every_half_and_bfloat_value_converts_as_on_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        // All 65,536 bit patterns, including subnormals, infinities and every NaN.
        let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        for dtype in [DTypeId::Float16, DTypeId::Bfloat16] {
            let got = decode_on_gpu(&gpu, dtype, &bytes, 65_536);
            assert_same_bits(&format!("{dtype:?}"), &got, &reference(dtype, &bytes));
        }
    }

    /// The whole kernel against the definition: the plain-Rust dot product of the plain-Rust
    /// decoders' values.
    #[test]
    fn products_give_the_bits_of_the_cpu_definition() {
        let Some((gpu, _guard)) = gpu() else { return };
        const ROWS: usize = 43;
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let (unit_bytes, unit_values) = unit(dtype);
            // 1,024 columns for the block formats, and widths that are not whole groups of 32 blocks (the
            // one-token kernels of the 32-value formats take 32 blocks at a time); the float types also get a
            // width that is not a whole number of 32, which exercises the tail of the definition.
            // 2880 (gpt-oss's) and the 32-value formats' 1312 and 224 are whole groups of 32 but not of 128:
            // exact.cu takes them padded (`lanes_cols`).
            let widths: &[usize] = match unit_values {
                1 => &[1024, 1000, 31, 2880],
                32 => &[1024, 1312, 224],
                _ => &[1024, 768],
            };
            for &cols in widths {
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(100 + i as u64, ROWS * row_bytes);
                tame_scales(dtype, &mut bytes);
                let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().expect("a kernel");
                assert_eq!((weights.bytes(), weights.ordinal()), (bytes.len() + WEIGHTS_SPARE, gpu.ordinal()));
                // 2 to 15 tokens take linear_few_staged<k>_<format> (2, 3 and 5 tokens its kernels of 2, 4 and 8
                // sums, 9 and 15 two grid rows of 8, the second cut), or linear_few_quad for the formats that have
                // it, and linear_few<k>_<format> where rows are not a multiple of 4 floats (31 columns, below);
                // 40, 70 and 130 the kernels of exact.cu where the GPU has them, for the widths of whole groups of
                // 128 values (130 tokens the wide tiles), and the tiled kernel otherwise; tiles are cut by the
                // last token.
                for n in [1, 2, 3, 5, 9, 15, 40, 70, 130] {
                    let x: Vec<f32> =
                        noise(7 + n as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
                    // Rows 2..6: a run that starts inside the matrix. And all the rows: 43 are not a whole
                    // number of the 4 rows a warp of linear_quad_<format> takes, nor of the 8 of a block.
                    for (first, rows) in [(2, 4), (0, ROWS)] {
                        let got = weights.products(first, rows, &x, n, Precision::Exact).unwrap();
                        let mut want = Vec::new();
                        for r in first..first + rows {
                            let row = reference(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes]);
                            for t in 0..n {
                                want.push(dot_reference(&row, &x[t * cols..(t + 1) * cols]));
                            }
                        }
                        assert_same_bits(&format!("{name}, {cols} columns, {n} tokens, {rows} rows"), &got, &want);
                        // The same tokens one float into a buffer, not 16-byte aligned: linear_few<k>_<format>
                        // reads them from global memory rather than staging them.
                        if n == 3 && first == 0 {
                            let mut placed = gpu.scratch.take(4 * (1 + x.len())).unwrap();
                            gpu.device.upload(f32_bytes(&x), placed.buffer_mut(), 4).unwrap();
                            let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                            launch_products(&[(&weights, 0, rows)], placed.buffer(), 1, x.len(), n, y.buffer_mut())
                                .unwrap();
                            let mut bytes_out = vec![0u8; 4 * rows * n];
                            gpu.device.download(y.buffer(), 0, &mut bytes_out).unwrap();
                            let unaligned: Vec<f32> =
                                bytes_out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                            assert_same_bits(
                                &format!("{name}, {cols} columns, {n} tokens at x_at 1"),
                                &unaligned,
                                &want,
                            );
                        }
                    }
                }
            }
        }
    }

    /// A mixture's experts against the definition ([`Gpu::products_moe_exact`]): runs of every size, so that each
    /// tile of linear_tiled_moe2/4/8_<format> and the tile of 16 run (and from 16 tokens the exact float32 kernel,
    /// where the GPU has it), the rows of a run cut by the tiles, and the experts' rows taken from inside them. Then
    /// runs of one size only, which the kernel reads from the caller's table, from an offset.
    #[test]
    fn expert_runs_of_every_size_give_the_bits_of_the_cpu_definition() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COLS: usize = 1024;
        let (n_expert, expert_rows, row_offset, rows) = (4, 21, 2, 19);
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = COLS / unit_values * unit_bytes;
            let mut bytes = noise(1300 + i as u64, n_expert * expert_rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, COLS).unwrap().expect("a kernel");
            for sizes in [&[1, 2, 3, 4, 5, 8, 9, 20, 1, 7][..], &[2, 1, 2]] {
                let mut runs = Vec::new();
                let mut first = 0;
                for (j, &m) in sizes.iter().enumerate() {
                    runs.push(((j * 3) % n_expert, first, m));
                    first += m;
                }
                let n = first;
                let x: Vec<f32> =
                    noise(31 + n as u64, n * COLS).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let at = 5;
                let words: Vec<u8> = std::iter::repeat_n(0u32, at)
                    .chain(runs.iter().flat_map(|&(e, f, m)| [e as u32, f as u32, m as u32]))
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let mut table = gpu.scratch.take(words.len()).unwrap();
                gpu.device.upload(&words, table.buffer_mut(), 0).unwrap();
                let ld = rows + 3;
                let mut y = gpu.scratch.take(4 * n * ld).unwrap();
                gpu.products_moe_exact(
                    &weights,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    &runs,
                    table.buffer(),
                    at,
                    x_gpu.buffer(),
                    y.buffer_mut(),
                    ld,
                    None,
                    false,
                )
                .unwrap();
                let mut out = vec![0u8; 4 * n * ld];
                gpu.device.download(y.buffer(), 0, &mut out).unwrap();
                let out: Vec<f32> = out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                let (mut got, mut want) = (Vec::new(), Vec::new());
                for &(e, first, m) in &runs {
                    for r in 0..rows {
                        let w_row = e * expert_rows + row_offset + r;
                        let row = reference(dtype, &bytes[w_row * row_bytes..(w_row + 1) * row_bytes]);
                        for t in first..first + m {
                            got.push(out[t * ld + r]);
                            want.push(dot_reference(&row, &x[t * COLS..(t + 1) * COLS]));
                        }
                    }
                }
                assert_same_bits(&format!("{name}, runs of {sizes:?} tokens"), &got, &want);
            }
        }
    }

    /// One token against many rows, which is where `linear_octo_<format>` and `linear_quad_<format>` run: the
    /// definition again, for a run of rows that starts inside the matrix and is not a whole number of warps' rows.
    /// The run is longer than the format's own threshold ([`quad_from_rows`], [`OCTO_FROM_ROWS`]), so that a format
    /// with such a kernel is checked through it whatever the threshold becomes.
    #[test]
    fn one_token_with_many_rows_gives_the_bits_of_the_cpu_definition() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COLS: usize = 1024;
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let rows = quad_from_rows(dtype).max(octo_from_rows(dtype)) + 5;
            let (total, first) = (rows + 4, 3);
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = COLS / unit_values * unit_bytes;
            let mut bytes = noise(900 + i as u64, total * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, COLS).unwrap().expect("a kernel");
            let x: Vec<f32> = noise(77, COLS).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
            // The kernel this many rows take: the four- or eight-row one where the format has it.
            let (kernel, ..) = weights.one_token_kernel(0, rows);
            let wide = weights.kernels.quad.as_ref().or(weights.kernels.octo.as_ref());
            assert!(wide.is_none_or(|k| std::ptr::eq(k, kernel)), "{name}: {rows} rows take its wide kernel");
            let got = weights.products(first, rows, &x, 1, Precision::Exact).unwrap();
            let want: Vec<f32> = (first..first + rows)
                .map(|r| dot_reference(&reference(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes]), &x))
                .collect();
            assert_same_bits(&format!("{name}, {rows} rows"), &got, &want);
        }
    }

    /// Weights reserved and then filled a run of rows at a time, on return and on a second stream, and filled
    /// again over rows already set, are the weights copied whole: each row's products have the same bits.
    #[test]
    fn weights_filled_in_runs_are_the_weights_uploaded_whole() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COLS: usize = 512;
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let (rows, cut) = (24, 9);
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = COLS / unit_values * unit_bytes;
            let mut bytes = noise(1300 + i as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let whole = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, COLS).unwrap().expect("a kernel");
            let mut runs = GpuWeights::reserve(&gpu, dtype, row_bytes, COLS, rows).unwrap().expect("a kernel");
            // Other rows first, where the last run will go: a slot filled again holds the later rows alone.
            runs.fill_rows(cut, &bytes[..(rows - cut) * row_bytes]).unwrap();
            runs.fill_rows(0, &bytes[..cut * row_bytes]).unwrap();
            let copies = gpu.device().new_stream().unwrap();
            // SAFETY: `bytes` lives until the stream is synchronised below.
            unsafe { runs.fill_rows_async(cut, &bytes[cut * row_bytes..], &copies) }.unwrap();
            copies.synchronize().unwrap();
            let x: Vec<f32> = noise(78, COLS).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
            let got = runs.products(0, rows, &x, 1, Precision::Exact).unwrap();
            let want = whole.products(0, rows, &x, 1, Precision::Exact).unwrap();
            assert_same_bits(&format!("{name}, filled in runs"), &got, &want);
            // Rows that are not whole, or past the end, are refused; so is a staged copy.
            assert!(runs.fill_rows(rows - 1, &bytes[..2 * row_bytes]).is_err(), "{name}: past the end");
            assert!(runs.fill_rows(0, &bytes[..row_bytes - 1]).is_err(), "{name}: part of a row");
        }
    }

    /// Weights staged from several runs of rows, on return and on a second stream, are those runs as one matrix:
    /// each row's products have the bits of the same rows uploaded whole.
    #[test]
    fn weights_staged_from_runs_are_the_runs_as_one_matrix() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COLS: usize = 512;
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let rows = 24;
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = COLS / unit_values * unit_bytes;
            let mut bytes = noise(1500 + i as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            // Rows 3..7, 12, and 18..24 of the matrix, in that order.
            let picked = [3..7, 12..13, 18..24];
            let runs: Vec<&[u8]> = picked.iter().map(|r| &bytes[r.start * row_bytes..r.end * row_bytes]).collect();
            let joined: Vec<u8> = runs.concat();
            let whole = GpuWeights::upload(&gpu, dtype, &joined, row_bytes, COLS).unwrap().expect("a kernel");
            let x: Vec<f32> = noise(79, COLS).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
            let want = whole.products(0, 11, &x, 1, Precision::Exact).unwrap();
            let staged = GpuWeights::stage_runs(&gpu, dtype, &runs, row_bytes, COLS).unwrap().expect("a kernel");
            let got = staged.products(0, 11, &x, 1, Precision::Exact).unwrap();
            assert_same_bits(&format!("{name}, staged from runs"), &got, &want);
            let copies = gpu.device().new_stream().unwrap();
            // SAFETY: `bytes` lives until the stream is synchronised below.
            let queued = unsafe { GpuWeights::stage_runs_async(&gpu, dtype, &runs, row_bytes, COLS, &copies) };
            let queued = queued.unwrap().expect("a kernel");
            copies.synchronize().unwrap();
            let got = queued.products(0, 11, &x, 1, Precision::Exact).unwrap();
            assert_same_bits(&format!("{name}, staged from runs on a stream"), &got, &want);
        }
    }

    /// Rows padded to whole groups of 128 for exact.cu (`lanes_cols`) keep every sum's bits, -0 included: products
    /// that underflow leave each running sum at -0, and the definition's result is -0; padding with +0 in both
    /// operands would have made it +0.
    #[test]
    fn padded_rows_keep_a_sum_of_minus_zero() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (cols, rows, n) = (160, 3, 40);
        let values = vec![1e-30f32; rows * cols];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let weights = GpuWeights::upload(&gpu, DTypeId::Float32, &bytes, 4 * cols, cols).unwrap().expect("a kernel");
        assert!(exact_lays_out(&gpu, n, cols) || gpu.exact.is_none(), "{n} tokens of {cols} take exact.cu");
        let x = vec![-1e-30f32; n * cols];
        let got = weights.products(0, rows, &x, n, Precision::Exact).unwrap();
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| (0..n).map(move |t| (r, t)))
            .map(|(r, t)| dot_reference(&values[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]))
            .collect();
        assert!(want.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()), "the definition gives -0");
        assert_same_bits("underflowing products, padded rows", &got, &want);
    }

    /// F32 matrices of few rows (a mixture's router), which `linear_one_staged_f32` computes: the definition,
    /// for widths its 16-byte copies take (2048; 2880 as gpt-oss's; 1000, not a multiple of 32), one they do
    /// not (99, not a multiple of 4: the plain copy), and runs of rows that start inside the matrix.
    #[test]
    fn f32_matrices_of_few_rows_give_the_bits_of_the_cpu_definition() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (cols, total, first, rows) in [(2048, 32, 0, 32), (2880, 40, 5, 32), (1000, 9, 1, 7), (99, 5, 0, 5)] {
            let row_bytes = 4 * cols;
            let values: Vec<f32> =
                noise(cols as u64, total * cols).iter().map(|&b| (f32::from(b) - 127.0) / 32.0).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let weights =
                GpuWeights::upload(&gpu, DTypeId::Float32, &bytes, row_bytes, cols).unwrap().expect("a kernel");
            assert!(weights.one_token_kernel(0, rows).3 > 0, "{cols} columns: the staged kernel");
            let x: Vec<f32> = noise(5, cols).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
            let got = weights.products(first, rows, &x, 1, Precision::Exact).unwrap();
            let want: Vec<f32> =
                (first..first + rows).map(|r| dot_reference(&values[r * cols..(r + 1) * cols], &x)).collect();
            assert_same_bits(&format!("F32, {cols} columns, {rows} rows from {first}"), &got, &want);
        }
    }

    #[test]
    fn several_matrices_with_one_input_are_each_their_own_product() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COLS: usize = 256;
        let matrix = |dtype: DTypeId, rows: usize, seed: u64| {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = COLS / unit_values * unit_bytes;
            let mut bytes = noise(seed, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, COLS).unwrap().unwrap()
        };
        // Different formats and row counts, as the Q, K and V of a block can have.
        let (a, b, c) =
            (matrix(DTypeId::GgmlQ4K, 9, 1), matrix(DTypeId::GgmlQ6K, 4, 2), matrix(DTypeId::Float16, 6, 3));
        for n in [1, 11] {
            let x: Vec<f32> = noise(40 + n as u64, n * COLS).iter().map(|&v| (f32::from(v) - 127.0) / 64.0).collect();
            let together = products_of(&[(&a, 0, 9), (&b, 1, 3), (&c, 0, 6)], &x, n, Precision::Exact).unwrap();
            let mut apart = a.products(0, 9, &x, n, Precision::Exact).unwrap();
            apart.extend(b.products(1, 3, &x, n, Precision::Exact).unwrap());
            apart.extend(c.products(0, 6, &x, n, Precision::Exact).unwrap());
            assert_same_bits(&format!("three matrices, {n} tokens"), &together, &apart);
        }
        // A part with other columns is refused.
        let narrow = GpuWeights::upload(&gpu, DTypeId::Float32, &[0; 512], 128, 32).unwrap().unwrap();
        assert!(products_of(&[(&a, 0, 1), (&narrow, 0, 1)], &[0.0; COLS], 1, Precision::Exact).is_err());
        assert!(products_of(&[], &[], 0, Precision::Exact).unwrap().is_empty());
    }

    /// Not a check: times the matrix kernel alone, on data already on the GPU, for each format.
    /// `cargo test --release --lib tests::time_ -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_matrix_kernel() {
        let Some((gpu, _guard)) = gpu() else { return };
        // A square-ish matrix, and the two shapes of a wide feed-forward (gemma4 E2B): many short rows
        // (gate, up) and few long ones (down), the second the hard case for one token. Each run goes
        // through COPIES copies of the matrix in turn, together larger than the GPU's L2 cache, so that
        // the weights come from memory as in a model, not from the cache.
        // TENSMATH_CUDA_TIME_FORMATS=q2_k,q6_k times those formats only, and TENSMATH_CUDA_TIME_TOKENS=1 that token count.
        let only = std::env::var("TENSMATH_CUDA_TIME_FORMATS").ok();
        let tokens: Vec<usize> = match std::env::var("TENSMATH_CUDA_TIME_TOKENS") {
            Ok(list) => list.split(',').filter_map(|n| n.parse().ok()).collect(),
            Err(_) => vec![1, 16, 64, 256],
        };
        const COPIES: usize = 8;
        for (rows, cols) in [(8192, 2048), (12288, 1536), (1536, 12288), (4864, 896)] {
            for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
                if only.as_ref().is_some_and(|list| !list.split(',').any(|f| f == name)) {
                    continue;
                }
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(300 + i as u64, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let copies: Vec<GpuWeights> = (0..COPIES)
                    .map(|_| GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap())
                    .collect();
                for &n in &tokens {
                    let x: Vec<f32> = noise(9, n * cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                    let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                    gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                    let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                    let run = |w: &GpuWeights, y: &mut PooledBuffer| {
                        launch_products(&[(w, 0, rows)], x_gpu.buffer(), 0, x.len(), n, y.buffer_mut()).unwrap()
                    };
                    run(&copies[0], &mut y);
                    gpu.device.synchronize().unwrap();
                    let reps = if n == 1 { 25 * COPIES } else { 3 * COPIES };
                    let start = std::time::Instant::now();
                    for r in 0..reps {
                        run(&copies[r % COPIES], &mut y);
                    }
                    gpu.device.synchronize().unwrap();
                    let seconds = start.elapsed().as_secs_f64() / reps as f64;
                    eprintln!(
                        "{name:5} {rows} x {cols}, {n:3} tokens: {:7.1} us, weights read at {:6.1} GB/s",
                        seconds * 1e6,
                        bytes.len() as f64 / seconds / 1e9
                    );
                }
            }
        }
    }

    /// Not a check: one token against `rows` rows of a matrix, for a model's shapes (by default Llama-3.1-8B's
    /// feed-forward down, 4096 x 14336, and attention output, 4096 x 4096), to see how the read rate depends on the
    /// rows of a launch and on a kernel's layout. TENSMATH_CUDA_TIME_FORMATS,
    /// TENSMATH_CUDA_TIME_COLS and TENSMATH_CUDA_TIME_ROWS choose the formats, widths and row counts.
    ///
    /// The weights must come from memory, as in a model, where a matrix is read once a token among gigabytes of
    /// others: every launch reads another window of rows, of as many copies of a 16,384-row matrix as make 600 MB,
    /// so that no byte is read again before 600 MB of others. (A first version read the same first rows of a few
    /// copies; for small shapes those fitted the GPU's second-level cache, and its timings, of a cache, chose
    /// read-aheads that were wrong for memory.)
    /// `cargo test --release --lib tests::time_one_token_rows -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_one_token_rows() {
        let Some((gpu, _guard)) = gpu() else { return };
        const TOTAL: usize = 16384;
        const COLD_BYTES: usize = 600_000_000;
        let only = std::env::var("TENSMATH_CUDA_TIME_FORMATS").unwrap_or_else(|_| "q4_k,q6_k".into());
        let list = |name: &str, default: &[usize]| -> Vec<usize> {
            match std::env::var(name) {
                Ok(list) => list.split(',').filter_map(|n| n.parse().ok()).collect(),
                Err(_) => default.to_vec(),
            }
        };
        let widths = list("TENSMATH_CUDA_TIME_COLS", &[14336, 4096]);
        let counts = list("TENSMATH_CUDA_TIME_ROWS", &[1024, 2048, 3072, 3456, 3840, 4096, 5120, 6912, 8192]);
        for (dtype, name) in FORMATS.into_iter().filter(|(_, name)| only.split(',').any(|f| f == *name)) {
            for &cols in &widths {
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(77, TOTAL * row_bytes);
                tame_scales(dtype, &mut bytes);
                let n_copies = COLD_BYTES.div_ceil(bytes.len()).max(2);
                let copies: Vec<GpuWeights> = (0..n_copies)
                    .map(|_| GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap())
                    .collect();
                let x: Vec<f32> = noise(9, cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let mut y = gpu.scratch.take(4 * TOTAL).unwrap();
                for &rows in counts.iter().filter(|&&rows| rows <= TOTAL) {
                    let windows = TOTAL / rows;
                    let run = |r: usize, y: &mut PooledBuffer| {
                        let first = (r / n_copies) % windows * rows;
                        launch_products(
                            &[(&copies[r % n_copies], first, rows)],
                            x_gpu.buffer(),
                            0,
                            x.len(),
                            1,
                            y.buffer_mut(),
                        )
                        .unwrap()
                    };
                    run(0, &mut y);
                    gpu.device.synchronize().unwrap();
                    // About 2 GB of weights a timing, at least 60 launches.
                    let reps = (2_000_000_000 / (rows * row_bytes)).clamp(60, 4000);
                    let mut best = f64::INFINITY;
                    for attempt in 0..3 {
                        let start = std::time::Instant::now();
                        for r in 0..reps {
                            run(attempt * reps + r + 1, &mut y);
                        }
                        gpu.device.synchronize().unwrap();
                        best = best.min(start.elapsed().as_secs_f64() / reps as f64);
                    }
                    eprintln!(
                        "{name} {rows:5} x {cols:5}: {:7.1} us, {:6.1} GB/s",
                        best * 1e6,
                        (rows * row_bytes) as f64 / best / 1e9
                    );
                }
            }
        }
    }

    /// The fast mode for the formats llama.cpp packs without integer kernels here (none since 2026-11-19, so this guards a
    /// format added to a packing before its integer kernels): the
    /// activations packed, dequantised and multiplied exactly, the bits of the CPU's `FastCpu::Dequantised`.
    #[test]
    fn fast_products_of_formats_without_integer_kernels_are_the_cpus() {
        let Some((gpu, _guard)) = gpu() else { return };
        const ROWS: usize = 19;
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let Some(packing) = tensmath::packing::vec_dot_packing(dtype) else { continue };
            if fast::packing_for(dtype).is_some() {
                continue;
            }
            let (unit_bytes, unit_values) = unit(dtype);
            let cols = 1024;
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(300 + i as u64, ROWS * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().expect("a kernel");
            assert_eq!(weights.fast_rewrite(), Some(Rewrite::Dequantised(packing)));
            for n in [1, 3, 40, 70] {
                let x: Vec<f32> =
                    noise(9 + n as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.0) / 64.0).collect();
                let got = weights.products(0, ROWS, &x, n, Precision::Fast).unwrap();
                let values = tensmath::packing::PackedRows::pack(&x, n, cols, packing).values();
                let mut want = Vec::new();
                for r in 0..ROWS {
                    let row = reference(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes]);
                    for t in 0..n {
                        want.push(dot_reference(&row, &values[t * cols..(t + 1) * cols]));
                    }
                }
                assert_same_bits(&format!("{name}, fast, {n} tokens"), &got, &want);
            }
        }
    }

    #[test]
    fn what_cannot_go_to_the_gpu_is_declined_not_refused() {
        let Some((gpu, _guard)) = gpu() else { return };
        // A format without a kernel (Q8_K, the activations' packing), and a row that is not whole blocks: both stay on
        // the CPU.
        let q8_k = DTypeId::GgmlQ8K.info().block.expect("a block format");
        let (bytes, values) = (q8_k.bytes as usize, q8_k.elements as usize);
        assert!(GpuWeights::upload(&gpu, DTypeId::GgmlQ8K, &vec![0; bytes], bytes, values).unwrap().is_none());
        assert!(GpuWeights::upload(&gpu, DTypeId::GgmlQ8_0, &[0; 70], 35, 32).unwrap().is_none());
        assert!(!gpu.supports(DTypeId::GgmlQ8K) && gpu.supports(DTypeId::GgmlQ2_0) && gpu.supports(DTypeId::GgmlNvfp4));
        // Weights count against the budget while they live, as the GPU memory they take (`Gpu::lasting_bytes`).
        let before = gpu.available_for_weights();
        let weights = GpuWeights::upload(&gpu, DTypeId::Float32, &[0; 4096], 128, 32).unwrap().unwrap();
        let taken = gpu.lasting_bytes(4096 + WEIGHTS_SPARE);
        assert!(taken >= 4096 + WEIGHTS_SPARE as u64);
        assert_eq!(gpu.available_for_weights(), before - taken);
        // A call that does not fit the matrix is an error, not a wrong answer.
        assert!(weights.products(30, 3, &[0.0; 32], 1, Precision::Exact).is_err());
        assert!(weights.products(0, 1, &[0.0; 33], 1, Precision::Exact).is_err());
        assert!(weights.products(0, 0, &[], 0, Precision::Exact).unwrap().is_empty());
        drop(weights);
        assert_eq!(gpu.available_for_weights(), before);
    }

    #[test]
    fn packing_on_the_gpu_gives_the_bytes_of_packing_rs() {
        let Some((gpu, _guard)) = gpu() else { return };
        // Two rows of 512 values, with a block of zeros, equal magnitudes of both signs and halves.
        let mut x: Vec<f32> = noise(77, 1024).iter().map(|&b| (f32::from(b) - 127.5) / 13.0).collect();
        x[256..512].fill(0.0);
        x[600] = -9.75;
        x[640] = 9.75;
        let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
        gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
        for packing in [fast::Packing::Q8_0, fast::Packing::Q8K, fast::Packing::Q8_1] {
            let packed = gpu.pack(x_gpu.buffer(), 0, 2, 512, packing).unwrap();
            let (qs, d) = packed.download(&gpu).unwrap();
            let (want_qs, want_d): (Vec<i8>, Vec<f32>) = match packing {
                fast::Packing::Q8_0 => {
                    let p = tensmath::packing::quantize_row_q8_0(&x);
                    (p.qs, p.d)
                }
                fast::Packing::Q8K => {
                    let p = tensmath::packing::quantize_row_q8_k(&x);
                    (p.qs, p.d)
                }
                // The scales and sums in pairs.
                fast::Packing::Q8_1 => {
                    let p = tensmath::packing::quantize_row_q8_1(&x);
                    (p.qs, p.d.iter().zip(&p.s).flat_map(|(&d, &s)| [d, s]).collect())
                }
            };
            assert_eq!(qs, want_qs, "{packing:?} values");
            assert_same_bits(&format!("{packing:?} scales"), &d, &want_d);
        }
    }

    /// Rows packed once and gathered (`Gpu::gather_packed`) are the bytes of packing the gathered rows.
    #[test]
    fn gathered_packed_rows_are_the_rows_packed_again() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n, cols) = (5, 768);
        let x: Vec<f32> = noise(78, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 13.0).collect();
        let idx = [4u32, 0, 0, 3, 1, 2, 4];
        let again: Vec<f32> = idx.iter().flat_map(|&r| x[r as usize * cols..][..cols].to_vec()).collect();
        let on_gpu = |v: &[f32]| {
            let mut b = gpu.device.allocate(4 * v.len()).unwrap();
            gpu.device.upload(f32_bytes(v), &mut b, 0).unwrap();
            b
        };
        // From an element that is not the first.
        let bits: Vec<f32> = [9, 9].iter().chain(&idx).map(|&i| f32::from_bits(i)).collect();
        let (x, again, idx_gpu) = (on_gpu(&x), on_gpu(&again), on_gpu(&bits));
        for packing in [fast::Packing::Q8_0, fast::Packing::Q8K, fast::Packing::Q8_1] {
            let once = gpu.pack(&x, 0, n, cols, packing).unwrap();
            let got = gpu.gather_packed(&once, &idx_gpu, 2, idx.len()).unwrap().download(&gpu).unwrap();
            let want = gpu.pack(&again, 0, idx.len(), cols, packing).unwrap().download(&gpu).unwrap();
            assert_eq!(got.0, want.0, "{packing:?} values");
            assert_same_bits(&format!("{packing:?} scales"), &got.1, &want.1);
        }
    }

    /// One token's products with two or three matrices in one launch (`Gpu::product_one_parts`,
    /// `Gpu::product_fast_parts`) give the bits of one launch each, for every format and kernel kind (one,
    /// quad, octo), with rows of different counts, biases and scales; and parts that cannot share a launch
    /// are refused.
    #[test]
    fn merged_one_token_products_are_the_single_ones() {
        let Some((gpu, _guard)) = gpu() else { return };
        let cols = 2048;
        let floats = |values: &[f32]| -> GpuBuffer {
            let mut b = gpu.device.allocate(4 * values.len().max(1)).unwrap();
            gpu.device.upload(f32_bytes(values), &mut b, 0).unwrap();
            b
        };
        let read = |b: &GpuBuffer, n: usize| {
            let mut v = vec![0.0f32; n];
            gpu.device.download(b, 0, f32_bytes_mut(&mut v)).unwrap();
            v
        };
        let x: Vec<f32> = noise(700, cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
        let x_gpu = floats(&x);
        let mut merges = 0;
        for (i, (dtype, _)) in FORMATS.iter().enumerate() {
            let dtype = *dtype;
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            // Q, K and V of a small model: K and V a quarter of Q, the second with a bias and a scale.
            let heights = [512, 128, 130];
            let weights: Vec<GpuWeights> = heights
                .iter()
                .enumerate()
                .map(|(j, &rows)| {
                    let mut bytes = noise(800 + 10 * i as u64 + j as u64, rows * row_bytes);
                    tame_scales(dtype, &mut bytes);
                    GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap()
                })
                .collect();
            let values: Vec<f32> = noise(900, 130).iter().map(|&b| f32::from(b) / 7.0).collect();
            let bias = gpu.upload_vector(&values).unwrap().unwrap();
            let settings = [(None, false, 1.0f32), (Some(&bias), true, 0.75), (None, true, 1.5)];
            for fast in [false, true] {
                if fast && weights[0].fast_packing().is_none() {
                    continue;
                }
                let packed = weights[0].fast_packing().map(|p| gpu.pack(&x_gpu, 0, 1, cols, p).unwrap());
                let mut singles: Vec<GpuBuffer> = Vec::new();
                for (j, w) in weights.iter().enumerate() {
                    let (b, affine, scale) = settings[j];
                    let mut y = gpu.device.allocate(4 * heights[j]).unwrap();
                    if fast {
                        gpu.product_fast_into(w, 0, heights[j], packed.as_ref().unwrap(), &mut y, 0, b, affine, scale)
                    } else {
                        gpu.product_one_into(w, 0, heights[j], &x_gpu, 0, &mut y, 0, b, affine, scale)
                    }
                    .unwrap();
                    singles.push(y);
                }
                for count in [2, 3] {
                    let mut ys: Vec<GpuBuffer> =
                        (0..count).map(|j| gpu.device.allocate(4 * heights[j]).unwrap()).collect();
                    let mut parts: Vec<OnePart> = ys
                        .iter_mut()
                        .enumerate()
                        .map(|(j, y)| OnePart {
                            weights: &weights[j],
                            first_row: 0,
                            rows: heights[j],
                            dst: y,
                            dst_at: 0,
                            bias: settings[j].0,
                            affine: settings[j].1,
                            scale: settings[j].2,
                        })
                        .collect();
                    let merged = if fast {
                        gpu.product_fast_parts(&mut parts, packed.as_ref().unwrap()).unwrap()
                    } else {
                        gpu.product_one_parts(&mut parts, &x_gpu, 0).unwrap()
                    };
                    drop(parts);
                    // The four- and eight-row kernels need at least OCTO_FROM_ROWS rows for the eight-row form;
                    // where the parts would take different kernels the launch is refused, which is allowed.
                    if !merged {
                        assert!(!fast, "{dtype:?}: the fast parts share a kernel");
                        eprintln!("{dtype:?}: {count} parts not merged");
                        continue;
                    }
                    merges += 1;
                    for j in 0..count {
                        assert_same_bits(
                            &format!("{dtype:?} fast {fast} part {j} of {count}"),
                            &read(&ys[j], heights[j]),
                            &read(&singles[j], heights[j]),
                        );
                    }
                }
            }
        }
        // Row ranges of one matrix (a fused QKV): parts at first rows 0, 300 and 428 of a 640-row matrix, with
        // one bias over all its rows, against the single launches of the same ranges.
        for (i, (dtype, _)) in FORMATS.iter().enumerate() {
            let dtype = *dtype;
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(950 + i as u64, 640 * row_bytes);
            tame_scales(dtype, &mut bytes);
            let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let values: Vec<f32> = noise(990, 640).iter().map(|&b| f32::from(b) / 9.0).collect();
            let bias = gpu.upload_vector(&values).unwrap().unwrap();
            let ranges = [(0, 300), (300, 128), (428, 212)];
            let mut singles = Vec::new();
            for &(first, rows) in &ranges {
                let mut y = gpu.device.allocate(4 * rows).unwrap();
                gpu.product_one_into(&w, first, rows, &x_gpu, 0, &mut y, 0, Some(&bias), true, 0.5).unwrap();
                singles.push(read(&y, rows));
            }
            let mut ys: Vec<GpuBuffer> =
                ranges.iter().map(|&(_, rows)| gpu.device.allocate(4 * rows).unwrap()).collect();
            let mut parts: Vec<OnePart> = ys
                .iter_mut()
                .zip(ranges)
                .map(|(y, (first, rows))| OnePart {
                    weights: &w,
                    first_row: first,
                    rows,
                    dst: y,
                    dst_at: 0,
                    bias: Some(&bias),
                    affine: true,
                    scale: 0.5,
                })
                .collect();
            if gpu.product_one_parts(&mut parts, &x_gpu, 0).unwrap() {
                merges += 1;
                drop(parts);
                for (j, &(_, rows)) in ranges.iter().enumerate() {
                    assert_same_bits(&format!("{dtype:?} range {j}"), &read(&ys[j], rows), &singles[j]);
                }
            }
        }
        eprintln!("{merges} merged launches");
        assert!(merges >= 33, "most formats merge");
        // Parts of different formats or widths do not share a launch.
        let q8 = GpuWeights::upload(&gpu, DTypeId::GgmlQ8_0, &vec![0u8; 34 * 64 * 4], 34 * 64, cols).unwrap().unwrap();
        let f32w =
            GpuWeights::upload(&gpu, DTypeId::Float32, &vec![0u8; 4 * cols * 4], 4 * cols, cols).unwrap().unwrap();
        let (mut a, mut b) = (gpu.device.allocate(16).unwrap(), gpu.device.allocate(16).unwrap());
        let part = |w, y| OnePart {
            weights: w,
            first_row: 0,
            rows: 4,
            dst: y,
            dst_at: 0,
            bias: None,
            affine: false,
            scale: 1.0,
        };
        assert!(!gpu.product_one_parts(&mut [part(&q8, &mut a), part(&f32w, &mut b)], &x_gpu, 0).unwrap());
    }

    /// The fast products against their definition in float64: the dequantised weights times the
    /// packed activations (d * q). Only the order of the float32 sums may differ.
    #[test]
    fn fast_products_are_the_packed_product() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, cols) = (37, 2048);
        for (i, dtype) in [
            DTypeId::GgmlQ4_0,
            DTypeId::GgmlQ5_0,
            DTypeId::GgmlQ4_1,
            DTypeId::GgmlQ5_1,
            DTypeId::GgmlQ8_0,
            DTypeId::GgmlQ4K,
            DTypeId::GgmlQ5K,
            DTypeId::GgmlQ6K,
            DTypeId::GgmlMxfp4,
            DTypeId::GgmlNvfp4,
            DTypeId::GgmlQ3K,
            DTypeId::GgmlIq4Nl,
            DTypeId::GgmlIq4Xs,
            DTypeId::GgmlQ2K,
            DTypeId::GgmlIq2Xxs,
            DTypeId::GgmlIq2Xs,
            DTypeId::GgmlIq2S,
            DTypeId::GgmlIq3Xxs,
            DTypeId::GgmlIq3S,
            DTypeId::GgmlIq1S,
            DTypeId::GgmlIq1M,
            DTypeId::GgmlTq1_0,
            DTypeId::GgmlTq2_0,
            DTypeId::GgmlQ2_0,
        ]
        .into_iter()
        .enumerate()
        {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(500 + i as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let packing = w.fast_packing().expect("a fast kernel");
            let x: Vec<f32> = noise(600 + i as u64, cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
            let mut x_gpu = gpu.scratch.take(4 * cols).unwrap();
            gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
            let packed = gpu.pack(x_gpu.buffer(), 0, 1, cols, packing).unwrap();
            let mut y = gpu.scratch.take(4 * rows).unwrap();
            gpu.product_fast_into(&w, 0, rows, &packed, y.buffer_mut(), 0, None, false, 1.0).unwrap();
            let mut got = vec![0.0f32; rows];
            gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
            // The packed row as values.
            let a: Vec<f64> = match packing {
                fast::Packing::Q8_0 | fast::Packing::Q8_1 => {
                    let p = tensmath::packing::quantize_row_q8_0(&x);
                    p.qs.iter().enumerate().map(|(k, &q)| f64::from(p.d[k / 32]) * f64::from(q)).collect()
                }
                fast::Packing::Q8K => {
                    let p = tensmath::packing::quantize_row_q8_k(&x);
                    p.qs.iter().enumerate().map(|(k, &q)| f64::from(p.d[k / 256]) * f64::from(q)).collect()
                }
            };
            // Q4_1 and Q5_1: their minimums multiply Q8_1's f16 block sums, not the sums of the values; the CPU's
            // product is their definition.
            let cpu = tensmath::packing::PackedRows::pack(&x, 1, cols, packing);
            let (mut worst, mut exact_worst, mut largest) = (0.0f64, 0.0f64, 0.0f64);
            for r in 0..rows {
                let wr = reference(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes]);
                let want: f64 = if packing == fast::Packing::Q8_1 {
                    f64::from(tensmath::packed::product_reference(
                        dtype,
                        &bytes[r * row_bytes..(r + 1) * row_bytes],
                        &cpu,
                        0,
                    ))
                } else {
                    wr.iter().zip(&a).map(|(&w, &a)| f64::from(w) * a).sum()
                };
                let exact: f64 = wr.iter().zip(&x).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum();
                worst = worst.max((f64::from(got[r]) - want).abs());
                exact_worst = exact_worst.max((f64::from(got[r]) - exact).abs());
                largest = largest.max(want.abs());
            }
            eprintln!(
                "{dtype:?}: {:.1e} of the largest output from the packed product, {:.1e} from the exact",
                worst / largest,
                exact_worst / largest
            );
            assert!(worst <= 2e-5 * largest, "{dtype:?}: {worst} against outputs up to {largest}");
        }
    }

    /// Not a check: how long the driver takes to load each file of kernels, in seconds. Run with
    /// `CUDA_CACHE_DISABLE=1` for the first load on a machine, when the driver compiles the PTX for its GPU; without
    /// it, for a load from the driver's cache of earlier compilations.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_module_loads() {
        let Ok(device) = crate::Device::open(0) else { return };
        let mut files: Vec<(String, &str)> = vec![
            ("linear/common".into(), COMMON_PTX),
            ("exact".into(), EXACT_PTX),
            ("bf16".into(), BF16_PTX),
            ("ops".into(), ops::OPS_PTX),
        ];
        for (_, name) in FORMATS {
            files.push((format!("linear/{name}"), linear_ptx(name).unwrap()));
            if let Some(ptx) = mma_ptx(name) {
                files.push((format!("mma/{name}"), ptx));
            }
        }
        let (mut seconds, mut bytes, mut kernels) = (0.0, 0, 0);
        for (name, ptx) in files {
            let start = std::time::Instant::now();
            let loaded = device.load_module(ptx).is_ok();
            let (took, count) = (start.elapsed().as_secs_f64(), ptx.matches(".visible .entry ").count());
            println!(
                "{name:15} {took:6.2} s  {:5.2} MB  {count:4} kernels{}",
                ptx.len() as f64 / 1e6,
                if loaded { "" } else { "  (refused)" }
            );
            (seconds, bytes, kernels) = (seconds + took, bytes + ptx.len(), kernels + count);
        }
        println!("{:15} {seconds:6.2} s  {:5.2} MB  {kernels:4} kernels", "all", bytes as f64 / 1e6);
    }

    /// Not a check: the exact products of many tokens, the tiled kernel against `linear_exact_f32` (after
    /// decoding), weights cycled through copies larger than the L2 cache, microseconds.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_exact_kernel() {
        let Some((gpu, _guard)) = gpu() else { return };
        let shapes: Vec<(usize, usize)> = match std::env::var("EXACT_SHAPES") {
            Ok(v) => v
                .split(',')
                .map(|s| {
                    let (r, c) = s.split_once('x').unwrap();
                    (r.parse().unwrap(), c.parse().unwrap())
                })
                .collect(),
            Err(_) => {
                vec![(4864, 896), (896, 4864), (8192, 2048), (2048, 8192), (12288, 1536), (1536, 12288), (1024, 1024)]
            }
        };
        let formats: Vec<String> =
            std::env::var("EXACT_FORMATS").unwrap_or("q4_k,q8_0".into()).split(',').map(String::from).collect();
        let tokens: Vec<usize> = std::env::var("EXACT_TOKENS")
            .unwrap_or("16,32,48,64,128,256".into())
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        const COPIES: usize = 4;
        for (rows, cols) in shapes {
            for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
                if !formats.iter().any(|f| f == name) {
                    continue;
                }
                let (unit_bytes, unit_values) = unit(dtype);
                if !cols.is_multiple_of(unit_values) {
                    continue;
                }
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(300 + i as u64, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let copies: Vec<GpuWeights> = (0..COPIES)
                    .map(|_| GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap())
                    .collect();
                let mut line = format!("{name:5} {rows:5} x {cols:5}:");
                for &n in &tokens {
                    let x: Vec<f32> = noise(9, n * cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                    let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                    gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                    let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                    let mut time = |off: bool| {
                        EXACT_OFF.store(off, std::sync::atomic::Ordering::Relaxed);
                        let mut run = |w: &GpuWeights| {
                            launch_products(&[(w, 0, rows)], x_gpu.buffer(), 0, x.len(), n, y.buffer_mut()).unwrap()
                        };
                        run(&copies[0]);
                        gpu.device.synchronize().unwrap();
                        let reps = 8 * COPIES;
                        let start = std::time::Instant::now();
                        for r in 0..reps {
                            run(&copies[r % COPIES]);
                        }
                        gpu.device.synchronize().unwrap();
                        EXACT_OFF.store(false, std::sync::atomic::Ordering::Relaxed);
                        start.elapsed().as_secs_f64() / reps as f64 * 1e6
                    };
                    let (old, new) = (time(true), time(false));
                    line += &format!("  {n}: {old:.0}/{new:.0}");
                }
                eprintln!("{line}");
            }
        }
    }

    /// Not a check: `decode_lanes_<format>` alone, values per second.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_lane_decoders() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, cols) = (8192, 2048);
        for (i, (dtype, name)) in FORMATS.into_iter().enumerate() {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(300 + i as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            for slab_rows in [1024usize, 8192] {
                let mut out = gpu.scratch.take(4 * slab_rows * cols).unwrap();
                let mut run = |s0: usize| {
                    decode_lanes_into(&w.kernels, w.memory(), s0 * row_bytes, slab_rows * cols, out.buffer_mut())
                        .unwrap()
                };
                run(0);
                gpu.device.synchronize().unwrap();
                let reps = 40;
                let start = std::time::Instant::now();
                for r in 0..reps {
                    run((r * slab_rows) % rows);
                }
                gpu.device.synchronize().unwrap();
                let seconds = start.elapsed().as_secs_f64() / reps as f64;
                eprintln!(
                    "{name:5} {slab_rows:5} rows of {cols}: {:7.1} us, {:6.2} G values/s, writes {:5.0} GB/s",
                    seconds * 1e6,
                    (slab_rows * cols) as f64 / seconds / 1e9,
                    4.0 * (slab_rows * cols) as f64 / seconds / 1e9
                );
            }
        }
    }

    /// Not a check: variants of `linear_exact_f32` (exact.cu) on float32 weights, each checked against it.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_exact_variants() {
        let Some((gpu, _guard)) = gpu() else { return };
        let module = gpu.device.load_module(EXACT_PTX).unwrap();
        let variants: Vec<(String, ExactTiles)> = EXACT_PTX
            .lines()
            .filter_map(|l| l.strip_prefix(".visible .entry "))
            .map(|l| l.trim_end_matches('(').to_string())
            .map(|name| {
                let tiles = if name == "linear_exact_f32" {
                    EXACT_SMALL
                } else if name == "linear_exact_f32_wide" {
                    EXACT_WIDE
                } else {
                    // exact_v_<WR>x<WT>_<GR>x<GT>_<SC>_<ST>[_<min blocks>]
                    let p: Vec<usize> =
                        name.trim_start_matches("exact_v_").split(['x', '_']).map(|v| v.parse().unwrap()).collect();
                    ExactTiles {
                        rows: p[0] * p[2],
                        tokens: p[1] * p[3],
                        threads: 32 * (p[2] * p[3]) as u32,
                        stages: p[5],
                        per_multiprocessor: 1,
                    }
                };
                (name, tiles)
            })
            .collect();
        // Rows in the order `decode_lanes_<format>` writes them.
        let lane_order = |v: &[f32]| -> Vec<f32> {
            v.chunks(128).flat_map(|g| (0..128).map(move |i| g[32 * (i % 4) + i / 4])).collect()
        };
        // Slabs as `launch_exact` makes them: up to 16 MB, which stay in the L2 cache.
        for (rows, cols) in [(1920, 2048), (320, 12288), (4096, 896)] {
            let w: Vec<f32> = noise(5, rows * cols).iter().map(|&b| (f32::from(b) - 127.5) / 64.0).collect();
            let mut w_gpu = gpu.scratch.take(4 * w.len()).unwrap();
            gpu.device.upload(f32_bytes(&lane_order(&w)), w_gpu.buffer_mut(), 0).unwrap();
            for n in [64usize, 256] {
                let x: Vec<f32> = noise(9, n * cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&lane_order(&x)), x_gpu.buffer_mut(), 0).unwrap();
                // A sample of the outputs from the definition.
                let sample: Vec<(usize, usize, f32)> = (0..997)
                    .map(|i| {
                        let (r, t) = ((i * 7919) % rows, (i * 104_729) % n);
                        (r, t, dot_reference(&w[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]))
                    })
                    .collect();
                for (name, tiles) in &variants {
                    let f = module.function(name).unwrap();
                    f.allow_shared(tiles.shared_bytes()).unwrap();
                    let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                    let mut run = || {
                        launch_exact_tiles(
                            &f,
                            *tiles,
                            w_gpu.buffer(),
                            0,
                            cols,
                            rows,
                            x_gpu.buffer(),
                            0,
                            n,
                            y.buffer_mut(),
                            Place::by_rows(0, n),
                        )
                        .unwrap()
                    };
                    run();
                    gpu.device.synchronize().unwrap();
                    let reps = 20;
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        run();
                    }
                    gpu.device.synchronize().unwrap();
                    let seconds = start.elapsed().as_secs_f64() / reps as f64;
                    let mut got = vec![0.0f32; rows * n];
                    gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                    let same = sample.iter().all(|&(r, t, want)| got[r * n + t].to_bits() == want.to_bits());
                    eprintln!(
                        "{rows:5} x {cols:5}, {n:3} tokens, {name:24}: {:8.1} us, {:5.2} TFLOPS{}",
                        seconds * 1e6,
                        2.0 * (rows * cols * n) as f64 / seconds / 1e12,
                        if same { "" } else { "  DIFFERENT BITS" }
                    );
                }
            }
        }
    }

    /// Not a check: the fast one-token products against the exact ones, weights from memory.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_fast_kernels() {
        let Some((gpu, _guard)) = gpu() else { return };
        const COPIES: usize = 8;
        for (rows, cols) in [(8192, 2048), (2048, 8192)] {
            for dtype in [
                DTypeId::GgmlQ4_0,
                DTypeId::GgmlQ5_0,
                DTypeId::GgmlQ4_1,
                DTypeId::GgmlQ5_1,
                DTypeId::GgmlQ8_0,
                DTypeId::GgmlQ4K,
                DTypeId::GgmlQ5K,
                DTypeId::GgmlQ6K,
                DTypeId::GgmlMxfp4,
                DTypeId::GgmlNvfp4,
                DTypeId::GgmlQ3K,
                DTypeId::GgmlIq4Nl,
                DTypeId::GgmlIq4Xs,
                DTypeId::GgmlQ2K,
                DTypeId::GgmlIq2Xxs,
                DTypeId::GgmlIq2Xs,
                DTypeId::GgmlIq2S,
                DTypeId::GgmlIq3Xxs,
                DTypeId::GgmlIq3S,
                DTypeId::GgmlIq1S,
                DTypeId::GgmlIq1M,
                DTypeId::GgmlTq1_0,
                DTypeId::GgmlTq2_0,
                DTypeId::GgmlQ2_0,
            ] {
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(9, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let copies: Vec<GpuWeights> = (0..COPIES)
                    .map(|_| GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap())
                    .collect();
                let x: Vec<f32> = noise(10, cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * cols).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let mut y = gpu.scratch.take(4 * rows).unwrap();
                let packing = copies[0].fast_packing().unwrap();
                let mut time = |fast: bool| {
                    let reps = 25 * COPIES;
                    gpu.device.synchronize().unwrap();
                    let start = std::time::Instant::now();
                    for r in 0..reps {
                        let w = &copies[r % COPIES];
                        if fast {
                            let packed = gpu.pack(x_gpu.buffer(), 0, 1, cols, packing).unwrap();
                            gpu.product_fast_into(w, 0, rows, &packed, y.buffer_mut(), 0, None, false, 1.0).unwrap();
                        } else {
                            gpu.product_one_into(w, 0, rows, x_gpu.buffer(), 0, y.buffer_mut(), 0, None, false, 1.0)
                                .unwrap();
                        }
                    }
                    gpu.device.synchronize().unwrap();
                    start.elapsed().as_secs_f64() / reps as f64
                };
                let (exact, fast) = (time(false), time(true));
                eprintln!(
                    "{dtype:?} {rows} x {cols}: exact {:6.1} us ({:5.1} GB/s), fast {:6.1} us ({:5.1} GB/s, packing included)",
                    exact * 1e6,
                    bytes.len() as f64 / exact / 1e9,
                    fast * 1e6,
                    bytes.len() as f64 / fast / 1e9
                );
            }
        }
    }

    /// The tensor-core products against the packed product in float64, for many tokens with partial tiles.
    #[test]
    fn tensor_core_products_are_the_packed_product() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, cols) = (100, 512);
        // 5 tokens take the integer kernels, 9 and 70 the tensor cores.
        for n in [5usize, 9, 70] {
            for (i, dtype) in [
                DTypeId::GgmlQ4_0,
                DTypeId::GgmlQ5_0,
                DTypeId::GgmlQ4_1,
                DTypeId::GgmlQ5_1,
                DTypeId::GgmlQ8_0,
                DTypeId::GgmlQ4K,
                DTypeId::GgmlQ5K,
                DTypeId::GgmlQ6K,
                DTypeId::GgmlMxfp4,
                DTypeId::GgmlNvfp4,
                DTypeId::GgmlQ3K,
                DTypeId::GgmlIq4Nl,
                DTypeId::GgmlIq4Xs,
                DTypeId::GgmlQ2K,
                DTypeId::GgmlIq2Xxs,
                DTypeId::GgmlIq2Xs,
                DTypeId::GgmlIq2S,
                DTypeId::GgmlIq3Xxs,
                DTypeId::GgmlIq3S,
                DTypeId::GgmlIq1S,
                DTypeId::GgmlIq1M,
                DTypeId::GgmlTq1_0,
                DTypeId::GgmlTq2_0,
                DTypeId::GgmlQ2_0,
            ]
            .into_iter()
            .enumerate()
            {
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(700 + i as u64, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
                let Some(packing) = Gpu::products_fast_cover(&[(&w, 0, rows)], n) else {
                    eprintln!("skipped, no tensor-core kernels on this GPU");
                    return;
                };
                let x: Vec<f32> =
                    noise(800 + i as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                // Rows 3 .. 3 + 90 of the matrix, as a part that starts inside it.
                let (first, take) = (3, 90);
                let mut y = gpu.scratch.take(4 * take * n).unwrap();
                gpu.products_fast(&[(&w, first, take)], &packed, y.buffer_mut()).unwrap();
                let mut got = vec![0.0f32; take * n];
                gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                let (mut worst, mut largest) = (0.0f64, 0.0f64);
                for t in 0..n {
                    let row = &x[t * cols..(t + 1) * cols];
                    let a: Vec<f64> = match packing {
                        fast::Packing::Q8_0 | fast::Packing::Q8_1 => {
                            let p = tensmath::packing::quantize_row_q8_0(row);
                            p.qs.iter().enumerate().map(|(k, &q)| f64::from(p.d[k / 32]) * f64::from(q)).collect()
                        }
                        fast::Packing::Q8K => {
                            let p = tensmath::packing::quantize_row_q8_k(row);
                            p.qs.iter().enumerate().map(|(k, &q)| f64::from(p.d[k / 256]) * f64::from(q)).collect()
                        }
                    };
                    // Q4_1 and Q5_1: the CPU's product is their definition (Q8_1's f16 block sums).
                    let cpu = tensmath::packing::PackedRows::pack(row, 1, cols, packing);
                    for r in 0..take {
                        let wbytes = &bytes[(first + r) * row_bytes..(first + r + 1) * row_bytes];
                        let wr = reference(dtype, wbytes);
                        let want: f64 = if packing == fast::Packing::Q8_1 {
                            f64::from(tensmath::packed::product_reference(dtype, wbytes, &cpu, 0))
                        } else {
                            wr.iter().zip(&a).map(|(&w, &a)| f64::from(w) * a).sum()
                        };
                        worst = worst.max((f64::from(got[r * n + t]) - want).abs());
                        largest = largest.max(want.abs());
                    }
                }
                eprintln!(
                    "{dtype:?}, {n} tokens: {:.1e} of the largest output from the packed product",
                    worst / largest
                );
                assert!(worst <= 2e-5 * largest, "{dtype:?}: {worst} against outputs up to {largest}");
            }
        }
    }

    /// The tensor-core products give the bits of the CPU's (`tensmath::packed`, the fast mode's definition),
    /// for every format, with partial tiles of rows and tokens, and rows of an odd number of K blocks (whose
    /// Q6_K blocks of 210 bytes start at addresses that are not 4-byte aligned).
    /// The fast mode's products of BF16 weights on the tensor cores (bf16.cu, 16 tokens or more): the input
    /// rounded to bfloat16 (as llama.cpp's CPU code rounds them), then the exact products, added in the tensor cores' order. So near the
    /// float64 sum of the same products, by rows (`launch_products_fast`) and laid out with the affine step
    /// (`Gpu::product_bf16_laid`), for parts that start inside the matrix and tokens and rows that are not
    /// whole tiles of 64.
    #[test]
    fn bf16_tensor_core_products_are_near_the_cpus() {
        let Some((gpu, _guard)) = gpu() else { return };
        let rows = 150;
        for cols in [64usize, 768, 2112] {
            let values: Vec<f32> =
                noise(77 + cols as u64, rows * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
            let w = GpuWeights::upload(&gpu, DTypeId::Bfloat16, &bytes, 2 * cols, cols).unwrap().unwrap();
            let weight = |r: usize, c: usize| {
                f64::from(
                    half::bf16::from_le_bytes([bytes[2 * (r * cols + c)], bytes[2 * (r * cols + c) + 1]]).to_f32(),
                )
            };
            for n in [16usize, 70, 129] {
                if !gpu.bf16_mma_covers(&w, n) {
                    eprintln!("skipped, no BF16 tensor-core kernel on this GPU");
                    return;
                }
                let mut x: Vec<f32> =
                    noise(5 + n as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 30.0).collect();
                // Ties to even, both ways (1 + 2^-8 and 1 + 3 * 2^-8 lie halfway between bfloat16 values).
                x[1] = 1.0 + 1.0 / 256.0;
                x[2] = 1.0 + 3.0 / 256.0;
                let rounded = tensmath::packing::round_bf16(&x);
                let (first, take) = (5, 140);
                // want[r][t] and the size of its terms, for the bound.
                let mut want = vec![0.0f64; take * n];
                let mut size = vec![0.0f64; take * n];
                for r in 0..take {
                    for t in 0..n {
                        for c in 0..cols {
                            let p = weight(first + r, c) * f64::from(rounded[t * cols + c]);
                            want[r * n + t] += p;
                            size[r * n + t] += p.abs();
                        }
                    }
                }
                let check = |got: &[f32], at: &dyn Fn(usize, usize) -> usize, scale: f64| {
                    for r in 0..take {
                        for t in 0..n {
                            let (g, v) = (f64::from(got[at(r, t)]), want[r * n + t] * scale);
                            // float32 sums of `cols` terms: a few units of 2^-24 of the terms' size per term.
                            let bound = 2e-7 * (cols as f64).sqrt() * 4.0 * size[r * n + t] * scale + 1e-6;
                            assert!((g - v).abs() <= bound, "cols {cols} n {n} row {r} token {t}: {g} against {v}");
                        }
                    }
                };
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let mut y = gpu.scratch.take(4 * take * n).unwrap();
                launch_products_fast(&[(&w, first, take)], x_gpu.buffer(), 0, n * cols, n, y.buffer_mut()).unwrap();
                let mut got = vec![0.0f32; take * n];
                gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                check(&got, &|r, t| r * n + t, 1.0);
                // Laid out a token at a time, 3 values apart past the part's rows, times 0.5.
                let r_gpu = gpu.pack_bf16(x_gpu.buffer(), 0, x.len()).unwrap();
                // pack_bf16 keeps the CPU's rounding (`packing::round_bf16`) as 16 bits.
                let mut packed = vec![0u8; 2 * x.len()];
                gpu.device.download(r_gpu.buffer(), 0, &mut packed).unwrap();
                for (i, pair) in packed.as_chunks::<2>().0.iter().enumerate() {
                    assert_eq!(u16::from_le_bytes(*pair), (rounded[i].to_bits() >> 16) as u16, "value {i}");
                }
                let stride = take + 3;
                let mut dst = gpu.scratch.take(4 * stride * n).unwrap();
                let laid = Laid { at: 0, stride, bias: None, affine: true, scale: 0.5 };
                gpu.product_bf16_laid(&w, first, take, r_gpu.buffer(), n, dst.buffer_mut(), laid).unwrap();
                let mut got = vec![0.0f32; stride * n];
                gpu.device.download(dst.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                check(&got, &|r, t| t * stride + r, 0.5);
            }
        }
    }

    /// Not a check: the tensor-core kernels for many tokens, wide (128-token blocks) against narrow (64), on a model's
    /// matrix shapes and prompt lengths, and which one `fast::wide_tiles` takes. The weights rotate through copies
    /// larger than the GPU's second-level cache, as in a model. TENSMATH_CUDA_TIME_FORMATS (default q4_k,q8_0),
    /// TENSMATH_CUDA_TIME_TOKENS and TENSMATH_CUDA_TIME_SHAPES (rows x cols, comma-separated: 2048x2048,6656x2048)
    /// choose what is timed.
    /// `cargo test --release --lib tests::time_tensor_core_tiles -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_tensor_core_tiles() {
        use std::sync::atomic::Ordering;
        let Some((gpu, _guard)) = gpu() else { return };
        let list = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
        let formats = list("TENSMATH_CUDA_TIME_FORMATS", "q4_k,q8_0");
        let tokens: Vec<usize> =
            list("TENSMATH_CUDA_TIME_TOKENS", "128,200,256,300,384,450,522,640,768,1024,1500,2048")
                .split(',')
                .filter_map(|n| n.parse().ok())
                .collect();
        let shapes: Vec<(usize, usize)> = list(
            "TENSMATH_CUDA_TIME_SHAPES",
            "512x2048,2048x2048,3072x2048,6656x2048,2048x6656,1024x4096,4096x4096,14336x4096,4096x14336",
        )
        .split(',')
        .filter_map(|s| s.split_once('x').and_then(|(r, c)| Some((r.parse().ok()?, c.parse().ok()?))))
        .collect();
        const COLD_BYTES: usize = 100_000_000;
        let mut wrong = 0;
        for (dtype, name) in FORMATS.into_iter().filter(|(_, name)| formats.split(',').any(|f| f == *name)) {
            for &(rows, cols) in &shapes {
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(42, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let copies: Vec<GpuWeights> = (0..COLD_BYTES.div_ceil(bytes.len()).max(2))
                    .map(|_| GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap())
                    .collect();
                for &n in &tokens {
                    let Some(packing) = Gpu::products_fast_cover(&[(&copies[0], 0, rows)], n) else {
                        eprintln!("skipped, no tensor-core kernels on this GPU");
                        return;
                    };
                    let x: Vec<f32> = noise(7, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
                    let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                    gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                    let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                    let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                    let mut time = |force: u8| {
                        fast::FORCE_TILES.store(force, Ordering::Relaxed);
                        let reps = 4 * copies.len();
                        let mut best = f64::INFINITY;
                        for _ in 0..3 {
                            gpu.device.synchronize().unwrap();
                            let start = std::time::Instant::now();
                            for r in 0..reps {
                                gpu.products_fast(&[(&copies[r % copies.len()], 0, rows)], &packed, y.buffer_mut())
                                    .unwrap();
                            }
                            gpu.device.synchronize().unwrap();
                            best = best.min(start.elapsed().as_secs_f64() / reps as f64);
                        }
                        fast::FORCE_TILES.store(0, Ordering::Relaxed);
                        best * 1e6
                    };
                    let (wide, narrow) = (time(1), time(2));
                    let picked_wide = fast::wide_tiles(
                        n,
                        rows,
                        fast::wide_rows(dtype),
                        gpu.device.info().multiprocessors.unwrap_or(1) as usize,
                    );
                    let picked = if picked_wide { wide } else { narrow };
                    let best = wide.min(narrow);
                    let mark = if picked > best * 1.02 {
                        wrong += 1;
                        "  <- the other is faster"
                    } else {
                        ""
                    };
                    eprintln!(
                        "{name:5} {rows:5} x {cols:5}, {n:4} tokens: wide {wide:8.1} us, narrow {narrow:8.1} us, takes {}{mark}",
                        if picked_wide { "wide" } else { "narrow" }
                    );
                }
            }
        }
        eprintln!("{wrong} choices more than 2% slower than the other kernel");
    }

    /// The experts' tensor-core products (`products_moe_fast`) give the CPU's bits, for runs of 1 to 130 tokens (one
    /// block of 64 tokens, part of one, or more), several to an expert, rows that start inside an expert and end
    /// inside a block of 64, and outputs at a stride wider than the rows.
    #[test]
    fn expert_products_are_the_cpus() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n_expert, expert_rows, row_offset, rows) = (4, 80, 3, 70);
        let sizes = [1usize, 15, 16, 17, 32, 33, 63, 64, 65, 130];
        let n: usize = sizes.iter().sum();
        let ld = rows + 3;
        for (i, dtype) in [
            DTypeId::GgmlQ4_0,
            DTypeId::GgmlQ5_0,
            DTypeId::GgmlQ4_1,
            DTypeId::GgmlQ5_1,
            DTypeId::GgmlQ8_0,
            DTypeId::GgmlQ4K,
            DTypeId::GgmlQ5K,
            DTypeId::GgmlQ6K,
            DTypeId::GgmlMxfp4,
            DTypeId::GgmlNvfp4,
            DTypeId::GgmlQ3K,
            DTypeId::GgmlIq4Nl,
            DTypeId::GgmlIq4Xs,
            DTypeId::GgmlQ2K,
            DTypeId::GgmlIq2Xxs,
            DTypeId::GgmlIq2Xs,
            DTypeId::GgmlIq2S,
            DTypeId::GgmlIq3Xxs,
            DTypeId::GgmlIq3S,
            DTypeId::GgmlIq1S,
            DTypeId::GgmlIq1M,
            DTypeId::GgmlTq1_0,
            DTypeId::GgmlTq2_0,
            DTypeId::GgmlQ2_0,
        ]
        .into_iter()
        .enumerate()
        {
            let (unit_bytes, unit_values) = unit(dtype);
            // A row of whole chunks, and for the 32-value formats one that ends inside a chunk (11 blocks).
            let widths: &[usize] = match unit_values {
                32 => &[256, 352],
                64 => &[256, 320],
                _ => &[256],
            };
            for &cols in widths {
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(1700 + i as u64 + cols as u64, n_expert * expert_rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
                let Some(packing) = Gpu::products_fast_cover(&[(&w, 0, rows)], n) else {
                    eprintln!("skipped, no tensor-core kernels on this GPU");
                    return;
                };
                let x: Vec<f32> =
                    noise(1800 + i as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                // Run k: expert k % n_expert, the next sizes[k] tokens.
                let mut runs = Vec::new();
                let mut first = 0;
                for (k, &m) in sizes.iter().enumerate() {
                    runs.push((k % n_expert, first, m));
                    first += m;
                }
                let table_bytes: Vec<u8> =
                    runs.iter().flat_map(|&(e, f, m)| [e, f, m]).flat_map(|v| (v as u32).to_le_bytes()).collect();
                let mut table = gpu.scratch.take(table_bytes.len()).unwrap();
                gpu.device.upload(&table_bytes, table.buffer_mut(), 0).unwrap();
                let mut y = gpu.scratch.take(4 * n * ld).unwrap();
                gpu.products_moe_fast(
                    &w,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    &runs,
                    table.buffer(),
                    0,
                    &packed,
                    y.buffer_mut(),
                    ld,
                    None,
                    false,
                )
                .unwrap();
                let mut got = vec![0.0f32; n * ld];
                gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                for &(e, first, m) in &runs {
                    let cpu_packed =
                        tensmath::packing::PackedRows::pack(&x[first * cols..(first + m) * cols], m, cols, packing);
                    let start = (e * expert_rows + row_offset) * row_bytes;
                    let mut want = vec![0.0f32; rows * m];
                    tensmath::packed::products(
                        dtype,
                        &bytes[start..start + rows * row_bytes],
                        row_bytes,
                        &cpu_packed,
                        &mut want,
                    );
                    let differ = (0..rows)
                        .flat_map(|r| (0..m).map(move |t| (r, t)))
                        .filter(|&(r, t)| got[(first + t) * ld + r].to_bits() != want[r * m + t].to_bits())
                        .count();
                    assert_eq!(
                        differ, 0,
                        "{dtype:?}, {cols} columns, a run of {m} tokens: {differ} outputs differ from the CPU's"
                    );
                }
            }
        }
    }

    #[test]
    fn tensor_core_products_are_the_cpus() {
        let Some((gpu, _guard)) = gpu() else { return };
        let rows = 150;
        for (i, dtype) in [
            DTypeId::GgmlQ4_0,
            DTypeId::GgmlQ5_0,
            DTypeId::GgmlQ4_1,
            DTypeId::GgmlQ5_1,
            DTypeId::GgmlQ8_0,
            DTypeId::GgmlQ4K,
            DTypeId::GgmlQ5K,
            DTypeId::GgmlQ6K,
            DTypeId::GgmlMxfp4,
            DTypeId::GgmlNvfp4,
            DTypeId::GgmlQ3K,
            DTypeId::GgmlIq4Nl,
            DTypeId::GgmlIq4Xs,
            DTypeId::GgmlQ2K,
            DTypeId::GgmlIq2Xxs,
            DTypeId::GgmlIq2Xs,
            DTypeId::GgmlIq2S,
            DTypeId::GgmlIq3Xxs,
            DTypeId::GgmlIq3S,
            DTypeId::GgmlIq1S,
            DTypeId::GgmlIq1M,
            DTypeId::GgmlTq1_0,
            DTypeId::GgmlTq2_0,
            DTypeId::GgmlQ2_0,
        ]
        .into_iter()
        .enumerate()
        {
            let (unit_bytes, unit_values) = unit(dtype);
            // Whole chunks of 128, and for the 32-value formats rows that end inside a chunk: 704 (2 blocks in
            // the last), 864 and 800 (3 and 1, and an odd number of blocks, so that every other row is only
            // 2-byte aligned).
            let widths: &[usize] = match unit_values {
                32 => &[768, 704, 864, 800],
                64 => &[768, 704, 832],
                _ => &[768],
            };
            for &cols in widths {
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(900 + i as u64 + cols as u64, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
                // 9 and 15: the fewest tokens the tensor cores take (TILES_FROM_TOKENS), and the most below
                // FAST_TOKENS, in a tile of 64 mostly empty.
                // 300: the wide kernel's tiles of 128 rows and 128 tokens, whole and partial, both ways.
                for n in [9usize, 15, 16, 70, 129, 300] {
                    let Some(packing) = Gpu::products_fast_cover(&[(&w, 0, rows)], n) else {
                        eprintln!("skipped, no tensor-core kernels on this GPU");
                        return;
                    };
                    let mut x: Vec<f32> =
                        noise(1000 + i as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
                    // A token of zeros packs to zero scales.
                    x[cols..2 * cols].fill(0.0);
                    let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                    gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                    let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                    // Rows 5 .. 5 + 140 of the matrix, as a part that starts inside it.
                    let (first, take) = (5, 140);
                    let mut y = gpu.scratch.take(4 * take * n).unwrap();
                    let cpu_packed = tensmath::packing::PackedRows::pack(&x, n, cols, packing);
                    let mut want = vec![0.0f32; take * n];
                    tensmath::packed::products(
                        dtype,
                        &bytes[first * row_bytes..(first + take) * row_bytes],
                        row_bytes,
                        &cpu_packed,
                        &mut want,
                    );
                    // The kernel `wide_tiles` picks, and from 128 tokens the wide one, which it may not pick for these
                    // few rows (FORCE_TILES 1).
                    for force in if n >= 128 { &[0u8, 1][..] } else { &[0u8][..] } {
                        fast::FORCE_TILES.store(*force, std::sync::atomic::Ordering::Relaxed);
                        gpu.products_fast(&[(&w, first, take)], &packed, y.buffer_mut()).unwrap();
                        fast::FORCE_TILES.store(0, std::sync::atomic::Ordering::Relaxed);
                        let mut got = vec![0.0f32; take * n];
                        gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                        let differ = got.iter().zip(&want).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
                        assert_eq!(
                            differ,
                            0,
                            "{dtype:?}, {cols} columns, {n} tokens (forced {force}): {differ} of {} outputs differ from \
                             the CPU's",
                            want.len()
                        );
                    }
                }
            }
        }
    }

    /// The products that `linear_exact_f32` and the tensor-core kernels lay out themselves
    /// ([`launch_exact_laid`], [`Gpu::product_mma_laid`]) are those of the products by rows with `finish`'s
    /// step, in its two forms, with and without a bias, for a part that starts inside its matrix; and nothing
    /// else of the destination is written.
    #[test]
    fn products_laid_out_in_their_own_launch_are_those_of_finish() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, cols, first, take) = (150, 768, 5, 140);
        let (at, stride) = (7, take + 3);
        let bias: Vec<f32> = noise(77, rows).iter().map(|&b| (f32::from(b) - 127.5) / 16.0).collect();
        let bias_gpu = gpu.upload_vector(&bias).unwrap().unwrap();
        for (i, dtype) in [DTypeId::GgmlQ4_0, DTypeId::GgmlQ8_0, DTypeId::GgmlQ4K, DTypeId::GgmlQ6K, DTypeId::Float32]
            .into_iter()
            .enumerate()
        {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(300 + i as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let part = [(&w, first, take)];
            // 9: the fewest tokens the tensor cores lay out (TILES_FROM_TOKENS).
            for n in [9usize, 16, 40, 129] {
                let x: Vec<f32> =
                    noise(400 + i as u64, n * cols).iter().map(|&b| (f32::from(b) - 127.5) / 50.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let size = at + n * stride;
                let mut by_rows = gpu.scratch.take(4 * take * n).unwrap();
                let mut dst = gpu.scratch.take(4 * size).unwrap();
                // The exact kernels, then the fast ones where this GPU and format have them.
                for fast in [false, true] {
                    let packed = match Gpu::products_fast_cover(&part, n) {
                        Some(packing) if fast => Some(gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap()),
                        _ if fast => continue,
                        _ if !exact_lays_out(&gpu, n, cols) => continue,
                        _ => None,
                    };
                    match &packed {
                        Some(packed) => gpu.products_fast(&part, packed, by_rows.buffer_mut()).unwrap(),
                        None => launch_products(&part, x_gpu.buffer(), 0, x.len(), n, by_rows.buffer_mut()).unwrap(),
                    }
                    let mut products = vec![0.0f32; take * n];
                    gpu.device.download(by_rows.buffer(), 0, f32_bytes_mut(&mut products)).unwrap();
                    for (affine, with_bias, scale) in [(false, false, 1.0f32), (true, false, 1.0), (true, true, 0.75)] {
                        let mut want = vec![-7.5f32; size];
                        for t in 0..n {
                            for o in 0..take {
                                let v = products[o * n + t];
                                let b = if with_bias { bias[first + o] } else { 0.0 };
                                want[at + t * stride + o] = if affine { v * scale + b } else { v };
                            }
                        }
                        gpu.device.upload(f32_bytes(&vec![-7.5f32; size]), dst.buffer_mut(), 0).unwrap();
                        let laid = Laid { at, stride, bias: with_bias.then_some(&bias_gpu), affine, scale };
                        match &packed {
                            Some(packed) => {
                                gpu.product_mma_laid(&w, first, take, packed, dst.buffer_mut(), laid).unwrap();
                            }
                            None => {
                                let lanes = in_lanes(&gpu, x_gpu.buffer(), 0, n, cols).unwrap();
                                launch_exact_laid(&w, first, take, lanes.buffer(), n, dst.buffer_mut(), laid).unwrap();
                            }
                        }
                        let mut got = vec![0.0f32; size];
                        gpu.device.download(dst.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
                        let differ = got.iter().zip(&want).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
                        assert_eq!(
                            differ, 0,
                            "{dtype:?}, {n} tokens, fast {fast}, affine {affine}, bias {with_bias}: {differ} of {size} \
                             values differ from the products by rows with finish's step"
                        );
                    }
                }
            }
        }
    }

    /// Not a check: the tensor-core products for the shapes of real models' matrices, where a launch has
    /// about as many blocks as the GPU runs at once (three to a multiprocessor). A launch takes whole rounds
    /// of blocks: 896 x 4864 with 448 tokens (98 blocks) 66 us, with 512 (112 blocks, 108 at once) 95 us.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_tensor_core_shapes() {
        let Some((gpu, _guard)) = gpu() else { return };
        // Qwen2.5-0.5B at Q4_K_M (rows of 896 values are not whole blocks of 256, so those matrices are
        // Q5_0) and gemma-4-E2B at Q8_0.
        for (dtype, shapes) in [
            (DTypeId::GgmlQ5_0, vec![(896usize, 896usize), (128, 896), (4864, 896)]),
            (DTypeId::GgmlQ4K, vec![(896, 4864)]),
            (DTypeId::GgmlQ8_0, vec![(1536, 1536), (256, 1536), (6144, 1536), (1536, 6144)]),
        ] {
            for (rows, cols) in shapes {
                let (unit_bytes, unit_values) = unit(dtype);
                let row_bytes = cols / unit_values * unit_bytes;
                let mut bytes = noise(9, rows * row_bytes);
                tame_scales(dtype, &mut bytes);
                let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
                let Some(packing) = Gpu::products_fast_cover(&[(&w, 0, rows)], 64) else { return };
                for n in [64usize, 256, 384, 448, 512] {
                    let x: Vec<f32> = noise(10, n * cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                    let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                    gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                    let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                    let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                    let reps = 50;
                    gpu.products_fast(&[(&w, 0, rows)], &packed, y.buffer_mut()).unwrap();
                    gpu.device.synchronize().unwrap();
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        gpu.products_fast(&[(&w, 0, rows)], &packed, y.buffer_mut()).unwrap();
                    }
                    gpu.device.synchronize().unwrap();
                    let seconds = start.elapsed().as_secs_f64() / reps as f64;
                    eprintln!(
                        "{dtype:?} {rows:4} x {cols:4}, {n:3} tokens: {:4} blocks {:6.1} us ({:5.1} TOPS)",
                        rows.div_ceil(64) * n.div_ceil(64),
                        seconds * 1e6,
                        2.0 * (rows * cols * n) as f64 / seconds / 1e12
                    );
                }
            }
        }
    }

    /// Not a check: the tensor-core products against the exact tiled ones, weights from memory.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_tensor_core_kernels() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, cols) = (8192, 2048);
        for dtype in [
            DTypeId::GgmlQ4_0,
            DTypeId::GgmlQ5_0,
            DTypeId::GgmlQ4_1,
            DTypeId::GgmlQ5_1,
            DTypeId::GgmlQ8_0,
            DTypeId::GgmlQ4K,
            DTypeId::GgmlQ5K,
            DTypeId::GgmlQ6K,
            DTypeId::GgmlMxfp4,
            DTypeId::GgmlNvfp4,
            DTypeId::GgmlQ3K,
            DTypeId::GgmlIq4Nl,
            DTypeId::GgmlIq4Xs,
            DTypeId::GgmlQ2K,
            DTypeId::GgmlIq2Xxs,
            DTypeId::GgmlIq2Xs,
            DTypeId::GgmlIq2S,
            DTypeId::GgmlIq3Xxs,
            DTypeId::GgmlIq3S,
            DTypeId::GgmlIq1S,
            DTypeId::GgmlIq1M,
            DTypeId::GgmlTq1_0,
            DTypeId::GgmlTq2_0,
            DTypeId::GgmlQ2_0,
        ] {
            let (unit_bytes, unit_values) = unit(dtype);
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(9, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let Some(packing) = Gpu::products_fast_cover(&[(&w, 0, rows)], 64) else { return };
            for n in [2usize, 4, 8, 15, 64, 512] {
                let x: Vec<f32> = noise(10, n * cols).iter().map(|&b| f32::from(b) / 255.0).collect();
                let mut x_gpu = gpu.scratch.take(4 * x.len()).unwrap();
                gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
                let mut y = gpu.scratch.take(4 * rows * n).unwrap();
                let mut time = |fast: bool| {
                    let reps = 20;
                    gpu.device.synchronize().unwrap();
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        if fast {
                            let packed = gpu.pack(x_gpu.buffer(), 0, n, cols, packing).unwrap();
                            gpu.products_fast(&[(&w, 0, rows)], &packed, y.buffer_mut()).unwrap();
                        } else {
                            launch_products(&[(&w, 0, rows)], x_gpu.buffer(), 0, x.len(), n, y.buffer_mut()).unwrap();
                        }
                    }
                    gpu.device.synchronize().unwrap();
                    start.elapsed().as_secs_f64() / reps as f64
                };
                let (exact, fast) = (time(false), time(true));
                let ops = 2.0 * (rows * cols * n) as f64;
                eprintln!(
                    "{dtype:?} {rows} x {cols}, {n:3} tokens: exact {:7.1} us ({:5.1} TOPS), fast {:7.1} us ({:5.1} TOPS, packing included)",
                    exact * 1e6,
                    ops / exact / 1e12,
                    fast * 1e6,
                    ops / fast / 1e12
                );
            }
        }
    }
}
