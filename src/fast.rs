//! # The fast mode on the GPU: packed activations and integer products
//!
//! See tensmath's `packing` for what the fast mode is (llama.cpp's CPU arithmetic). Here: the packing of rows of
//! activations on the GPU ([`Gpu::pack`], the bytes of tensmath's `packing.rs`), and the products with them, which sum integer
//! products per block and scale them in float32: `linear_fast_<format>` (linear.cu) for 1 to 15 tokens,
//! `linear_mma_<format>` (mma.cu, the tensor cores) from 16 on. The tensor-core products follow the CPU's
//! definition of the fast product (tensmath's `packed`) and give its bits; the kernels for fewer tokens add the
//! same terms in an order of their own.
//!
//! ```text
//!   x (f32, on the GPU) --pack_q8_0 / pack_q8_k--> Packed (int8 values, one scale per block)
//!                                                     |  read by every product of x with weights
//!   weights (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K,  -----+-> linear_fast_<format>, linear_mma_<format> -> y
//!            MXFP4, NVFP4, Q2_K, Q3_K, the IQ and TQ formats)
//! ```
//!
//! Every product of the fast mode goes through here: [`launch_products_fast`] for a group of products
//! (each run of parts that read one packing in one launch, BF16 parts with their activations rounded to
//! bfloat16, the rest exact), and [`Gpu::product_fast_into`] for one token's product with its affine step.
//!
//! DECISION: the fast mode is llama.cpp's CPU backend's arithmetic; llama.cpp's CUDA backend packs
//! differently: Q8_1 blocks of 32 for every quantized type (where the CPU packs the K formats as Q8_K blocks
//! of 256), rounded half away from zero with an F16 scale for up to 8 tokens (MMVQ) and by multiplying with
//! the reciprocal beyond (MMQ), and float weights summed in F16 by cuBLAS. The fast mode follows the CPU's on
//! the GPU too, so that it means one thing on every device: the same packing, the same integer products per
//! block, only the float sums in another order. Its GPU results are therefore not llama.cpp's CUDA results
//! either; a mode that wanted those would follow its CUDA backend, which this library does not.
//!
//! ## Not covered
//!
//! - F32 and F16 weights: llama.cpp packs nothing for them, so both modes
//!   compute them exactly, as the fast mode should.
//! - Every format llama.cpp packs has integer kernels here, Q4_1 and Q5_1 (Q8_1 packing) among them; a format added
//!   to a packing without them would take [`Rewrite::Dequantised`]: its activations packed and dequantised, then the
//!   exact kernels.
//! - Products of 16 tokens or more on a GPU without the tensor-core module (older than the RTX 30 series): exact.

/// From this many tokens the tensor-core products take `linear_mma_wide_<format>`: blocks of 64 rows by 128
/// tokens (8 warps), which load and unpack each tile of weights once for twice the tokens of
/// `linear_mma_<format>`'s 64. Below it, and for a mixture's experts (few tokens each), the narrow blocks
/// leave fewer of their tokens empty. Measured on 512-token prompts, the products' time: Llama-3.1-8B Q4_K_M
/// 123.1 -> 119.0 ms, Qwen3-0.6B Q8_0 9.47 -> 8.60 ms; gemma-4-26B-A4B's experts 53.7 -> 68.7 ms wide.
const MMA_WIDE_FROM: usize = 128;

/// The weight rows of a block of `linear_mma_wide_<format>`: mma.cu's WIDE_ROWS_<format> (where the timings are).
pub(crate) fn wide_rows(dtype: DTypeId) -> usize {
    match dtype {
        DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => 128,
        _ => 64,
    }
}

/// Whether a product of `n` tokens by `rows` rows takes `linear_mma_wide_<format>` (blocks of 128 tokens by 64 rows)
/// rather than `linear_mma_<format>` (64 tokens): from MMA_WIDE_FROM tokens on, unless the narrow blocks leave the
/// busiest multiprocessor less to do. A launch lasts as long as its busiest multiprocessor, which holds
/// ceil(blocks / multiprocessors) blocks: 512 rows of 522 tokens are 40 wide blocks on 36 multiprocessors, so four of
/// them take two blocks of 128 tokens, or 72 narrow ones, two of 64 tokens each. A narrow block's tokens cost more
/// (each tile of weights is unpacked for half the tokens: 10 to 14% slower on whole tiles of large launches), counted
/// as 15%.
///
/// DECISION (2026-12-07, RTX 5060 Ti): `time_tensor_core_tiles` timed both kernels on 9 shapes of Spark-X2.5 and
/// Llama-3.1-8B, Q4_K and Q8_0, 128 to 2048 tokens (216 cases). Always wide was 0.54% over the faster choice in total,
/// 39 cases more than 2% slower, the worst 43%; this rule 0.17%, 11 cases, the worst 8%. Counting whole waves (blocks
/// over twice or four times the multiprocessors) did worse: 0.35%, 30 cases, the worst 42%. Splitting a launch (the
/// whole 128-token blocks, then the rest in 64-token blocks) was 2 to 4% slower on models: two launches do not
/// overlap their last waves.
pub(crate) fn wide_tiles(n: usize, rows: usize, wide_rows: usize, multiprocessors: usize) -> bool {
    #[cfg(test)]
    match FORCE_TILES.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return n >= MMA_WIDE_FROM,
        2 => return false,
        _ => {}
    }
    // The busiest multiprocessor's work in (64 rows by 1 token) units: a wide block is 128 rows by 128 tokens.
    let sms = multiprocessors.max(1);
    let wide = (n.div_ceil(128) * rows.div_ceil(wide_rows)).div_ceil(sms) * 128 * (wide_rows / 64);
    let narrow = (n.div_ceil(64) * rows.div_ceil(64)).div_ceil(sms) * 64;
    // In hundredths: a narrow block's token counted as 1.25 of a wide one's where the wide blocks are 128 rows
    // (Q4_K, Q5_K), 1.10 where they are 64. Refitted 2026-12-11 (time_tensor_core_tiles, 16 shapes of Llama-3.1-8B,
    // Spark-X2.5, Phi-4-mini and gemma-4-E2B by 13 lengths from 128 to 2,048 tokens, 7 formats, 1,456 cases): the
    // rule's total over the faster choice's 1.00% -> 0.35% for Q4_K and Q5_K, 0.48% -> 0.36% for the others, with 1.15
    // for both; always wide 1.06% and 1.20% over, always narrow 14.5% and 6.9%.
    let pct = if wide_rows == 128 { 125 } else { 110 };
    n >= MMA_WIDE_FROM && 100 * wide <= pct * narrow
}

/// For the timing test: 0 lets [`wide_tiles`] choose, 1 takes the wide kernel from MMA_WIDE_FROM tokens on, 2 never.
#[cfg(test)]
pub(crate) static FORCE_TILES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
use crate::driver::{Function, GpuBuffer, KernelArg, Module};
use crate::pool::PooledBuffer;

use super::{Error, Result};
use super::{Gpu, GpuWeights, Laid, Place};

/// Warps (a weight row each) in a block of the fast kernels for a few tokens: 2. DECISION (2026-12-11, tokens a
/// second generated after prompts of about 400 and 4,000 tokens, two rounds, RTX 5060 Ti): 8 -> 4 -> 2 warps,
/// Llama-3.1-8B 80.9 -> 81.0 -> 81.1 and 76.1 -> 76.2 -> 76.3, gemma-4-E2B 156.5 -> 157.5 -> 157.9 and 149.1 -> 149.7
/// -> 150.1, Phi-4-mini 157.0 -> 157.5 -> 157.5 and 138.6 -> 138.8 -> 138.9: smaller blocks leave less of a last,
/// partly filled wave (Llama's down projection, 4,096 rows: 512 blocks of 8 were 2.4 waves on 36 multiprocessors).
/// A row's sum is the same whichever block holds it: the same bits.
const FAST_WARPS: usize = 2;
use tensmath::DTypeId;

pub use tensmath::packing::Packing;

/// The packing the fast product of `dtype` reads, for the formats that have a fast kernel.
pub(super) fn packing_for(dtype: DTypeId) -> Option<Packing> {
    match dtype {
        DTypeId::GgmlQ4_0
        | DTypeId::GgmlQ5_0
        | DTypeId::GgmlQ8_0
        | DTypeId::GgmlMxfp4
        | DTypeId::GgmlNvfp4
        | DTypeId::GgmlIq4Nl
        | DTypeId::GgmlQ2_0 => Some(Packing::Q8_0),
        DTypeId::GgmlQ4K
        | DTypeId::GgmlQ5K
        | DTypeId::GgmlQ6K
        | DTypeId::GgmlQ3K
        | DTypeId::GgmlIq4Xs
        | DTypeId::GgmlQ2K
        | DTypeId::GgmlIq2Xxs
        | DTypeId::GgmlIq2Xs
        | DTypeId::GgmlIq2S
        | DTypeId::GgmlIq3Xxs
        | DTypeId::GgmlIq3S
        | DTypeId::GgmlIq1S
        | DTypeId::GgmlIq1M
        | DTypeId::GgmlTq1_0
        | DTypeId::GgmlTq2_0 => Some(Packing::Q8K),
        DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => Some(Packing::Q8_1),
        _ => None,
    }
}

/// The packing kernels.
#[derive(Debug, Clone)]
pub(super) struct Packers {
    q8_0: Function,
    q8_k: Function,
    q8_1: Function,
    /// `packed_values`: what packed rows stand for, in f32.
    values: Function,
}

impl Packers {
    pub(super) fn load(module: &Module) -> Result<Self> {
        Ok(Packers {
            q8_0: module.function("pack_q8_0")?,
            q8_1: module.function("pack_q8_1")?,
            q8_k: module.function("pack_q8_k")?,
            values: module.function("packed_values")?,
        })
    }
}

/// What the fast mode's exact products read in place of the activations, by the weights' format,
/// where the format has no integer kernel: [`GpuWeights::fast_rewrite`], made by [`Gpu::rewrite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rewrite {
    /// Rounded to bfloat16 (BF16 weights).
    Bf16,
    /// Packed, then dequantised (`PackedRows::values`): the formats llama.cpp packs that have no integer
    /// products here (none since 2026-11-19), as the CPU's `FastCpu::Dequantised`.
    Dequantised(Packing),
}

/// The floats a packed block's scales take ([`Packed`]): Q8_1's scale and sum (in pairs), or the others' scale.
pub(crate) fn scale_floats(packing: Packing) -> usize {
    if packing == Packing::Q8_1 { 2 } else { 1 }
}

/// `n` rows of `cols` activations packed on the GPU: `n * cols` int8 values, then one f32 scale per block (Q8_1: the
/// scale and the block's sum, in pairs).
#[derive(Debug)]
pub struct Packed {
    buffer: PooledBuffer,
    packing: Packing,
    n: usize,
    cols: usize,
    /// Where the scales start, in bytes (16-byte aligned).
    d_at: usize,
}

impl Packed {
    /// The packing.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// The packed values and scales, copied back (for the tests).
    #[cfg(test)]
    pub(super) fn download(&self, gpu: &Gpu) -> Result<(Vec<i8>, Vec<f32>)> {
        let values = self.n * self.cols;
        let blocks = values / self.packing.block();
        let mut qs = vec![0u8; values];
        gpu.device.download(self.buffer.buffer(), 0, &mut qs)?;
        let mut d = vec![0u8; 4 * blocks * scale_floats(self.packing)];
        gpu.device.download(self.buffer.buffer(), self.d_at, &mut d)?;
        Ok((
            qs.into_iter().map(|b| b as i8).collect(),
            d.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        ))
    }
}

impl GpuWeights {
    /// The format of the weights.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }

    /// The packing a fast product with these weights reads, if their format has a fast kernel.
    pub fn fast_packing(&self) -> Option<Packing> {
        self.kernels.fast.as_ref().and(packing_for(self.dtype))
    }

    /// What the fast mode's exact products with these weights read in place of the activations ([`Rewrite`]):
    /// None where they read them as they are (F32 and F16 weights, and formats with integer products, which do not
    /// take the exact way in the fast mode).
    pub fn fast_rewrite(&self) -> Option<Rewrite> {
        if self.dtype == DTypeId::Bfloat16 {
            return Some(Rewrite::Bf16);
        }
        match tensmath::packing::vec_dot_packing(self.dtype) {
            Some(p) if self.fast_packing().is_none() && self.cols.is_multiple_of(p.block()) => {
                Some(Rewrite::Dequantised(p))
            }
            _ => None,
        }
    }

    /// Whether the fast mode can multiply these weights for a mixture's experts on the tensor cores, all
    /// experts in one launch ([`Gpu::products_moe_fast`]).
    pub fn grouped_fast(&self) -> bool {
        self.kernels.mma_moe.is_some()
    }
}

/// How the fast mode computes one part of a launch ([`launch_products_fast`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// The activations packed, and the fast kernels.
    Packed(Packing),
    /// The activations rounded to bfloat16, and the exact kernels.
    Bf16,
    /// The activations packed and dequantised, and the exact kernels ([`Rewrite::Dequantised`]).
    Dequantised(Packing),
    /// The exact kernels: F32 and F16 weights, which llama.cpp does not pack, and formats without fast
    /// kernels for this many tokens.
    Exact,
}

/// [`super::launch_products`] in the fast mode: parts whose weights have fast kernels for `n`
/// tokens read the activations packed, each packing made once; BF16 parts read them rounded to bfloat16;
/// the rest are computed exactly. Consecutive parts computed the same way go in one launch, and the
/// outputs are laid out as `launch_products` lays them out.
///
/// # Errors
///
/// As for [`super::launch_products`].
///
/// # Panics
///
/// Never: a slot read was packed in the same call.
pub fn launch_products_fast(
    parts: &[(&GpuWeights, usize, usize)],
    x: &GpuBuffer,
    x_at: usize,
    x_len: usize,
    n: usize,
    y: &mut GpuBuffer,
) -> Result<()> {
    let Some(&(first, _, _)) = parts.first() else { return Ok(()) };
    let gpu: &Gpu = &first.gpu;
    let cols = super::check_parts(parts, x_len, n)?;
    let way = |w: &GpuWeights| match w.fast_packing() {
        Some(p) if n < FAST_TOKENS || w.kernels.mma.is_some() => Way::Packed(p),
        _ if w.dtype == DTypeId::Bfloat16 => Way::Bf16,
        _ => match w.fast_rewrite() {
            Some(Rewrite::Dequantised(p)) => Way::Dequantised(p),
            _ => Way::Exact,
        },
    };
    let (mut q8_0, mut q8k, mut q8_1, mut bf16, mut halves) = (None, None, None, None, None);
    // The dequantised inputs, one per packing, made when a run first needs one.
    let (mut values_q8_0, mut values_q8k, mut values_q8_1) = (None, None, None);
    let mut at = 0;
    for run in parts.chunk_by(|a, b| way(a.0) == way(b.0)) {
        match way(run[0].0) {
            Way::Packed(packing) => {
                let slot = match packing {
                    Packing::Q8_0 => &mut q8_0,
                    Packing::Q8K => &mut q8k,
                    Packing::Q8_1 => &mut q8_1,
                };
                if slot.is_none() {
                    *slot = Some(gpu.pack(x, x_at, n, cols, packing)?);
                }
                gpu.products_fast_at(run, slot.as_ref().expect("packed above"), y, at)?;
            }
            Way::Bf16 if run.iter().all(|&(w, _, _)| gpu.bf16_mma_covers(w, n)) => {
                if halves.is_none() {
                    halves = Some(gpu.pack_bf16(x, x_at, x_len)?);
                }
                let packed = halves.as_ref().expect("packed above").buffer();
                let mut first = at;
                for &(w, first_row, rows) in run {
                    gpu.launch_bf16_mma(w, first_row, rows, packed, n, y, Place::by_rows(first, n))?;
                    first += rows * n;
                }
            }
            Way::Bf16 => {
                if bf16.is_none() {
                    bf16 = Some(gpu.round_bf16(x, x_at, x_len)?);
                }
                let rounded = bf16.as_ref().expect("rounded above").buffer();
                super::launch_products_at(run, rounded, 0, x_len, n, y, at)?;
            }
            Way::Dequantised(packing) => {
                let slot = match packing {
                    Packing::Q8_0 => &mut values_q8_0,
                    Packing::Q8K => &mut values_q8k,
                    Packing::Q8_1 => &mut values_q8_1,
                };
                if slot.is_none() {
                    *slot = Some(gpu.rewrite(x, x_at, n, cols, Rewrite::Dequantised(packing))?);
                }
                let values = slot.as_ref().expect("made above").buffer();
                super::launch_products_at(run, values, 0, x_len, n, y, at)?;
            }
            Way::Exact => super::launch_products_at(run, x, x_at, x_len, n, y, at)?,
        }
        at += run.iter().map(|&(_, _, rows)| rows * n).sum::<usize>();
    }
    Ok(())
}

/// `FAST_TOKENS` of linear.cu: the integer kernels take up to this many tokens less one; from here on the
/// tensor cores do (mma.cu), where the GPU has them.
pub const FAST_TOKENS: usize = 16;

/// From this many tokens a product with packed inputs goes to the tensor cores where its weights have their
/// kernels ([`Gpu::fast_takes_tiles`]); below it, and up to [`FAST_TOKENS`] less one where they have not, the
/// integer kernels take it. Both compute the same values (the integer products of each block, then the float steps
/// in the blocks' order), so a check of a few proposed tokens gives each token the bits it gets alone.
///
/// DECISION: 9. On an RTX 50 series card (16 GB), a reply repeating 2,400 characters of its prompt, which prompt
/// lookup proposes nearly whole: with at most 8 and 14 proposals a check, Llama-3.1-8B Q4_K_M went from 228 and 223
/// tokens a second to 268 and 310, and every format tried gained or held: IQ4_XS on Llama-3.2-1B 763 -> 1,281 at 14,
/// Q3_K 1,018 -> 1,257, Q2_K 679 -> 892, gemma-4-E2B's Q8_0 323 -> 430, gemma-4-26B-A4B's Q4_0 186 -> 240, TQ2_0 and
/// gpt-oss-20b's MXFP4 unchanged. The tensor cores from 5 tokens lost to the integer kernels at 8 proposals (248 against
/// 252), from 3 at 3 (138 against 200): a tile of 64 tokens costs about what 9 tokens cost the integer kernels, which
/// read the weights once a token group. BF16 weights keep [`FAST_TOKENS`]: their tensor-core products add in another
/// order than their one-token products.
pub const TILES_FROM_TOKENS: usize = 9;

impl Gpu {
    /// Whether a fast product of `weights` with `n` packed tokens goes to the tensor cores: from [`FAST_TOKENS`]
    /// tokens always (no integer kernel takes as many), from [`TILES_FROM_TOKENS`] where the weights have the
    /// tensor-core kernels.
    #[must_use]
    pub fn fast_takes_tiles(weights: &GpuWeights, n: usize) -> bool {
        n >= FAST_TOKENS || (n >= TILES_FROM_TOKENS && weights.kernels.mma.is_some())
    }

    /// Whether [`Gpu::products_fast`] can compute `parts` for `n` tokens, and with which packing: every part
    /// reads the same packing and has the same width; below [`FAST_TOKENS`] tokens the integer kernels take
    /// them, from [`FAST_TOKENS`] on the tensor-core kernels, which every part must have.
    pub fn products_fast_cover(parts: &[(&GpuWeights, usize, usize)], n: usize) -> Option<Packing> {
        let first = parts.first()?;
        let packing = first.0.fast_packing()?;
        let same = parts.iter().all(|(w, _, _)| w.fast_packing() == Some(packing) && w.cols == first.0.cols);
        let kernels = n < FAST_TOKENS || parts.iter().all(|(w, _, _)| w.kernels.mma.is_some());
        (same && kernels).then_some(packing)
    }

    /// The fast products of `parts` with all `packed.n` packed tokens, laid out as the exact kernels lay them
    /// out (each part's rows, each row's tokens): on the tensor cores where [`Gpu::fast_takes_tiles`] says so,
    /// with the integer kernels otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when [`Gpu::products_fast_cover`] does not cover `parts` or the packing does
    /// not fit; [`Error::OutOfBounds`] if `y` is short; [`Error::Driver`] if the driver fails.
    pub fn products_fast(
        &self,
        parts: &[(&GpuWeights, usize, usize)],
        packed: &Packed,
        y: &mut GpuBuffer,
    ) -> Result<()> {
        self.products_fast_at(parts, packed, y, 0)
    }

    /// [`Gpu::products_fast`], writing the outputs to `y` from element `y_at`.
    fn products_fast_at(
        &self,
        parts: &[(&GpuWeights, usize, usize)],
        packed: &Packed,
        y: &mut GpuBuffer,
        y_at: usize,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let n = packed.n;
        if Self::products_fast_cover(parts, n) != Some(packed.packing) || parts[0].0.cols != packed.cols {
            return Err(unsupported("these products have no fast kernel for this packing".into()));
        }
        let outputs: usize = parts.iter().map(|&(_, _, rows)| rows * n).sum();
        y.check_range(4 * y_at, 4 * outputs)?;
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| unsupported("too large for a launch".into()));
        let mut first_output = y_at;
        for &(weights, first_row, rows) in parts {
            let total_rows = weights.total_rows();
            if first_row + rows > total_rows {
                return Err(unsupported(format!("rows {first_row}..{} of a matrix of {total_rows}", first_row + rows)));
            }
            if rows == 0 || n == 0 {
                continue;
            }
            if !Self::fast_takes_tiles(weights, n) {
                // The kernel with the fewest running sums that holds n tokens: kept in registers, more of its
                // warps fit a multiprocessor (2 tokens took the registers of 16 before `linear_fast_few`).
                let few = weights.kernels.fast_few.as_ref();
                let kernel = match n {
                    1 => weights.kernels.fast.as_ref(),
                    2 => few.map(|f| &f[0]),
                    3..=4 => few.map(|f| &f[1]),
                    5..=8 => few.map(|f| &f[2]),
                    _ => weights.kernels.fast_many.as_ref(),
                }
                .ok_or_else(|| unsupported("no fast kernel".into()))?;
                let mut arguments = [
                    KernelArg::In(weights.memory()),
                    KernelArg::U64(first_row as u64),
                    KernelArg::U64(weights.row_bytes as u64),
                    KernelArg::InAt(packed.buffer.buffer(), 0),
                    KernelArg::InAt(packed.buffer.buffer(), packed.d_at),
                    KernelArg::Out(y),
                    KernelArg::U32(as_u32(weights.cols)?),
                    KernelArg::U32(as_u32(rows)?),
                    KernelArg::U32(as_u32(n)?),
                    KernelArg::U64(first_output as u64),
                    KernelArg::In(packed.buffer.buffer()),
                    KernelArg::U32(0),
                    KernelArg::U32(0),
                    KernelArg::F32(1.0),
                ];
                let blocks = as_u32(rows.div_ceil(FAST_WARPS))?;
                // SAFETY: linear_fast_<format> / linear_fast_few<k>_<format> / linear_fast_many_<format>(..., u32
                // rows, u32 n, u64
                // first_output, const float* bias, u32 affine, u32 has_bias, float scale) with 1 <= n <
                // FAST_TOKENS and affine 0, a warp per row: it reads the rows of the weights (inside, checked
                // above), n packed rows of `cols` values with their scales (the packing of n rows of cols,
                // checked above), writes y[first_output + r * n + t] for r < rows, t < n (inside the outputs
                // checked above), and reads no bias.
                unsafe { kernel.launch([blocks, 1, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
            } else {
                self.launch_mma(weights, first_row, rows, packed, y, Place::by_rows(first_output, n))?;
            }
            first_output += rows * n;
        }
        Ok(())
    }

    /// `linear_mma_<format>` for rows `first_row .. first_row + rows` of `weights` with all `packed.n` packed
    /// tokens, into `y` at `place`. The caller has checked that the packing suits the weights, that the rows
    /// are in the matrix and that `place` lies inside `y` and its bias.
    fn launch_mma(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &Packed,
        y: &mut GpuBuffer,
        place: Place,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| unsupported("too large for a launch".into()));
        let n = packed.n;
        // (kernel, tokens a block, threads a block)
        let (kernel, tile, tile_rows, threads) = match (&weights.kernels.mma_wide, &weights.kernels.mma) {
            (Some(wide), _) if wide_tiles(n, rows, wide_rows(weights.dtype), self.multiprocessors) => {
                (wide, 128, wide_rows(weights.dtype), 256)
            }
            (_, Some(narrow)) => (narrow, 64, 64, 128),
            _ => return Err(unsupported("no tensor-core kernel for these weights".into())),
        };
        let [first_output, row_step, token_step, bias, affine, has_bias, scale] =
            place.arguments(packed.buffer.buffer());
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(packed.buffer.buffer(), 0),
            KernelArg::InAt(packed.buffer.buffer(), packed.d_at),
            KernelArg::Out(y),
            KernelArg::U32(as_u32(weights.cols)?),
            KernelArg::U32(as_u32(n)?),
            KernelArg::U32(as_u32(rows)?),
            first_output,
            row_step,
            token_step,
            bias,
            affine,
            has_bias,
            scale,
        ];
        // Tokens first: the blocks of a row tile run together and share its weights (mma.cu).
        let grid = [as_u32(n.div_ceil(tile))?, as_u32(rows.div_ceil(tile_rows))?, 1];
        // SAFETY: linear_mma_<format>(const u8* w, u64 first_row, u64 row_bytes, const signed char* qs, const
        // float* dq, float* y, u32 cols, u32 n, u32 rows, u64 first_output, u64 row_step, u64 token_step, const
        // float* bias, u32 affine, u32 has_bias, float scale), grid (ceil(n / tile), ceil(rows / 64)) of
        // `threads` (linear_mma_wide_<format>: the same arguments, tiles of 128 tokens and 256 threads), 128
        // threads: it reads rows first_row .. first_row + rows of the weights (inside, checked by the
        // callers), n packed rows of `cols` values and their scales (the packing of n rows of cols, checked
        // by the callers; the last chunk of a row reads only its blocks), and writes y[first_output + r *
        // row_step + t * token_step] for r < rows, t < n, inside `y` (checked by the callers: `products_fast_at`
        // for the steps (n, 1), `Laid::place` for (1, stride)); it reads bias[r] only with has_bias, from a
        // pointer at the launch's first row in a bias of at least a value per row (`Laid::place`). Word loads
        // of Q4_K and Q5_K bytes are 4-byte aligned (blocks of 144 or 176 bytes from an allocation's start);
        // the other formats are read in words from their 2-byte aligned rows, an unaligned start taking the
        // 2 bytes before it, which lie in the same matrix (never its first byte).
        unsafe { kernel.launch(grid, [threads, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `count` values of `x` from element `x_at` rounded to bfloat16 as llama.cpp's CPU code rounds them (`Gpu::round_bf16`'s
    /// rounding) and kept as 16 bits (`pack_bf16`, bf16.cu): the input of [`Gpu::product_bf16_laid`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] on a GPU without bf16.cu; [`Error::OutOfBounds`] if `x` is short; [`Error::Driver`] if the driver fails.
    #[doc(hidden)]
    pub fn pack_bf16(&self, x: &GpuBuffer, x_at: usize, count: usize) -> Result<PooledBuffer> {
        let Some(kernel) = self.bf16_pack.as_ref() else {
            return Err(Error::Unsupported { detail: "no pack_bf16 on this GPU".into() });
        };
        x.check_range(4 * x_at, 4 * count)?;
        let mut out = self.scratch(count.div_ceil(2).max(1))?;
        if count > 0 {
            let blocks = u32::try_from(count.div_ceil(256))
                .map_err(|_| Error::Unsupported { detail: "too many values for a launch".into() })?;
            let mut arguments =
                [KernelArg::InAt(x, 4 * x_at), KernelArg::Out(out.buffer_mut()), KernelArg::U64(count as u64)];
            // SAFETY: pack_bf16(const float* x, u16* y, u64 count), a thread per value: count floats of x from
            // x_at (inside, checked above) into count halves of `out` (taken for at least count / 2 floats).
            unsafe { kernel.launch([blocks, 1, 1], [256, 1, 1], &mut arguments) }?;
        }
        Ok(out)
    }

    /// Whether the fast mode's BF16 products of `weights` with `n` tokens go to the tensor cores
    /// (`linear_bf16_mma`, bf16.cu): BF16 weights, [`FAST_TOKENS`] tokens or more, rows of a multiple of 64
    /// values, on a GPU that took the kernel.
    #[doc(hidden)]
    pub fn bf16_mma_covers(&self, weights: &GpuWeights, n: usize) -> bool {
        self.bf16_mma.is_some()
            && weights.dtype == DTypeId::Bfloat16
            && n >= FAST_TOKENS
            && weights.cols.is_multiple_of(64)
            && weights.row_bytes.is_multiple_of(16)
    }

    /// The fast products of rows `first_row .. first_row + rows` of BF16 `weights` with `n` tokens of `halves`
    /// (the input as bfloat16, [`Gpu::pack_bf16`], n rows of `weights.cols` from its start) on the tensor
    /// cores, written where `laid` says, with its affine step. Not the CPU's bits: the same exact
    /// products, added in the tensor cores' order (bf16.cu).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where [`Gpu::bf16_mma_covers`] does not hold or the rows are not in the matrix;
    /// [`Error::OutOfBounds`] if `halves` or `dst` is short; [`Error::Driver`] if the driver fails.
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn product_bf16_laid(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        halves: &GpuBuffer,
        n: usize,
        dst: &mut GpuBuffer,
        laid: Laid,
    ) -> Result<()> {
        let place = laid.place(weights, first_row, rows, n, dst)?;
        self.launch_bf16_mma(weights, first_row, rows, halves, n, dst, place)
    }

    /// `linear_bf16_mma` for rows `first_row .. first_row + rows` of `weights`, written at `place`.
    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_mma(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        halves: &GpuBuffer,
        n: usize,
        y: &mut GpuBuffer,
        place: Place,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| unsupported("too large for a launch".into()));
        let (Some(kernel), true) = (self.bf16_mma.as_ref(), self.bf16_mma_covers(weights, n)) else {
            return Err(unsupported("these products have no BF16 tensor-core kernel".into()));
        };
        if first_row + rows > weights.total_rows() {
            return Err(unsupported(format!("rows {first_row}..{} of {}", first_row + rows, weights.total_rows())));
        }
        halves.check_range(0, 2 * n * weights.cols)?;
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let [first_output, row_step, token_step, bias, affine, has_bias, scale] = place.arguments(halves);
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::In(halves),
            KernelArg::Out(y),
            KernelArg::U32(as_u32(weights.cols)?),
            KernelArg::U32(as_u32(n)?),
            KernelArg::U32(as_u32(rows)?),
            first_output,
            row_step,
            token_step,
            bias,
            affine,
            has_bias,
            scale,
        ];
        let grid = [as_u32(n.div_ceil(64))?, as_u32(rows.div_ceil(64))?, 1];
        // SAFETY: linear_bf16_mma(const u16* w, u64 first_row, u64 row_bytes, const u16* x, float* y, u32 cols,
        // u32 n, u32 rows, u64 first_output, u64 row_step, u64 token_step, const float* bias, u32 affine, u32
        // has_bias, float scale), grid (ceil(n / 64), ceil(rows / 64)) of 128 threads: it reads rows first_row ..
        // first_row + rows of the weights (inside, checked above), 16 bytes at a time from rows of a multiple
        // of 16 bytes of a buffer the driver aligned, and n * cols halves of x (checked above; cols a multiple
        // of 64, so 16-byte pieces), and writes y[first_output + r * row_step + t * token_step] for r < rows, t < n, inside `y`
        // (checked by the callers: `launch_products_fast` for the steps (n, 1), `Laid::place` for (1,
        // stride)); it reads bias[r] only with has_bias, as `launch_mma`'s kernels do.
        unsafe { kernel.launch(grid, [128, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The fast products of rows `first_row .. first_row + rows` of `weights` with all `packed.n` packed
    /// tokens, on the tensor cores, written where `laid` says, with its affine step: what
    /// [`Gpu::products_fast`] and then `finish` write, in the product's own launch. Where
    /// [`Gpu::fast_takes_tiles`] says so: from [`TILES_FROM_TOKENS`] tokens on, for weights with a tensor-core
    /// kernel.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when [`Gpu::products_fast_cover`] does not cover the part, the products do not go to
    /// the tensor cores ([`Gpu::fast_takes_tiles`]), or the rows are not in the matrix; [`Error::OutOfBounds`] if `dst` is
    /// short; [`Error::Driver`] if the driver fails.
    #[doc(hidden)]
    pub fn product_mma_laid(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        laid: Laid,
    ) -> Result<()> {
        let n = packed.n;
        let covered = Self::products_fast_cover(&[(weights, first_row, rows)], n) == Some(packed.packing);
        if !covered || !Self::fast_takes_tiles(weights, n) || weights.cols != packed.cols {
            return Err(Error::Unsupported {
                detail: "these products have no tensor-core kernel for this packing".into(),
            });
        }
        let place = laid.place(weights, first_row, rows, n, dst)?;
        if rows == 0 {
            return Ok(());
        }
        self.launch_mma(weights, first_row, rows, packed, dst, place)
    }

    /// The fast products of a mixture's experts for many tokens, all in one launch on the tensor cores
    /// (`linear_mma_moe_<format>`): for each run `(e, first, m)` of `runs`, rows `row_offset .. row_offset +
    /// rows` of expert `e` (whose rows start at `e * expert_rows`) with packed rows `first .. first + m`, written
    /// token by token into `dst`, row `first + t` of `ld` floats, as `v * scale + 0` when `affine` (the scale
    /// `scales[e]`, 1 without). The kernel reads the same runs from `table` (three u32 each, from element
    /// `runs_at`). Each value is that of `linear_mma_<format>`, the CPU's (`tensmath::packed`).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the weights have no such kernel, the packing does not suit them, or a run
    /// lies outside the matrix, the packed rows or `dst`; [`Error::OutOfBounds`] if `table` is short; [`Error::Driver`] if the driver fails.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a scale per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_fast(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[(usize, usize, usize)],
        table: &GpuBuffer,
        runs_at: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        ld: usize,
        scales: Option<&super::ops::GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let Some(kernel) = &weights.kernels.mma_moe else {
            return Err(unsupported(format!("no tensor-core product for {:?}", weights.dtype)));
        };
        if packing_for(weights.dtype) != Some(packed.packing) || packed.cols != weights.cols {
            return Err(unsupported("these packed rows do not suit these weights".into()));
        }
        let total_rows = weights.total_rows();
        if n_expert * expert_rows > total_rows || row_offset + rows > expert_rows || rows > ld {
            return Err(unsupported(format!(
                "rows {row_offset}..{} of experts of {expert_rows} rows",
                row_offset + rows
            )));
        }
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| unsupported("too large for a launch".into()));
        let mut largest = 0;
        for &(e, first, m) in runs {
            if e >= n_expert || first + m > packed.n || (first + m) * ld > dst.len() / 4 {
                return Err(unsupported(format!("expert {e}'s rows {first}..{} outside the products", first + m)));
            }
            largest = largest.max(m);
        }
        if runs.is_empty() || rows == 0 || largest == 0 {
            return Ok(());
        }
        table.check_range(4 * runs_at, 12 * runs.len())?;
        if let Some(s) = scales {
            assert!(s.len() >= n_expert, "a scale per expert");
        }
        let scales_buffer = scales.map_or(packed.buffer.buffer(), |s| s.buffer());
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(expert_rows as u64),
            KernelArg::U64(row_offset as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(table, 4 * runs_at),
            KernelArg::InAt(packed.buffer.buffer(), 0),
            KernelArg::InAt(packed.buffer.buffer(), packed.d_at),
            KernelArg::Out(dst),
            KernelArg::U64(ld as u64),
            KernelArg::U32(as_u32(weights.cols)?),
            KernelArg::U32(as_u32(rows)?),
            KernelArg::In(scales_buffer),
            KernelArg::U32(u32::from(scales.is_some())),
            KernelArg::U32(u32::from(affine)),
        ];
        let grid = [as_u32(largest.div_ceil(64))?, as_u32(rows.div_ceil(64))?, as_u32(runs.len())?];
        // SAFETY: linear_mma_moe_<format>(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes, const
        // u32* runs, const signed char* qs, const float* dq, float* y, u64 ld, u32 cols, u32 rows, const float*
        // scales, u32 has_scales, u32 affine), grid (ceil(largest m / 64), ceil(rows / 64), runs) of 128
        // threads: block z reads run z of the table (the caller promises it holds `runs`, inside, checked
        // above), rows e * expert_rows + row_offset .. + rows of the weights (inside: e < n_expert and
        // n_expert * expert_rows rows fit, row_offset + rows <= expert_rows), packed rows first .. first + m
        // and their scales (inside the packing of packed.n rows of cols), writes y[(first + t) * ld + r] for
        // t < m, r < rows <= ld (inside dst, checked above), and reads scales[e] only when has_scales
        // (asserted long enough). Its loads are those of linear_mma_<format> (see `products_fast_at`).
        unsafe { kernel.launch(grid, [128, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// Packs `n` rows of `cols` values of `x` (from element `x_at`) for the fast mode (`tensmath::packing`,
    /// the same bytes).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `cols` is not a whole number of blocks; [`Error::OutOfMemory`] if the GPU
    /// is out of memory; [`Error::OutOfBounds`] if `x` is short.
    pub fn pack(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize, packing: Packing) -> Result<Packed> {
        let block = packing.block();
        if !cols.is_multiple_of(block) {
            return Err(Error::Unsupported {
                detail: format!("rows of {cols} values cannot be packed in blocks of {block}"),
            });
        }
        x.check_range(4 * x_at, 4 * n * cols)?;
        let blocks = n * cols / block;
        let d_at = (n * cols).div_ceil(16) * 16;
        let scales = 4 * blocks * scale_floats(packing);
        // Through `Gpu::scratch`, which recovers from a full GPU (the held working memory, then the pools' kept
        // buffers of other sizes): a packing's size is often one the pools keep none of.
        let mut buffer = self.scratch((d_at + scales.max(4)).div_ceil(4))?;
        if blocks > 0 {
            let kernel = match packing {
                Packing::Q8_0 => &self.packers.q8_0,
                Packing::Q8K => &self.packers.q8_k,
                Packing::Q8_1 => &self.packers.q8_1,
            };
            let grid = u32::try_from(blocks.div_ceil(FAST_WARPS))
                .map_err(|_| Error::Unsupported { detail: "too many blocks to pack".into() })?;
            let out = buffer.buffer_mut();
            out.check_range(d_at, scales)?;
            let mut arguments = [
                KernelArg::InAt(x, 4 * x_at),
                KernelArg::OutAt(out, 0),
                KernelArg::U64(d_at as u64),
                KernelArg::U64(blocks as u64),
            ];
            // SAFETY: pack_q8_0 / pack_q8_k / pack_q8_1(const float* x, signed char* qs, u64 d_at, u64 blocks), a warp
            // per block: it reads blocks * block floats of x from x_at (inside, checked above), writes as many
            // bytes of `out` from 0 and `blocks` floats (pack_q8_1: twice as many) from byte d_at (inside, checked
            // above; d_at is past the values and 16-byte aligned).
            unsafe { kernel.launch([grid, 1, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
        }
        Ok(Packed { buffer, packing, n, cols, d_at })
    }

    /// `rows` packed rows of which row `r` is row `idx[r]` of `packed` (u32 indices from element `idx_at` of `idx`, each a
    /// row of `packed`, which the caller promises): the bytes that packing copies of those rows gives. For a mixture,
    /// whose tokens each go to several experts: a token's row is packed once.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU is out of memory; [`Error::OutOfBounds`] if `idx` is short.
    pub fn gather_packed(&self, packed: &Packed, idx: &GpuBuffer, idx_at: usize, rows: usize) -> Result<Packed> {
        let (packing, cols) = (packed.packing, packed.cols);
        let d_at = (rows * cols).div_ceil(16) * 16;
        let scales = 4 * (cols / packing.block()) * scale_floats(packing);
        let mut buffer = self.scratch((d_at + (rows * scales).max(4)).div_ceil(4))?;
        let (from, to) = (packed.buffer.buffer(), buffer.buffer_mut());
        self.gather_words(from, 0, packed.n, to, 0, idx, idx_at, rows, cols)?;
        self.gather_words(from, packed.d_at, packed.n, to, d_at, idx, idx_at, rows, scales)?;
        Ok(Packed { buffer, packing, n: rows, cols, d_at })
    }

    /// The swiglu of `n` rows of `cols` gate values `g` (from element `g_at`) and up values `u` (from `u_at`), packed for
    /// the fast mode in one pass (`swiglu_pack_q8_k` / `swiglu_pack_q8_0`): the same bytes as [`Gpu::gate`] then
    /// [`Gpu::pack`], without writing the gated values. `g` is left as it was.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::pack`].
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_packed(
        &self,
        g: &GpuBuffer,
        g_at: usize,
        u: &GpuBuffer,
        u_at: usize,
        n: usize,
        cols: usize,
        packing: Packing,
    ) -> Result<Packed> {
        let block = packing.block();
        if !cols.is_multiple_of(block) {
            return Err(Error::Unsupported {
                detail: format!("rows of {cols} values cannot be packed in blocks of {block}"),
            });
        }
        g.check_range(4 * g_at, 4 * n * cols)?;
        u.check_range(4 * u_at, 4 * n * cols)?;
        let blocks = n * cols / block;
        let d_at = (n * cols).div_ceil(16) * 16;
        let scales = 4 * blocks * scale_floats(packing);
        // Through `Gpu::scratch`, which recovers from a full GPU (the held working memory, then the pools' kept
        // buffers of other sizes): a packing's size is often one the pools keep none of.
        let mut buffer = self.scratch((d_at + scales.max(4)).div_ceil(4))?;
        if blocks > 0 {
            let kernel = match packing {
                Packing::Q8_0 => &self.ops.swiglu_pack_q8_0,
                Packing::Q8K => &self.ops.swiglu_pack_q8_k,
                Packing::Q8_1 => &self.ops.swiglu_pack_q8_1,
            };
            let grid = u32::try_from(blocks.div_ceil(FAST_WARPS))
                .map_err(|_| Error::Unsupported { detail: "too many blocks to pack".into() })?;
            let out = buffer.buffer_mut();
            out.check_range(d_at, scales)?;
            let mut arguments = [
                KernelArg::InAt(g, 4 * g_at),
                KernelArg::InAt(u, 4 * u_at),
                KernelArg::OutAt(out, 0),
                KernelArg::U64(d_at as u64),
                KernelArg::U64(blocks as u64),
            ];
            // SAFETY: swiglu_pack_q8_0 / _q8_k / _q8_1 (scales and sums in pairs)(const float* g, const float* u, signed char* qs, u64 d_at,
            // u64 blocks), a warp per block: it reads blocks * block floats of g and u from their starts (inside,
            // checked above), writes as many bytes of `out` from 0 and `blocks` floats from byte d_at (inside,
            // checked above; d_at is past the values and 16-byte aligned).
            unsafe { kernel.launch([grid, 1, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
        }
        Ok(Packed { buffer, packing, n, cols, d_at })
    }

    /// What `packed` stands for, `d * q` for each value in f32 (`PackedRows::values`, the same bits), in a new
    /// buffer of `n * cols` floats.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver fails.
    pub fn packed_values(&self, packed: &Packed) -> Result<PooledBuffer> {
        let count = packed.n * packed.cols;
        if packed.packing == Packing::Q8_1 {
            return Err(Error::Unsupported {
                detail: "Q8_1's values are Q8_0's: pack as Q8_0 for them (`Gpu::rewrite`)".into(),
            });
        }
        let mut out = self.scratch(count)?;
        if count > 0 {
            let source = packed.buffer.buffer();
            source.check_range(packed.d_at, 4 * (count / packed.packing.block()))?;
            let mut arguments = [
                KernelArg::In(source),
                KernelArg::U64(packed.d_at as u64),
                KernelArg::U32(packed.packing.block() as u32),
                KernelArg::Out(out.buffer_mut()),
                KernelArg::U64(count as u64),
            ];
            let grid = u32::try_from(count.div_ceil(256))
                .map_err(|_| Error::Unsupported { detail: "too many values to unpack".into() })?;
            // SAFETY: packed_values(const signed char* qs, u64 d_at, u32 block, float* out, u64 count): count
            // bytes of the packed values from 0 and count / block floats of scales from byte d_at (inside: the
            // packing holds them, checked above), count floats of `out` (taken for count floats).
            unsafe { self.packers.values.launch([grid, 1, 1], [256, 1, 1], &mut arguments) }?;
        }
        Ok(out)
    }

    /// `n` rows of `cols` activations from `x_at`, as the fast mode's exact products read them for `rewrite`:
    /// rounded to bfloat16, or packed and dequantised.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::pack`].
    pub fn rewrite(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize, rewrite: Rewrite) -> Result<PooledBuffer> {
        match rewrite {
            Rewrite::Bf16 => self.round_bf16(x, x_at, n * cols),
            // Q8_1's values and scales are Q8_0's (its sums are not values), so its dequantised form is Q8_0's.
            Rewrite::Dequantised(Packing::Q8_1) => self.packed_values(&self.pack(x, x_at, n, cols, Packing::Q8_0)?),
            Rewrite::Dequantised(packing) => self.packed_values(&self.pack(x, x_at, n, cols, packing)?),
        }
    }

    /// The fast products of one token with the `slots` experts it chose (`ids`, u32 from `ids_at`, each below
    /// `n_expert`), in one launch (`linear_fast_moe_<format>`): as [`Gpu::product_one_moe`], slot s reading
    /// packed row s of `packed` when `per_slot` (each expert its own input, as the down products), its one
    /// row otherwise.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::product_fast_into`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a scale per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn product_fast_moe(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        ids: &GpuBuffer,
        ids_at: usize,
        slots: usize,
        packed: &Packed,
        per_slot: bool,
        dst: &mut GpuBuffer,
        dst_at: usize,
        scales: Option<&super::ops::GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let Some(kernel) = &weights.kernels.fast_moe else {
            return Err(unsupported(format!("no fast product for {:?}", weights.dtype)));
        };
        let needed_rows = if per_slot { slots } else { 1 };
        if weights.fast_packing() != Some(packed.packing) || packed.cols != weights.cols || packed.n < needed_rows {
            return Err(unsupported("the packed activations do not fit these weights".into()));
        }
        let total_rows = weights.total_rows();
        if n_expert * expert_rows > total_rows || row_offset + rows > expert_rows {
            return Err(unsupported(format!("{n_expert} experts of {expert_rows} rows in a matrix of {total_rows}")));
        }
        if slots == 0 || rows == 0 {
            return Ok(());
        }
        ids.check_range(4 * ids_at, 4 * slots)?;
        dst.check_range(4 * dst_at, 4 * slots * rows)?;
        if let Some(s) = scales {
            assert!(s.len() >= n_expert, "a scale per expert");
        }
        let block = packed.packing.block();
        let per_row = packed.cols / block * scale_floats(packed.packing);
        let (q_step, d_step) = if per_slot { (packed.cols, per_row) } else { (0, 0) };
        let scales_buffer = scales.map_or(packed.buffer.buffer(), |s| s.buffer());
        let mut arguments = [
            KernelArg::InAt(weights.memory(), row_offset * weights.row_bytes),
            KernelArg::U64(expert_rows as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(ids, 4 * ids_at),
            KernelArg::InAt(packed.buffer.buffer(), 0),
            KernelArg::InAt(packed.buffer.buffer(), packed.d_at),
            KernelArg::U64(q_step as u64),
            KernelArg::U64(d_step as u64),
            KernelArg::OutAt(dst, 4 * dst_at),
            KernelArg::U64(rows as u64),
            KernelArg::U32(u32::try_from(weights.cols).map_err(|_| unsupported("too many columns".into()))?),
            KernelArg::U32(u32::try_from(rows).map_err(|_| unsupported("too many rows".into()))?),
            KernelArg::In(scales_buffer),
            KernelArg::U32(u32::from(scales.is_some())),
            KernelArg::U32(u32::from(affine)),
        ];
        let blocks = u32::try_from(rows.div_ceil(FAST_WARPS)).map_err(|_| unsupported("too many rows".into()))?;
        let slots_u32 = u32::try_from(slots).map_err(|_| unsupported("too many slots".into()))?;
        // SAFETY: linear_fast_moe_<format>(const u8* w, u64 expert_rows, u64 row_bytes, const u32* ids, const
        // signed char* qs, const float* dq, u64 q_step, u64 d_step, float* y, u64 y_step, u32 cols, u32 rows,
        // const float* scales, u32 has_scales, u32 affine), grid (blocks of whole warps covering `rows`,
        // slots), w from row row_offset: slot s reads weight rows ids[s] * expert_rows + row_offset .. + rows,
        // inside the matrix when every id is below n_expert (the caller's ids come from `moe_route`; n_expert *
        // expert_rows rows fit and row_offset + rows <= expert_rows, checked above), packed row s (per_slot, packed.n >= slots) or 0 with its scales, writes rows floats of dst
        // from dst_at + s * rows (inside, checked above), and reads scales[ids[s]] only when has_scales.
        unsafe { kernel.launch([blocks, slots_u32, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The product of rows `first_row .. first_row + rows` of `weights` with one packed token, written to
    /// `dst` from element `dst_at`, with `v * scale + bias[first_row + r]` when `affine`, as
    /// [`Gpu::product_one_into`] does for the exact mode.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the weights have no fast kernel, or the packing, rows or widths do not
    /// fit; [`Error::Driver`] if the driver fails.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a bias value per output.
    #[allow(clippy::too_many_arguments)]
    pub fn product_fast_into(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&super::ops::GpuVec>,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let Some(kernel) = &weights.kernels.fast else {
            return Err(unsupported(format!("no fast product for {:?}", weights.dtype)));
        };
        if weights.fast_packing() != Some(packed.packing) || packed.n != 1 || packed.cols != weights.cols {
            return Err(unsupported("the packed activations do not fit these weights".into()));
        }
        let total_rows = weights.total_rows();
        if first_row + rows > total_rows {
            return Err(unsupported(format!("rows {first_row}..{} of a matrix of {total_rows}", first_row + rows)));
        }
        dst.check_range(4 * dst_at, 4 * rows)?;
        if let Some(bias) = bias {
            assert!(bias.len() >= first_row + rows, "a bias value per output");
        }
        if rows == 0 {
            return Ok(());
        }
        let bias_buffer = bias.map_or(packed.buffer.buffer(), |b| b.buffer());
        let cols = u32::try_from(weights.cols).map_err(|_| unsupported("too many columns".into()))?;
        let rows_u32 = u32::try_from(rows).map_err(|_| unsupported("too many rows".into()))?;
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(packed.buffer.buffer(), 0),
            KernelArg::InAt(packed.buffer.buffer(), packed.d_at),
            KernelArg::OutAt(dst, 4 * dst_at),
            KernelArg::U32(cols),
            KernelArg::U32(rows_u32),
            KernelArg::U32(1),
            KernelArg::U64(0),
            KernelArg::In(bias_buffer),
            KernelArg::U32(u32::from(affine)),
            KernelArg::U32(u32::from(bias.is_some())),
            KernelArg::F32(scale),
        ];
        let blocks = u32::try_from(rows.div_ceil(FAST_WARPS)).map_err(|_| unsupported("too many rows".into()))?;
        // SAFETY: linear_fast_<format>(const u8* w, u64 first_row, u64 row_bytes, const signed char* qs,
        // const float* dq, float* y, u32 cols, u32 rows, u32 n, u64 first_output, const float* bias, u32
        // affine, u32 has_bias, float scale) with n = 1, blocks of whole warps, a warp per row: it reads rows first_row ..
        // first_row + rows of the weights (inside, checked above; each row whole blocks, checked in
        // `upload`), `cols` packed values and cols / block scales of one row (the packing of `cols`
        // values, checked above), writes `rows` floats of dst from dst_at (inside, checked above), and
        // reads bias[first_row + r] only with has_bias (asserted above). Word loads: the packed values
        // start a GPU allocation and blocks are whole words; Q4_K blocks are 144 bytes from an
        // allocation's start, Q8_0 and Q4_0 blocks are read in 2-byte halves.
        unsafe { kernel.launch([blocks, 1, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::product_fast_into`] for two or three matrices of one format and width with the same packed
    /// input, in one launch (`linear_fast3_<format>`): the same bits. Returns false, and launches nothing, when
    /// the parts cannot share a launch; the caller then launches them one by one.
    ///
    /// # Errors
    ///
    /// As for `product_fast_into`.
    pub fn product_fast_parts(&self, parts: &mut [super::OnePart<'_>], packed: &Packed) -> Result<bool> {
        if !super::parts_mergeable(parts) {
            return Ok(false);
        }
        let w = parts[0].weights;
        let Some(kernel) = &w.kernels.fast3 else { return Ok(false) };
        if w.fast_packing() != Some(packed.packing) || packed.n != 1 || packed.cols != w.cols {
            return Ok(false);
        }
        let widest = parts.iter().map(|p| p.rows).max().unwrap_or(0);
        let blocks = super::ops::u32_of(widest.div_ceil(FAST_WARPS))?;
        let count = parts.len() as u32;
        let (row_bytes, cols) = (w.row_bytes as u64, super::ops::u32_of(w.cols)?);
        let input = packed.buffer.buffer();
        let mut arguments = vec![
            KernelArg::U64(row_bytes),
            KernelArg::InAt(input, 0),
            KernelArg::InAt(input, packed.d_at),
            KernelArg::U32(cols),
        ];
        arguments.extend(super::parts_arguments(parts, input)?);
        // SAFETY: linear_fast3_<format>(u64 row_bytes, const signed char* qs, const float* dq, u32 cols, then for
        // each of three parts const u8* w, u64 first_row, float* y, u32 rows, const float* bias, u32 affine, u32
        // has_bias, float scale): each block row is one part running linear_fast_<format>'s body with n = 1,
        // blocks of whole warps and a warp per row of the widest part; the packed input is one row of `cols`
        // values (checked above) and each part's ranges are checked in `OnePart::arguments`; word loads as in
        // `product_fast_into`.
        unsafe { kernel.launch([blocks, count, 1], [32 * FAST_WARPS as u32, 1, 1], &mut arguments) }?;
        Ok(true)
    }
}
