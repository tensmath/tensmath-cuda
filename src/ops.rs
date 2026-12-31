//! # The operations of a forward pass that need no model, on the GPU
//!
//! `ops.cu` holds one kernel per operation (normalisation, RoPE, the activations, sums and scales of rows, the store
//! of half precision values); this file loads them and launches them on buffers in GPU memory. Each is the bits of
//! tensmath's function of the same name.
//!
//! Every kernel copies a CPU function bit for bit, and each has a test here that runs both on the
//! same random inputs and compares the bits (two NaNs count as equal; see the parent module).
//!
//! The launch functions check every range they pass against its buffer before the kernel is
//! queued, so a mistake in the caller is an error, not a kernel writing outside its buffer.

use super::{Error, Result};
use super::{Gpu, f32_bytes, f32_bytes_mut};
use crate::budget::Reservation;
use crate::driver::{Device, Function, GpuBuffer, KernelArg};
use crate::pool::PooledBuffer;
use tensmath::DTypeId;

/// The operations that need no model (`ops.cu`): norms, rotary positions, activations, sums and scales of rows.
pub(super) const OPS_PTX: &str = include_str!("../kernels/ops.ptx");

/// Threads in a block of the elementwise kernels.
#[doc(hidden)]
pub const BLOCK: u32 = 256;

/// From how many tokens an expert's exact products for a prompt take the exact float32 kernel
/// ([`Gpu::products_moe_exact`]) rather than the tiled one, where that kernel takes the width at all (rows a
/// multiple of 32 values, padded to groups of 128; from 16 tokens only for rows shorter than `EXACT_SHORT_ROWS`, from 32 for longer).
///
/// DECISION: 16, the fewest the kernel takes. Exact prompts of about 500 tokens, back to back (2026-11-19): from 16
/// tokens, LFM2.5-8B-A1B 2,367 tokens/s, DeepSeek-V2-Lite 1,260, gemma-4-26B-A4B 654 and Qwen3-30B-A3B 527, against
/// 1,358, 767, 549 and 407 with the tiled kernel alone; from 32 or 64 tokens, 1 to 6% and 5 to 22% slower than from 16.
const EXPERTS_EXACT_FROM_TOKENS: usize = 16;

/// A run of a mixture's expert products: the expert, its first token, and how many tokens.
pub type ExpertRun = (usize, usize, usize);

/// f32 values that live on the GPU for as long as a model does (norm weights, biases), counted
/// against the GPU's budget for weights.
#[derive(Debug)]
pub struct GpuVec {
    /// Where the values are.
    pub buffer: GpuBuffer,
    /// How many values.
    pub len: usize,
    _reservation: Reservation,
}

impl GpuVec {
    /// Where the values are.
    pub fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// The number of values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The grid of a launch with a thread per value: `count` values in blocks of [`BLOCK`] threads.
///
/// # Errors
///
/// [`Error::Unsupported`] for more blocks than a launch counts.
#[doc(hidden)]
pub fn grid(count: usize) -> Result<[u32; 3]> {
    u32::try_from(count.div_ceil(BLOCK as usize)).map(|blocks| [blocks, 1, 1]).map_err(|_| Error::Unsupported {
        detail: format!("a GPU step over {count} values is too large for one launch"),
    })
}

/// Checks that `buffer` holds `len` elements of `size` bytes from element `at`.
///
/// # Errors
///
/// [`Error::OutOfBounds`] where it does not.
#[doc(hidden)]
pub fn need(buffer: &GpuBuffer, at: usize, len: usize, size: usize) -> Result<()> {
    buffer.check_range(at * size, len * size)
}

/// `value` as the 32-bit count a kernel takes.
///
/// # Errors
///
/// [`Error::Unsupported`] for a value that does not fit.
#[doc(hidden)]
pub fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::Unsupported { detail: format!("{value} is too large for the GPU") })
}

/// The kernels of ops.cu.
#[derive(Debug)]
#[doc(hidden)]
pub struct OpsKernels {
    /// `rms_norm` of ops.cu.
    pub rms_norm: Function,
    /// `situ` of ops.cu.
    pub situ: Function,
    /// k2-horizon's group RMS norm (`Gpu::rms_norm_groups`).
    pub rms_norm_groups: Function,
    /// `rms_norm_in_place` of ops.cu.
    pub rms_norm_in_place: Function,
    /// `finish` of ops.cu.
    pub finish: Function,
    /// `rope` of ops.cu.
    pub rope: Function,
    /// `scale` of ops.cu.
    pub scale: Function,
    /// `softcap` of ops.cu.
    pub softcap: Function,
    /// `round_bf16` of ops.cu.
    pub round_bf16: Function,
    /// `add` of ops.cu.
    pub add: Function,
    /// `add_rms_norm` of ops.cu.
    pub add_rms_norm: Function,
    /// One of K or V; the pass stores both with `kv_store2`, and the tests compare the two.
    #[cfg_attr(not(test), allow(dead_code))]
    pub kv_store: Function,
    /// `kv_store2` of ops.cu.
    pub kv_store2: Function,
    /// `fwht_chunks` of ops.cu.
    pub fwht_chunks: Function,
    /// `rope_qk` of ops.cu.
    pub rope_qk: Function,
    /// `swiglu` of ops.cu.
    pub swiglu: Function,
    /// `swiglu` and the fast mode's packing of its result in one pass (`Gpu::swiglu_packed`).
    pub swiglu_pack_q8_k: Function,
    /// `swiglu_pack_q8_0` of ops.cu.
    pub swiglu_pack_q8_0: Function,
    /// `swiglu_pack_q8_1` of ops.cu.
    pub swiglu_pack_q8_1: Function,
    /// `geglu` of ops.cu.
    pub geglu: Function,
    /// `rms_norm_parts` of ops.cu.
    pub rms_norm_parts: Function,
    /// `rms_norm_two` of ops.cu.
    pub rms_norm_two: Function,
    /// `rms_norm_pair_add` of ops.cu.
    pub rms_norm_pair_add: Function,
    /// Packed rows copied by index (`Gpu::gather_packed`).
    pub gather_words: Function,
    /// deepseek2's reshaping (`Gpu::copy_cols`).
    pub copy_cols: Function,
    /// gpt-oss's activation, with its experts' gate and up biases (`Gpu::swiglu_oai`).
    pub swiglu_oai: Function,
    /// `sigmoid_mul` of ops.cu.
    pub sigmoid_mul: Function,
    /// `silu_mul` of ops.cu.
    pub silu_mul: Function,
    /// `mul` of ops.cu.
    pub mul: Function,
    /// `scale_rows` of ops.cu.
    pub scale_rows: Function,
    /// `l2_norm_rows` of ops.cu.
    pub l2_norm_rows: Function,
    #[cfg_attr(not(test), allow(dead_code))]
    /// `math_test` of ops.cu.
    pub math_test: Function,
}

impl OpsKernels {
    /// Loads ops.ptx onto `device`.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses the kernels or one is missing.
    pub fn load(device: &Device) -> Result<Self> {
        let module = device.load_module(OPS_PTX)?;
        let f = |name: &str| module.function(name);
        Ok(OpsKernels {
            rms_norm: f("rms_norm")?,
            situ: f("situ")?,
            rms_norm_groups: f("rms_norm_groups")?,
            rms_norm_in_place: f("rms_norm_in_place")?,
            finish: f("finish")?,
            rope: f("rope")?,
            scale: f("scale")?,
            softcap: f("softcap")?,
            round_bf16: f("round_bf16")?,
            add: f("add")?,
            add_rms_norm: f("add_rms_norm")?,
            kv_store: f("kv_store")?,
            kv_store2: f("kv_store2")?,
            fwht_chunks: f("fwht_chunks")?,
            rope_qk: f("rope_qk")?,
            swiglu: f("swiglu")?,
            swiglu_pack_q8_k: f("swiglu_pack_q8_k")?,
            swiglu_pack_q8_0: f("swiglu_pack_q8_0")?,
            swiglu_pack_q8_1: f("swiglu_pack_q8_1")?,
            geglu: f("geglu")?,
            rms_norm_parts: f("rms_norm_parts")?,
            rms_norm_two: f("rms_norm_two")?,
            rms_norm_pair_add: f("rms_norm_pair_add")?,
            gather_words: f("gather_words")?,
            copy_cols: f("copy_cols")?,
            swiglu_oai: f("swiglu_oai")?,
            sigmoid_mul: f("sigmoid_mul")?,
            silu_mul: f("silu_mul")?,
            mul: f("mul")?,
            scale_rows: f("scale_rows")?,
            l2_norm_rows: f("l2_norm_rows")?,
            math_test: f("math_test")?,
        })
    }
}

impl Gpu {
    /// Copies `values` to the GPU to stay there. `None` when the budget for weights is used up.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver fails.
    pub fn upload_vector(&self, values: &[f32]) -> Result<Option<GpuVec>> {
        let bytes = f32_bytes(values);
        let Ok(reservation) = self.budget().try_reserve(self.lasting_bytes(bytes.len())) else { return Ok(None) };
        let mut buffer = match self.lasting(bytes.len()) {
            Ok(buffer) => buffer,
            Err(crate::Error::OutOfMemory { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        self.device.upload(bytes, &mut buffer, 0)?;
        Ok(Some(GpuVec { buffer, len: values.len(), _reservation: reservation }))
    }

    /// Copies `count` floats from element `src_at` of `src` to element `dst_at` of `dst`, in order with the
    /// kernels queued before and after.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside either buffer; [`Error::Driver`] if the driver fails.
    pub fn copy_f32(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        self.device.copy(src, 4 * src_at, dst, 4 * dst_at, 4 * count)
    }

    /// Working memory for `floats` f32 values, from the pool of reused buffers; when the GPU is out of memory,
    /// after the pools' kept buffers are freed.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the GPU is out of memory.
    pub fn scratch(&self, floats: usize) -> Result<PooledBuffer> {
        match self.scratch.take(4 * floats.max(1)) {
            Err(crate::Error::OutOfMemory { .. }) => {
                // The memory held for working memory is ours to take first (`Gpu::hold_working_memory`).
                if self.give_up_held()
                    && let Ok(buffer) = self.scratch.take(4 * floats.max(1))
                {
                    return Ok(buffer);
                }
                // Freed buffers kept for reuse, of other sizes, may hold the room: give them back and ask again.
                log::debug!("out of GPU memory for {} MiB of working memory: freeing the kept buffers", floats >> 18);
                self.scratch.trim();
                self.staging.trim();
                Ok(self.scratch.take(4 * floats.max(1))?)
            }
            other => Ok(other?),
        }
    }

    /// Waits for every kernel queued so far, and reports a failure in any of them.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if a kernel failed.
    pub fn wait(&self) -> Result<()> {
        self.device.synchronize()
    }

    /// Whether `count` values of the format `dtype` can be decoded on the GPU ([`Gpu::decode_stored`]).
    pub fn decodes(&self, dtype: DTypeId, count: usize) -> bool {
        count > 0 && u32::try_from(count).is_ok() && self.supports(dtype)
    }

    /// Decodes whole rows of the format `dtype`, `bytes` as a file stores them, into `count` float32 values of
    /// `dst` from element `at`: the values of tensmath's decoder of the format, bit for bit. A prompt's rows as
    /// f32 were more bytes than the link carries quickly (gemma-4-E2B's per-layer rows: 18 MB for 512 tokens,
    /// 4.9 MB as Q8_0).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a format or a count [`Gpu::decodes`] refuses; [`Error::OutOfBounds`] if `dst` is
    /// too small; [`Error::Driver`] if the driver fails.
    pub fn decode_stored(
        &self,
        dtype: DTypeId,
        bytes: &[u8],
        count: usize,
        dst: &mut GpuBuffer,
        at: usize,
    ) -> Result<()> {
        need(dst, at, count, 4)?;
        let Some(kernels) = (if self.decodes(dtype, count) { self.kernels.get(dtype)? } else { None }) else {
            return Err(Error::Unsupported {
                detail: format!("{count} values of {} are not decoded on the GPU", dtype.name()),
            });
        };
        let mut stored = self.scratch(bytes.len().div_ceil(4) + 4)?;
        self.device.upload(bytes, stored.buffer_mut(), 0)?;
        let mut arguments =
            [KernelArg::In(stored.buffer()), KernelArg::OutAt(dst, 4 * at), KernelArg::U32(count as u32)];
        // SAFETY: decode_<format>(const u8* w, float* out, u32 count): it reads the first `count` values of `w`,
        // whole rows of the format that `stored` holds (with spare bytes after them), and writes `count` floats
        // from the address, inside `dst` (checked above).
        unsafe { kernels.decode.launch([count.div_ceil(256) as u32, 1, 1], [256, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// Copies `values` to the GPU, into `dst` from element `at`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if `dst` is too small; [`Error::Driver`] if the driver fails.
    pub fn upload_f32(&self, values: &[f32], dst: &mut GpuBuffer, at: usize) -> Result<()> {
        self.device.upload(f32_bytes(values), dst, 4 * at)
    }

    /// Copies `out.len()` values from element `at` of `src` back from the GPU. Waits for every kernel
    /// queued before it, and reports a failure in any of them.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if `src` is too small; [`Error::Driver`] if the GPU reports a failure.
    pub fn download_f32(&self, src: &GpuBuffer, at: usize, out: &mut [f32]) -> Result<()> {
        self.device.download(src, 4 * at, f32_bytes_mut(out))
    }

    /// `tensmath::ops::rms_norm` of `rows` rows of `width` values of `x` (from element `x_at`) into `y`
    /// (from `y_at`), with the weights `w`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Driver`] for a failed launch.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a norm weight per value.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        x: &GpuBuffer,
        x_at: usize,
        y: &mut GpuBuffer,
        y_at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, x_at, rows * width, 4)?;
        need(y, y_at, rows * width, 4)?;
        assert_eq!(w.len, width, "a norm weight per value");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::InAt(x, 4 * x_at),
            KernelArg::OutAt(y, 4 * y_at),
            KernelArg::In(&w.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm(const float* x, float* y, const float* w, u32 width, float eps), one block
        // per row: it reads and writes `rows` rows of `width` floats from the two addresses, which
        // both buffers hold (checked above), and `width` weights, which `w` holds.
        unsafe { self.ops.rms_norm.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::rms_norm`] over each of `groups` equal slices of every row, each with its part of the weight:
    /// k2-horizon's group norm (the CPU's bits). `groups` of 1 is [`Gpu::rms_norm`].
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a norm weight per value.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups(
        &self,
        x: &GpuBuffer,
        x_at: usize,
        y: &mut GpuBuffer,
        y_at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        groups: usize,
        eps: f32,
    ) -> Result<()> {
        if groups <= 1 {
            return self.rms_norm(x, x_at, y, y_at, w, rows, width, eps);
        }
        need(x, x_at, rows * width, 4)?;
        need(y, y_at, rows * width, 4)?;
        assert_eq!(w.len, width, "a norm weight per value");
        assert!(width.is_multiple_of(groups), "equal slices");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::InAt(x, 4 * x_at),
            KernelArg::OutAt(y, 4 * y_at),
            KernelArg::In(&w.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(groups)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm_groups(const float* x, float* y, const float* w, u32 width, u32 groups, float eps), one
        // block per slice: it reads and writes `rows` rows of `width` floats from the two addresses (checked above)
        // and `width` weights, which `w` holds.
        unsafe { self.ops.rms_norm_groups.launch([u32_of(rows * groups)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::rms_norm`] in place.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a norm weight per value.
    pub fn rms_norm_in_place(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, at, rows * width, 4)?;
        assert_eq!(w.len, width, "a norm weight per value");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::OutAt(x, 4 * at),
            KernelArg::In(&w.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm_in_place(float* x, const float* w, u32 width, float eps), one block per row:
        // `rows` rows of `width` floats from the address, which `x` holds (checked above).
        unsafe { self.ops.rms_norm_in_place.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::rms_norm_in_place`] of up to three sets of rows of the same width in one launch (`rms_norm_parts` in
    /// ops.cu): each part is (buffer, rows, weight), the rows from element 0. The same bits as a launch a part.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): three parts at most.
    pub fn rms_norm_parts(&self, parts: &mut [(&mut GpuBuffer, usize, &GpuVec)], width: usize, eps: f32) -> Result<()> {
        assert!(parts.len() <= 3, "three parts at most");
        for (x, rows, w) in parts.iter() {
            need(x, 0, rows * width, 4)?;
            assert_eq!(w.len, width, "a norm weight per value");
        }
        let most = parts.iter().map(|(_, rows, _)| *rows).max().unwrap_or(0);
        if most == 0 {
            return Ok(());
        }
        // Unused parts point at the first part's buffers, with no rows: the kernel reads nothing of them.
        let rows: Vec<u32> = (0..3).map(|i| parts.get(i).map_or(Ok(0), |p| u32_of(p.1))).collect::<Result<_>>()?;
        let weights: Vec<&GpuBuffer> = (0..3).map(|i| &parts.get(i).unwrap_or(&parts[0]).2.buffer).collect();
        let mut iter = parts.iter_mut();
        let first = iter.next().expect("a part");
        let (x0, w0) = (&mut *first.0, weights[0]);
        let mut rest: Vec<&mut GpuBuffer> = iter.map(|p| &mut *p.0).collect();
        let (x1, x2): (KernelArg, KernelArg) = match rest.as_mut_slice() {
            [a, b] => (KernelArg::Out(a), KernelArg::Out(b)),
            [a] => (KernelArg::Out(a), KernelArg::In(weights[0])),
            _ => (KernelArg::In(weights[0]), KernelArg::In(weights[0])),
        };
        let mut arguments = [
            KernelArg::Out(x0),
            KernelArg::In(w0),
            KernelArg::U32(rows[0]),
            x1,
            KernelArg::In(weights[1]),
            KernelArg::U32(rows[1]),
            x2,
            KernelArg::In(weights[2]),
            KernelArg::U32(rows[2]),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm_parts(float* x0, const float* w0, u32 rows0, float* x1, const float* w1, u32 rows1, float*
        // x2, const float* w2, u32 rows2, u32 width, float eps), BLOCK threads, grid (most rows, 3): block (x, p)
        // touches row x of part p only when x < rows_p, inside its buffer (checked above), and width weights;
        // unused parts have 0 rows, so their stand-in pointers are not read or written.
        unsafe { self.ops.rms_norm_parts.launch([u32_of(most)?, 3, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::rms_norm`] of `rows` rows of `x` with `w1` into `y1` and with `w2` into `y2` (`rms_norm_two`): one
    /// launch, the same bits as two.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a norm weight per value.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_two(
        &self,
        x: &GpuBuffer,
        y1: &mut GpuBuffer,
        w1: &GpuVec,
        y2: &mut GpuBuffer,
        w2: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, 0, rows * width, 4)?;
        need(y1, 0, rows * width, 4)?;
        need(y2, 0, rows * width, 4)?;
        assert!(w1.len == width && w2.len == width, "a norm weight per value");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::Out(y1),
            KernelArg::In(&w1.buffer),
            KernelArg::Out(y2),
            KernelArg::In(&w2.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm_two(const float* x, float* y1, const float* w1, float* y2, const float* w2, u32 width,
        // float eps), one block per row: rows rows of width floats of x, y1 and y2 (checked above) and width
        // weights of each.
        unsafe { self.ops.rms_norm_two.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// gemma-4's two feed-forwards joined: `o = rms_norm(o) * w1 + rms_norm(m) * w2`, then with `post` its norm
    /// with that weight, in place (`rms_norm_pair_add`): one launch, the same bits as the four.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a weight per value.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_pair_add(
        &self,
        o: &mut GpuBuffer,
        m: &GpuBuffer,
        w1: &GpuVec,
        w2: &GpuVec,
        post: Option<&GpuVec>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(o, 0, rows * width, 4)?;
        need(m, 0, rows * width, 4)?;
        assert!(w1.len == width && w2.len == width && post.is_none_or(|w| w.len == width), "a weight per value");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(o),
            KernelArg::In(m),
            KernelArg::In(&w1.buffer),
            KernelArg::In(&w2.buffer),
            KernelArg::In(&post.unwrap_or(w1).buffer),
            KernelArg::U32(u32::from(post.is_some())),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm_pair_add(float* o, const float* m, const float* w1, const float* w2, const float* w3,
        // u32 has_post, u32 width, float eps), one block per row: rows rows of width floats of o and m (checked
        // above) and width weights of each (w3 only with has_post).
        unsafe { self.ops.rms_norm_pair_add.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The `finish` kernel of ops.cu: rows `first .. first + out` of the products in `src` (from
    /// element `src_at`, `n` values per row) into `dst` (from `dst_at`, a token's row `dst_stride`
    /// values apart), with `v * scale + b` when `affine`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        n: usize,
        out: usize,
        first: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        self.finish_from(src, src_at, dst, dst_at, bias, 0, n, out, first, dst_stride, affine, scale)
    }

    /// [`Gpu::finish`] for products that hold only rows `first_row .. first_row + out` of a matrix (from
    /// element `src_at` of `src`), whose biases are `bias[first_row ..]`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    pub fn finish_rows(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        first_row: usize,
        n: usize,
        out: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        self.finish_from(src, src_at, dst, dst_at, bias, first_row, n, out, 0, dst_stride, affine, scale)
    }

    /// The launch of [`Gpu::finish`], with output `o`'s bias at `bias[bias_at + first + o]`.
    #[allow(clippy::too_many_arguments)]
    fn finish_from(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        bias_at: usize,
        n: usize,
        out: usize,
        first: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        need(src, src_at, (first + out) * n, 4)?;
        if n > 0 {
            need(dst, dst_at, (n - 1) * dst_stride + out, 4)?;
        }
        if let Some(bias) = bias {
            assert!(bias.len >= bias_at + first + out, "a bias value per output");
        }
        if n * out == 0 {
            return Ok(());
        }
        let bias_argument = match bias {
            Some(b) => KernelArg::InAt(&b.buffer, 4 * bias_at),
            None => KernelArg::In(src),
        };
        let mut arguments = [
            KernelArg::InAt(src, 4 * src_at),
            KernelArg::OutAt(dst, 4 * dst_at),
            bias_argument,
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(out)?),
            KernelArg::U32(u32_of(first)?),
            KernelArg::U32(u32_of(dst_stride)?),
            KernelArg::U32(u32::from(affine)),
            KernelArg::U32(u32::from(bias.is_some())),
            KernelArg::F32(scale),
        ];
        let tiles = [u32_of(out.div_ceil(32))?, u32_of(n.div_ceil(32))?, 1];
        // SAFETY: finish(const float* src, float* dst, const float* bias, u32 n, u32 out, u32 first,
        // u32 dst_stride, u32 affine, u32 has_bias, float scale), grid (ceil(out / 32), ceil(n / 32)) of
        // 32 x 8 threads, a tile of 32 outputs by 32 tokens per block, skipping t >= n and o >= out: it
        // reads src[(first + o) * n + t] (inside, checked above), writes dst[t * dst_stride + o] (inside,
        // checked above), and reads bias[first + o] only when has_bias, from a pointer bias_at values into a
        // bias of at least bias_at + first + out values (asserted above).
        unsafe { self.ops.finish.launch(tiles, [32, 8, 1], &mut arguments) }?;
        Ok(())
    }

    /// `tensmath::ops::rope` on `x` (from element `at`; `n` tokens of `heads` heads of `d` values) with
    /// the cos/sin table `cs` (from `cs_at`; `n` rows of `n_rot / 2` pairs), in place.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): RoPE turns pairs within a head.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        cs: &GpuBuffer,
        cs_at: usize,
        n: usize,
        heads: usize,
        d: usize,
        n_rot: usize,
        neox: bool,
    ) -> Result<()> {
        assert!(n_rot <= d && n_rot.is_multiple_of(2), "RoPE turns pairs within a head");
        need(x, at, n * heads * d, 4)?;
        need(cs, cs_at, n * n_rot, 4)?;
        if n * heads * n_rot == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::OutAt(x, 4 * at),
            KernelArg::InAt(cs, 4 * cs_at),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(n_rot)?),
            KernelArg::U32(u32::from(neox)),
        ];
        // SAFETY: rope(float* x, const float* cs, u32 n, u32 heads, u32 d, u32 n_rot, u32 neox), one
        // thread per (token, head, pair): it touches n * heads heads of d floats of x and reads n
        // rows of n_rot floats of cs (both inside, checked above); a pair's two indices are below
        // n_rot <= d (asserted above).
        unsafe { self.ops.rope.launch(grid(n * heads * n_rot / 2)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::rope`] of `q` (`hq` heads from element 0) and of `k` (`hk` heads from element 0) in one
    /// launch.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): RoPE turns pairs within a head.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_qk(
        &self,
        q: &mut GpuBuffer,
        k: &mut GpuBuffer,
        cs: &GpuBuffer,
        cs_at: usize,
        n: usize,
        hq: usize,
        hk: usize,
        d: usize,
        n_rot: usize,
        neox: bool,
    ) -> Result<()> {
        assert!(n_rot <= d && n_rot.is_multiple_of(2), "RoPE turns pairs within a head");
        need(q, 0, n * hq * d, 4)?;
        need(k, 0, n * hk * d, 4)?;
        need(cs, cs_at, n * n_rot, 4)?;
        if n * (hq + hk) * n_rot == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(q),
            KernelArg::Out(k),
            KernelArg::InAt(cs, 4 * cs_at),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(hq)?),
            KernelArg::U32(u32_of(hk)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(n_rot)?),
            KernelArg::U32(u32::from(neox)),
        ];
        // SAFETY: rope_qk(float* q, float* k, const float* cs, u32 n, u32 hq, u32 hk, u32 d, u32 n_rot, u32
        // neox), one thread per (token, head of Q then K, pair): as `rope` on n * hq heads of q and n * hk
        // heads of k, and n rows of n_rot floats of cs, all inside (checked above).
        unsafe { self.ops.rope_qk.launch(grid(n * (hq + hk) * n_rot / 2)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::kv_store`] of `k` into `kd` and of `v` into `vd` (both from element `dst_at`) in one launch.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[doc(hidden)]
    pub fn kv_store2(
        &self,
        k: &GpuBuffer,
        v: &GpuBuffer,
        kd: &mut GpuBuffer,
        vd: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        need(k, 0, count, 4)?;
        need(v, 0, count, 4)?;
        need(kd, dst_at, count, 2)?;
        need(vd, dst_at, count, 2)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(k),
            KernelArg::In(v),
            KernelArg::OutAt(kd, 2 * dst_at),
            KernelArg::OutAt(vd, 2 * dst_at),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: kv_store2(const float* k, const float* v, u16* kd, u16* vd, u64 count): count values
        // from each address, inside (checked above).
        unsafe { self.ops.kv_store2.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The Hadamard rotation (tensmath's `hadamard`, as llama.cpp rotates a quantised cache) of every chunk of `n` values (a power of two, at most
    /// 1,024) of the `count` floats of `x` from element `at`, in place. Its own inverse.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): chunks of a power of two.
    pub fn fwht(&self, x: &mut GpuBuffer, at: usize, count: usize, n: usize) -> Result<()> {
        assert!(n.is_power_of_two() && n <= 1024 && count.is_multiple_of(n), "chunks of a power of two");
        need(x, at, count, 4)?;
        let chunks = count / n;
        if chunks == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::OutAt(x, 4 * at), KernelArg::U64(chunks as u64), KernelArg::U32(n as u32)];
        let blocks =
            u32::try_from(chunks).map_err(|_| Error::Unsupported { detail: "too many chunks for a launch".into() })?;
        // SAFETY: fwht_chunks(float* x, u64 chunks, u32 n), a block of n threads per chunk: it reads and writes the
        // chunks * n floats of x from `at` (inside, checked above).
        unsafe { self.ops.fwht_chunks.launch([blocks, 1, 1], [n as u32, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `x += y` and then `h = rms_norm(x) * w`, `rows` rows of `width` from element 0 of each, in one
    /// launch ([`Gpu::add`] then [`Gpu::rms_norm`]).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a norm weight per value.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &self,
        x: &mut GpuBuffer,
        y: &GpuBuffer,
        h: &mut GpuBuffer,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, 0, rows * width, 4)?;
        need(y, 0, rows * width, 4)?;
        need(h, 0, rows * width, 4)?;
        assert_eq!(w.len, width, "a norm weight per value");
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(x),
            KernelArg::In(y),
            KernelArg::Out(h),
            KernelArg::In(&w.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: add_rms_norm(float* x, const float* y, float* h, const float* w, u32 width, float eps),
        // one block per row: `rows` rows of `width` floats of x, y and h (inside, checked above), and
        // `width` weights, which `w` holds.
        unsafe { self.ops.add_rms_norm.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `x[i] *= s` for `count` values from element `at`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn scale(&self, x: &mut GpuBuffer, at: usize, count: usize, s: f32) -> Result<()> {
        need(x, at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::OutAt(x, 4 * at), KernelArg::U64(count as u64), KernelArg::F32(s)];
        // SAFETY: scale(float* x, u64 count, float s): count floats from the address, inside x.
        unsafe { self.ops.scale.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The product of `rows` rows of `weights` from `first_row` with one token's `x` (from element
    /// `x_at`), written to `dst` from element `dst_at`, with `finish`'s step `v * scale + bias[first_row +
    /// r]` applied when `affine`: one launch where products and `finish` take two. The same bits.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and when the rows are not in the matrix or `x` is short.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a bias value per output.
    #[allow(clippy::too_many_arguments)]
    pub fn product_one_into(
        &self,
        weights: &super::GpuWeights,
        first_row: usize,
        rows: usize,
        x: &GpuBuffer,
        x_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        let total_rows = weights.total_rows();
        if first_row + rows > total_rows {
            return Err(Error::Unsupported {
                detail: format!("rows {first_row}..{} of a matrix of {total_rows}", first_row + rows),
            });
        }
        need(x, x_at, weights.cols, 4)?;
        need(dst, dst_at, rows, 4)?;
        if let Some(bias) = bias {
            assert!(bias.len >= first_row + rows, "a bias value per output");
        }
        if rows == 0 {
            return Ok(());
        }
        let bias_buffer = bias.map_or(x, |b| &b.buffer);
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(x, 4 * x_at),
            KernelArg::OutAt(dst, 4 * dst_at),
            KernelArg::U32(u32_of(weights.cols)?),
            KernelArg::U32(u32_of(rows)?),
            KernelArg::U64(0),
            KernelArg::In(bias_buffer),
            KernelArg::U32(u32::from(affine)),
            KernelArg::U32(u32::from(bias.is_some())),
            KernelArg::F32(scale),
        ];
        let (kernel, blocks, threads, shared) = weights.one_token_kernel(x_at, rows);
        // SAFETY: linear_one_<format>(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y,
        // u32 cols, u32 rows, u64 first_output, const float* bias, u32 affine, u32 has_bias, float scale),
        // blocks of whole warps, a warp per row: it reads rows first_row .. first_row + rows of the weights
        // (inside, checked above), `cols` floats of x from x_at and writes `rows` floats of dst from dst_at
        // (both inside, checked above), and reads bias[first_row + r] only when has_bias, which then
        // points at a bias of at least first_row + rows values (asserted above). linear_one_staged_f32 takes the
        // same, and `shared` bytes for its copies of the row and x.
        unsafe { kernel.launch_with_shared([blocks, 1, 1], [threads, 1, 1], shared, &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::product_one_into`] for two or three matrices of one format and width with the same `x`, in one
    /// launch (`linear_one3_<format>` and its four- and eight-row forms): the same bits. Returns false, and
    /// launches nothing, when the parts cannot share a launch (formats or widths differ, or their single
    /// launches would take different kernels); the caller then launches them one by one.
    ///
    /// # Errors
    ///
    /// As for `product_one_into`.
    pub fn product_one_parts(&self, parts: &mut [super::OnePart<'_>], x: &GpuBuffer, x_at: usize) -> Result<bool> {
        if !super::parts_mergeable(parts) {
            return Ok(false);
        }
        let w = parts[0].weights;
        need(x, x_at, w.cols, 4)?;
        // The kernel each part would take alone (each matrix holds its own copy of the format's kernels, so
        // the kind is read against its own: 0 one, 1 quad, 2 octo); one launch needs them to be the same.
        let kinds: Vec<(u8, u32, u32)> = parts
            .iter()
            .map(|p| {
                let (kernel, blocks, threads, _) = p.weights.one_token_kernel(x_at, p.rows);
                let k = &p.weights.kernels;
                let kind = if k.quad.as_ref().is_some_and(|q| std::ptr::eq(q, kernel)) {
                    1
                } else if k.octo.as_ref().is_some_and(|o| std::ptr::eq(o, kernel)) {
                    2
                } else if k.staged.as_ref().is_some_and(|s| std::ptr::eq(s, kernel)) {
                    3
                } else {
                    0
                };
                (kind, blocks, threads)
            })
            .collect();
        let (kind, threads) = (kinds[0].0, kinds[0].2);
        if kinds.iter().any(|k| k.0 != kind || k.2 != threads) {
            return Ok(false);
        }
        let k = &w.kernels;
        let merged = match kind {
            1 => k.quad3.as_ref(),
            2 => k.octo3.as_ref(),
            // linear_one_staged_f32 has no merged form: each part alone.
            3 => None,
            _ => Some(&k.one3),
        };
        let Some(merged) = merged else { return Ok(false) };
        let blocks = kinds.iter().map(|k| k.1).max().unwrap_or(1);
        let count = parts.len() as u32;
        let (row_bytes, cols) = (w.row_bytes as u64, u32_of(w.cols)?);
        let mut arguments = vec![KernelArg::U64(row_bytes), KernelArg::InAt(x, 4 * x_at), KernelArg::U32(cols)];
        arguments.extend(super::parts_arguments(parts, x)?);
        // SAFETY: linear_one3_<format> (and quad3, octo3)(u64 row_bytes, const float* x, u32 cols, then for each
        // of three parts const u8* w, u64 first_row, float* y, u32 rows, const float* bias, u32 affine, u32
        // has_bias, float scale): each block row of the grid is one part, which runs the single kernel's body,
        // with the blocks, threads and alignment that kernel takes for its own rows (the same kernel for every
        // part, checked above, and the widest part's blocks); each part's ranges are checked in
        // `OnePart::arguments` as `product_one_into` checks them, and `x` holds `cols` floats from x_at.
        unsafe { merged.launch([blocks, count, 1], [threads, 1, 1], &mut arguments) }?;
        Ok(true)
    }

    /// The fast mode's input for BF16 weights: `count` values of `x` from `x_at`, each rounded to the nearest
    /// bfloat16 (ties to even, as `tensmath::dtype::f32_to_bf16_bits`), in a new buffer.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn round_bf16(&self, x: &GpuBuffer, x_at: usize, count: usize) -> Result<PooledBuffer> {
        need(x, x_at, count, 4)?;
        let mut out = self.scratch(count)?;
        if count > 0 {
            let mut arguments =
                [KernelArg::InAt(x, 4 * x_at), KernelArg::Out(out.buffer_mut()), KernelArg::U64(count as u64)];
            // SAFETY: round_bf16(const float* x, float* y, u64 count): count floats of x from x_at (inside,
            // checked above) into the first count floats of `out` (taken for count floats).
            unsafe { self.ops.round_bf16.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        }
        Ok(out)
    }

    /// Gemma's final soft-capping, `x = tanh(x / cap) * cap` with the defined tanh, for `count` values.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn softcap(&self, x: &mut GpuBuffer, at: usize, count: usize, cap: f32) -> Result<()> {
        need(x, at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::OutAt(x, 4 * at), KernelArg::U64(count as u64), KernelArg::F32(cap)];
        // SAFETY: softcap(float* x, u64 count, float cap): count floats from the address, inside x.
        unsafe { self.ops.softcap.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `x[i] += y[i]` for `count` values.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn add(&self, x: &mut GpuBuffer, x_at: usize, y: &GpuBuffer, y_at: usize, count: usize) -> Result<()> {
        need(x, x_at, count, 4)?;
        need(y, y_at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::OutAt(x, 4 * x_at), KernelArg::InAt(y, 4 * y_at), KernelArg::U64(count as u64)];
        // SAFETY: add(float* x, const float* y, u64 count): count floats from each address, inside.
        unsafe { self.ops.add.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `count` f32 values of `src` (from element `src_at`) as half precision into `dst` (from half
    /// `dst_at`).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[cfg_attr(not(test), allow(dead_code))]
    #[doc(hidden)]
    pub fn kv_store(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        need(src, src_at, count, 4)?;
        need(dst, dst_at, count, 2)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments =
            [KernelArg::InAt(src, 4 * src_at), KernelArg::OutAt(dst, 2 * dst_at), KernelArg::U64(count as u64)];
        // SAFETY: kv_store(const float* src, u16* dst, u64 count): count values from each address,
        // inside (checked above, at 4 and 2 bytes a value).
        unsafe { self.ops.kv_store.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `tensmath::ops::swiglu` (or `tensmath::ops::geglu` with `gelu_k`, which is sqrt(2 / pi) as the CPU computes
    /// it) on `count` values: `g` in place, with `u`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    /// `tensmath::ops::swiglu_oai` (gpt-oss) of `count` values, in place on `g`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    /// gpt-oss's activation (`tensmath::ops::swiglu_oai`) of `count` values, in place on `g`. With `biases`, `g` and `u`
    /// are rows of `width` values of experts' products without their affine step, row `r` of expert `ids[r]`
    /// (u32), and each first takes its expert's gate or up bias: the values of adding each bias in a pass of its own,
    /// then the activation.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): whole rows.
    pub fn swiglu_oai(
        &self,
        g: &mut GpuBuffer,
        u: &GpuBuffer,
        count: usize,
        biases: Option<(&GpuBuffer, &GpuVec, &GpuVec, usize)>,
    ) -> Result<()> {
        need(g, 0, count, 4)?;
        need(u, 0, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        // A placeholder where there are no biases: the kernel does not read it.
        let (ids, gb, ub, width, has_bias) = match biases {
            Some((ids, gb, ub, width)) => {
                assert!(width > 0 && count.is_multiple_of(width), "whole rows");
                need(ids, 0, count / width, 4)?;
                (ids, &gb.buffer, &ub.buffer, width, 1u32)
            }
            None => (u, u, u, 1, 0u32),
        };
        let mut arguments = [
            KernelArg::Out(g),
            KernelArg::In(u),
            KernelArg::U64(count as u64),
            KernelArg::In(ids),
            KernelArg::In(gb),
            KernelArg::In(ub),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(has_bias),
        ];
        // SAFETY: swiglu_oai(float* g, const float* u, u64 count, const u32* ids, const float* gb, const float*
        // ub, u32 width, u32 has_bias): count floats from g and u (inside, checked above); with has_bias, the
        // count / width u32 of ids (inside, checked above) and gb, ub at ids[r] * width + j, j < width: the
        // callers' ids are experts below the model's count and each bias holds `width` values for each.
        unsafe { self.ops.swiglu_oai.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The gated activation of `count` values, in place on `g` (from element `g_at`) with `u` (from `u_at`):
    /// tensmath's `swiglu`, `g = silu(g) * u`, or with `gelu_k` its `geglu`, the tanh GELU of `g` times `u` (the
    /// constant `sqrt(2 / pi)` given as the caller computes it).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if a buffer is too small; [`Error::Driver`] if the driver fails.
    pub fn gate(
        &self,
        g: &mut GpuBuffer,
        g_at: usize,
        u: &GpuBuffer,
        u_at: usize,
        count: usize,
        gelu_k: Option<f32>,
    ) -> Result<()> {
        need(g, g_at, count, 4)?;
        need(u, u_at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let (g_arg, u_arg, count_arg) =
            (KernelArg::OutAt(g, 4 * g_at), KernelArg::InAt(u, 4 * u_at), KernelArg::U64(count as u64));
        match gelu_k {
            None => {
                let mut arguments = [g_arg, u_arg, count_arg];
                // SAFETY: swiglu(float* g, const float* u, u64 count): count floats from each address,
                // inside (checked above).
                unsafe { self.ops.swiglu.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
            }
            Some(k) => {
                let mut arguments = [g_arg, u_arg, count_arg, KernelArg::F32(k)];
                // SAFETY: geglu(float* g, const float* u, u64 count, float k): as swiglu.
                unsafe { self.ops.geglu.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
            }
        }
        Ok(())
    }

    /// Launches an elementwise kernel of the form `f(float* x, const float* y, u64 count)` on `count`
    /// values from element `x_at` of `x` and `y_at` of `y`.
    fn pairwise(
        &self,
        function: &Function,
        x: &mut GpuBuffer,
        x_at: usize,
        y: &GpuBuffer,
        y_at: usize,
        count: usize,
    ) -> Result<()> {
        need(x, x_at, count, 4)?;
        need(y, y_at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::OutAt(x, 4 * x_at), KernelArg::InAt(y, 4 * y_at), KernelArg::U64(count as u64)];
        // SAFETY: every caller passes a kernel `f(float* x, const float* y, u64 count)` of ops.cu
        // that touches elements 0 .. count from each address, which both buffers hold (checked
        // above).
        unsafe { function.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `moe_route` (a caller's routing kernel) for `rows` rows: `dst[r * dst_stride + dst_col + j] = src[(r / src_div) * src_stride +
    /// src_col + j]` for `j < width`, and with `pad` zeros from `dst_col + width` to the end of each row of
    /// `dst`. deepseek2's reshaping; copies, so exact.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): columns inside rows.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_cols(
        &self,
        src: &GpuBuffer,
        src_stride: usize,
        src_col: usize,
        src_div: usize,
        dst: &mut GpuBuffer,
        dst_stride: usize,
        dst_col: usize,
        width: usize,
        rows: usize,
        pad: bool,
    ) -> Result<()> {
        assert!(src_div > 0 && src_col + width <= src_stride && dst_col + width <= dst_stride, "columns inside rows");
        if rows == 0 {
            return Ok(());
        }
        need(src, 0, rows.div_ceil(src_div) * src_stride, 4)?;
        need(dst, 0, rows * dst_stride, 4)?;
        let span = if pad { dst_stride - dst_col } else { width };
        let mut arguments = [
            KernelArg::In(src),
            KernelArg::U64(src_stride as u64),
            KernelArg::U64(src_col as u64),
            KernelArg::U32(u32_of(src_div)?),
            KernelArg::Out(dst),
            KernelArg::U64(dst_stride as u64),
            KernelArg::U64(dst_col as u64),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(rows)?),
            KernelArg::U32(u32::from(pad)),
        ];
        // SAFETY: copy_cols(const float* src, u64 src_stride, u64 src_col, u32 src_div, float* dst, u64
        // dst_stride, u64 dst_col, u32 width, u32 rows, u32 pad), a thread per value written: it reads rows
        // below ceil(rows / src_div) of src and writes `rows` rows of dst, inside both (checked above), at
        // columns inside a row (asserted).
        unsafe { self.ops.copy_cols.launch(grid(rows * span)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The products of one token with the `slots` experts it chose (`ids`, u32 from `ids_at`, each below
    /// `n_expert`), in one launch (`linear_one_moe_<format>`): slot s takes rows `ids[s] * expert_rows +
    /// row_offset ..` `+ rows` of `weights` with `x` from element `x_at + s * x_step`, into `dst` from `dst_at + s * rows`,
    /// then, when `affine`, `v * scales[ids[s]] + 0` (1 without `scales`). Slot by slot, the bits of
    /// [`Gpu::product_one_into`] with that expert's first row and scale.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::product_one_into`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a scale per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn product_one_moe(
        &self,
        weights: &super::GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        ids: &GpuBuffer,
        ids_at: usize,
        slots: usize,
        x: &GpuBuffer,
        x_at: usize,
        x_step: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let total_rows = weights.total_rows();
        if n_expert * expert_rows > total_rows || row_offset + rows > expert_rows {
            return Err(Error::Unsupported {
                detail: format!("{n_expert} experts of {expert_rows} rows in a matrix of {total_rows}"),
            });
        }
        if slots == 0 || rows == 0 {
            return Ok(());
        }
        need(ids, ids_at, slots, 4)?;
        need(x, x_at, (slots - 1) * x_step + weights.cols, 4)?;
        need(dst, dst_at, slots * rows, 4)?;
        if let Some(s) = scales {
            assert!(s.len >= n_expert, "a scale per expert");
        }
        let scales_buffer = scales.map_or(x, |s| &s.buffer);
        let mut arguments = [
            KernelArg::InAt(weights.memory(), row_offset * weights.row_bytes),
            KernelArg::U64(expert_rows as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(ids, 4 * ids_at),
            KernelArg::InAt(x, 4 * x_at),
            KernelArg::U64(x_step as u64),
            KernelArg::OutAt(dst, 4 * dst_at),
            KernelArg::U64(rows as u64),
            KernelArg::U32(u32_of(weights.cols)?),
            KernelArg::U32(u32_of(rows)?),
            KernelArg::In(scales_buffer),
            KernelArg::U32(u32::from(scales.is_some())),
            KernelArg::U32(u32::from(affine)),
        ];
        let (kernel, blocks, threads) = weights.one_token_moe_kernel(x_at, x_step, rows, slots);
        // SAFETY: linear_one_moe_<format> (or linear_quad_moe_<format> or linear_octo_moe_<format>, which take
        // the same arguments and read and write the same)(const u8* w, u64 expert_rows, u64 row_bytes, const u32* ids, const
        // float* x, u64 x_step, float* y, u64 y_step, u32 cols, u32 rows, const float* scales, u32
        // has_scales, u32 affine), grid (blocks of whole warps covering `rows`, slots), w from row
        // row_offset: slot s reads `slots` ids, weight rows ids[s] * expert_rows + row_offset .. + rows, inside
        // the matrix when every id is below n_expert (the caller's ids come from `moe_route` over n_expert
        // experts; n_expert * expert_rows rows fit and row_offset + rows <= expert_rows, checked above), cols floats of x from x_at + s * x_step and writes rows floats of dst from dst_at
        // + s * rows (all inside, checked above), and reads scales[ids[s]] only when has_scales (asserted
        // long enough).
        unsafe { kernel.launch([blocks, u32_of(slots)?, 1], [threads, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// The exact products of a mixture's experts for many tokens: those of experts with at least
    /// `EXPERTS_EXACT_FROM_TOKENS` tokens by the exact float32 kernel, one launch each, the rest in a launch per
    /// size of run (`linear_tiled_moe_<format>`, and `linear_tiled_moe2_<format>`, `4` and `8` for runs of at most
    /// that many tokens): for each run `(e, first, m)` of `runs`, rows `row_offset .. row_offset +
    /// rows` of expert `e` (whose rows start at `e * expert_rows`) with rows `first .. first + m` of `x` (rows of
    /// the weights' width), written token by token into `dst`, row `first + t` of `ld` floats, as `v * scale +
    /// 0` when `affine` (the scale `scales[e]`, 1 without). The kernel reads the same runs from `table` (three
    /// u32 each, from element `runs_at`). Each value is that of `linear_tiled_<format>`: the CPU's.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when a run lies outside the matrix, `x` or `dst`; [`Error::OutOfBounds`] if `table`
    /// is short; [`Error::Driver`] if the driver fails.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a scale per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_exact(
        &self,
        weights: &super::GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[(usize, usize, usize)],
        table: &GpuBuffer,
        runs_at: usize,
        x: &GpuBuffer,
        dst: &mut GpuBuffer,
        ld: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let total_rows = weights.total_rows();
        if n_expert * expert_rows > total_rows || row_offset + rows > expert_rows || rows > ld {
            return Err(unsupported(format!(
                "rows {row_offset}..{} of experts of {expert_rows} rows",
                row_offset + rows
            )));
        }
        let cols = weights.cols;
        let mut largest = 0;
        for &(e, first, m) in runs {
            if e >= n_expert || (first + m) * cols > x.len() / 4 || (first + m) * ld > dst.len() / 4 {
                return Err(unsupported(format!("expert {e}'s rows {first}..{} outside the products", first + m)));
            }
            largest = largest.max(m);
        }
        if runs.is_empty() || rows == 0 || largest == 0 {
            return Ok(());
        }
        table.check_range(4 * runs_at, 12 * runs.len())?;
        if let Some(s) = scales {
            assert!(s.len >= n_expert, "a scale per expert");
        }
        // An expert with enough tokens takes the exact float32 kernel (exact.cu) as a dense product does: its rows
        // decoded to float32 once and multiplied there, the same bits as linear_tiled_moe, which decodes every
        // weight again for each tile of 16 tokens and kept the multiply-add units 17% busy (Nsight Compute,
        // 2026-11-19; the dense kernel 54%). The rest stay on the tiled kernel, with a table of their own runs.
        // A run with a per-expert scale stays there too: the exact kernel takes its scale from the host.
        if scales.is_none() && super::exact_lays_out(self, EXPERTS_EXACT_FROM_TOKENS, weights.cols) {
            let (wide, narrow): (Vec<ExpertRun>, Vec<ExpertRun>) = runs.iter().partition(|&&(_, _, m)| {
                m >= EXPERTS_EXACT_FROM_TOKENS && super::exact_lays_out(self, m, weights.cols)
            });
            if !wide.is_empty() {
                for (e, first, m) in wide {
                    let x_lanes = super::in_lanes(self, x, first * weights.cols, m, weights.cols)?;
                    let laid = super::Laid { at: first * ld, stride: ld, bias: None, affine, scale: 1.0 };
                    super::launch_exact_laid(
                        weights,
                        e * expert_rows + row_offset,
                        rows,
                        x_lanes.buffer(),
                        m,
                        dst,
                        laid,
                    )?;
                }
                if narrow.is_empty() {
                    return Ok(());
                }
                let words: Vec<u8> = narrow
                    .iter()
                    .flat_map(|&(e, first, m)| [e as u32, first as u32, m as u32])
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let mut own = self.scratch.take(words.len())?;
                self.device.upload(&words, own.buffer_mut(), 0)?;
                return self.products_moe_exact(
                    weights,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    &narrow,
                    own.buffer(),
                    0,
                    x,
                    dst,
                    ld,
                    None,
                    affine,
                );
            }
        }
        // Runs of few tokens take tiles of fewer tokens (the same sums: each pair of a row and a token is one
        // warp's, its lanes' values in the order of the columns): a tile of 16 tokens for a run of 2 did 8 times the
        // multiplications needed, and half its warps had none.
        // Runs of a few tokens take tiles of as few tokens (linear.cu, linear_tiled_moe2_<format>, the DECISION
        // there): the runs of each size class, smallest first, then those of more than 8 tokens on the tile of 16.
        let class = |m: usize| match m {
            0..=2 => 0,
            3..=4 => 1,
            5..=8 => 2,
            _ => 3,
        };
        let mut counts = [0usize; 4];
        for &(_, _, m) in runs {
            counts[class(m)] += 1;
        }
        // The runs class by class in a table of our own where there is more than one class; else the caller's.
        let own = if counts.iter().filter(|&&c| c > 0).count() > 1 {
            let words: Vec<u8> = (0..4)
                .flat_map(|c| runs.iter().filter(move |&&(_, _, m)| class(m) == c))
                .flat_map(|&(e, first, m)| [e as u32, first as u32, m as u32])
                .flat_map(u32::to_le_bytes)
                .collect();
            let mut own = self.scratch.take(words.len())?;
            self.device.upload(&words, own.buffer_mut(), 0)?;
            Some(own)
        } else {
            None
        };
        let (table, runs_at) = match &own {
            Some(own) => (own.buffer(), 0),
            None => (table, runs_at),
        };
        let scales_buffer = scales.map_or(x, |s| &s.buffer);
        let mut start = 0;
        for (c, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let (kernel, tile_rows, tile_tokens) = match c {
                3 => (&weights.kernels.tiled_moe, super::TILE_ROWS, super::TILE_TOKENS),
                _ => (&weights.kernels.tiled_moe_small[c], super::SMALL_TILE_ROWS, 2 << c),
            };
            let largest = runs.iter().filter(|&&(_, _, m)| class(m) == c).map(|&(_, _, m)| m).max().unwrap_or(0);
            let mut arguments = [
                KernelArg::In(weights.memory()),
                KernelArg::U64(expert_rows as u64),
                KernelArg::U64(row_offset as u64),
                KernelArg::U64(weights.row_bytes as u64),
                KernelArg::InAt(table, 4 * (runs_at + 3 * start)),
                KernelArg::In(x),
                KernelArg::Out(dst),
                KernelArg::U64(ld as u64),
                KernelArg::U32(u32_of(cols)?),
                KernelArg::U32(u32_of(rows)?),
                KernelArg::In(scales_buffer),
                KernelArg::U32(u32::from(scales.is_some())),
                KernelArg::U32(u32::from(affine)),
            ];
            let grid = [u32_of(rows.div_ceil(tile_rows))?, u32_of(largest.div_ceil(tile_tokens))?, u32_of(count)?];
            // SAFETY: linear_tiled_moe_<format> and linear_tiled_moe2/4/8_<format>(const u8* w, u64 expert_rows,
            // u64 row_offset, u64 row_bytes, const u32* runs, const float* x, float* y, u64 ld, u32 cols, u32 rows,
            // const float* scales, u32 has_scales, u32 affine), grid (ceil(rows / tile rows), ceil(largest m / tile
            // tokens), runs of the class) of 32 * WARPS_TILED threads (every tile's warps): block z reads run start
            // + z of the table, which holds `runs` (the caller's promise, or ours; inside, checked above), rows e *
            // expert_rows + row_offset .. + rows of the weights (inside: e < n_expert and n_expert * expert_rows
            // rows fit, row_offset + rows <= expert_rows), rows first .. first + m of x (inside, checked above),
            // writes y[(first + t) * ld + r] for t < m, r < rows <= ld (inside dst, checked above), and reads
            // scales[e] only when has_scales (asserted long enough).
            unsafe { kernel.launch(grid, [32 * super::WARPS_TILED as u32, 1, 1], &mut arguments) }?;
            start += count;
        }
        Ok(())
    }

    /// `x = x * c * w[j]`, `w` one value per column of rows of `width`, in place on the first `count`
    /// values of `x` (gemma4's router input).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): one weight per column.
    pub fn scale_rows(&self, x: &mut GpuBuffer, w: &GpuVec, width: usize, c: f32, count: usize) -> Result<()> {
        need(x, 0, count, 4)?;
        assert!(w.len == width && width > 0 && count.is_multiple_of(width), "one weight per column");
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(x),
            KernelArg::In(&w.buffer),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(c),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: scale_rows(float* x, const float* w, u32 width, float c, u64 count) writes x[0 .. count]
        // and reads w[0 .. width], both inside (checked and asserted above).
        unsafe { self.ops.scale_rows.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// qwen35's gated attention output: `a *= sigmoid(gate)` for `count` values.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn sigmoid_mul(
        &self,
        a: &mut GpuBuffer,
        a_at: usize,
        gate: &GpuBuffer,
        gate_at: usize,
        count: usize,
    ) -> Result<()> {
        self.pairwise(&self.ops.sigmoid_mul, a, a_at, gate, gate_at, count)
    }

    /// The last gate of a linear-attention block: `o *= silu(z)` for `count` values.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn silu_mul(&self, o: &mut GpuBuffer, o_at: usize, z: &GpuBuffer, z_at: usize, count: usize) -> Result<()> {
        self.pairwise(&self.ops.silu_mul, o, o_at, z, z_at, count)
    }

    /// Row `r` of `dst`, from byte `dst_at`, is row `idx[r]` of the `src_rows` rows of `src` from byte `src_at`: `width`
    /// bytes a row (whole words), `rows` rows; `idx` holds u32 from element `idx_at`, each below `src_rows`, which the
    /// caller promises.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_words(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        src_rows: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        idx: &GpuBuffer,
        idx_at: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        debug_assert!(width.is_multiple_of(4) && src_at.is_multiple_of(4) && dst_at.is_multiple_of(4));
        src.check_range(src_at, src_rows * width)?;
        dst.check_range(dst_at, rows * width)?;
        idx.check_range(4 * idx_at, 4 * rows)?;
        let count = rows * width / 4;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::InAt(src, src_at),
            KernelArg::OutAt(dst, dst_at),
            KernelArg::InAt(idx, 4 * idx_at),
            KernelArg::U32(u32_of(width / 4)?),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: gather_words(const u32* src, u32* dst, const u32* idx, u32 width, u64 count), a thread a word: it reads
        // idx[0 .. rows] and words of rows idx[r] of src, and writes dst[0 .. count], all inside the buffers (checked above)
        // as long as every index is below src_rows, which the caller promises.
        unsafe { self.ops.gather_words.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `a = a * b`, `count` values, in place on `a` (lfm2's short convolution).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn mul(&self, a: &mut GpuBuffer, a_at: usize, b: &GpuBuffer, b_at: usize, count: usize) -> Result<()> {
        self.pairwise(&self.ops.mul, a, a_at, b, b_at, count)
    }

    /// `tensmath::ops::l2_norm` of `heads` rows of `width` values per token for `n` tokens, the rows of
    /// token t starting at element `at + t * token_stride` of `x`, in place.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_rows(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        n: usize,
        heads: usize,
        width: usize,
        token_stride: usize,
        eps: f32,
    ) -> Result<()> {
        if n * heads * width == 0 {
            return Ok(());
        }
        need(x, at, (n - 1) * token_stride + heads * width, 4)?;
        let mut arguments = [
            KernelArg::OutAt(x, 4 * at),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U64(token_stride as u64),
            KernelArg::F32(eps),
        ];
        // SAFETY: l2_norm_rows(float* x, u32 heads, u32 width, u64 token_stride, float eps), one block
        // of 32 threads per (token, head): it touches heads rows of width from at + t * token_stride
        // for t < n, the last ending inside x (checked above).
        unsafe { self.ops.l2_norm_rows.launch([u32_of(n * heads)?, 1, 1], [32, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// `tensmath::ops::situ` (inkling2_loop's experts) on `count` values: `g` in place, with `u`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    pub fn situ(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize, beta: f32, linear_beta: f32) -> Result<()> {
        need(g, 0, count, 4)?;
        need(u, 0, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(g),
            KernelArg::In(u),
            KernelArg::U64(count as u64),
            KernelArg::F32(beta),
            KernelArg::F32(linear_beta),
        ];
        // SAFETY: situ(float* g, const float* u, u64 count, float beta, float lb), a thread per value: count floats of
        // each (inside, checked above).
        unsafe { self.ops.situ.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// Waits for every kernel queued so far.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if a kernel failed.
    pub fn synchronize(&self) -> Result<()> {
        self.device.synchronize()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::tests::assert_same_bits;
    use super::*;
    use tensmath::ops::RopeParams;
    use tensmath::{math, ops as kernels};

    fn gpu() -> Option<(std::sync::Arc<Gpu>, std::sync::MutexGuard<'static, ()>)> {
        super::super::tests::gpu()
    }

    /// Floats of mixed size and sign from an LCG: the same on every run.
    fn floats(seed: u64, n: usize, range: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * range
            })
            .collect()
    }

    /// Copies values to a fresh GPU buffer.
    fn on_gpu(gpu: &Gpu, values: &[f32]) -> GpuBuffer {
        let mut buffer = gpu.device.allocate(4 * values.len().max(1)).unwrap();
        gpu.upload_f32(values, &mut buffer, 0).unwrap();
        buffer
    }

    fn back(gpu: &Gpu, buffer: &GpuBuffer, count: usize) -> Vec<f32> {
        let mut values = vec![0.0f32; count];
        gpu.download_f32(buffer, 0, &mut values).unwrap();
        values
    }

    #[test]
    fn the_defined_functions_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let mut x = floats(1, 400_000, 110.0);
        x.extend(floats(2, 200_000, 10.0));
        x.extend(floats(3, 100_000, 0.4));
        x.extend([0.0, -0.0, 1e-30, -1e-30, 88.72, 88.73, -103.9, -104.0, 9.01, -9.01, f32::INFINITY]);
        x.extend([f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE, 0.346_573_6]);
        let input = on_gpu(&gpu, &x);
        let mut output = gpu.device.allocate(20 * x.len()).unwrap();
        let mut arguments = [KernelArg::In(&input), KernelArg::Out(&mut output), KernelArg::U64(x.len() as u64)];
        // SAFETY: math_test(const float* x, float* out, u64 count) reads count floats and writes
        // 5 * count, which the two buffers hold.
        unsafe { gpu.ops.math_test.launch(grid(x.len()).unwrap(), [BLOCK, 1, 1], &mut arguments) }.unwrap();
        let got = back(&gpu, &output, 5 * x.len());
        let column = |f: usize| -> Vec<f32> { got.iter().skip(f).step_by(5).copied().collect() };
        let cpu = |f: fn(f32) -> f32| -> Vec<f32> { x.iter().map(|&v| f(v)).collect() };
        assert_same_bits("exp", &column(0), &cpu(math::exp));
        assert_same_bits("tanh", &column(1), &cpu(math::tanh));
        assert_same_bits("log1p", &column(2), &cpu(|v| math::log1p(v.abs())));
        assert_same_bits("sigmoid", &column(3), &cpu(math::sigmoid));
        assert_same_bits("softplus", &column(4), &cpu(math::softplus));
    }

    #[test]
    fn rms_norm_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (rows, width) in [(5, 896), (3, 1000), (4, 31), (1, 3072)] {
            let x = floats(10 + width as u64, rows * width, 4.0);
            let w = floats(20 + width as u64, width, 2.0);
            let mut want = x.clone();
            kernels::rms_norm(&mut want, width, 1e-6, &w);
            let weights = gpu.upload_vector(&w).unwrap().unwrap();
            let input = on_gpu(&gpu, &x);
            let mut output = gpu.device.allocate(4 * x.len()).unwrap();
            gpu.rms_norm(&input, 0, &mut output, 0, &weights, rows, width, 1e-6).unwrap();
            assert_same_bits(&format!("rms_norm {rows} x {width}"), &back(&gpu, &output, x.len()), &want);
            let mut in_place = on_gpu(&gpu, &x);
            gpu.rms_norm_in_place(&mut in_place, 0, &weights, rows, width, 1e-6).unwrap();
            assert_same_bits("rms_norm in place", &back(&gpu, &in_place, x.len()), &want);
        }
    }

    #[test]
    fn finish_lays_out_and_applies_the_affine_step_as_the_cpu_does() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n, rows) = (3, 10);
        // Products in the layout of `products`, with negative zeros among them.
        let mut by_output = floats(30, rows * n, 3.0);
        by_output[4] = -0.0;
        let bias = floats(31, rows, 1.0);
        let src = on_gpu(&gpu, &by_output);
        let bias_gpu = gpu.upload_vector(&bias).unwrap().unwrap();
        // Rows 2..9 of the products, as linear_rows and linear_group lay them out.
        let (first, out) = (2, 7);
        for (affine, with_bias, scale) in [(false, false, 1.0), (true, false, 1.0), (true, true, 0.5)] {
            let mut want = vec![0.0f32; n * out];
            for o in 0..out {
                for t in 0..n {
                    let v = by_output[(first + o) * n + t];
                    let b = if with_bias { bias[first + o] } else { 0.0 };
                    want[t * out + o] = if affine { v * scale + b } else { v };
                }
            }
            let mut dst = gpu.device.allocate(4 * n * out).unwrap();
            let bias_arg = with_bias.then_some(&bias_gpu);
            gpu.finish(&src, 0, &mut dst, 0, bias_arg, n, out, first, out, affine, scale).unwrap();
            assert_same_bits(&format!("finish {affine} {with_bias}"), &back(&gpu, &dst, n * out), &want);
        }
    }

    #[test]
    fn rope_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let p = RopeParams {
            freq_base: 10000.0,
            freq_scale: 0.25,
            ext_factor: 1.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: 4096,
        };
        let pos = [0usize, 7, 300, 4100];
        let (heads, d) = (3, 64);
        for (n_rot, neox, factors) in [(64, true, false), (48, true, true), (64, false, false)] {
            let ff: Vec<f32> = (0..n_rot / 2).map(|i| 1.0 + i as f32 * 0.25).collect();
            let ff = factors.then_some(ff.as_slice());
            let x = floats(40 + n_rot as u64, pos.len() * heads * d, 2.0);
            let mut want = x.clone();
            kernels::rope(&mut want, &pos, heads, d, n_rot, neox, &p, ff);
            let table = kernels::rope_table(&pos, n_rot, &p, ff);
            let mut x_gpu = on_gpu(&gpu, &x);
            let cs = on_gpu(&gpu, &table);
            gpu.rope(&mut x_gpu, 0, &cs, 0, pos.len(), heads, d, n_rot, neox).unwrap();
            assert_same_bits(&format!("rope {n_rot} {neox}"), &back(&gpu, &x_gpu, x.len()), &want);
        }
    }

    /// `swiglu_pack_q8_k` and `swiglu_pack_q8_0` give the bytes of `gate` then `pack` (`Gpu::swiglu_packed`): 3 rows of
    /// 512 values, with one row of zeros (a zero block) and a block whose largest magnitude appears twice.
    #[test]
    fn the_fused_swiglu_packs_as_the_two_steps() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n, cols) = (3, 512);
        let mut g = floats(60, n * cols, 6.0);
        let u = floats(61, n * cols, 2.0);
        g[cols..2 * cols].iter_mut().for_each(|v| *v = 0.0);
        g[2 * cols + 3] = 4.0;
        g[2 * cols + 200] = 4.0;
        let (g_gpu, u_gpu) = (on_gpu(&gpu, &g), on_gpu(&gpu, &u));
        for packing in
            [tensmath::packing::Packing::Q8K, tensmath::packing::Packing::Q8_0, tensmath::packing::Packing::Q8_1]
        {
            let mut gated = on_gpu(&gpu, &g);
            gpu.gate(&mut gated, 0, &u_gpu, 0, g.len(), None).unwrap();
            let want = gpu.pack(&gated, 0, n, cols, packing).unwrap().download(&gpu).unwrap();
            let got = gpu.swiglu_packed(&g_gpu, 0, &u_gpu, 0, n, cols, packing).unwrap().download(&gpu).unwrap();
            assert_eq!(got.0, want.0, "{packing:?} values");
            assert_eq!(
                got.1.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                want.1.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                "{packing:?} scales"
            );
        }
    }

    #[test]
    fn the_small_steps_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let g = floats(50, 5000, 12.0);
        let u = floats(51, 5000, 3.0);
        let u_gpu = on_gpu(&gpu, &u);
        // swiglu and geglu.
        let mut want = g.clone();
        kernels::swiglu(&mut want, &u);
        let mut g_gpu = on_gpu(&gpu, &g);
        gpu.gate(&mut g_gpu, 0, &u_gpu, 0, g.len(), None).unwrap();
        assert_same_bits("swiglu", &back(&gpu, &g_gpu, g.len()), &want);
        let mut want = g.clone();
        kernels::geglu(&mut want, &u);
        let mut g_gpu = on_gpu(&gpu, &g);
        gpu.gate(&mut g_gpu, 0, &u_gpu, 0, g.len(), Some((2.0 / std::f32::consts::PI).sqrt())).unwrap();
        assert_same_bits("geglu", &back(&gpu, &g_gpu, g.len()), &want);
        // add and scale, at offsets.
        let mut x_gpu = on_gpu(&gpu, &g);
        gpu.add(&mut x_gpu, 100, &u_gpu, 7, 1000).unwrap();
        gpu.scale(&mut x_gpu, 2000, 500, 0.125).unwrap();
        let mut want = g.clone();
        for i in 0..1000 {
            want[100 + i] += u[7 + i];
        }
        for v in &mut want[2000..2500] {
            *v *= 0.125;
        }
        assert_same_bits("add and scale", &back(&gpu, &x_gpu, g.len()), &want);
        // The fused steps against the ones they join.
        let (qv, kv) = (floats(53, 3 * 4 * 64, 2.0), floats(54, 3 * 2 * 64, 2.0));
        let cs = floats(55, 3 * 64, 1.0);
        let cs_gpu = on_gpu(&gpu, &cs);
        for neox in [false, true] {
            let (mut q1, mut k1) = (on_gpu(&gpu, &qv), on_gpu(&gpu, &kv));
            gpu.rope(&mut q1, 0, &cs_gpu, 0, 3, 4, 64, 64, neox).unwrap();
            gpu.rope(&mut k1, 0, &cs_gpu, 0, 3, 2, 64, 64, neox).unwrap();
            let (mut q2, mut k2) = (on_gpu(&gpu, &qv), on_gpu(&gpu, &kv));
            gpu.rope_qk(&mut q2, &mut k2, &cs_gpu, 0, 3, 4, 2, 64, 64, neox).unwrap();
            assert_same_bits("rope_qk q", &back(&gpu, &q2, qv.len()), &back(&gpu, &q1, qv.len()));
            assert_same_bits("rope_qk k", &back(&gpu, &k2, kv.len()), &back(&gpu, &k1, kv.len()));
        }
        // Rows of 256, 4,096, 3,000 (a tail past whole groups of 32) and 13,000 values.
        for width in [256usize, 4096, 3000, 13_000] {
            let w = gpu.upload_vector(&floats(56, width, 1.0)).unwrap().unwrap();
            let (xa, ya) = (floats(57, 3 * width, 4.0), floats(58, 3 * width, 4.0));
            let (mut x1, y_gpu, mut h1) = (on_gpu(&gpu, &xa), on_gpu(&gpu, &ya), on_gpu(&gpu, &xa));
            gpu.add(&mut x1, 0, &y_gpu, 0, xa.len()).unwrap();
            gpu.rms_norm(&x1, 0, &mut h1, 0, &w, 3, width, 1e-6).unwrap();
            let (mut x2, mut h2) = (on_gpu(&gpu, &xa), on_gpu(&gpu, &xa));
            gpu.add_rms_norm(&mut x2, &y_gpu, &mut h2, &w, 3, width, 1e-6).unwrap();
            assert_same_bits(
                &format!("add_rms_norm x {width}"),
                &back(&gpu, &x2, xa.len()),
                &back(&gpu, &x1, xa.len()),
            );
            assert_same_bits(
                &format!("add_rms_norm h {width}"),
                &back(&gpu, &h2, xa.len()),
                &back(&gpu, &h1, xa.len()),
            );
        }
        let (xa, ya) = (floats(57, 3 * 256, 4.0), floats(58, 3 * 256, 4.0));
        let (kk, vv) = (on_gpu(&gpu, &xa), on_gpu(&gpu, &ya));
        let (mut kd, mut vd) = (gpu.device.allocate(2 * 800).unwrap(), gpu.device.allocate(2 * 800).unwrap());
        gpu.kv_store2(&kk, &vv, &mut kd, &mut vd, 16, 700).unwrap();
        let (mut kd1, mut vd1) = (gpu.device.allocate(2 * 800).unwrap(), gpu.device.allocate(2 * 800).unwrap());
        gpu.kv_store(&kk, 0, &mut kd1, 16, 700).unwrap();
        gpu.kv_store(&vv, 0, &mut vd1, 16, 700).unwrap();
        for (a, b) in [(&kd, &kd1), (&vd, &vd1)] {
            let (mut x, mut y) = (vec![0u8; 1600], vec![0u8; 1600]);
            gpu.device.download(a, 0, &mut x).unwrap();
            gpu.device.download(b, 0, &mut y).unwrap();
            assert_eq!(x[32..1432], y[32..1432], "kv_store2");
        }
        // The fast mode's BF16 rounding, against the CPU's, on every kind of value.
        let mut values = floats(59, 4000, 1e3);
        values.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0 + f32::EPSILON, f32::MAX, 1e-40]);
        let rounded = gpu.round_bf16(&on_gpu(&gpu, &values), 0, values.len()).unwrap();
        let want_bf16: Vec<f32> =
            values.iter().map(|&v| f32::from_bits(u32::from(tensmath::dtype::f32_to_bf16_bits(v)) << 16)).collect();
        assert_same_bits("round_bf16", &back(&gpu, rounded.buffer(), values.len()), &want_bf16);
        // Gemma's soft-capping, on values across tanh's range (the logits of a large vocabulary).
        let logits = floats(52, 5000, 80.0);
        let mut l_gpu = on_gpu(&gpu, &logits);
        gpu.softcap(&mut l_gpu, 0, logits.len(), 30.0).unwrap();
        let capped: Vec<f32> = logits.iter().map(|&v| math::tanh(v / 30.0) * 30.0).collect();
        assert_same_bits("softcap", &back(&gpu, &l_gpu, logits.len()), &capped);
        // kv_store: half precision, rounded as the half crate rounds.
        let mut halves = gpu.device.allocate(2 * g.len()).unwrap();
        gpu.kv_store(&x_gpu, 0, &mut halves, 0, g.len()).unwrap();
        let mut bytes = vec![0u8; 2 * g.len()];
        gpu.device.download(&halves, 0, &mut bytes).unwrap();
        let got: Vec<f32> = bytes.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect();
        let want: Vec<f32> = want.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        assert_same_bits("kv_store", &got, &want);
    }

    /// Not a check: what one small kernel launch costs, on the CPU (queueing) and in all (to the end of
    /// the GPU's work).
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_a_small_launch() {
        let Some((gpu, _guard)) = gpu() else { return };
        let mut x = on_gpu(&gpu, &floats(1, 2048, 1.0));
        for _ in 0..100 {
            gpu.scale(&mut x, 0, 2048, 1.0).unwrap();
        }
        gpu.device.synchronize().unwrap();
        let reps = 20_000;
        let start = std::time::Instant::now();
        for _ in 0..reps {
            gpu.scale(&mut x, 0, 2048, 1.0).unwrap();
        }
        let queued = start.elapsed().as_secs_f64();
        gpu.device.synchronize().unwrap();
        let all = start.elapsed().as_secs_f64();
        eprintln!(
            "per launch: {:.2} us to queue, {:.2} us in all",
            queued / reps as f64 * 1e6,
            all / reps as f64 * 1e6
        );
    }

    /// Not a check: what a warp's chains of dependent float operations cost, from a scratch kernel file
    /// (`TENSMATH_CUDA_BENCH_PTX`, the PTX of a file whose kernels take `(const float* in, float* out, u32 iters)` and
    /// do 16 steps an iteration; `TENSMATH_CUDA_BENCH_KERNELS`, their names).
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_dependent_chains() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (Ok(path), Ok(names)) =
            (std::env::var("TENSMATH_CUDA_BENCH_PTX"), std::env::var("TENSMATH_CUDA_BENCH_KERNELS"))
        else {
            return;
        };
        let module = gpu.device.load_module(&std::fs::read_to_string(path).unwrap()).unwrap();
        let input = on_gpu(&gpu, &floats(3, 4096, 1.0));
        let mut out = gpu.device.allocate(4 * 1024 * 1024).unwrap();
        let iters = 20_000u32;
        for name in names.split(',') {
            let f = module.function(name).unwrap();
            for (blocks, threads) in [(36u32, 32u32), (144, 32), (144, 128), (432, 128)] {
                let mut run = || {
                    let mut arguments = [KernelArg::In(&input), KernelArg::Out(&mut out), KernelArg::U32(iters)];
                    // SAFETY: the scratch kernels read at most 32 * 17 + 128 floats of `in` (4096 here) and
                    // write one float per thread of `out` (room for a million).
                    unsafe { f.launch([blocks, 1, 1], [threads, 1, 1], &mut arguments) }.unwrap();
                    gpu.device.synchronize().unwrap();
                };
                run();
                let start = std::time::Instant::now();
                run();
                let seconds = start.elapsed().as_secs_f64();
                eprintln!(
                    "{name:12} {blocks:3} blocks of {threads:3} threads: {:6.2} ns a step",
                    seconds / (16.0 * f64::from(iters)) * 1e9
                );
            }
        }
    }

    /// Not a check: what copying a token's logits to the host costs, with the GPU idle (152,000 floats:
    /// 134 us; into memory the driver has pinned, 88 us, measured 2026-11-13 and not used).
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_a_download() {
        let Some((gpu, _guard)) = gpu() else { return };
        for count in [32_000usize, 152_000, 262_144] {
            let x = on_gpu(&gpu, &floats(1, count, 1.0));
            let mut host = vec![0.0f32; count];
            gpu.download_f32(&x, 0, &mut host).unwrap();
            let reps = 500;
            let start = std::time::Instant::now();
            for _ in 0..reps {
                gpu.download_f32(&x, 0, &mut host).unwrap();
            }
            eprintln!("{count} floats: {:.1} us", start.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
    }
}
