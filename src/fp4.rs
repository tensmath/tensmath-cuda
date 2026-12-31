//! # 4-bit activations for NVFP4 weights (compute capability 12.x)
//!
//! A precision of its own, beside the exact products and the fast mode's 8-bit ones: the activations packed to NVFP4
//! on the GPU ([`Gpu::pack_nvfp4`]), then multiplied with NVFP4 weights as stored by the block-scaled FP4 instruction of
//! the RTX 50 series' tensor cores ([`Gpu::product_fp4_laid`]). `kernels/fp4.cu` says what each computes.
//!
//! ```text
//!   x (f32) --pack_nvfp4--> PackedFp4 (E2M1 codes, a UE4M3 scale per 16 values, a float scale per row)
//!   NVFP4 weights ---------------+--> linear_fp4_nvfp4 (mma ... kind::mxf4nvf4.block_scale) --> y
//! ```
//!
//! Its results are not reproducible bit for bit on other hardware or by other code: the instruction sums inside the
//! tensor core in an order NVIDIA does not document. A runtime that offers it names it as its own mode and judges it
//! by the KL divergence of its results from the exact products', on text it states. The packing is correctly
//! rounded (no fast math), so the packed values are the same on every such GPU.

use crate::driver::{Function, GpuBuffer, KernelArg, Module};
use crate::pool::PooledBuffer;

use super::{DTypeId, Error, Gpu, GpuWeights, Laid, Result};

/// The kernels of `kernels/fp4.cu`, compiled for compute_120a: loaded only on a GPU of compute capability 12.x whose
/// driver takes them.
pub(crate) const FP4_PTX: &str = include_str!("../kernels/fp4.ptx");

/// The kernels of `fp4.cu`: for NVFP4 and for MXFP4, the packing, the products and the experts' products.
#[derive(Debug, Clone)]
pub(crate) struct Fp4Kernels {
    pack: [Function; 2],
    linear: [Function; 2],
    moe: [Function; 2],
}

impl Fp4Kernels {
    /// The module's kernels, on a GPU of compute capability 12.x (`capability`); None elsewhere, or where the driver
    /// refuses the module.
    pub(crate) fn load(load: impl FnOnce() -> Result<Module>, capability: Option<(u32, u32)>) -> Option<Self> {
        if capability.is_none_or(|(major, _)| major != 12) {
            return None;
        }
        let module = load().ok()?;
        let f = |name: &str| module.function(name).ok();
        Some(Fp4Kernels {
            pack: [f("pack_nvfp4")?, f("pack_mxfp4")?],
            linear: [f("linear_fp4_nvfp4")?, f("linear_fp4_mxfp4")?],
            moe: [f("linear_fp4_moe_nvfp4")?, f("linear_fp4_moe_mxfp4")?],
        })
    }
}

/// Which of the two 4-bit formats: 0 NVFP4, 1 MXFP4 (the kernels' index).
fn format_of(dtype: DTypeId) -> Option<usize> {
    match dtype {
        DTypeId::GgmlNvfp4 => Some(0),
        DTypeId::GgmlMxfp4 => Some(1),
        _ => None,
    }
}

/// `n` rows of `cols` activations packed for the 4-bit products of NVFP4 or MXFP4 weights ([`Gpu::pack_fp4`]): in one
/// buffer, the codes (`n * cols / 2` bytes, as the format's blocks store them), then each row's scale bytes (NVFP4: a
/// UE4M3 scale per 16 values; MXFP4: an E8M0 exponent per 32) padded to a multiple of 8, then a float scale per row
/// (`n`; 1 for MXFP4).
#[derive(Debug)]
pub struct PackedFp4 {
    buffer: PooledBuffer,
    dtype: DTypeId,
    n: usize,
    cols: usize,
}

impl PackedFp4 {
    /// The packed rows.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The values of a row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The weights' format these rows were packed for.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }

    /// Values per scale byte.
    fn block(&self) -> usize {
        if self.dtype == DTypeId::GgmlMxfp4 { 32 } else { 16 }
    }

    fn scales_at(&self) -> usize {
        self.n * self.cols / 2
    }

    /// A row's scale bytes, padded.
    fn scale_stride(&self) -> usize {
        (self.cols / self.block()).next_multiple_of(8)
    }

    fn rows_at(&self) -> usize {
        self.scales_at() + self.n * self.scale_stride()
    }

    /// The codes, scale bytes and row scales, copied back (for the tests).
    #[cfg(test)]
    pub(crate) fn download(&self, gpu: &Gpu) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>)> {
        let mut codes = vec![0u8; self.scales_at()];
        gpu.device.download(self.buffer.buffer(), 0, &mut codes)?;
        let mut padded = vec![0u8; self.n * self.scale_stride()];
        gpu.device.download(self.buffer.buffer(), self.scales_at(), &mut padded)?;
        let per = self.cols / self.block();
        let scales = padded.chunks(self.scale_stride()).flat_map(|r| &r[..per]).copied().collect();
        let mut rows = vec![0u8; 4 * self.n];
        gpu.device.download(self.buffer.buffer(), self.rows_at(), &mut rows)?;
        Ok((codes, scales, rows.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()))
    }
}

impl Gpu {
    /// Whether this GPU has the 4-bit products (compute capability 12.x, a driver that took `fp4.cu`).
    pub fn has_fp4(&self) -> bool {
        self.fp4.is_some()
    }

    /// Whether [`Gpu::product_fp4_laid`] and [`Gpu::products_moe_fp4`] take `weights`, on a GPU with the 4-bit
    /// products: NVFP4 weights in rows of a multiple of 128 values (the kernels' stages, read in 8-byte pieces), MXFP4
    /// weights in rows of a multiple of 64 (read as words around each stage's blocks, the last stage maybe half).
    pub fn fp4_covers(&self, weights: &GpuWeights) -> bool {
        self.fp4.is_some()
            && match format_of(weights.dtype) {
                Some(0) => weights.cols.is_multiple_of(128),
                Some(_) => weights.cols.is_multiple_of(64),
                None => false,
            }
    }

    /// `n` rows of `cols` values of `x` (from element `x_at`) packed for the 4-bit products of `dtype` weights (NVFP4 or
    /// MXFP4), as `fp4.cu`'s `pack_nvfp4` and `pack_mxfp4` say.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without the 4-bit products, for another format, or for rows that are not whole blocks of
    /// 64 values or longer than 32,768; [`Error::OutOfBounds`] if `x` is short; [`Error::Driver`] if the driver fails.
    pub fn pack_fp4(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize, dtype: DTypeId) -> Result<PackedFp4> {
        let (Some(kernels), Some(format)) = (self.fp4.as_ref(), format_of(dtype)) else {
            return Err(Error::Unsupported { detail: format!("no 4-bit products for {dtype:?} on this GPU") });
        };
        if !cols.is_multiple_of(64) || cols > 32768 {
            return Err(Error::Unsupported {
                detail: format!("rows of {cols} values (whole blocks of 64, at most 32,768)"),
            });
        }
        x.check_range(4 * x_at, 4 * n * cols)?;
        let as_u32 =
            |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported { detail: "too large for a launch".into() });
        let block = if format == 1 { 32 } else { 16 };
        // Codes, scale bytes and row scales, in floats.
        let mut buffer = self.scratch((n * cols / 2 + n * (cols / block).next_multiple_of(8) + 4 * n).div_ceil(4))?;
        if n > 0 {
            let mut arguments = [
                KernelArg::In(x),
                KernelArg::U64(x_at as u64),
                KernelArg::U32(as_u32(n)?),
                KernelArg::U32(as_u32(cols)?),
                KernelArg::Out(buffer.buffer_mut()),
            ];
            // NVFP4: a thread per two sub-blocks of 16; MXFP4: a thread per block of 32; in whole warps.
            let threads = as_u32((cols / 32).div_ceil(32) * 32)?;
            // SAFETY: pack_nvfp4 / pack_mxfp4(const float* x, u64 x_at, u32 n, u32 cols, u8* out), a block per row of
            // `threads` (cols / 32 in whole warps, at most 1024 for the cols allowed above): they read n * cols floats
            // of x from x_at (inside, checked above) and write n * cols / 2 + n * scale stride bytes and n floats from
            // the start of `out` (taken for that many bytes; the row scales start at a multiple of 4: cols is a multiple
            // of 64 and the scale rows are padded to 8).
            unsafe { kernels.pack[format].launch([as_u32(n)?, 1, 1], [threads, 1, 1], &mut arguments) }?;
        }
        Ok(PackedFp4 { buffer, dtype, n, cols })
    }

    /// [`Gpu::pack_fp4`] for NVFP4 weights.
    ///
    /// # Errors
    ///
    /// Those of [`Gpu::pack_fp4`].
    pub fn pack_nvfp4(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize) -> Result<PackedFp4> {
        self.pack_fp4(x, x_at, n, cols, DTypeId::GgmlNvfp4)
    }

    /// The 4-bit products of rows `first_row .. first_row + rows` of NVFP4 or MXFP4 `weights` with all `packed.n`
    /// packed rows, written where `laid` says, with its affine step (the weight's scale tensor is its scale).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where [`Gpu::fp4_covers`] does not hold, `packed` was not made for these weights or the
    /// rows are not in the matrix; [`Error::OutOfBounds`] if `dst` is short; [`Error::Driver`] if the driver fails.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn product_fp4_laid(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &PackedFp4,
        dst: &mut GpuBuffer,
        laid: Laid,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let as_u32 = |v: usize| u32::try_from(v).map_err(|_| unsupported("too large for a launch".into()));
        let (Some(kernels), Some(format), true) =
            (self.fp4.as_ref(), format_of(weights.dtype), self.fp4_covers(weights))
        else {
            return Err(unsupported(format!("no 4-bit products of {:?} weights on this GPU", weights.dtype)));
        };
        if packed.cols != weights.cols || packed.dtype != weights.dtype {
            return Err(unsupported("these packed rows were not made for these weights".into()));
        }
        let n = packed.n;
        let place = laid.place(weights, first_row, rows, n, dst)?;
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let [first_output, row_step, token_step, bias, affine, has_bias, scale] =
            place.arguments(packed.buffer.buffer());
        let p = packed.buffer.buffer();
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(first_row as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(p, 0),
            KernelArg::InAt(p, packed.scales_at()),
            KernelArg::InAt(p, packed.rows_at()),
            KernelArg::Out(dst),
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
        let grid = [as_u32(n.div_ceil(128))?, as_u32(rows.div_ceil(128))?, 1];
        // SAFETY: linear_fp4_nvfp4 / linear_fp4_mxfp4(const u8* w, u64 first_row, u64 row_bytes, const u8* codes, const
        // u8* scales, const float* col_scale, float* y, u32 cols, u32 n, u32 rows, then Place's seven), grid (ceil(n /
        // 128), ceil(rows / 128)) of 256 threads: they read rows first_row .. first_row + rows of the weights (inside:
        // `place` checked them; rows past them are not read; NVFP4 rows in 8-byte pieces, rows of a multiple of 128
        // values being a multiple of 72 bytes in a buffer the driver aligned; MXFP4 rows as aligned words around each
        // stage's 68 bytes, at most 6 bytes past a row, which the weights' spare bytes cover), the packed buffer's codes,
        // scale bytes and row scales of n rows (made for those sizes, each part 4-byte aligned and the codes 16), and
        // write y where `Laid::place` checked.
        unsafe { kernels.linear[format].launch(grid, [256, 1, 1], &mut arguments) }?;
        Ok(())
    }

    /// [`Gpu::gather_packed`] for rows packed for the 4-bit products.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::gather_packed`].
    pub fn gather_packed_fp4(
        &self,
        packed: &PackedFp4,
        idx: &GpuBuffer,
        idx_at: usize,
        rows: usize,
    ) -> Result<PackedFp4> {
        let (cols, stride) = (packed.cols, packed.scale_stride());
        let mut buffer = self.scratch((rows * (cols / 2 + stride) + 4 * rows).div_ceil(4))?;
        let (from, to) = (packed.buffer.buffer(), buffer.buffer_mut());
        self.gather_words(from, 0, packed.n, to, 0, idx, idx_at, rows, cols / 2)?;
        self.gather_words(from, packed.scales_at(), packed.n, to, rows * cols / 2, idx, idx_at, rows, stride)?;
        self.gather_words(from, packed.rows_at(), packed.n, to, rows * (cols / 2 + stride), idx, idx_at, rows, 4)?;
        Ok(PackedFp4 { buffer, dtype: packed.dtype, n: rows, cols })
    }

    /// The 4-bit products of a mixture's experts for many tokens, all in one launch (`linear_fp4_moe_<format>`): for
    /// each run `(e, first, m)` of `runs`, rows `row_offset .. row_offset + rows` of expert `e` (whose rows start at
    /// `e * expert_rows`) with packed rows `first .. first + m`, written token by token into `dst`, row `first + t` of
    /// `ld` floats, as `v * scale + 0` when `affine` (the scale `scales[e]`, 1 without). The kernel reads the same runs
    /// from `table` (three u32 each, from element `runs_at`). As [`Gpu::products_moe_fast`] for the 8-bit products.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where [`Gpu::fp4_covers`] does not hold, the packed rows were not made for these weights,
    /// or a run lies outside the matrix, the packed rows or `dst`; [`Error::OutOfBounds`] if `table` is short;
    /// [`Error::Driver`] if the driver fails.
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): a scale per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_fp4(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[(usize, usize, usize)],
        table: &GpuBuffer,
        runs_at: usize,
        packed: &PackedFp4,
        dst: &mut GpuBuffer,
        ld: usize,
        scales: Option<&super::ops::GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let unsupported = |detail: String| Error::Unsupported { detail };
        let (Some(kernels), Some(format), true) =
            (self.fp4.as_ref(), format_of(weights.dtype), self.fp4_covers(weights))
        else {
            return Err(unsupported(format!("no 4-bit products of {:?} weights on this GPU", weights.dtype)));
        };
        if packed.cols != weights.cols || packed.dtype != weights.dtype {
            return Err(unsupported("these packed rows were not made for these weights".into()));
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
        let p = packed.buffer.buffer();
        let scales_buffer = scales.map_or(p, |s| s.buffer());
        let mut arguments = [
            KernelArg::In(weights.memory()),
            KernelArg::U64(expert_rows as u64),
            KernelArg::U64(row_offset as u64),
            KernelArg::U64(weights.row_bytes as u64),
            KernelArg::InAt(table, 4 * runs_at),
            KernelArg::InAt(p, 0),
            KernelArg::InAt(p, packed.scales_at()),
            KernelArg::InAt(p, packed.rows_at()),
            KernelArg::Out(dst),
            KernelArg::U64(ld as u64),
            KernelArg::U32(as_u32(weights.cols)?),
            KernelArg::U32(as_u32(rows)?),
            KernelArg::In(scales_buffer),
            KernelArg::U32(u32::from(scales.is_some())),
            KernelArg::U32(u32::from(affine)),
        ];
        let grid = [as_u32(largest.div_ceil(128))?, as_u32(rows.div_ceil(128))?, as_u32(runs.len())?];
        // SAFETY: linear_fp4_moe_<format>(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes, const u32* runs,
        // const u8* codes, const u8* scales, const float* col_scale, float* y, u64 ld, u32 cols, u32 rows, const float*
        // expert_scales, u32 has_scales, u32 affine), grid (ceil(largest m / 128), ceil(rows / 128), runs) of 256
        // threads: block z reads run z of the table (the caller promises it holds `runs`, inside, checked above), rows
        // e * expert_rows + row_offset .. + rows of the weights (inside: e < n_expert and n_expert * expert_rows rows
        // fit, row_offset + rows <= expert_rows; their loads are those of linear_fp4_<format>), packed rows first ..
        // first + m with their scales (inside the packing of packed.n rows), writes y[(first + t) * ld + r] for t < m,
        // r < rows <= ld (inside dst, checked above), and reads expert_scales[e] only with has_scales (asserted).
        unsafe { kernels.moe[format].launch(grid, [256, 1, 1], &mut arguments) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f32_bytes, f32_bytes_mut};

    /// The E2M1 code of x: nearest, ties to even, saturating at +-6, the sign kept (as cvt.rn.satfinite.e2m1x2.f32
    /// does for every float32 input, checked on an RTX 5060 Ti).
    fn e2m1_code(x: f32) -> u8 {
        const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let (a, sign) = (x.abs(), if x.is_sign_negative() { 8 } else { 0 });
        if a >= 6.0 {
            return 7 | sign;
        }
        let k = GRID.iter().rposition(|&g| g <= a).expect("0 is on the grid");
        let (dl, dh) = (a - GRID[k], GRID[k + 1] - a);
        let code = if dl < dh || (dl == dh && k % 2 == 0) { k } else { k + 1 };
        code as u8 | sign
    }

    fn e2m1_abs(q: u8) -> f32 {
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(q & 7)]
    }

    /// The value of an E4M3 code 0 .. 0x7e.
    fn e4m3_value(c: u32) -> f32 {
        let (e, m) = ((c >> 3) & 15, (c & 7) as f32);
        if e == 0 { m * 2f32.powi(-9) } else { (8.0 + m) * 2f32.powi(e as i32 - 10) }
    }

    /// The E4M3 code of x >= 0: nearest, ties to even (the even code), saturating at 448 (0x7e).
    fn e4m3_code(x: f32) -> u32 {
        if x >= 448.0 {
            return 0x7e;
        }
        let c = (0..0x7e).rposition(|c| e4m3_value(c) <= x).expect("0 is a code") as u32;
        let (dl, dh) = (f64::from(x) - f64::from(e4m3_value(c)), f64::from(e4m3_value(c + 1)) - f64::from(x));
        if dl < dh || (dl == dh && c.is_multiple_of(2)) { c } else { c + 1 }
    }

    /// fp4.cu's packing of one row, in correctly rounded float32 (Rust's): (codes, scale bytes, row scale).
    fn pack_row(row: &[f32]) -> (Vec<u8>, Vec<u8>, f32) {
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let col = amax / 2688.0;
        let inv_col = if col > 0.0 { 1.0 / col } else { 0.0 };
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        for v in row.as_chunks::<16>().0 {
            let u: Vec<f32> = v.iter().map(|&a| a * inv_col).collect();
            let m = u.iter().fold(0.0f32, |m, a| m.max(a.abs()));
            let c0 = if m > 0.0 { e4m3_code(m / 6.0) as i32 } else { 0 };
            let (mut best, mut best_err) = (c0, 0.0f32);
            for (o, off) in [0, -1, 1, -2, 2].into_iter().enumerate() {
                let c = c0 + off;
                if o != 0 && !(0..=0x7e).contains(&c) {
                    continue;
                }
                let half = e4m3_value(c as u32) * 0.5;
                let inv = if half > 0.0 { 0.5 / half } else { 0.0 };
                let mut err = 0.0f32;
                for &a in &u {
                    let d = a.abs() - e2m1_abs(e2m1_code(a * inv)) * (2.0 * half);
                    err = d.mul_add(d, err);
                }
                if o == 0 || err < best_err {
                    (best, best_err) = (c, err);
                }
            }
            let half = e4m3_value(best as u32) * 0.5;
            let k = inv_col * if half > 0.0 { 0.5 / half } else { 0.0 };
            for i in 0..8 {
                codes.push(e2m1_code(v[i] * k) | (e2m1_code(v[i + 8] * k) << 4));
            }
            scales.push(best as u8);
        }
        (codes, scales, col)
    }

    /// fp4.cu's MXFP4 packing of one row: (codes, exponent bytes). The exponent's rounding decided exactly in f64.
    fn pack_row_mx(row: &[f32]) -> (Vec<u8>, Vec<u8>) {
        let (mut codes, mut exps) = (Vec::new(), Vec::new());
        for v in row.as_chunks::<32>().0 {
            let amax = v.iter().fold(0.0f32, |m, a| m.max(a.abs()));
            let (e, inv) = if amax > 0.0 {
                let d = f64::from(amax);
                let k = ((d.to_bits() >> 52) & 0x7FF) as i32 - 1023;
                let m = d / 2f64.powi(k);
                let rounded = k + i32::from(m * m >= 2.0);
                let b = (rounded - 2 + 127).clamp(0, 254);
                (b as u8, 2f64.powi(127 - b) as f32)
            } else {
                (0, 0.0)
            };
            for j in 0..16 {
                codes.push(e2m1_code(v[j] * inv) | (e2m1_code(v[j + 16] * inv) << 4));
            }
            exps.push(e);
        }
        (codes, exps)
    }

    /// The value packed value `c` of row `t` stands for.
    fn packed_value(dtype: DTypeId, codes: &[u8], scales: &[u8], rows: &[f32], cols: usize, t: usize, c: usize) -> f64 {
        let (byte, q, scale) = if dtype == DTypeId::GgmlMxfp4 {
            let byte = codes[t * cols / 2 + 16 * (c / 32) + c % 16];
            let q = if c % 32 < 16 { byte & 15 } else { byte >> 4 };
            (byte, q, 2f64.powi(i32::from(scales[(t * cols + c) / 32]) - 127))
        } else {
            let byte = codes[t * cols / 2 + 8 * (c / 16) + c % 8];
            let q = if c % 16 < 8 { byte & 15 } else { byte >> 4 };
            (byte, q, f64::from(e4m3_value(u32::from(scales[(t * cols + c) / 16]))))
        };
        let _ = byte;
        let sign = if q & 8 != 0 { -1.0 } else { 1.0 };
        sign * f64::from(e2m1_abs(q)) * scale * f64::from(rows[t])
    }

    /// Whether the tests of the 4-bit products run on this GPU: those of compute capability 12.x must have them (a
    /// module that failed to load would otherwise skip every test).
    fn fp4_gpu(gpu: &Gpu) -> bool {
        let wanted = gpu.capability.is_some_and(|(major, _)| major == 12);
        assert_eq!(gpu.has_fp4(), wanted, "the 4-bit kernels load exactly on compute capability 12.x");
        wanted
    }

    /// Activations with a spread of sizes, some large, some zero rows of 16, one row all zeros.
    fn activations(n: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n * cols)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                let (t, c) = (i / cols, i % cols);
                if t == 1 || (c / 16) % 7 == 3 {
                    0.0
                } else if c % 13 == 0 {
                    u * 40.0
                } else {
                    u
                }
            })
            .collect()
    }

    #[test]
    fn the_packing_is_the_algorithm_bit_for_bit() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        let (n, cols) = (5, 576); // 36 scale bytes a row, padded to 40
        let x = activations(n, cols, 3);
        let mut x_gpu = gpu.scratch(x.len()).unwrap();
        gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
        let packed = gpu.pack_nvfp4(x_gpu.buffer(), 0, n, cols).unwrap();
        let (codes, scales, rows) = packed.download(&gpu).unwrap();
        for t in 0..n {
            let (want_codes, want_scales, want_col) = pack_row(&x[t * cols..(t + 1) * cols]);
            assert_eq!(&codes[t * cols / 2..(t + 1) * cols / 2], &want_codes[..], "row {t}: codes");
            assert_eq!(&scales[t * cols / 16..(t + 1) * cols / 16], &want_scales[..], "row {t}: scale codes");
            assert_eq!(rows[t].to_bits(), want_col.to_bits(), "row {t}: row scale");
        }
    }

    #[test]
    fn the_mxfp4_packing_is_the_algorithm_bit_for_bit() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        let (n, cols) = (5, 576); // 18 exponents a row, padded to 24
        let mut x = activations(n, cols, 3);
        // Maxima near the rounding of the exponent: just below and above sqrt(2) times a power of two.
        x[0] = std::f32::consts::SQRT_2 * 4.0;
        x[32] = f32::from_bits((std::f32::consts::SQRT_2 * 4.0).to_bits() - 1);
        x[64] = 1e-30;
        let mut x_gpu = gpu.scratch(x.len()).unwrap();
        gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
        let packed = gpu.pack_fp4(x_gpu.buffer(), 0, n, cols, DTypeId::GgmlMxfp4).unwrap();
        let (codes, scales, rows) = packed.download(&gpu).unwrap();
        for t in 0..n {
            let (want_codes, want_exps) = pack_row_mx(&x[t * cols..(t + 1) * cols]);
            assert_eq!(&codes[t * cols / 2..(t + 1) * cols / 2], &want_codes[..], "row {t}: codes");
            assert_eq!(&scales[t * cols / 32..(t + 1) * cols / 32], &want_exps[..], "row {t}: exponents");
            assert_eq!(rows[t], 1.0, "row {t}: row scale");
        }
    }

    /// Rows packed once and gathered are the bytes of packing the gathered rows.
    #[test]
    fn gathered_rows_are_the_rows_packed_again() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        let (n, cols) = (5, 192);
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 90.0).collect();
        let idx = [4u32, 0, 0, 3, 1, 2, 4];
        let again: Vec<f32> = idx.iter().flat_map(|&r| x[r as usize * cols..][..cols].to_vec()).collect();
        let on_gpu = |v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut b = gpu.device.allocate(bytes.len()).unwrap();
            gpu.device.upload(&bytes, &mut b, 0).unwrap();
            b
        };
        let bits: Vec<f32> = [9, 9].iter().chain(&idx).map(|&i| f32::from_bits(i)).collect();
        let (x, again, idx_gpu) = (on_gpu(&x), on_gpu(&again), on_gpu(&bits));
        for dtype in [DTypeId::GgmlNvfp4, DTypeId::GgmlMxfp4] {
            let once = gpu.pack_fp4(&x, 0, n, cols, dtype).unwrap();
            let got = gpu.gather_packed_fp4(&once, &idx_gpu, 2, idx.len()).unwrap().download(&gpu).unwrap();
            let want = gpu.pack_fp4(&again, 0, idx.len(), cols, dtype).unwrap().download(&gpu).unwrap();
            assert_eq!((got.0, got.1), (want.0, want.1), "{dtype:?}");
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got.2), bits(&want.2), "{dtype:?}");
        }
    }

    #[test]
    fn the_products_are_the_packed_values_products() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        // MXFP4 rows of 1,088 values: eight stages and a half.
        for (dtype, block_values, block_bytes, cols) in
            [(DTypeId::GgmlNvfp4, 64, 36, 1024), (DTypeId::GgmlMxfp4, 32, 17, 1088)]
        {
            let (rows, n) = (75, 70);
            let w_bytes = tensmath::quant::quantize(dtype, &activations(rows, cols, 9)).unwrap();
            let row_bytes = cols / block_values * block_bytes;
            let w = GpuWeights::upload(&gpu, dtype, &w_bytes, row_bytes, cols).unwrap().unwrap();
            assert!(gpu.fp4_covers(&w));
            let x = activations(n, cols, 4);
            let mut x_gpu = gpu.scratch(x.len()).unwrap();
            gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
            let packed = gpu.pack_fp4(x_gpu.buffer(), 0, n, cols, dtype).unwrap();
            let mut y = gpu.scratch(rows * n).unwrap();
            let laid = Laid { at: 0, stride: rows, bias: None, affine: false, scale: 1.0 };
            gpu.product_fp4_laid(&w, 0, rows, &packed, y.buffer_mut(), laid).unwrap();
            let mut got = vec![0.0f32; rows * n];
            gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
            // The values the packed activations and the weights stand for, multiplied in float64.
            let (codes, scales, col) = packed.download(&gpu).unwrap();
            let a: Vec<f64> =
                (0..n * cols).map(|i| packed_value(dtype, &codes, &scales, &col, cols, i / cols, i % cols)).collect();
            let mut wd = Vec::new();
            tensmath::quant::dequantize_into(dtype, &w_bytes, &mut wd).unwrap();
            let want: Vec<f64> = (0..rows * n)
                .map(|i| {
                    let (t, r) = (i / rows, i % rows);
                    (0..cols).map(|c| f64::from(wd[r * cols + c]) * a[t * cols + c]).sum::<f64>()
                })
                .collect();
            let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let worst = got.iter().zip(&want).fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
            eprintln!(
                "{dtype:?} 4-bit products: {:.1e} of the largest from the packed values' product",
                worst / largest
            );
            assert!(worst <= 1e-5 * largest, "{dtype:?}: {worst} against outputs up to {largest}");
        }
    }

    #[test]
    fn the_experts_products_are_the_packed_values_products() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        // MXFP4 rows of 2,880 values (gpt-oss's): 22 stages and a half, 17-byte blocks at every alignment.
        for (dtype, block_values, block_bytes, cols) in
            [(DTypeId::GgmlNvfp4, 64, 36, 512), (DTypeId::GgmlMxfp4, 32, 17, 2880)]
        {
            // Four experts of 136 rows stacked; rows 8 .. 136 of each multiplied (row_offset 8, rows 128).
            let (n_expert, expert_rows, row_offset, rows) = (4, 136, 8, 128);
            let w_bytes = tensmath::quant::quantize(dtype, &activations(n_expert * expert_rows, cols, 11)).unwrap();
            let row_bytes = cols / block_values * block_bytes;
            let w = GpuWeights::upload(&gpu, dtype, &w_bytes, row_bytes, cols).unwrap().unwrap();
            // Runs of uneven lengths, one empty, in another order than the experts'.
            let runs = [(2usize, 0usize, 150usize), (0, 150, 7), (3, 157, 0), (1, 157, 40)];
            let total = 197;
            let x = activations(total, cols, 5);
            let mut x_gpu = gpu.scratch(x.len()).unwrap();
            gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
            let packed = gpu.pack_fp4(x_gpu.buffer(), 0, total, cols, dtype).unwrap();
            let table: Vec<f32> =
                runs.iter().flat_map(|&(e, f, m)| [e, f, m]).map(|v| f32::from_bits(v as u32)).collect();
            let mut table_gpu = gpu.scratch(table.len()).unwrap();
            gpu.device.upload(f32_bytes(&table), table_gpu.buffer_mut(), 0).unwrap();
            let expert_scales = [0.5f32, 2.0, 1.5, 3.0];
            let scales_gpu = gpu.upload_vector(&expert_scales).unwrap().expect("a vector");
            let mut y = gpu.scratch(total * rows).unwrap();
            gpu.products_moe_fp4(
                &w,
                n_expert,
                expert_rows,
                row_offset,
                rows,
                &runs,
                table_gpu.buffer(),
                0,
                &packed,
                y.buffer_mut(),
                rows,
                Some(&scales_gpu),
                true,
            )
            .unwrap();
            let mut got = vec![0.0f32; total * rows];
            gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
            let (codes, scales, col) = packed.download(&gpu).unwrap();
            let mut wd = Vec::new();
            tensmath::quant::dequantize_into(dtype, &w_bytes, &mut wd).unwrap();
            let (mut worst, mut largest) = (0.0f64, 0.0f64);
            for &(e, first, m) in &runs {
                for t in first..first + m {
                    for r in 0..rows {
                        let wr = (e * expert_rows + row_offset + r) * cols;
                        let want: f64 = (0..cols)
                            .map(|c| f64::from(wd[wr + c]) * packed_value(dtype, &codes, &scales, &col, cols, t, c))
                            .sum::<f64>()
                            * f64::from(expert_scales[e]);
                        worst = worst.max((f64::from(got[t * rows + r]) - want).abs());
                        largest = largest.max(want.abs());
                    }
                }
            }
            eprintln!("{dtype:?} experts' 4-bit products: {:.1e} of the largest", worst / largest);
            assert!(worst <= 1e-5 * largest, "{dtype:?}: {worst} against outputs up to {largest}");
        }
    }

    /// Not a check: the packing's and the products' times for one shape, against the fast mode's 8-bit tensor-core
    /// products of the same weights.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_fp4_products() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !fp4_gpu(&gpu) {
            return;
        }
        let shapes = [(8192, 2048, 512), (14336, 4096, 512), (4096, 14336, 512), (4096, 4096, 2048)];
        for ((rows, cols, n), (dtype, bv, bb)) in shapes
            .into_iter()
            .flat_map(|s| [(DTypeId::GgmlNvfp4, 64, 36), (DTypeId::GgmlMxfp4, 32, 17)].map(|f| (s, f)))
        {
            let w_bytes = tensmath::quant::quantize(dtype, &activations(rows, cols, 9)).unwrap();
            let w = GpuWeights::upload(&gpu, dtype, &w_bytes, cols / bv * bb, cols).unwrap().unwrap();
            let x = activations(n, cols, 4);
            let mut x_gpu = gpu.scratch(x.len()).unwrap();
            gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
            let mut y = gpu.scratch(rows * n).unwrap();
            let time = |f: &mut dyn FnMut()| {
                f();
                gpu.device.synchronize().unwrap();
                let start = std::time::Instant::now();
                for _ in 0..20 {
                    f();
                }
                gpu.device.synchronize().unwrap();
                start.elapsed().as_secs_f64() * 1e6 / 20.0
            };
            let pack = time(&mut || drop(gpu.pack_fp4(x_gpu.buffer(), 0, n, cols, dtype).unwrap()));
            let packed = gpu.pack_fp4(x_gpu.buffer(), 0, n, cols, dtype).unwrap();
            let product = time(&mut || {
                let laid = Laid { at: 0, stride: rows, bias: None, affine: false, scale: 1.0 };
                gpu.product_fp4_laid(&w, 0, rows, &packed, y.buffer_mut(), laid).unwrap();
            });
            let q8 = gpu.pack(x_gpu.buffer(), 0, n, cols, crate::Packing::Q8_0).unwrap();
            let eight = time(&mut || gpu.products_fast(&[(&w, 0, rows)], &q8, y.buffer_mut()).unwrap());
            let tops = |us: f64| 2.0 * (rows * cols * n) as f64 / us / 1e6;
            eprintln!(
                "{dtype:?} {rows} x {cols}, {n} tokens: packing {pack:.1} us, 4-bit products {product:.1} us ({:.0} TOPS), \
                 8-bit {eight:.1} us ({:.0} TOPS)",
                tops(product),
                tops(eight)
            );
        }
    }
}
