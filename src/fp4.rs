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

/// The kernels of `fp4.cu`.
#[derive(Debug, Clone)]
pub(crate) struct Fp4Kernels {
    pack_nvfp4: Function,
    linear_nvfp4: Function,
}

impl Fp4Kernels {
    /// The module's kernels, on a GPU of compute capability 12.x (`capability`); None elsewhere, or where the driver
    /// refuses the module.
    pub(crate) fn load(load: impl FnOnce() -> Result<Module>, capability: Option<(u32, u32)>) -> Option<Self> {
        if capability.is_none_or(|(major, _)| major != 12) {
            return None;
        }
        let module = load().ok()?;
        Some(Fp4Kernels {
            pack_nvfp4: module.function("pack_nvfp4").ok()?,
            linear_nvfp4: module.function("linear_fp4_nvfp4").ok()?,
        })
    }
}

/// `n` rows of `cols` activations packed to NVFP4 on the GPU ([`Gpu::pack_nvfp4`]): in one buffer, the codes
/// (`n * cols / 2` bytes, as NVFP4 blocks store them), then a UE4M3 scale byte per 16 values (`n * cols / 16`), then a
/// float scale per row (`n`).
#[derive(Debug)]
pub struct PackedFp4 {
    buffer: PooledBuffer,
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

    fn scales_at(&self) -> usize {
        self.n * self.cols / 2
    }

    fn rows_at(&self) -> usize {
        self.scales_at() + self.n * self.cols / 16
    }

    /// The codes, scale bytes and row scales, copied back (for the tests).
    #[cfg(test)]
    pub(crate) fn download(&self, gpu: &Gpu) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>)> {
        let mut codes = vec![0u8; self.scales_at()];
        gpu.device.download(self.buffer.buffer(), 0, &mut codes)?;
        let mut scales = vec![0u8; self.n * self.cols / 16];
        gpu.device.download(self.buffer.buffer(), self.scales_at(), &mut scales)?;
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

    /// Whether [`Gpu::product_fp4_laid`] takes `weights`: NVFP4 weights in rows of a multiple of 128 values (the
    /// kernel's stages), on a GPU with the 4-bit products.
    pub fn fp4_covers(&self, weights: &GpuWeights) -> bool {
        self.fp4.is_some() && weights.dtype == DTypeId::GgmlNvfp4 && weights.cols.is_multiple_of(128)
    }

    /// `n` rows of `cols` values of `x` (from element `x_at`) packed to NVFP4 for [`Gpu::product_fp4_laid`], as
    /// `fp4.cu`'s `pack_nvfp4` says.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without the 4-bit products or for rows that are not whole blocks of 64 values;
    /// [`Error::OutOfBounds`] if `x` is short; [`Error::Driver`] if the driver fails.
    pub fn pack_nvfp4(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize) -> Result<PackedFp4> {
        let Some(kernels) = self.fp4.as_ref() else {
            return Err(Error::Unsupported { detail: "no 4-bit products on this GPU".into() });
        };
        if !cols.is_multiple_of(64) || cols > 32768 {
            return Err(Error::Unsupported {
                detail: format!("rows of {cols} values (whole blocks of 64, at most 32,768)"),
            });
        }
        x.check_range(4 * x_at, 4 * n * cols)?;
        let as_u32 =
            |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported { detail: "too large for a launch".into() });
        // Codes, scales and row scales: n * cols / 2 + n * cols / 16 + 4 n bytes, in floats.
        let mut buffer = self.scratch((n * cols / 2 + n * cols / 16 + 4 * n).div_ceil(4))?;
        if n > 0 {
            let mut arguments = [
                KernelArg::In(x),
                KernelArg::U64(x_at as u64),
                KernelArg::U32(as_u32(n)?),
                KernelArg::U32(as_u32(cols)?),
                KernelArg::Out(buffer.buffer_mut()),
            ];
            // A thread per two sub-blocks of 16, in whole warps.
            let threads = as_u32((cols / 32).div_ceil(32) * 32)?;
            // SAFETY: pack_nvfp4(const float* x, u64 x_at, u32 n, u32 cols, u8* out), a block per row of `threads`
            // (cols / 32 in whole warps, at most 1024 for the cols allowed above), each with two sub-blocks:
            // it reads n * cols floats of x from x_at (inside, checked above) and writes n * cols / 2 + n * cols / 16
            // bytes and n floats from the start of `out` (taken for that many bytes; the row scales start at a
            // multiple of 4: cols is a multiple of 64).
            unsafe { kernels.pack_nvfp4.launch([as_u32(n)?, 1, 1], [threads, 1, 1], &mut arguments) }?;
        }
        Ok(PackedFp4 { buffer, n, cols })
    }

    /// The 4-bit products of rows `first_row .. first_row + rows` of NVFP4 `weights` with all `packed.n` packed rows,
    /// written where `laid` says, with its affine step (the weight's scale tensor is its scale).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where [`Gpu::fp4_covers`] does not hold, `packed` is not of the weights' width or the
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
        let (Some(kernels), true) = (self.fp4.as_ref(), self.fp4_covers(weights)) else {
            return Err(unsupported(format!("no 4-bit products of {:?} weights on this GPU", weights.dtype)));
        };
        if packed.cols != weights.cols {
            return Err(unsupported(format!("rows of {} values for weights of {}", packed.cols, weights.cols)));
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
        // SAFETY: linear_fp4_nvfp4(const u8* w, u64 first_row, u64 row_bytes, const u8* codes, const u8* scales,
        // const float* col_scale, float* y, u32 cols, u32 n, u32 rows, then Place's seven), grid (ceil(n / 128),
        // ceil(rows / 128)) of 256 threads: it reads rows first_row .. first_row + rows of the weights (inside: `place`
        // checked them; rows past them are not read, their copies zero-filled), in 8-byte pieces (rows of a multiple
        // of 128 values are a multiple of 72 bytes, in a buffer the driver aligned), n * cols / 2 codes and n * cols /
        // 16 scale bytes in 16- and 8-byte pieces and n row scales of the packed buffer (made for those sizes, each
        // part starting at a multiple of 16 bytes), and writes y where `Laid::place` checked.
        unsafe { kernels.linear_nvfp4.launch(grid, [256, 1, 1], &mut arguments) }?;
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
        if !gpu.has_fp4() {
            return;
        }
        let (n, cols) = (5, 512);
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
    fn the_products_are_the_packed_values_products() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !gpu.has_fp4() {
            return;
        }
        let (rows, n, cols) = (75, 70, 1024);
        let w_values = activations(rows, cols, 9);
        let w_bytes = tensmath::quant::quantize(DTypeId::GgmlNvfp4, &w_values).unwrap();
        let row_bytes = cols / 64 * 36;
        let w = GpuWeights::upload(&gpu, DTypeId::GgmlNvfp4, &w_bytes, row_bytes, cols).unwrap().unwrap();
        assert!(gpu.fp4_covers(&w));
        let x = activations(n, cols, 4);
        let mut x_gpu = gpu.scratch(x.len()).unwrap();
        gpu.device.upload(f32_bytes(&x), x_gpu.buffer_mut(), 0).unwrap();
        let packed = gpu.pack_nvfp4(x_gpu.buffer(), 0, n, cols).unwrap();
        let mut y = gpu.scratch(rows * n).unwrap();
        let laid = Laid { at: 0, stride: rows, bias: None, affine: false, scale: 1.0 };
        gpu.product_fp4_laid(&w, 0, rows, &packed, y.buffer_mut(), laid).unwrap();
        let mut got = vec![0.0f32; rows * n];
        gpu.device.download(y.buffer(), 0, f32_bytes_mut(&mut got)).unwrap();
        // The values the packed activations and the weights stand for, multiplied in float64.
        let (codes, scales, col) = packed.download(&gpu).unwrap();
        let a: Vec<f64> = (0..n * cols)
            .map(|i| {
                let (t, c) = (i / cols, i % cols);
                let byte = codes[t * cols / 2 + 8 * (c / 16) + c % 8];
                let q = if c % 16 < 8 { byte & 15 } else { byte >> 4 };
                let sign = if q & 8 != 0 { -1.0 } else { 1.0 };
                sign * f64::from(e2m1_abs(q)) * f64::from(e4m3_value(u32::from(scales[i / 16]))) * f64::from(col[t])
            })
            .collect();
        let mut wd = Vec::new();
        tensmath::quant::dequantize_into(DTypeId::GgmlNvfp4, &w_bytes, &mut wd).unwrap();
        let want: Vec<f64> = (0..rows * n)
            .map(|i| {
                let (t, r) = (i / rows, i % rows);
                (0..cols).map(|c| f64::from(wd[r * cols + c]) * a[t * cols + c]).sum::<f64>()
            })
            .collect();
        let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
        eprintln!("4-bit products: {:.1e} of the largest from the packed values' product", worst / largest);
        assert!(worst <= 1e-5 * largest, "{worst} against outputs up to {largest}");
    }

    /// Not a check: the packing's and the products' times for one shape, against the fast mode's 8-bit tensor-core
    /// products of the same weights.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_fp4_products() {
        let Some((gpu, _guard)) = crate::testing::gpu() else { return };
        if !gpu.has_fp4() {
            return;
        }
        for (rows, cols, n) in [(8192, 2048, 512), (14336, 4096, 512), (4096, 14336, 512), (4096, 4096, 2048)] {
            let w_bytes = tensmath::quant::quantize(DTypeId::GgmlNvfp4, &activations(rows, cols, 9)).unwrap();
            let w = GpuWeights::upload(&gpu, DTypeId::GgmlNvfp4, &w_bytes, cols / 64 * 36, cols).unwrap().unwrap();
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
            let pack = time(&mut || drop(gpu.pack_nvfp4(x_gpu.buffer(), 0, n, cols).unwrap()));
            let packed = gpu.pack_nvfp4(x_gpu.buffer(), 0, n, cols).unwrap();
            let product = time(&mut || {
                let laid = Laid { at: 0, stride: rows, bias: None, affine: false, scale: 1.0 };
                gpu.product_fp4_laid(&w, 0, rows, &packed, y.buffer_mut(), laid).unwrap();
            });
            let q8 = gpu.pack(x_gpu.buffer(), 0, n, cols, crate::Packing::Q8_0).unwrap();
            let eight = time(&mut || gpu.products_fast(&[(&w, 0, rows)], &q8, y.buffer_mut()).unwrap());
            let tops = |us: f64| 2.0 * (rows * cols * n) as f64 / us / 1e6;
            eprintln!(
                "{rows} x {cols}, {n} tokens: packing {pack:.1} us, 4-bit products {product:.1} us ({:.0} TOPS), \
                 8-bit {eight:.1} us ({:.0} TOPS)",
                tops(product),
                tops(eight)
            );
        }
    }
}
