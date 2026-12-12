// The definitions every kernel file shares: the math functions, half precision, and the sums, each as the CPU code
// defines it (tensmath), operation for operation. Included by ops.cu, and by the kernels of a library built on this one.
//
// * `def_exp`, `def_tanh` and the others are tensmath's `src/math.rs`, not CUDA's.
// * `warp_dot` and `reduce_lanes` are the defined sum of tensmath's `src/dot.rs` (32 running sums, a fixed order of
//   the final additions), which a warp of 32 threads computes lane for lane.
// * `rms_norm_row` and `rms_scale` are `rms_norm` of one row by one warp, which several kernels are made of.

#pragma once

#include "griddep.cuh"

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// ---- the defined math of tensmath's src/math.rs --------------------------------------------------------

#define LN2_HI 0.693145751953125f
#define LN2_LO 1.4286068e-6f
#define LOG2_E 1.44269504088896340736f

static __device__ __forceinline__ float pow2(int k) { return __int_as_float((k + 127) << 23); }

// math::expm1_reduced
static __device__ __forceinline__ float expm1_reduced(float r) {
    float q = 2.7557319e-6f;
    q = fmaf(q, r, 2.4801587e-5f);
    q = fmaf(q, r, 1.984127e-4f);
    q = fmaf(q, r, 1.3888889e-3f);
    q = fmaf(q, r, 8.333334e-3f);
    q = fmaf(q, r, 4.1666668e-2f);
    q = fmaf(q, r, 0.16666667f);
    q = fmaf(q, r, 0.5f);
    q = fmaf(q, r, 1.0f);
    return r * q;
}

// math::reduce: k = round(x / ln 2), ties to even (rintf is that), and r = x - k ln 2.
static __device__ __forceinline__ float reduce_arg(float x, int* k) {
    float kf = rintf(x * LOG2_E);
    float r = fmaf(-kf, LN2_HI, x);
    r = fmaf(-kf, LN2_LO, r);
    *k = (int)kf;
    return r;
}

// math::exp
static __device__ float def_exp(float x) {
    if (isnan(x)) return x;
    if (x > 88.72284f) return __int_as_float(0x7F800000);
    if (x < -103.97208f) return 0.0f;
    int k;
    float r = reduce_arg(x, &k);
    float p = 1.0f + expm1_reduced(r);
    if (k > 127) return p * pow2(127) * 2.0f;
    if (k < -126) return p * pow2(k + 126) * pow2(-126);
    return p * pow2(k);
}

// math::expm1_nonnegative
static __device__ float expm1_nonnegative(float y) {
    if (y <= 0.3465736f) return expm1_reduced(y);
    int k;
    float r = reduce_arg(y, &k);
    float s = pow2(k);
    return fmaf(s, expm1_reduced(r), s - 1.0f);
}

// math::tanh
static __device__ float def_tanh(float x) {
    if (isnan(x)) return x;
    float a = fabsf(x);
    float t;
    if (a >= 9.01f) {
        t = 1.0f;
    } else {
        float e = expm1_nonnegative(2.0f * a);
        t = e / (e + 2.0f);
    }
    return copysignf(t, x);
}

// math::twice_atanh: 2 atanh(s) for |s| <= 0.1716. The coefficients are the f32 quotients 2/13 ...
// 2/3 as Rust computes them, given by their bits so that no compiler can round them differently.
static __device__ __forceinline__ float twice_atanh(float s) {
    float s2 = s * s;
    float p = __int_as_float(0x3e1d89d9);       // 2/13
    p = fmaf(p, s2, __int_as_float(0x3e3a2e8c));  // 2/11
    p = fmaf(p, s2, __int_as_float(0x3e638e39));  // 2/9
    p = fmaf(p, s2, __int_as_float(0x3e924925));  // 2/7
    p = fmaf(p, s2, __int_as_float(0x3ecccccd));  // 2/5
    p = fmaf(p, s2, __int_as_float(0x3f2aaaab));  // 2/3
    return fmaf(s * s2, p, 2.0f * s);
}

// math::ln_normal, for positive, finite, normal x.
static __device__ float ln_normal(float x) {
    u32 bits = __float_as_uint(x);
    int k = (int)((bits >> 23) & 0xFFu) - 127;
    float m = __uint_as_float((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > __int_as_float(0x3fb504f3)) {  // sqrt(2)
        m = m * 0.5f;
        k += 1;
    }
    float t = twice_atanh((m - 1.0f) / (m + 1.0f));
    float kf = (float)k;
    return fmaf(kf, LN2_HI, fmaf(kf, LN2_LO, t));
}

// math::log1p, for y >= 0.
static __device__ float def_log1p(float y) {
    if (isnan(y) || y == __int_as_float(0x7F800000)) return y;
    if (y <= __int_as_float(0x3ed413cd)) return twice_atanh(y / (2.0f + y));  // sqrt(2) - 1
    float u = 1.0f + y;
    return ln_normal(u) * (y / (u - 1.0f));
}

// math::sigmoid and math::softplus.
static __device__ __forceinline__ float def_sigmoid(float x) { return 1.0f / (1.0f + def_exp(-x)); }
static __device__ __forceinline__ float def_softplus(float x) { return x > 20.0f ? x : def_log1p(def_exp(x)); }

// ---- half precision, for the KV cache ----------------------------------------------------------------

// f32 to IEEE half, rounded to nearest, ties to even, as half::f16::from_f32 (the PTX instruction is
// that rounding). A NaN becomes the canonical half NaN where the CPU keeps payload bits; both are NaN.
static __device__ __forceinline__ u16 to_half(float x) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

// IEEE half to f32, exactly.
static __device__ __forceinline__ float from_half(u16 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

// ---- the defined sums of tensmath's src/dot.rs ----------------------------------------------------------

// Steps 2 to 5 of the dot product's definition across a warp; thread 0 ends with the sum. See
// linear.cu, which has the same function, for what each line leaves where.
static __device__ __forceinline__ float reduce_lanes(float sum) {
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 8);
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 16);
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 4);
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 2);
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 1);
    return sum;
}

// dot::dot of a[0..n] and b[0..n], computed by one whole warp; every thread returns the result.
//
// A lane's terms are read eight at a time before they are added: a warp issues in order, so a value used as
// soon as it is loaded holds the warp for the whole way to memory, which for one token's row was most of
// the kernel (add_rms_norm 10.8 us for 3072 values). The sum is the same, term by term, in the same order.
static __device__ float warp_dot(const float* a, const float* b, u32 n, u32 lane) {
    u32 whole = n - n % 32;
    float s = 0.0f;
    u32 i = lane;
    for (; i + 32 * 7 < whole; i += 32 * 8) {
        float x[8], y[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            x[j] = a[i + 32 * j];
            y[j] = b[i + 32 * j];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) s = fmaf(x[j], y[j], s);
    }
    for (; i < whole; i += 32) s = fmaf(a[i], b[i], s);
    s = reduce_lanes(s);
    if (lane == 0) {
        for (u32 i = whole; i < n; i++) s = fmaf(a[i], b[i], s);
    }
    return __shfl_sync(0xffffffffu, s, 0);
}

// Asks for the `n` floats from `w` in L2 (a thread a 128-byte line), without waiting: a norm's weights, which no
// kernel writes, so a norm asks for them before it waits for the kernel before it (grid_start). A one-token norm read
// them in its last pass, from memory, once a pass round: 5 to 14 us a launch where the rest takes about 2.
static __device__ __forceinline__ void prefetch_vector(const float* w, u32 n) {
    for (u32 i = 32 * threadIdx.x; i < n; i += 32 * blockDim.x) asm volatile("prefetch.global.L2 [%0];" ::"l"(w + i));
}

// tensmath::ops::rms_norm of one row of `width` values: out = row * (1 / sqrt(dot(row, row) / width + eps)) * w.
// `row` and `out` may be the same: every value is read before any is written. Called by a whole block
// of threads; its first warp computes the sum.
static __device__ void rms_norm_row(const float* row, float* out, const float* w, u32 width, float eps) {
    __shared__ float scale;
    if (threadIdx.x < 32) {
        float s = warp_dot(row, row, width, threadIdx.x);
        if (threadIdx.x == 0) {
            float mean = s / (float)width;
            scale = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();
    // Four values a thread at a time, read before they are used (see warp_dot); the same operations.
    u32 i = threadIdx.x;
    for (; i + 3 * blockDim.x < width; i += 4 * blockDim.x) {
        float r[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            r[j] = row[i + j * blockDim.x];
            v[j] = w[i + j * blockDim.x];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) out[i + j * blockDim.x] = r[j] * scale * v[j];
    }
    for (; i < width; i += blockDim.x) out[i] = row[i] * scale * w[i];
}

// The scale rms_norm_row multiplies a row by, 1 / sqrt(dot(row, row) / width + eps), for the whole block (its first
// warp sums); safe to call again in the same block.
static __device__ float rms_scale(const float* row, u32 width, float eps) {
    __shared__ float scale;
    if (threadIdx.x < 32) {
        float s = warp_dot(row, row, width, threadIdx.x);
        if (threadIdx.x == 0) {
            float mean = s / (float)width;
            scale = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();
    float r = scale;
    __syncthreads();
    return r;
}
