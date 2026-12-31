// The operations of a forward pass that need no model: norms, rotary positions, the activations, sums and scales of
// rows, each the bits of tensmath's function of the same name (`src/ops.rs`), on an NVIDIA GPU.
//
//   linear.cu: the matrix products      this file: the operations between them
//
// Like linear.cu, this is CUDA C that `tools/build_cuda_kernels.sh` compiles to `ops.ptx`, kept in the repository, and
// it must give the bits of the CPU code, which it transcribes: each kernel names the function it copies, and a test
// per kernel compares the two on random inputs. What makes that possible:
//
// * `--fmad=false`: no multiply and add are merged unless the source calls fmaf, as Rust never merges them either.
// * The same order of operations, written out. Where the CPU code adds up a row, it uses the defined sum of
//   tensmath's `src/dot.rs`, which a warp of 32 threads computes lane for lane (defined.cuh).
// * `exp` and `tanh` are not CUDA's: `def_exp` and `def_tanh` (defined.cuh) are tensmath's `src/math.rs`, operation
//   for operation.
// * Division and square root are IEEE (NVRTC's defaults `--prec-div=true --prec-sqrt=true`), as on the CPU.
//
// A kernel that takes a `float*` it writes and also reads it ("in place") says so; the others never write what they
// read.

#include "defined.cuh"

// Several norms of one launch, each value as rms_norm_in_place computes it: a launch costs about 2 to 4 us of the
// GPU's time whatever it does, and a gemma-4 token ran about ten norms a layer (301 launches, 1.35 of its 9.3 ms
// of kernels at a context of 600). Results are the same bits as the separate launches.
//
// rms_norm_parts(x0, w0, rows0, x1, w1, rows1, x2, w2, rows2, width, eps)
//     rms_norm_in_place of rows0 rows of x0 with w0, and the same of the other two parts (rows 0 for an unused
//     part), in one launch: block (x, part) takes row x of that part. Grid (most rows, 3).
// rms_norm_two(x, y1, w1, y2, w2, width, eps)
//     rms_norm of row blockIdx.x of x with w1 into y1 and with w2 into y2: the same sum, once.
// rms_norm_pair_add(o, m, w1, w2, w3, has_post, width, eps)
//     Row blockIdx.x: o = rms_norm(o) * w1 + rms_norm(m) * w2, then, with has_post, rms_norm of that with w3, in
//     place: gemma-4's two feed-forwards joined and its post-feed-forward norm (rms_norm_in_place, twice, add,
//     rms_norm_in_place), each value with the same operations in the same order.
extern "C" __global__ void rms_norm_parts(float* x0, const float* w0, u32 rows0, float* x1, const float* w1, u32 rows1,
                                          float* x2, const float* w2, u32 rows2, u32 width, float eps) {
    grid_start();
    u32 part = blockIdx.y;
    float* x = part == 0 ? x0 : part == 1 ? x1 : x2;
    const float* w = part == 0 ? w0 : part == 1 ? w1 : w2;
    u32 rows = part == 0 ? rows0 : part == 1 ? rows1 : rows2;
    if (blockIdx.x >= rows) return;
    float* row = x + (u64)blockIdx.x * width;
    rms_norm_row(row, row, w, width, eps);
}
extern "C" __global__ void rms_norm_two(const float* x, float* y1, const float* w1, float* y2, const float* w2,
                                        u32 width, float eps) {
    prefetch_vector(w1, width);
    prefetch_vector(w2, width);
    grid_start();
    u64 offset = (u64)blockIdx.x * width;
    const float* row = x + offset;
    float scale = rms_scale(row, width, eps);
    // Four values a thread at a time, read before they are used; the same operations.
    u32 i = threadIdx.x;
    for (; i + 3 * blockDim.x < width; i += 4 * blockDim.x) {
        float r[4], v1[4], v2[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            r[j] = row[i + j * blockDim.x];
            v1[j] = w1[i + j * blockDim.x];
            v2[j] = w2[i + j * blockDim.x];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            y1[offset + i + j * blockDim.x] = r[j] * scale * v1[j];
            y2[offset + i + j * blockDim.x] = r[j] * scale * v2[j];
        }
    }
    for (; i < width; i += blockDim.x) {
        float r = row[i];
        y1[offset + i] = r * scale * w1[i];
        y2[offset + i] = r * scale * w2[i];
    }
}
extern "C" __global__ void rms_norm_pair_add(float* o, const float* m, const float* w1, const float* w2,
                                             const float* w3, u32 has_post, u32 width, float eps) {
    prefetch_vector(w1, width);
    prefetch_vector(w2, width);
    if (has_post) prefetch_vector(w3, width);
    grid_start();
    u64 offset = (u64)blockIdx.x * width;
    float* a = o + offset;
    const float* b = m + offset;
    float sa = rms_scale(a, width, eps), sb = rms_scale(b, width, eps);
    // Four values a thread at a time, read before they are used; the same operations.
    u32 i = threadIdx.x;
    for (; i + 3 * blockDim.x < width; i += 4 * blockDim.x) {
        float x[4], y[4], v1[4], v2[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = a[i + j * blockDim.x];
            y[j] = b[i + j * blockDim.x];
            v1[j] = w1[i + j * blockDim.x];
            v2[j] = w2[i + j * blockDim.x];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) a[i + j * blockDim.x] = (x[j] * sa * v1[j]) + (y[j] * sb * v2[j]);
    }
    for (; i < width; i += blockDim.x) a[i] = (a[i] * sa * w1[i]) + (b[i] * sb * w2[i]);
    if (!has_post) return;
    __syncthreads();
    float sc = rms_scale(a, width, eps);
    i = threadIdx.x;
    for (; i + 3 * blockDim.x < width; i += 4 * blockDim.x) {
        float x[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = a[i + j * blockDim.x];
            v[j] = w3[i + j * blockDim.x];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) a[i + j * blockDim.x] = x[j] * sc * v[j];
    }
    for (; i < width; i += blockDim.x) a[i] = a[i] * sc * w3[i];
}

// rms_norm of row blockIdx.x of x into the same row of y. One block per row.
extern "C" __global__ void rms_norm(const float* x, float* y, const float* w, u32 width, float eps) {
    prefetch_vector(w, width);
    grid_start();
    u64 offset = (u64)blockIdx.x * width;
    rms_norm_row(x + offset, y + offset, w, width, eps);
}

// A group RMS norm (k2-horizon's): rows of `width` values in `groups`
// slices, each normalised on its own and multiplied by its part of the full-width weight, one block per slice
// (block b: row b / groups, slice b % groups). Each slice is rms_norm_row's arithmetic, so the CPU's bits.
extern "C" __global__ void rms_norm_groups(const float* x, float* y, const float* w, u32 width, u32 groups, float eps) {
    u32 slice = width / groups, part = blockIdx.x % groups;
    u64 offset = (u64)(blockIdx.x / groups) * width + (u64)part * slice;
    rms_norm_row(x + offset, y + offset, w + (u64)part * slice, slice, eps);
}

// rms_norm of row blockIdx.x of x, in place. One block per row.
extern "C" __global__ void rms_norm_in_place(float* x, const float* w, u32 width, float eps) {
    prefetch_vector(w, width);
    grid_start();
    float* row = x + (u64)blockIdx.x * width;
    rms_norm_row(row, row, w, width, eps);
}

// The last step of `linear` (tensmath::ops::linear_rows) and `linear_group`: the products, which the
// matrix kernels leave with the n values of a weight row together, laid out a token's row at a time,
// with the scale and bias applied. The kernels for one token, and for prompts `linear_exact_f32` (exact.cu)
// and `linear_mma_<format>` (mma.cu), do this step as they write; `finish` remains for the products between
// (2 to 15 tokens, rows that are not whole groups of 128 values) and for those laid out in pieces (qwen35's
// gated query, a mixture's routers and runs).
//
//   dst[t * dst_stride + o] = v                 when affine == 0
//                           = v * scale + b     when affine == 1, b = bias[o] or 0 without one
//   where v = src[(first + o) * n + t], for t < n and o < out
//
// `affine` follows the CPU: linear_rows applies `v * s + b` only when there is a scale or a bias, and
// linear_group always does (v * 1 + 0 turns -0 into +0, so the difference shows in the bits).
//
// A block moves a tile of 32 outputs by 32 tokens through shared memory, so that it reads src a row (of
// tokens) at a time and writes dst a row (of outputs) at a time. A thread per (t, o), reading straight
// from src, read 32 rows n values apart for every 32 values it wrote, and for a prompt that took as long
// as many of the products. Launch: grid (ceil(out / 32), ceil(n / 32)), blocks of 32 x 8 threads.
extern "C" __global__ void finish(const float* src, float* dst, const float* bias, u32 n, u32 out, u32 first,
                                  u32 dst_stride, u32 affine, u32 has_bias, float scale) {
    __shared__ float tile[32][33];
    u32 o0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    for (u32 r = threadIdx.y; r < 32; r += 8) {
        u32 o = o0 + r, t = t0 + threadIdx.x;
        if (o < out && t < n) tile[r][threadIdx.x] = src[(u64)(first + o) * n + t];
    }
    __syncthreads();
    for (u32 r = threadIdx.y; r < 32; r += 8) {
        u32 t = t0 + r, o = o0 + threadIdx.x;
        if (o < out && t < n) {
            float v = tile[threadIdx.x][r];
            if (affine) {
                float b = has_bias ? bias[first + o] : 0.0f;
                v = v * scale + b;
            }
            dst[(u64)t * dst_stride + o] = v;
        }
    }
}

// tensmath::ops::rope, with the cos and sin of each (token, pair) computed on the CPU (`cs`: n rows of
// n_rot / 2 pairs, cos then sin). In place on x, which is [n, heads, d]. One thread per (token, head,
// pair).
extern "C" __global__ void rope(float* x, const float* cs, u32 n, u32 heads, u32 d, u32 n_rot, u32 neox) {
    grid_start();
    u32 pairs = n_rot / 2;
    u64 index = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (u64)n * heads * pairs) return;
    u32 p = (u32)(index % pairs);
    u64 th = index / pairs;
    u32 t = (u32)(th / heads);
    float* head = x + th * d;
    float c = cs[((u64)t * pairs + p) * 2], s = cs[((u64)t * pairs + p) * 2 + 1];
    u32 i0 = 2 * p;
    u32 a = neox ? p : i0, b = neox ? p + pairs : i0 + 1;
    float x0 = head[a], x1 = head[b];
    head[a] = x0 * c - x1 * s;
    head[b] = x0 * s + x1 * c;
}

// `rope` of Q (hq heads) and of K (hk heads) in one launch: the heads of a token are Q's then K's.
extern "C" __global__ void rope_qk(float* q, float* k, const float* cs, u32 n, u32 hq, u32 hk, u32 d, u32 n_rot,
                                   u32 neox) {
    grid_start();
    u32 pairs = n_rot / 2, heads = hq + hk;
    u64 index = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (u64)n * heads * pairs) return;
    u32 p = (u32)(index % pairs);
    u64 th = index / pairs;
    u32 t = (u32)(th / heads), hh = (u32)(th % heads);
    float* head = hh < hq ? q + ((u64)t * hq + hh) * d : k + ((u64)t * hk + (hh - hq)) * d;
    float c = cs[((u64)t * pairs + p) * 2], s = cs[((u64)t * pairs + p) * 2 + 1];
    u32 i0 = 2 * p;
    u32 a = neox ? p : i0, b = neox ? p + pairs : i0 + 1;
    float x0 = head[a], x1 = head[b];
    head[a] = x0 * c - x1 * s;
    head[b] = x0 * s + x1 * c;
}

// x[i] *= s, in place (the query scale of gemma3 and phi3).
extern "C" __global__ void scale(float* x, u64 count, float s) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] * s;
}

// Gemma's final soft-capping: x = tanh(x / cap) * cap, in place, with the
// defined tanh; the division is IEEE, as Rust's.
extern "C" __global__ void softcap(float* x, u64 count, float cap) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = def_tanh(x[i] / cap) * cap;
}

// x[i] += y[i], in place on x (the residual connections).
extern "C" __global__ void add(float* x, const float* y, u64 count) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] + y[i];
}

// `add` and then `rms_norm` of the sum into h, one block per row: the residual connection and the next
// norm, which always follow each other, in one launch. The same operations in the same order.
extern "C" __global__ void add_rms_norm(float* x, const float* y, float* h, const float* w, u32 width, float eps) {
    prefetch_vector(w, width);
    grid_start();
    u64 offset = (u64)blockIdx.x * width;
    // Four values a thread at a time, read before they are used (see warp_dot); the same additions.
    u32 i = threadIdx.x;
    for (; i + 3 * blockDim.x < width; i += 4 * blockDim.x) {
        float a[4], b[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            a[j] = x[offset + i + j * blockDim.x];
            b[j] = y[offset + i + j * blockDim.x];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) x[offset + i + j * blockDim.x] = a[j] + b[j];
    }
    for (; i < width; i += blockDim.x) x[offset + i] = x[offset + i] + y[offset + i];
    __syncthreads();
    rms_norm_row(x + offset, h + offset, w, width, eps);
}

// The fast mode's rounding of activations for BF16 weights (as llama.cpp's CPU code rounds them): each value to the
// nearest bfloat16, ties to even, NaN quieted (as tensmath's dtype::f32_to_bf16_bits), kept as f32.
extern "C" __global__ void round_bf16(const float* x, float* y, u64 count) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 u = __float_as_uint(x[i]);
    u32 h;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        h = (u >> 16) | 0x40u;
    } else {
        h = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    }
    y[i] = __uint_as_float(h << 16);
}

// The Hadamard rotation (tensmath's hadamard, as llama.cpp rotates a quantised cache): every chunk of n values (n a power of
// two, at most 1024) of x, a block of n threads per chunk: y = x * (1 / sqrt(n)) first, then the butterflies of span 1, 2,
// 4, ... ((u, v) -> (u + v, u - v)), each a float32 operation, as ggml's CPU transform. Its own inverse.
// The butterflies of span below 32 go between the lanes of a warp (each lane holds its value: the lower of a pair takes
// u + v, the upper u - v: the same operations), the larger ones through shared memory, a barrier each; before, every
// span took a barrier (n = 128: 7 against 2).
extern "C" __global__ void fwht_chunks(float* x, u64 chunks, u32 n) {
    grid_start();
    __shared__ float s[1024];
    u64 c = blockIdx.x;
    u32 t = threadIdx.x;
    if (c >= chunks) return;
    float scale = 1.0f / sqrtf((float)n);
    float v = x[c * n + t] * scale;
    // A chunk of fewer than 32 is a block of fewer threads: only they take part (their partners t ^ span are below n).
    const u32 lanes = n >= 32 ? 0xffffffffu : (1u << n) - 1u;
    for (u32 span = 1; span < 32 && span < n; span *= 2) {
        float other = __shfl_xor_sync(lanes, v, span);
        v = (t & span) == 0 ? v + other : other - v;
    }
    for (u32 span = 32; span < n; span *= 2) {
        __syncthreads();
        s[t] = v;
        __syncthreads();
        float other = s[t ^ span];
        v = (t & span) == 0 ? v + other : other - v;
    }
    x[c * n + t] = v;
}

// tensmath::ops::swiglu: g = g / (1 + exp(-g)) * u, in place on g.
extern "C" __global__ void swiglu(float* g, const float* u, u64 count) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = g[i];
        g[i] = x / (1.0f + def_exp(-x)) * u[i];
    }
}

// The swiglu above and the fast mode's packing of its result in one pass, for the down projection's input: g is
// not written, and the packed bytes and scales are those `swiglu` then `pack_q8_k` / `pack_q8_0` / `pack_q8_1` (linear.cu,
// packing.rs) give, one warp per block of 256 or 32 values. It saves writing the gated values and reading them back.
static __device__ __forceinline__ float swiglu_value(float x, float u) { return x / (1.0f + def_exp(-x)) * u; }

extern "C" __global__ void swiglu_pack_q8_k(const float* g, const float* u, signed char* qs, u64 d_at, u64 blocks) {
    float* d = (float*)((unsigned char*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    float v[8];
    float amax = 0.0f;
    u32 at = 0xFFFFFFFFu;
    for (u32 k = 0; k < 8; k++) {
        u64 i = b * 256 + 32 * k + lane;
        v[k] = swiglu_value(g[i], u[i]);
        if (fabsf(v[k]) > amax) {
            amax = fabsf(v[k]);
            at = 32 * k + lane;
        }
    }
    for (u32 o = 16; o > 0; o /= 2) {
        float other = __shfl_xor_sync(0xffffffffu, amax, o);
        u32 other_at = __shfl_xor_sync(0xffffffffu, at, o);
        if (other > amax || (other == amax && other_at < at)) {
            amax = other;
            at = other_at;
        }
    }
    if (amax == 0.0f) {
        for (u32 k = 0; k < 8; k++) qs[b * 256 + 32 * k + lane] = 0;
        if (lane == 0) d[b] = 0.0f;
        return;
    }
    // The value of largest magnitude, from the lane that holds it (pack_q8_k reads it back from x).
    float mx = 0.0f;
    for (u32 k = 0; k < 8; k++) {
        float here = __shfl_sync(0xffffffffu, v[k], at % 32);
        if (at / 32 == k) mx = here;
    }
    float iscale = -127.0f / mx;
    for (u32 k = 0; k < 8; k++) qs[b * 256 + 32 * k + lane] = (signed char)fminf(127.0f, rintf(iscale * v[k]));
    if (lane == 0) d[b] = 1.0f / iscale;
}

extern "C" __global__ void swiglu_pack_q8_0(const float* g, const float* u, signed char* qs, u64 d_at, u64 blocks) {
    float* d = (float*)((unsigned char*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    u64 i = b * 32 + lane;
    float v = swiglu_value(g[i], u[i]);
    float amax = fabsf(v);
    for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float dd = amax / 127.0f;
    float idv = dd != 0.0f ? 1.0f / dd : 0.0f;
    qs[i] = (signed char)roundf(v * idv);
    if (lane == 0) d[b] = from_half(to_half(dd));
}

// The same for Q8_1 (Q4_1 and Q5_1 down projections): pack_q8_1's values, and its scales and sums in pairs.
extern "C" __global__ void swiglu_pack_q8_1(const float* g, const float* u, signed char* qs, u64 d_at, u64 blocks) {
    float* d = (float*)((unsigned char*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    u64 i = b * 32 + lane;
    float v = swiglu_value(g[i], u[i]);
    float amax = fabsf(v);
    for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float dd = amax / 127.0f;
    float idv = dd != 0.0f ? 1.0f / dd : 0.0f;
    int q = (int)roundf(v * idv);
    qs[i] = (signed char)q;
    int sum = q;
    for (u32 o = 16; o > 0; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        d[2 * b] = from_half(to_half(dd));
        d[2 * b + 1] = from_half(to_half((float)sum * dd));
    }
}

// tensmath::ops::swiglu_oai (gpt-oss): x = min(g, 7), y = clamp(u, -7, 7), g = x / (1 + exp(-1.702 x)) * (y + 1),
// in place on g. With `has_bias`, g and u are first their experts' products without the affine step, and each
// takes its expert's bias (the CPU's `v * 1 + b`), row r of `width` values being an
// output of expert ids[r]: the same values, without two passes over g and u of their own.
extern "C" __global__ void swiglu_oai(float* g, const float* u, u64 count, const u32* ids, const float* gb,
                                      const float* ub, u32 width, u32 has_bias) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float gv = g[i], uv = u[i];
        if (has_bias) {
            u64 at = (u64)ids[i / width] * width + i % width;
            gv = gv + gb[at];
            uv = uv + ub[at];
        }
        float x = fminf(gv, 7.0f);
        float y = fminf(fmaxf(uv, -7.0f), 7.0f);
        g[i] = x / (1.0f + def_exp(-1.702f * x)) * (y + 1.0f);
    }
}

// tensmath::ops::geglu: g = 0.5 * x * (1 + tanh(k * x * (1 + 0.044715 * x * x))) * u, in place on g, with
// k = sqrt(2 / pi) as the CPU computes it (passed in).
extern "C" __global__ void geglu(float* g, const float* u, u64 count, float k) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = g[i];
        g[i] = 0.5f * x * (1.0f + def_tanh(k * x * (1.0f + 0.044715f * x * x))) * u[i];
    }
}

// The gated attention of qwen35: a = a * sigmoid(gate), in place on a.
extern "C" __global__ void sigmoid_mul(float* a, const float* gate, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) a[i] = a[i] * def_sigmoid(gate[i]);
}

// gemma4's router input: x = x * c * w[i % width], in place, `count` values, from left to
// right as the CPU writes `*v = *v * inv * s`.
extern "C" __global__ void scale_rows(float* x, const float* w, u32 width, float c, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] * c * w[i % width];
}

// A reshaping of columns (deepseek2's): for r < rows, dst[r * dst_stride + dst_col + j] =
// src[(r / src_div) * src_stride + src_col + j] for j < width; with `pad`, also dst[r * dst_stride + j] = 0
// for j from dst_col + width to dst_stride. Copies, so exact.
extern "C" __global__ void copy_cols(const float* src, u64 src_stride, u64 src_col, u32 src_div, float* dst,
                                     u64 dst_stride, u64 dst_col, u32 width, u32 rows, u32 pad) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 span = pad ? dst_stride - dst_col : (u64)width;
    if (i >= (u64)rows * span) return;
    u64 r = i / span, j = i % span;
    dst[r * dst_stride + dst_col + j] = j < width ? src[(r / src_div) * src_stride + src_col + j] : 0.0f;
}

// Rows of packed activations copied to where each expert of a mixture reads them: row r of dst is row idx[r] of src,
// `width` words of 4 bytes a row, `count` words in all. A token's row is packed once and copied for each of its experts.
extern "C" __global__ void gather_words(const u32* src, u32* dst, const u32* idx, u32 width, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[(u64)idx[i / width] * width + i % width];
}

// A linear-attention block's last gate: o = o * silu(z), in place on o; silu(z) = z / (1 + exp(-z)).
extern "C" __global__ void silu_mul(float* o, const float* z, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = z[i];
        o[i] = o[i] * (x / (1.0f + def_exp(-x)));
    }
}

// lfm2's short convolution: a = a * b, in place on a.
extern "C" __global__ void mul(float* a, const float* b, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) a[i] = a[i] * b[i];
}

// tensmath::ops::l2_norm of `heads` rows of `width` values per token, the rows of token t starting at
// x + t * token_stride, in place: v = v / sqrt(dot(row, row) + eps). One block of 32 threads per
// (token, head).
extern "C" __global__ void l2_norm_rows(float* x, u32 heads, u32 width, u64 token_stride, float eps) {
    u32 t = blockIdx.x / heads, h = blockIdx.x % heads;
    float* row = x + (u64)t * token_stride + (u64)h * width;
    float s = warp_dot(row, row, width, threadIdx.x);
    float root = sqrtf(s + eps);
    for (u32 i = threadIdx.x; i < width; i += 32) row[i] = row[i] / root;
}

// math::exp, tanh, log1p, sigmoid and softplus on count values, for the tests: out[5i + f] for the five
// functions in that order. log1p takes |x|, the range it is defined on.
extern "C" __global__ void math_test(const float* x, float* out, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[5 * i] = def_exp(x[i]);
        out[5 * i + 1] = def_tanh(x[i]);
        out[5 * i + 2] = def_log1p(fabsf(x[i]));
        out[5 * i + 3] = def_sigmoid(x[i]);
        out[5 * i + 4] = def_softplus(x[i]);
    }
}

// tensmath::ops::situ, inkling2_loop's experts' activation, written into g: beta * tanh(g / beta) * sigmoid(g) * (lb *
// tanh(u / lb) if lb > 0 else u), in that order.
extern "C" __global__ void situ(float* g, const float* u, u64 count, float beta, float lb) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float ui = u[i], gi = g[i];
    float up = lb > 0.0f ? lb * def_tanh(ui / lb) : ui;
    g[i] = beta * def_tanh(gi / beta) * def_sigmoid(gi) * up;
}

// A store of half precision values (a cache's): `count` values of src as half precision into dst (the cache, from the first new
// token's row on).
extern "C" __global__ void kv_store(const float* src, u16* dst, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = to_half(src[i]);
}

// `kv_store` of K and of V in one launch.
extern "C" __global__ void kv_store2(const float* k, const float* v, u16* kd, u16* vd, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        kd[i] = to_half(k[i]);
        vd[i] = to_half(v[i]);
    }
}
