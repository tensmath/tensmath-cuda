// 4-bit activations for NVFP4 weights on the tensor cores of compute capability 12.x (RTX 50 series): the
// activations packed to NVFP4, then multiplied with the weights as stored by the block-scaled FP4 instruction.
//
//   x (f32, n rows of cols) --pack_nvfp4--> codes (E2M1, as an NVFP4 block stores them), a UE4M3 scale per 16
//                                           values, a float scale per row
//   weights (NVFP4, as stored) ------------+--> mma.sync ... kind::mxf4nvf4.block_scale m16n8k64 -> f32
//                                                     -> times the row's float scale -> y
//
// This is not the fast mode. The fast mode packs activations to 8 bits and gives the CPU's bits on every device; the
// instruction here sums 64 products inside the tensor core in an order NVIDIA does not document, so no other code
// gives these bits. It is a precision of its own, used only where it is asked for (tenslib's 4-bit prompt mode), and
// it is judged by how far its results are from the exact product's, not by bits.
//
// It needs PTX for compute_120a: `tools/build_cuda_kernels.sh` compiles this file alone with CUDA 12.8's runtime
// compiler, whose PTX every driver for these GPUs loads (570 on), and the library loads it only on such a GPU.
//
// PACKING (pack_nvfp4). Per activation row, in correctly rounded float32 arithmetic (this file is built without fast
// math, and with --fmad=false: each operation rounds unless fmaf is called):
//
//   col     = amax / 2688                   (6 * 448: E2M1's largest value times E4M3's)
//   inv_col = 1 / col (0 when col is 0)
//   per 16 values v: u = v * inv_col; the scale code c0 = E4M3(max |u| / 6) (0 when that maximum is 0), then the codes
//     c0, c0 - 1, c0 + 1, c0 - 2, c0 + 2 (those outside 0 .. 0x7e skipped) are tried in that order, each by
//     half = E4M3value(c) / 2, inv = 0.5 / half (0 when half is 0), and the summed squared error
//     err = fmaf(d, d, err) over the 16 values in order, d = |u| - |E2M1value(E2M1(u * inv))| * (2 half);
//     a later code replaces the best only when its error is strictly smaller
//   the values: E2M1(v * k), k = inv_col * (0.5 / half) for the chosen code (0 when half is 0)
//
// E2M1(x) and E4M3(x) are the instructions cvt.rn.satfinite.e2m1x2.f32 and cvt.rn.satfinite.e4m3x2.f32: nearest, ties
// to even, saturating (+-6; 448, code 0x7e). Value j of the result is E2M1value(code) * E4M3value(scale code) * col.
// This follows llama.cpp's packing for these weights on such GPUs (ggml-cuda/quantize.cu quantize_mmq_nvfp4 and
// quantize_nvfp4_subblock at llama.cpp a9d9b7e28652), with its divisions correctly rounded where llama.cpp's build makes
// them approximate (-use_fast_math).
//
// The codes are laid out as an NVFP4 block stores its values: per 16 values, eight bytes, byte i holding value i in its
// low four bits and value i + 8 in its high four. Within a group of 16 that share a scale the order of the products
// does not change their sum, so the weights and the activations meet in the instruction as both are stored.
//
// pack_nvfp4(const float* x, u64 x_at, u32 n, u32 cols, u8* out)
//     Rows t < n of x (from element x_at, cols values each, cols a multiple of 64) into one buffer: the codes at
//     out + t * cols / 2 (cols / 2 bytes), the scale bytes from out + n * cols / 2 (a byte per 16 values, row t's at
//     t * cols / 16), the row scales (float) from out + n * cols / 2 + n * cols / 16. A block per row of cols / 32
//     threads rounded up to whole warps (at most 1024: rows of up to 32,768 values), each holding two sub-blocks.
//
// THE PRODUCT (linear_fp4_nvfp4). mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X
// .f32.e2m1.e2m1.f32.ue4m3: 16 weight rows by 8 tokens by 64 columns, four UE4M3 scales per row and per token (one per
// 16 columns), accumulated in float32. A 32-bit register holds 8 E2M1 values; for weights as stored, a block of 64
// values is one word of its four scales then eight words of codes, so a row's register j of a 64-column step is word
// 1 + j of its block, and its scale register word 0. Thread lane (gid = lane / 4, tig = lane % 4) gives:
//
//   A: rows gid and gid + 8, words tig and tig + 4      B: token gid, words tig and tig + 4
//   scale of A: row gid (tig even) or gid + 8 (tig odd)  scale of B: token gid     (selectors 0, 0)
//   D: rows gid, gid + 8 by tokens 2 tig, 2 tig + 1
//
// (the PTX ISA's fragment layouts for m16n8k64 FP4 and warp-level block scaling; as llama.cpp's mmq-vec-dot.cuh
// ggml_cuda_mmq_vec_dot_fp4_fp4_mma at a9d9b7e28652 reads them). Then v = the sum times col_scale[token], and
// y[first_output + r * row_step + t * token_step] = v, or v * scale + b when `affine` (b = bias[r], or 0 without
// has_bias): the weight's scale tensor (GGUF's <name>.scale) is that `scale`.
//
// linear_fp4_nvfp4(const u8* w, u64 first_row, u64 row_bytes, const u8* codes, const u8* scales,
//                  const float* col_scale, float* y, u32 cols, u32 n, u32 rows, u64 first_output, u64 row_step,
//                  u64 token_step, const float* bias, u32 affine, u32 has_bias, float scale)
//     Rows first_row .. first_row + rows of w (NVFP4, row_bytes each, cols values, a multiple of 128) with the n
//     packed rows. Grid (ceil(n / 128), ceil(rows / 128)), blocks of 256 threads: a block's tile of 128 rows by 128
//     tokens goes through shared memory 128 columns at a time (asynchronous copies, two stages), and a warp takes
//     32 rows by 64 tokens of it.

// The packed rows' layout, in one buffer: the codes (cols / 2 bytes a row), then each row's scale bytes (cols / 16 for
// NVFP4, cols / 32 for MXFP4) padded to a multiple of 8 bytes (scale_stride), then a float per row.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// A packed row's scale bytes: one per `per` values, padded to a multiple of 8.
static __device__ __forceinline__ u32 scale_stride(u32 cols, u32 per) { return (cols / per + 7u) & ~7u; }

// The E2M1 codes of lo and hi in one byte: lo in the low four bits.
static __device__ __forceinline__ u32 e2m1_pair(float lo, float hi) {
    u16 s;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; mov.b16 %0, {t, 0}; }" : "=h"(s) : "f"(lo), "f"(hi));
    return s & 0xFFu;
}

static __device__ __forceinline__ u32 e2m1_code(float x) { return e2m1_pair(x, 0.0f) & 15u; }

// |E2M1 value| of a code: 0, 0.5, 1, 1.5, 2, 3, 4, 6, the doubled values read as nibbles of one constant, halved
// (exact).
static __device__ __forceinline__ float e2m1_abs(u32 q) { return (float)((0xC8643210u >> (4 * (q & 7u))) & 15u) * 0.5f; }

// The E4M3 code of x >= 0: nearest, ties to even, saturating at 448 (0x7e).
static __device__ __forceinline__ u32 e4m3_code(float x) {
    u16 s;
    asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(s) : "f"(x), "f"(0.0f));
    return s & 0xFFu;
}

// The value of an E4M3 code 0 .. 0x7e: m 2^-9 for exponent 0, else (8 + m) 2^(e - 10); exact.
static __device__ __forceinline__ float e4m3_value(u32 c) {
    u32 e = (c >> 3) & 15u, m = c & 7u;
    return e == 0u ? (float)m * 0.001953125f : (float)(8u + m) * __uint_as_float((e + 117u) << 23);
}

// One sub-block of 16 values: its scale code by the error search, and its eight code bytes as two words.
static __device__ __forceinline__ u32 pack_sub(const float* v, float inv_col, u32* lo, u32* hi) {
    float u[16], m = 0.0f;
#pragma unroll
    for (u32 i = 0; i < 16; i++) {
        u[i] = v[i] * inv_col;
        m = fmaxf(m, fabsf(u[i]));
    }
    int c0 = m > 0.0f ? (int)e4m3_code(m / 6.0f) : 0;
    // The five candidates' errors side by side, each still summed over the 16 values in order.
    const int offsets[5] = {0, -1, 1, -2, 2};
    float inv[5], two_half[5], err[5];
#pragma unroll
    for (u32 o = 0; o < 5; o++) {
        int c = min(max(c0 + offsets[o], 0), 0x7e);
        float half = e4m3_value((u32)c) * 0.5f;
        inv[o] = half > 0.0f ? 0.5f / half : 0.0f;
        two_half[o] = 2.0f * half;
        err[o] = 0.0f;
    }
#pragma unroll
    for (u32 i = 0; i < 16; i++) {
        float a = fabsf(u[i]);
#pragma unroll
        for (u32 o = 0; o < 5; o++) {
            float d = a - e2m1_abs(e2m1_code(u[i] * inv[o])) * two_half[o];
            err[o] = fmaf(d, d, err[o]);
        }
    }
    int best = c0;
    float best_err = err[0];
#pragma unroll
    for (u32 o = 1; o < 5; o++) {
        int c = c0 + offsets[o];
        if (c >= 0 && c <= 0x7e && err[o] < best_err) best = c, best_err = err[o];
    }
    float half = e4m3_value((u32)best) * 0.5f;
    float k = inv_col * (half > 0.0f ? 0.5f / half : 0.0f);
    *lo = 0, *hi = 0;
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        *lo |= e2m1_pair(v[i] * k, v[i + 8] * k) << (8 * i);
        *hi |= e2m1_pair(v[i + 4] * k, v[i + 12] * k) << (8 * i);
    }
    return (u32)best;
}

// A row read once: thread k holds sub-blocks k and k + blockDim.x in registers (blockDim.x = cols / 32 rounded up to
// whole warps, at most 1024, so rows of up to 32,768 values), the row's largest value is found across the block, then
// each thread packs its own.
extern "C" __global__ void __launch_bounds__(1024) pack_nvfp4(const float* x, u64 x_at, u32 n, u32 cols, u8* out) {
    __shared__ float red[32];
    u32 t = blockIdx.x;
    if (t >= n) return;
    u8* codes = out;
    u8* scales = out + (u64)n * cols / 2;
    u32 ss = scale_stride(cols, 16);
    float* col_scale = (float*)(scales + (u64)n * ss);
    const float* row = x + x_at + (u64)t * cols;
    u32 subs = cols / 16, s0 = threadIdx.x, s1 = threadIdx.x + blockDim.x;
    float v0[16], v1[16], amax = 0.0f;
#pragma unroll
    for (u32 i = 0; i < 16; i++) {
        v0[i] = s0 < subs ? row[16 * s0 + i] : 0.0f;
        v1[i] = s1 < subs ? row[16 * s1 + i] : 0.0f;
        amax = fmaxf(amax, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
    }
    for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = amax;
    __syncthreads();
    amax = 0.0f;
    for (u32 k = 0; k < blockDim.x / 32; k++) amax = fmaxf(amax, red[k]);
    float col = amax / 2688.0f;
    float inv_col = col > 0.0f ? 1.0f / col : 0.0f;
    if (threadIdx.x == 0) col_scale[t] = col;
    u32 lo, hi;
    if (s0 < subs) {
        u32 c = pack_sub(v0, inv_col, &lo, &hi);
        u32* o = (u32*)(codes + (u64)t * (cols / 2) + 8ull * s0);
        o[0] = lo, o[1] = hi;
        scales[(u64)t * ss + s0] = (u8)c;
    }
    if (s1 < subs) {
        u32 c = pack_sub(v1, inv_col, &lo, &hi);
        u32* o = (u32*)(codes + (u64)t * (cols / 2) + 8ull * s1);
        o[0] = lo, o[1] = hi;
        scales[(u64)t * ss + s1] = (u8)c;
    }
}

// MXFP4 activations, a block per row of cols / 32 threads rounded up to whole warps (at most 1024): per 32 values the
// E8M0 exponent e = clamp(round(log2(amax)) - 2 + 127, 0, 254) (0 for an amax of 0), the rounding decided exactly: with
// amax = m 2^k, 1 <= m < 2, round(log2(amax)) is k + 1 where m * m >= 2 (fmaf(m, m, -2) >= 0; no float lies on sqrt(2)),
// else k; then the values E2M1(v 2^(127 - e)), the power of two exact. The row scale is 1. This follows llama.cpp's
// quantize_mmq_mxfp4 and compute_e8m0_scale (ggml-cuda/quantize.cu at a9d9b7e28652) with the exponent decided exactly
// where llama.cpp's build takes an approximate log2f. Codes as an MXFP4 block stores them: per 32 values, 16 bytes, byte j
// holding value j in its low four bits and value j + 16 in its high four.
extern "C" __global__ void __launch_bounds__(1024) pack_mxfp4(const float* x, u64 x_at, u32 n, u32 cols, u8* out) {
    u32 t = blockIdx.x;
    if (t >= n) return;
    u8* codes = out;
    u8* scales = out + (u64)n * cols / 2;
    u32 ss = scale_stride(cols, 32);
    float* col_scale = (float*)(scales + (u64)n * ss);
    const float* row = x + x_at + (u64)t * cols;
    if (threadIdx.x == 0) col_scale[t] = 1.0f;
    for (u32 blk = threadIdx.x; blk < cols / 32; blk += blockDim.x) {
        float v[32], amax = 0.0f;
#pragma unroll
        for (u32 i = 0; i < 32; i++) {
            v[i] = row[32 * blk + i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
        u32 e = 0;
        float inv = 0.0f;
        if (amax > 0.0f) {
            int k;
            float m = 2.0f * frexpf(amax, &k);  // amax = m 2^(k - 1), 1 <= m < 2
            int rounded = k - 1 + (fmaf(m, m, -2.0f) >= 0.0f ? 1 : 0);
            int b = min(max(rounded - 2 + 127, 0), 254);
            e = (u32)b;
            inv = ldexpf(1.0f, 127 - b);
        }
        u32 words[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (u32 i = 0; i < 16; i++) words[i / 4] |= e2m1_pair(v[i] * inv, v[i + 16] * inv) << (8 * (i % 4));
        u32* o = (u32*)(codes + (u64)t * (cols / 2) + 16ull * blk);
#pragma unroll
        for (u32 i = 0; i < 4; i++) o[i] = words[i];
        scales[(u64)t * ss + blk] = (u8)e;
    }
}

// One step of 64 columns: acc += A (16 x 64) times B (64 x 8), with four UE4M3 scales per row or token (NVFP4, MX
// false) or two UE8M0 scales, in the two low bytes of the scale word (MXFP4, MX true).
template <bool MX>
static __device__ __forceinline__ void mma_fp4(float* acc, const u32* a, const u32* b, u32 sa, u32 sb) {
    if (MX) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
    }
}

// The copies into shared memory: `bytes` (4, 8 or 16) from global `src`, or zeros when `full` is false (src is then
// not read, but must be a valid address).
static __device__ __forceinline__ void copy4(void* dst, const void* src, bool full) {
    u32 d = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(d), "l"(src), "r"(full ? 4u : 0u));
}
static __device__ __forceinline__ void copy8(void* dst, const void* src, bool full) {
    u32 d = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(d), "l"(src), "r"(full ? 8u : 0u));
}
static __device__ __forceinline__ void copy16(void* dst, const void* src, bool full) {
    u32 d = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(full ? 16u : 0u));
}

// A block's tile: TM weight rows by TN tokens, STAGE_COLS columns a stage, two stages. In shared memory, each padded to
// ROW_WORDS words (20, at which the fragments' reads, 8 rows apart in gid and 4 words apart in tig, meet no bank twice):
//   an NVFP4 weight row's stage: its two blocks as stored (2 x 9 words: the scale word, then eight words of codes);
//   an MXFP4 weight row's stage: its four blocks' codes (16 words, block b in words 4b ..), then their four exponent
//     bytes (word 16): MXFP4 blocks are 17 bytes, at any byte, so they are read as aligned words and shifted into place
//     (the weights' buffer has spare bytes after its end for the last row's few bytes past it);
//   a token's stage: its 64 code bytes (16 words), then its scale bytes (NVFP4 8, MXFP4 4) from word 16.
#define TM 128
#define TN 128
#define STAGE_COLS 128
#define ROW_WORDS 20

// The products of rows row_base + r (r < rows) of w with packed tokens t < n, for the block's tile at row0, token0;
// each result goes to out(r, t, value), the value already multiplied by the token's row scale. NVFP4 rows are a
// multiple of 128 values; MXFP4 rows a multiple of 64, the last stage then half (its second 64 columns zero and not
// multiplied).
template <bool MX, typename Out>
static __device__ __forceinline__ void fp4_tile(const u8* w, u64 row_base, u64 row_bytes, const u8* codes,
                                                const u8* scales, const float* col_scale, u32 cols, u32 n, u32 rows,
                                                u32 row0, u32 token0, Out out) {
    __shared__ __align__(16) u32 wt[2][TM * ROW_WORDS];
    __shared__ __align__(16) u32 xt[2][TN * ROW_WORDS];
    u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32, gid = lane / 4, tig = lane % 4;
    // The warp's 32 rows (two tiles of 16) and 64 tokens (eight tiles of 8).
    u32 wr = 32 * (warp % 4), wn = 64 * (warp / 4);
    u32 stages = (cols + STAGE_COLS - 1) / STAGE_COLS;
    const bool ends_half = cols % STAGE_COLS != 0;
    const u32 scale_bytes = MX ? 4 : 8, ss = scale_stride(cols, MX ? 32 : 16);
    // MXFP4 weights go through registers: two threads to a row, two blocks (34 bytes) each, read as the ten aligned
    // words around them (fetch_w, for the next stage before this one's products) and shifted into place in shared
    // memory after them (store_w).
    u32 raw[10], wshift = 0;
    const u32 wr_row = threadIdx.x / 2, wr_part = threadIdx.x % 2;
    const bool w_in = row0 + wr_row < rows;
    bool w_now = false;
    auto fetch_w = [&](u32 s) {
        w_now = w_in && !(ends_half && s + 1 == stages && wr_part == 1);
        if (w_now) {
            u64 at = (u64)(w + (row_base + row0 + wr_row) * row_bytes + 68ull * s + 34 * wr_part);
            const u32* aligned = (const u32*)(at & ~3ull);
            wshift = 8 * (u32)(at & 3);
#pragma unroll
            for (u32 k = 0; k < 10; k++) raw[k] = aligned[k];
        }
    };
    auto store_w = [&](u32 b) {
        u32* dst = &wt[b][wr_row * ROW_WORDS];
        const u32 p = wr_part;
        if (w_now) {
            u32 v[9];
#pragma unroll
            for (u32 k = 0; k < 9; k++) v[k] = __funnelshift_r(raw[k], raw[k + 1], wshift);
            // Block 2p: exponent in byte 0, codes in bytes 1..17; block 2p + 1: exponent in byte 17, codes 18..34.
#pragma unroll
            for (u32 k = 0; k < 4; k++) {
                dst[8 * p + k] = (v[k] >> 8) | (v[k + 1] << 24);
                dst[8 * p + 4 + k] = (v[4 + k] >> 16) | (v[5 + k] << 16);
            }
            ((u16*)&dst[16])[p] = (u16)((v[0] & 0xFFu) | (((v[4] >> 8) & 0xFFu) << 8));
        } else {
#pragma unroll
            for (u32 k = 0; k < 8; k++) dst[8 * p + k] = 0u;
            ((u16*)&dst[16])[p] = 0;
        }
    };
    auto load = [&](u32 s, u32 b) {
        const bool half = ends_half && s + 1 == stages;
        if (!MX) {
            // Each weight row's 72 bytes in nine 8-byte copies.
            for (u32 k = threadIdx.x; k < TM * 9; k += 256) {
                u32 r = k / 9, piece = k % 9;
                bool in = row0 + r < rows;
                const u8* src = w + (row_base + (in ? row0 + r : 0)) * row_bytes + 72ull * s + 8 * piece;
                copy8(&wt[b][r * ROW_WORDS + 2 * piece], src, in);
            }
        }
        // Each token's 64 code bytes in four 16-byte copies, its scale bytes in one copy.
        for (u32 k = threadIdx.x; k < TN * 5; k += 256) {
            u32 t = k / 5, piece = k % 5;
            bool in = token0 + t < n;
            u64 tt = in ? token0 + t : 0;
            if (piece < 4) {
                bool here = in && (!half || piece < 2);
                copy16(&xt[b][t * ROW_WORDS + 4 * piece], codes + tt * (cols / 2) + (here ? 64ull * s + 16 * piece : 0),
                       here);
            } else {
                // A half stage's two scale bytes come with two of the row's padding or a later block's: not read.
                const u8* src = scales + tt * ss + (u64)scale_bytes * s;
                if (MX) {
                    copy4(&xt[b][t * ROW_WORDS + 16], src, in);
                } else {
                    copy8(&xt[b][t * ROW_WORDS + 16], src, in);
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[2][8][4];
#pragma unroll
    for (u32 i = 0; i < 2; i++)
#pragma unroll
        for (u32 j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    if (MX) {
        fetch_w(0);
        store_w(0);
    }
    load(0, 0);
    for (u32 s = 0; s < stages; s++) {
        u32 b = s % 2;
        if (s + 1 < stages) {
            load(s + 1, b ^ 1);
            if (MX) fetch_w(s + 1);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const u32* W = wt[b];
        const u32* X = xt[b];
        const u32 steps = (ends_half && s + 1 == stages) ? 1 : 2;
#pragma unroll
        for (u32 kb = 0; kb < 2; kb++) {
            if (kb >= steps) break;
            u32 a[2][4], sa[2];
#pragma unroll
            for (u32 i = 0; i < 2; i++) {
                const u32* r0 = W + (wr + 16 * i + gid) * ROW_WORDS;
                const u32* r1 = r0 + 8 * ROW_WORDS;
                if (MX) {
                    a[i][0] = r0[8 * kb + tig];
                    a[i][1] = r1[8 * kb + tig];
                    a[i][2] = r0[8 * kb + 4 + tig];
                    a[i][3] = r1[8 * kb + 4 + tig];
                    sa[i] = ((tig % 2 == 0) ? r0[16] : r1[16]) >> (16 * kb) & 0xFFFFu;
                } else {
                    a[i][0] = r0[9 * kb + 1 + tig];
                    a[i][1] = r1[9 * kb + 1 + tig];
                    a[i][2] = r0[9 * kb + 5 + tig];
                    a[i][3] = r1[9 * kb + 5 + tig];
                    sa[i] = (tig % 2 == 0) ? r0[9 * kb] : r1[9 * kb];
                }
            }
#pragma unroll
            for (u32 j = 0; j < 8; j++) {
                const u32* t = X + (wn + 8 * j + gid) * ROW_WORDS;
                u32 bf[2] = {t[8 * kb + tig], t[8 * kb + 4 + tig]};
                u32 sb = MX ? (t[16] >> (16 * kb)) & 0xFFFFu : t[16 + kb];
#pragma unroll
                for (u32 i = 0; i < 2; i++) mma_fp4<MX>(acc[i][j], a[i], bf, sa[i], sb);
            }
        }
        // The next stage's MXFP4 weights, fetched before these products, into the other buffer (read by no warp now:
        // every warp finished the stage before at the last barrier).
        if (MX && s + 1 < stages) store_w(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (u32 i = 0; i < 2; i++)
#pragma unroll
        for (u32 j = 0; j < 8; j++)
#pragma unroll
            for (u32 e = 0; e < 4; e++) {
                u32 r = row0 + wr + 16 * i + gid + (e >= 2 ? 8 : 0), t = token0 + wn + 8 * j + 2 * tig + e % 2;
                if (r < rows && t < n) out(r, t, acc[i][j][e] * col_scale[t]);
            }
}

#define FP4_KERNELS(NAME, MX)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) linear_fp4_##NAME(                                              \
        const u8* w, u64 first_row, u64 row_bytes, const u8* codes, const u8* scales, const float* col_scale,        \
        float* y, u32 cols, u32 n, u32 rows, u64 first_output, u64 row_step, u64 token_step, const float* bias,       \
        u32 affine, u32 has_bias, float scale) {                                                                      \
        fp4_tile<MX>(w, first_row, row_bytes, codes, scales, col_scale, cols, n, rows, blockIdx.y * TM,               \
                     blockIdx.x * TN, [&](u32 r, u32 t, float v) {                                                    \
                         if (affine) v = v * scale + (has_bias ? bias[r] : 0.0f);                                     \
                         y[first_output + (u64)r * row_step + (u64)t * token_step] = v;                               \
                     });                                                                                              \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) linear_fp4_moe_##NAME(                                          \
        const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes, const u32* runs, const u8* codes,                \
        const u8* scales, const float* col_scale, float* y, u64 ld, u32 cols, u32 rows, const float* expert_scales,   \
        u32 has_scales, u32 affine) {                                                                                 \
        u32 e = runs[3 * blockIdx.z], first = runs[3 * blockIdx.z + 1], m = runs[3 * blockIdx.z + 2];                 \
        if (blockIdx.x * TN >= m) return;                                                                             \
        float s = has_scales ? expert_scales[e] : 1.0f;                                                               \
        u32 ss = scale_stride(cols, (MX) ? 32 : 16);                                                                  \
        fp4_tile<MX>(w, (u64)e * expert_rows + row_offset, row_bytes, codes + (u64)first * (cols / 2),                \
                     scales + (u64)first * ss, col_scale + first, cols, m, rows, blockIdx.y * TM,           \
                     blockIdx.x * TN, [&](u32 r, u32 t, float v) {                                                    \
                         y[(u64)(first + t) * ld + r] = affine ? v * s + 0.0f : v;                                    \
                     });                                                                                              \
    }
FP4_KERNELS(nvfp4, false)
FP4_KERNELS(mxfp4, true)
