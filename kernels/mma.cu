// The fast mode's products for many tokens, on the tensor cores: weights and packed activations (llama.cpp's CPU arithmetic,
// tensmath's src/packing.rs) multiplied as 8-bit integers by mma.sync, which needs sm_80 (RTX 30 series) or
// later. `tools/build_cuda_kernels.sh` compiles this file for compute_80, once for each format, into
// `mma/<format>.ptx` (as linear.cu, whose header says how and why); the library loads a format's file with its
// other kernels, only where the driver accepts it, and computes these products exactly otherwise.
//
// THE RESULT IS DEFINED ELSEWHERE, AND THIS FILE MUST REPRODUCE IT BIT FOR BIT
//
// The fast mode's product is defined in tensmath's src/packed.rs (`product_reference`): per weight row and
// packed token, y starts at 0 and takes the blocks in order, each block's integer sums exact and its float
// step one fused multiply-add:
//
//   Q4_0, Q5_0, Q8_0, each block of 32:   I = sum w*a  (w = q - 8, q - 16, q)      y = fma(dw * da, I, y)
//   Q4_1, Q5_1, each block of 32:         I = sum q*a  (q the code)                y = fma(dw * da, I, fma(mw, sa, y))
//                                         (Q8_1 packing: sa the packed block's sum)
//   MXFP4, IQ4_NL, each block of 32:      the same as Q4_0 with w a table value
//   Q2_0, each half of a block of 64:     the same as Q4_0 with w = q - 1 and dw the block's scale for both halves
//   NVFP4, each sub-block of 16:          the same per 16 values with w a table value, dw ue4m3_half(d[s]), and
//                                         da the scale of the packed block of 32 that holds the sub-block
//   Q4_K, Q5_K, each block of 256:        I = sum over sub-blocks of 32: sc * sum q*a
//                                         M = sum over sub-blocks of 32: m * sum a  y = fma(da, fma(d, I, -(dmin * M)), y)
//   Q6_K, each block of 256:              I = sum over sub-blocks of 16: sc * sum (q - 32)*a
//   Q3_K, each block of 256:              I = sum over sub-blocks of 16: (sc - 32) * sum w*a  (w = q, or q - 4)
//   IQ4_XS, each block of 256:            I = sum over sub-blocks of 32: (ls - 32) * sum w*a  (w a table value)
//   Q2_K, each block of 256:              I = sum over sub-blocks of 16: sc * sum q*a
//                                         M = sum over sub-blocks of 16: m * sum a  y = fma(da, fma(d, I, -(dmin * M)), y)
//                                                                                   y = fma(d * da, I, y)
//
// Integer sums are the same in any order, so the tensor cores may add the products within a block as they
// like; the float steps are taken here in block order, so each result is the CPU's.
// `tensmath::ops::cuda::tests::tensor_core_products_are_the_cpus` demands it for every format.
//
//   weights -unpack-> int8 tile (Q4_0, Q5_0, Q8_0, Q6_K: the signed w; Q4_K, Q5_K: the codes q),
//                     and each row's scales                                              -+
//   packed activations -> int8 tile, each token's scales (and, for Q4_K and Q5_K, the sums of 32) -+
//                     mma.sync: exact integer sums of 32 (16 for Q6_K and NVFP4) <-----------------+
//                     then per block, in order: the float step above
//
// ORDER OF THE BLOCKS. The grid's x is the tokens and y the rows, so that the blocks of one row tile start
// together and read its weights from memory once, then from the L2 cache. With rows first, every token tile
// was a pass over the whole matrix, and a matrix larger than the cache (Llama-3.1-8B's gate and up, 66 MB) was
// read from memory once per 64 tokens.
//
// LAYOUT OF A LAUNCH. A block computes TILE_M = 64 weight rows by TN tokens, a warp to each 32 rows by 32
// tokens (2 x 4 tensor-core tiles of 16 by 8): TN = 64 (4 warps; linear_mma_<format> and the experts' kernel)
// or 128 (8 warps; linear_mma_wide_<format>, for 128 tokens or more, which loads and unpacks each tile of
// weights once for twice the tokens). It walks the columns CHUNK = 128 at a time (a K format's block of 256
// in two halves): the chunk's weights are unpacked into `wt` by the first 128 threads, two to a row, its
// packed activations copied into `xt` (shared memory, rows padded so that ldmatrix meets no bank conflict),
// and each warp multiplies its rows by its tokens 32 columns at a time. While a chunk is multiplied, every
// thread already reads its share of the next one from global memory into registers.
//
// Measured and dropped (Llama-3.1-8B's 512-token prompt, 2026-11-16): reading a row's chunk in 16-byte pieces
// that consecutive threads take (as many cache lookups, and slower unpacking: 119 -> 145 ms); two register
// buffers of weights, two chunks ahead (registers spill: 116 -> 129 ms); prefetching into L2 two or four chunks
// ahead (1 to 5% on large matrices, 7% slower on small ones); the sub-block scales read a word per row (no
// change); 3 or 2 blocks to a multiprocessor for the experts' kernel (no spills at 168 registers, no faster).
//
// linear_mma_moe_<format>(w, expert_rows, row_offset, row_bytes, runs, qs, dq, y, ld, cols, rows, scales,
//                         has_scales, affine)
//     The same products for the experts of a mixture, all in one launch: run z of `runs` (expert e, first,
//     m: three u32) multiplies rows row_offset .. row_offset + rows of expert e (whose rows start at e *
//     expert_rows) with packed rows first .. first + m, and writes them token by token, y[(first + t) * ld +
//     r], as v * scales[e] + 0 when `affine` (finish's step, with a scale of 1 without `has_scales`). Grid
//     (ceil(largest m / 64), ceil(rows / 64), runs); a block past its run's tokens does nothing.
//
// linear_mma_<format>(w, first_row, row_bytes, qs, dq, y, cols, n, rows, first_output, row_step, token_step,
//                     bias, affine, has_bias, scale)
//     y[first_output + r * row_step + t * token_step] = v, or v * scale + b when `affine` (b = bias[r], or 0
//     without `has_bias`: finish's step), where v = the fast product of weight row first_row + r with packed
//     token t, for r < rows, t < n. With steps (n, 1) that is the layout of linear_<format>, which `finish`
//     then lays out; with steps (1, a token's row length) a token's values lie together and no `finish` is
//     needed. `qs`, `dq`: n packed rows of `cols` values (Q8_0 for Q4_0, Q5_0 and Q8_0 weights, Q8_K for the
//     K formats). Grid (ceil(n / 64), ceil(rows / 64)), blocks of 128 threads; cols whole blocks of the
//     format (32 values, or 256 for the K formats), so that the last chunk of a row may hold fewer than 128.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#include "iq.cuh"

#define TILE_M 64
// The weight rows of a block of linear_mma_wide_<format>: 128 for Q4_K and Q5_K, where every one of its 256 threads then
// reads and unpacks weights, two to a row, and each warp takes 64 rows by 32 tokens; 64 (and two blocks a
// multiprocessor) for the others. Timed (tensmath-cuda's time_tensor_core_tiles, 8 shapes of Llama-3.1-8B, Phi-4-mini
// and gemma-4-E2B at 512, 1,024 and 2,048 tokens, RTX 5060 Ti), the wide kernel's time with 128 rows against 64: Q5_K
// 0.886, Q4_K 0.967, Q8_0 1.004, IQ4_NL and Q3_K 1.04, Q5_0, Q6_K, Q2_K and IQ4_XS 1.05 to 1.07, Q4_0 1.08, MXFP4 1.14.
// fast.rs's wide_rows must say the same.
#define WIDE_ROWS_q4_k 128
#define WIDE_ROWS_q5_k 128
#define WIDE_ROWS_q4_0 64
#define WIDE_ROWS_q5_0 64
#define WIDE_ROWS_q2_0 64
#define WIDE_ROWS_q4_1 64
#define WIDE_ROWS_q5_1 64
#define WIDE_ROWS_q8_0 64
#define WIDE_ROWS_q6_k 64
#define WIDE_ROWS_q3_k 64
#define WIDE_ROWS_iq4_xs 64
#define WIDE_ROWS_iq4_nl 64
#define WIDE_ROWS_q2_k 64
#define WIDE_ROWS_iq2_xxs 64
#define WIDE_ROWS_iq2_xs 64
#define WIDE_ROWS_iq2_s 64
#define WIDE_ROWS_iq3_xxs 64
#define WIDE_ROWS_iq3_s 64
#define WIDE_ROWS_iq1_s 64
#define WIDE_ROWS_iq1_m 64
#define WIDE_ROWS_tq1_0 64
#define WIDE_ROWS_tq2_0 64
#define WIDE_ROWS_mxfp4 64
#define WIDE_ROWS_nvfp4 64
#define WIDE_ROWS(FORMAT) WIDE_ROWS_##FORMAT
// The blocks of 128 threads a multiprocessor holds for linear_mma_<format> and linear_mma_moe_<format> (the bound that
// sets their registers: 128 a thread for 4, 168 for 3). 3 for Q6_K, Q3_K and Q8_0, whose unpacking holds the most words
// across the tensor-core products: at 4 the products waited on their own fragments and the accumulators spilled.
// DECISION (2026-12-11, time_tensor_core_tiles, 5 shapes of Llama-3.1-8B and Phi-4-mini at 448 and 2,048 tokens, two
// alternating rounds on the RTX 5060 Ti): the narrow kernel's time at 3 against 4 Q6_K 0.93, Q3_K 0.92, Q8_0 0.98; Q5_K
// 0.99 (within the rounds' 2% noise), Q2_K 1.02, Q4_0 1.03, IQ4_XS 1.03, Q4_K 1.04, Q5_0 1.05, IQ4_NL 1.05, MXFP4 1.08
// (one round), so 4 for those. The wide kernel's two blocks of 256 as they were: one (255 registers) was 15 to 19%
// slower for Q6_K and Q3_K.
#define NARROW_BLOCKS_q4_0 4
#define NARROW_BLOCKS_q5_0 4
#define NARROW_BLOCKS_q8_0 3
#define NARROW_BLOCKS_q2_0 4
#define NARROW_BLOCKS_q4_1 4
#define NARROW_BLOCKS_q5_1 4
#define NARROW_BLOCKS_q4_k 4
#define NARROW_BLOCKS_q5_k 4
#define NARROW_BLOCKS_q6_k 3
#define NARROW_BLOCKS_q3_k 3
#define NARROW_BLOCKS_iq4_xs 4
#define NARROW_BLOCKS_iq4_nl 4
#define NARROW_BLOCKS_q2_k 4
#define NARROW_BLOCKS_iq2_xxs 4
#define NARROW_BLOCKS_iq2_xs 4
#define NARROW_BLOCKS_iq2_s 4
#define NARROW_BLOCKS_iq3_xxs 4
#define NARROW_BLOCKS_iq3_s 4
#define NARROW_BLOCKS_iq1_s 4
#define NARROW_BLOCKS_iq1_m 4
#define NARROW_BLOCKS_tq1_0 4
#define NARROW_BLOCKS_tq2_0 4
#define NARROW_BLOCKS_mxfp4 4
#define NARROW_BLOCKS_nvfp4 4
#define NARROW_BLOCKS(FORMAT) NARROW_BLOCKS_##FORMAT
#define CHUNK 128
#define STRIDE (CHUNK + 16)
// The most words of weights a thread reads for one chunk (Q5_K: 4 of header, 8 of codes, 8 of fifth bits).
#define WORDS 20

static __device__ __forceinline__ u32 le16(const u8* p) { return (u32)p[0] | ((u32)p[1] << 8); }
// A 16-bit load from an even address.
static __device__ __forceinline__ u32 ld16(const u8* p) { return (u32)*(const u16*)p; }

static __device__ __forceinline__ float half_to_float(u32 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"((u16)h));
    return x;
}

// An int as float, rounded to nearest even (Rust's `as f32`).
static __device__ __forceinline__ float int_to_float(int i) {
    float x;
    asm("cvt.rn.f32.s32 %0, %1;" : "=f"(x) : "r"(i));
    return x;
}

// An int of magnitude below 2^22 as float, exactly, without the conversion unit (slow on most GPUs): the bits
// 0x4B400000 + i are the float 1.5 * 2^23 + i, and the subtraction of 1.5 * 2^23 is exact.
#define FLOAT_BIAS 0x4B400000
static __device__ __forceinline__ float small_int_to_float(int i) {
    float x;
    asm("mov.b32 %0, %1;" : "=f"(x) : "r"(FLOAT_BIAS + i));
    return x - 12582912.0f;
}
// The same for a sum the tensor cores started from FLOAT_BIAS (biased = FLOAT_BIAS + i), which saves the addition.
static __device__ __forceinline__ float biased_int_to_float(int biased) {
    return __int_as_float(biased) - 12582912.0f;
}

static __device__ __forceinline__ int dp4a(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// The four bits of `bits` as the bit 4 of four bytes (byte t gets bit t).
static __device__ __forceinline__ u32 spread4(u32 bits) {
    return ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) | ((bits & 8u) << 25);
}

// Four codes q (bytes, each below 128 + offset) as the four signed bytes q - offset, OFFSET80 = 0x80 - offset
// in every byte: q + 0x80 - offset stays inside its byte, and flipping its top bit subtracts 0x80.
static __device__ __forceinline__ u32 minus(u32 q, u32 offset80) { return (q + offset80) ^ 0x80808080u; }

// kquants::scale_min_k4: the 6-bit scale and minimum of sub-block j (0..8), packed in 12 bytes.
static __device__ __forceinline__ void scale_min_k4(u32 j, const u8* q, u32* scale, u32* minimum) {
    if (j < 4) {
        *scale = q[j] & 63u;
        *minimum = q[j + 4] & 63u;
    } else {
        *scale = (q[j + 4] & 15u) | ((u32)(q[j - 4] >> 6) << 4);
        *minimum = (u32)(q[j + 4] >> 4) | ((u32)(q[j] >> 6) << 4);
    }
}

// scale_min_k4 with the 12 bytes in three words (byte x in bits 8 (x % 4) of word x / 4). Taken from an array
// at a sub-block j known only at run time, they went through local memory (Nsight: 20 MB of local loads in one
// launch of Llama-3.1-8B's products); here every byte is picked out of the registers.
static __device__ __forceinline__ u32 byte_of(u32 w0, u32 w1, u32 w2, u32 x) {
    u32 w = x < 4 ? w0 : (x < 8 ? w1 : w2);
    return (w >> (8 * (x % 4))) & 255u;
}
static __device__ __forceinline__ void scale_min_k4_words(u32 j, u32 w0, u32 w1, u32 w2, u32* scale,
                                                          u32* minimum) {
    if (j < 4) {
        *scale = byte_of(w0, w1, w2, j) & 63u;
        *minimum = byte_of(w0, w1, w2, j + 4) & 63u;
    } else {
        u32 hi = byte_of(w0, w1, w2, j + 4);
        *scale = (hi & 15u) | ((byte_of(w0, w1, w2, j - 4) >> 6) << 4);
        *minimum = (hi >> 4) | ((byte_of(w0, w1, w2, j) >> 6) << 4);
    }
}

// N words of the bytes from p, which is 2-byte aligned. When p is not 4-byte aligned this reads the 2 bytes
// before it, which belong to the same matrix (its start is aligned, so p is never its first byte), and
// nothing after p + 4 N.
template <u32 N>
static __device__ __forceinline__ void words_at(const u8* p, u32* out) {
    if (((u64)p & 3u) == 0) {
#pragma unroll
        for (u32 k = 0; k < N; k++) out[k] = ((const u32*)p)[k];
    } else {
        const u32* a = (const u32*)(p - 2);
        u32 prev = a[0];
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            u32 next = k + 1 < N ? a[k + 1] : le16(p + 4 * N - 2);
            out[k] = (prev >> 16) | (next << 16);
            prev = next;
        }
    }
}

// The bytes p .. p + BYTES (p 2-byte aligned, BYTES even) as little-endian words, v[0 .. ceil(BYTES / 4)), the
// last word's missing half zero. When p is not 4-byte aligned it reads the 2 bytes before p, which belong to the
// same matrix (its start is aligned, so p is never its first byte); it never reads past p + BYTES.
template <u32 BYTES>
static __device__ __forceinline__ void bytes_at(const u8* p, u32* v) {
    const u32 words = BYTES / 4, half = BYTES % 4;
    if (((u64)p & 3u) == 0) {
#pragma unroll
        for (u32 k = 0; k < words; k++) v[k] = ((const u32*)p)[k];
        if (half) v[words] = le16(p + 4 * words);
    } else {
        const u32* a = (const u32*)(p - 2);
        u32 prev = a[0];
#pragma unroll
        for (u32 k = 0; k < words; k++) {
            u32 next = (k + 1 < words || half) ? a[k + 1] : le16(p + 4 * k + 2);
            v[k] = (prev >> 16) | (next << 16);
            prev = next;
        }
        if (half) v[words] = prev >> 16;
    }
}

// bytes_at for a whole number of words, read 16 bytes at a time where p is 4-byte aligned. A warp's threads
// each read their own part of their own row, so every load instruction looks up 32 places in the cache
// whatever its size, and those lookups were half of the kernel's time (2026-11-13: 18 loads of 4 bytes for a
// part of Q8_0, and 447 us for 8192 x 2048 with 512 tokens, of which 242 went when nothing was read). The
// loads cover the 16-byte lines from the one that holds p's first byte on: up to 12 bytes before p, which
// are the matrix's own (its first byte starts a line), and up to 15 after p + BYTES, which are the matrix's
// or the 16 spare bytes kept after it (`GpuWeights::upload`).
template <u32 BYTES>
static __device__ __forceinline__ void bytes_wide(const u8* p, u32* v) {
    static_assert(BYTES % 4 == 0, "whole words");
    if (((u64)p & 3u) != 0) {
        bytes_at<BYTES>(p, v);
        return;
    }
    constexpr u32 words = BYTES / 4, lines = (words + 3 + 3) / 4;
    // The word of its line that p starts at.
    u32 o = ((u32)(u64)p & 15u) >> 2;
    const uint4* a = (const uint4*)(p - 4 * o);
    u32 wd[4 * lines + 4];
#pragma unroll
    for (u32 l = 0; l < lines; l++) {
        uint4 q = a[l];
        wd[4 * l] = q.x, wd[4 * l + 1] = q.y, wd[4 * l + 2] = q.z, wd[4 * l + 3] = q.w;
    }
#pragma unroll
    for (u32 k = 0; k < words; k++) {
        u32 even = (o & 2u) ? wd[k + 2] : wd[k], odd = (o & 2u) ? wd[k + 3] : wd[k + 1];
        v[k] = (o & 1u) ? odd : even;
    }
}

// words_at, read 16 bytes at a time (see bytes_wide): N words of the bytes from p, which is 2-byte aligned,
// out of the 16-byte lines from the one that holds p's first byte on. The words wanted start `shift` words
// into those, and 2 bytes further where p is not 4-byte aligned.
template <u32 N>
static __device__ __forceinline__ void words_wide(const u8* p, u32* out) {
    constexpr u32 lines = (14 + 4 * N + 15) / 16;
    u32 o = (u32)(u64)p & 15u, shift = o >> 2;
    bool half = o & 2u;
    const uint4* a = (const uint4*)(p - o);
    u32 wd[4 * lines + 4];
#pragma unroll
    for (u32 l = 0; l < lines; l++) {
        uint4 q = a[l];
        wd[4 * l] = q.x, wd[4 * l + 1] = q.y, wd[4 * l + 2] = q.z, wd[4 * l + 3] = q.w;
    }
#pragma unroll
    for (u32 k = 4 * lines; k < 4 * lines + 4; k++) wd[k] = 0;
    // u[k] = word shift + k of the lines; the words wanted are those, or the upper half of each with the lower
    // half of the next.
    u32 u[N + 1];
#pragma unroll
    for (u32 k = 0; k <= N; k++) {
        u32 even = (shift & 2u) ? wd[k + 2] : wd[k], odd = (shift & 2u) ? wd[k + 3] : wd[k + 1];
        u[k] = (shift & 1u) ? odd : even;
    }
#pragma unroll
    for (u32 k = 0; k < N; k++) out[k] = half ? ((u[k] >> 16) | (u[k + 1] << 16)) : u[k];
}

// The weight side of a chunk, the same whatever the tile's tokens, for M rows (TILE_M, or 128 for the wide kernel).
template <u32 M>
struct TilesM {
    // The chunk's weights (signed values, or a K format's codes).
    signed char wt[M][STRIDE];
    // Per weight row: Q4_0, Q5_0, Q8_0 the scales of the chunk's 4 blocks; Q4_K, Q5_K d and dmin; Q6_K d.
    float wd[M][4];
    // Q4_K, Q5_K: the block's 8 sub-block scales and minimums (each half writes its 4). Q6_K: the half's 8
    // sub-block scales (int8).
    u8 sc[M][8];
    // Q4_K, Q5_K: the block's 8 minimums. Q2_K: the block's 16 minimums, each half writing its 8 (the product with the
    // activations' sums is taken once a block, at its end). Q4_1, Q5_1: the minimums of the chunk's 4 blocks, as
    // floats.
    u8 mw[M][16];
};
using Tiles = TilesM<TILE_M>;

// The token side, TN tokens (64 or 128: the kernels' two widths).
template <u32 TN>
struct XTiles {
    // The chunk's packed activations.
    signed char xt[TN][STRIDE];
    // Per token: Q8_0 packing the scales of the chunk's 4 blocks; Q8_K the block's scale in xd[0].
    float xd[4][TN];
    // Q4_K, Q5_K: the sums of the block's 8 sub-blocks of packed activations, low byte (0..255) and high
    // byte (signed), for the minimums' product on the tensor cores. Q8_1 (Q4_1, Q5_1): the chunk's 4 block sums
    // `s`, as floats, in xlo.
    u8 xlo[TN][16];
    signed char xhi[TN][16];
};

// ---- the weights of one chunk, per format -----------------------------------------------------------------
//
// Two threads per weight row (part p = 0, 1). fetch_<format> reads the part's bytes of chunk c into `v`;
// store_<format> unpacks them into the tiles (row r). A row past the matrix stores zeros (store_zero_row).

// Q4_0, Q5_0 and Q8_0 rows may end inside a chunk: the last chunk of a row has nb of its 4 blocks (1 to 3),
// and a part with only its first block reads that block's bytes alone; a part with none reads nothing. Its
// missing words are zeros, whose decoded scales are 0, and the tensor cores skip those blocks.
#define FETCH_LEGACY(PART, BLOCK)                                                                     \
    _Pragma("unroll") for (u32 k = 0; k < WORDS; k++) v[k] = 0;                                     \
    u32 valid = nb > 2 * p ? min(nb - 2 * p, 2u) : 0u;                                              \
    if (valid == 2) {                                                                               \
        bytes_wide<PART>(b, v);                                                                     \
    } else if (valid == 1) {                                                                        \
        bytes_at<BLOCK>(b, v);                                                                      \
    }

// Q8_0: chunk c is blocks 4 c .. 4 c + 3 of 34 bytes (an f16 scale, 32 int8); part p takes blocks 2 p and
// 2 p + 1, bytes 68 p .. 68 p + 68 of the chunk.
static __device__ __forceinline__ void fetch_q8_0(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 136ull * c + 68 * p;
    FETCH_LEGACY(68, 34)
}
template <u32 M> static __device__ __forceinline__ void store_q8_0(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale in bytes 0..2, values in 2..34; block 2 p + 1: scale in 34..36, values in 36..68.
    uint4 a0, a1, b0, b1;
    u32 q[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) q[k] = (v[k] >> 16) | (v[k + 1] << 16);
    a0 = make_uint4(q[0], q[1], q[2], q[3]);
    a1 = make_uint4(q[4], q[5], q[6], q[7]);
    b0 = make_uint4(v[9], v[10], v[11], v[12]);
    b1 = make_uint4(v[13], v[14], v[15], v[16]);
    *(uint4*)&t.wt[r][64 * p] = a0;
    *(uint4*)&t.wt[r][64 * p + 16] = a1;
    *(uint4*)&t.wt[r][64 * p + 32] = b0;
    *(uint4*)&t.wt[r][64 * p + 48] = b1;
    t.wd[r][2 * p] = half_to_float(v[0] & 0xFFFFu);
    t.wd[r][2 * p + 1] = half_to_float(v[8] >> 16);
}

// Q4_0: blocks of 18 bytes; part p takes bytes 36 p .. 36 p + 36 of the chunk's 72. Value i < 16 of a block
// is the low nibble of code byte i, value 16 + i the high nibble, each minus 8.
static __device__ __forceinline__ void fetch_q4_0(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 72ull * c + 36 * p;
    FETCH_LEGACY(36, 18)
}
template <u32 M> static __device__ __forceinline__ void store_q4_0(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale in bytes 0..2, codes in 2..18; block 2 p + 1: scale in 18..20, codes in 20..36.
    u32 q0[4], q1[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        q0[k] = (v[k] >> 16) | (v[k + 1] << 16);
        q1[k] = v[5 + k];
    }
    const u32 o = 0x78787878u;
    *(uint4*)&t.wt[r][64 * p] = make_uint4(minus(q0[0] & 0x0F0F0F0Fu, o), minus(q0[1] & 0x0F0F0F0Fu, o),
                                           minus(q0[2] & 0x0F0F0F0Fu, o), minus(q0[3] & 0x0F0F0F0Fu, o));
    *(uint4*)&t.wt[r][64 * p + 16] =
        make_uint4(minus((q0[0] >> 4) & 0x0F0F0F0Fu, o), minus((q0[1] >> 4) & 0x0F0F0F0Fu, o),
                   minus((q0[2] >> 4) & 0x0F0F0F0Fu, o), minus((q0[3] >> 4) & 0x0F0F0F0Fu, o));
    *(uint4*)&t.wt[r][64 * p + 32] = make_uint4(minus(q1[0] & 0x0F0F0F0Fu, o), minus(q1[1] & 0x0F0F0F0Fu, o),
                                                minus(q1[2] & 0x0F0F0F0Fu, o), minus(q1[3] & 0x0F0F0F0Fu, o));
    *(uint4*)&t.wt[r][64 * p + 48] =
        make_uint4(minus((q1[0] >> 4) & 0x0F0F0F0Fu, o), minus((q1[1] >> 4) & 0x0F0F0F0Fu, o),
                   minus((q1[2] >> 4) & 0x0F0F0F0Fu, o), minus((q1[3] >> 4) & 0x0F0F0F0Fu, o));
    t.wd[r][2 * p] = half_to_float(v[0] & 0xFFFFu);
    t.wd[r][2 * p + 1] = half_to_float(v[4] >> 16);
}

// Q2_0: blocks of 64 values in 18 bytes (an f16 scale, 16 code bytes, value j in bits 2 (j % 4) of byte j / 4), each value
// the code less 1; a chunk is two blocks, part p block p: two of the tile's blocks of 32, with the same scale. A row's last
// chunk may have one block (nb 2).
static __device__ __forceinline__ void fetch_q2_0(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 36ull * c + 18 * p;
    _Pragma("unroll") for (u32 k = 0; k < WORDS; k++) v[k] = 0;
    if (nb > 2 * p) bytes_at<18>(b, v);
}
// Byte `i` of `codes`, four 2-bit codes, as four signed bytes, each the code less 1 (linear.cu's q2_0_bytes).
static __device__ __forceinline__ u32 q2_0_bytes(u32 codes, u32 i) {
    u32 v = (codes >> (8 * i)) & 255u;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    return (v + 0x7F7F7F7Fu) ^ 0x80808080u;
}
template <u32 M> static __device__ __forceinline__ void store_q2_0(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        u32 q = (v[k] >> 16) | (v[k + 1] << 16);
        *(uint4*)&t.wt[r][64 * p + 16 * k] =
            make_uint4(q2_0_bytes(q, 0), q2_0_bytes(q, 1), q2_0_bytes(q, 2), q2_0_bytes(q, 3));
    }
    t.wd[r][2 * p] = t.wd[r][2 * p + 1] = half_to_float(v[0] & 0xFFFFu);
}

// MXFP4: blocks of 17 bytes (an E8M0 scale, 16 code bytes); part p takes bytes 34 p .. 34 p + 34 of the
// chunk's 68. Blocks start at any byte, so the part is read as the ten aligned words around it, shifted into
// place: up to 6 bytes past it, which are the matrix's or the 16 spare bytes after it. A part whose blocks
// are past the row's end reads bytes that are not used (the tensor cores skip those blocks). Value i < 16 is
// the KVALUES_FP4 value of the low nibble of code byte i, value 16 + i of the high nibble; the scale is
// e8m0_half(e).
static __device__ __forceinline__ u32 mxfp4_bytes(u32 q) {
    u32 t = q & 0x07070707u;
    u32 x = t | (t >> 4);
    u32 sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    u32 pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    u32 neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    u32 m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (pos & ~m) | (neg & m);
}
static __device__ __forceinline__ float e8m0_half(u32 e) {
    return __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
}
static __device__ __forceinline__ void fetch_mxfp4(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
#pragma unroll
    for (u32 k = 0; k < WORDS; k++) v[k] = 0;
    if (nb <= 2 * p) return;
    u64 at = (u64)(row + 68ull * c + 34 * p);
    const u32* aligned = (const u32*)(at & ~3ull);
    u32 shift = 8 * (u32)(at & 3), raw[10];
#pragma unroll
    for (u32 k = 0; k < 10; k++) raw[k] = aligned[k];
#pragma unroll
    for (u32 k = 0; k < 9; k++) v[k] = __funnelshift_r(raw[k], raw[k + 1], shift);
}
template <u32 M> static __device__ __forceinline__ void store_mxfp4(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale in byte 0, codes in 1..17; block 2 p + 1: scale in byte 17, codes in 18..34.
    u32 q0[4], q1[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        q0[k] = (v[k] >> 8) | (v[k + 1] << 24);
        q1[k] = (v[4 + k] >> 16) | (v[5 + k] << 16);
    }
    const u32 m = 0x0F0F0F0Fu;
    *(uint4*)&t.wt[r][64 * p] =
        make_uint4(mxfp4_bytes(q0[0] & m), mxfp4_bytes(q0[1] & m), mxfp4_bytes(q0[2] & m), mxfp4_bytes(q0[3] & m));
    *(uint4*)&t.wt[r][64 * p + 16] = make_uint4(mxfp4_bytes((q0[0] >> 4) & m), mxfp4_bytes((q0[1] >> 4) & m),
                                                mxfp4_bytes((q0[2] >> 4) & m), mxfp4_bytes((q0[3] >> 4) & m));
    *(uint4*)&t.wt[r][64 * p + 32] =
        make_uint4(mxfp4_bytes(q1[0] & m), mxfp4_bytes(q1[1] & m), mxfp4_bytes(q1[2] & m), mxfp4_bytes(q1[3] & m));
    *(uint4*)&t.wt[r][64 * p + 48] = make_uint4(mxfp4_bytes((q1[0] >> 4) & m), mxfp4_bytes((q1[1] >> 4) & m),
                                                mxfp4_bytes((q1[2] >> 4) & m), mxfp4_bytes((q1[3] >> 4) & m));
    t.wd[r][2 * p] = e8m0_half(v[0] & 255u);
    t.wd[r][2 * p + 1] = e8m0_half((v[4] >> 8) & 255u);
}

// NVFP4: blocks of 64 values in 36 bytes (four UE4M3 scale bytes, then eight code bytes for each sub-block of 16, whose
// low nibbles are its values 0..8 and high nibbles 8..16); a chunk is two blocks, part p takes block p, nine words
// (rows are whole words: 36 bytes a block). Values are KVALUES_FP4 entries; the chunk's eight sub-block scales are
// converted once as they are stored (ue4m3_half: m * 2^-10 for exponent 0, else (8 + m) * 2^(e - 11), 0 for the bytes
// 0 and 0x7F; exact), sub-blocks 0..4 into wd[r] and 4..8 into mw[r] read as four floats (nvfp4_scales), which no
// other use of the tiles has for NVFP4.
static __device__ __forceinline__ float ue4m3_half(u32 x) {
    u32 e = (x >> 3) & 15u, m = x & 7u;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    return e == 0u ? (float)m * 0.0009765625f : (float)(8u + m) * __uint_as_float((e + 116u) << 23);
}
static __device__ __forceinline__ void fetch_nvfp4(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
#pragma unroll
    for (u32 k = 0; k < WORDS; k++) v[k] = 0;
    if (nb <= 2 * p) return;
    const u32* b = (const u32*)(row + 72ull * c + 36 * p);
#pragma unroll
    for (u32 k = 0; k < 9; k++) v[k] = b[k];
}
// The float scales of row r's sub-block s (0..8) of the chunk: wd[r] holds 0..4, mw[r] 4..8.
template <u32 M> static __device__ __forceinline__ float* nvfp4_scales(TilesM<M>& t, u32 r, u32 s) {
    return s < 4 ? &t.wd[r][s] : (float*)&t.mw[r][4 * (s - 4)];
}
template <u32 M> static __device__ __forceinline__ void store_nvfp4(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    const u32 m = 0x0F0F0F0Fu;
#pragma unroll
    for (u32 s = 0; s < 4; s++) {
        u32 x0 = v[1 + 2 * s], x1 = v[2 + 2 * s];
        *(uint4*)&t.wt[r][64 * p + 16 * s] =
            make_uint4(mxfp4_bytes(x0 & m), mxfp4_bytes(x1 & m), mxfp4_bytes((x0 >> 4) & m), mxfp4_bytes((x1 >> 4) & m));
        *nvfp4_scales(t, r, 4 * p + s) = ue4m3_half((v[0] >> (8 * s)) & 255u);
    }
}

// Q5_0: blocks of 22 bytes (an f16 scale, the 32 fifth bits, 16 code bytes); part p takes bytes 44 p .. 44 p
// + 44 of the chunk's 88. Value i < 16 is the low nibble of code byte i with bit i, value 16 + i the high
// nibble with bit 16 + i, each minus 16.
static __device__ __forceinline__ void fetch_q5_0(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 88ull * c + 44 * p;
    FETCH_LEGACY(44, 22)
}
template <u32 M> static __device__ __forceinline__ void store_q5_0_block(TilesM<M>& t, u32 r, u32 at, u32 qh, const u32* q) {
    const u32 o = 0x70707070u;
    u32 lo[4], hi[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        lo[k] = minus((q[k] & 0x0F0F0F0Fu) | spread4((qh >> (4 * k)) & 15u), o);
        hi[k] = minus(((q[k] >> 4) & 0x0F0F0F0Fu) | spread4((qh >> (16 + 4 * k)) & 15u), o);
    }
    *(uint4*)&t.wt[r][at] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *(uint4*)&t.wt[r][at + 16] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}
template <u32 M> static __device__ __forceinline__ void store_q5_0(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale 0..2, fifth bits 2..6, codes 6..22; block 2 p + 1: scale 22..24, bits 24..28, codes 28..44.
    u32 q0[4], q1[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        q0[k] = (v[k + 1] >> 16) | (v[k + 2] << 16);
        q1[k] = v[7 + k];
    }
    store_q5_0_block(t, r, 64 * p, (v[0] >> 16) | (v[1] << 16), q0);
    store_q5_0_block(t, r, 64 * p + 32, v[6], q1);
    t.wd[r][2 * p] = half_to_float(v[0] & 0xFFFFu);
    t.wd[r][2 * p + 1] = half_to_float(v[5] >> 16);
}

// Q4_1: blocks of 20 bytes (an f16 scale, an f16 minimum, 16 code bytes); part p takes bytes 40 p .. 40 p + 40 of the
// chunk's 80. Value i < 16 is the low nibble of code byte i, value 16 + i the high nibble: the codes as they are
// (below 16, so the signed bytes the tensor cores read hold them), the minimum kept apart (`TilesM::mw`, as floats).
static __device__ __forceinline__ void fetch_q4_1(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 80ull * c + 40 * p;
    FETCH_LEGACY(40, 20)
}
template <u32 M> static __device__ __forceinline__ void store_q4_1(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale and minimum in word 0, codes in words 1..5; block 2 p + 1: word 5, codes in words 6..10.
#pragma unroll
    for (u32 h = 0; h < 2; h++) {
        const u32* q = v + 5 * h + 1;
        u32 at = 64 * p + 32 * h;
        *(uint4*)&t.wt[r][at] =
            make_uint4(q[0] & 0x0F0F0F0Fu, q[1] & 0x0F0F0F0Fu, q[2] & 0x0F0F0F0Fu, q[3] & 0x0F0F0F0Fu);
        *(uint4*)&t.wt[r][at + 16] = make_uint4((q[0] >> 4) & 0x0F0F0F0Fu, (q[1] >> 4) & 0x0F0F0F0Fu,
                                                (q[2] >> 4) & 0x0F0F0F0Fu, (q[3] >> 4) & 0x0F0F0F0Fu);
        t.wd[r][2 * p + h] = half_to_float(v[5 * h] & 0xFFFFu);
        *(float*)&t.mw[r][4 * (2 * p + h)] = half_to_float(v[5 * h] >> 16);
    }
}

// Q5_1: blocks of 24 bytes (an f16 scale, an f16 minimum, the 32 fifth bits, 16 code bytes); part p takes bytes 48 p
// .. 48 p + 48 of the chunk's 96. Value i < 16 is the low nibble of code byte i with bit i, value 16 + i the high
// nibble with bit 16 + i: the codes as they are (below 32), the minimum kept apart as for Q4_1.
static __device__ __forceinline__ void fetch_q5_1(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 96ull * c + 48 * p;
    FETCH_LEGACY(48, 24)
}
template <u32 M> static __device__ __forceinline__ void store_q5_1(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    // Block 2 p: scale and minimum in word 0, fifth bits in word 1, codes in words 2..6; block 2 p + 1: words 6..12.
#pragma unroll
    for (u32 h = 0; h < 2; h++) {
        const u32* q = v + 6 * h + 2;
        u32 qh = v[6 * h + 1], at = 64 * p + 32 * h;
        u32 lo[4], hi[4];
#pragma unroll
        for (u32 k = 0; k < 4; k++) {
            lo[k] = (q[k] & 0x0F0F0F0Fu) | spread4((qh >> (4 * k)) & 15u);
            hi[k] = ((q[k] >> 4) & 0x0F0F0F0Fu) | spread4((qh >> (16 + 4 * k)) & 15u);
        }
        *(uint4*)&t.wt[r][at] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *(uint4*)&t.wt[r][at + 16] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        t.wd[r][2 * p + h] = half_to_float(v[6 * h] & 0xFFFFu);
        *(float*)&t.mw[r][4 * (2 * p + h)] = half_to_float(v[6 * h] >> 16);
    }
}

// Q4_K: chunk c is half h = c % 2 of block c / 2 (144 bytes, 16-byte aligned): d, dmin, 12 bytes of scales
// and minimums, 128 code bytes. Code bytes 32 j .. 32 j + 32 hold sub-block 2 j (low nibbles) and 2 j + 1
// (high nibbles); part p takes j = 2 h + p. Q5_K is the same with code bytes at 48 and the fifth bit of
// value l of sub-block s in bit s of qh byte l (bytes 16 .. 48).
#define DEFINE_K4(FORMAT, BYTES, CODES, FIFTH)                                                                \
    static __device__ __forceinline__ void fetch_##FORMAT(const u8* row, u32 c, u32 p, u32, u32* v) {        \
        const u8* b = row + (u64)(BYTES) * (c / 2);                                                           \
        u32 j = 2 * (c % 2) + p;                                                                              \
        uint4 head = *(const uint4*)b;                                                                        \
        uint4 c0 = *(const uint4*)(b + (CODES) + 32 * j), c1 = *(const uint4*)(b + (CODES) + 32 * j + 16);    \
        v[0] = head.x, v[1] = head.y, v[2] = head.z, v[3] = head.w;                                           \
        v[4] = c0.x, v[5] = c0.y, v[6] = c0.z, v[7] = c0.w, v[8] = c1.x, v[9] = c1.y, v[10] = c1.z;           \
        v[11] = c1.w;                                                                                         \
        if (FIFTH) {                                                                                          \
            uint4 h0 = *(const uint4*)(b + 16), h1 = *(const uint4*)(b + 32);                                 \
            v[12] = h0.x, v[13] = h0.y, v[14] = h0.z, v[15] = h0.w, v[16] = h1.x, v[17] = h1.y;               \
            v[18] = h1.z, v[19] = h1.w;                                                                       \
        }                                                                                                     \
    }                                                                                                         \
    template <u32 M> static __device__ __forceinline__ void store_##FORMAT(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {     \
        u32 j = 2 * (c % 2) + p;                                                                              \
        u32 lo[8], hi[8];                                                                                     \
        _Pragma("unroll") for (u32 k = 0; k < 8; k++) {                                                       \
            lo[k] = v[4 + k] & 0x0F0F0F0Fu;                                                                   \
            hi[k] = (v[4 + k] >> 4) & 0x0F0F0F0Fu;                                                            \
            if (FIFTH) {                                                                                      \
                lo[k] |= ((v[12 + k] >> (2 * j)) & 0x01010101u) << 4;                                         \
                hi[k] |= ((v[12 + k] >> (2 * j + 1)) & 0x01010101u) << 4;                                     \
            }                                                                                                 \
        }                                                                                                     \
        *(uint4*)&t.wt[r][64 * p] = make_uint4(lo[0], lo[1], lo[2], lo[3]);                                   \
        *(uint4*)&t.wt[r][64 * p + 16] = make_uint4(lo[4], lo[5], lo[6], lo[7]);                              \
        *(uint4*)&t.wt[r][64 * p + 32] = make_uint4(hi[0], hi[1], hi[2], hi[3]);                              \
        *(uint4*)&t.wt[r][64 * p + 48] = make_uint4(hi[4], hi[5], hi[6], hi[7]);                              \
        u32 sc0, m0, sc1, m1;                                                                                 \
        scale_min_k4_words(2 * j, v[1], v[2], v[3], &sc0, &m0);                                               \
        scale_min_k4_words(2 * j + 1, v[1], v[2], v[3], &sc1, &m1);                                           \
        t.sc[r][2 * j] = (u8)sc0, t.sc[r][2 * j + 1] = (u8)sc1;                                               \
        t.mw[r][2 * j] = (u8)m0, t.mw[r][2 * j + 1] = (u8)m1;                                                 \
        if (p == 0) {                                                                                         \
            t.wd[r][0] = half_to_float(v[0] & 0xFFFFu);                                                       \
            t.wd[r][1] = half_to_float(v[0] >> 16);                                                           \
        }                                                                                                     \
    }
DEFINE_K4(q4_k, 144, 16, 0)
DEFINE_K4(q5_k, 176, 48, 1)

// Q6_K: chunk c is half h = c % 2 of block c / 2 (210 bytes, so only 2-byte aligned): ql (128 bytes), qh
// (64), 16 int8 scales, d. Value 32 g + l of the half (g < 4, l < 32) is the nibble of ql[64 h + 32 (g & 1) + l]
// (low for g < 2) with bits 2 g of qh[32 h + l] above it, minus 32, and has scale 2 g + l / 16 of the half's 8.
// Part p takes ql bytes 64 h + 32 p .. + 32, so the groups g = p (low nibbles) and g = p + 2 (high).
static __device__ __forceinline__ void fetch_q6_k(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 210ull * (c / 2);
    u32 h = c % 2;
    words_wide<8>(b + 64 * h + 32 * p, v);
    words_wide<8>(b + 128 + 32 * h, v + 8);
    words_wide<2>(b + 192 + 8 * h, v + 16);
    v[18] = le16(b + 208);
}
template <u32 M> static __device__ __forceinline__ void store_q6_k(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    const u32 o = 0x60606060u;
    u32 lo[8], hi[8];
#pragma unroll
    for (u32 k = 0; k < 8; k++) {
        lo[k] = minus((v[k] & 0x0F0F0F0Fu) | (((v[8 + k] >> (2 * p)) & 0x03030303u) << 4), o);
        hi[k] = minus(((v[k] >> 4) & 0x0F0F0F0Fu) | (((v[8 + k] >> (2 * p + 4)) & 0x03030303u) << 4), o);
    }
    *(uint4*)&t.wt[r][32 * p] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *(uint4*)&t.wt[r][32 * p + 16] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
    *(uint4*)&t.wt[r][32 * p + 64] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    *(uint4*)&t.wt[r][32 * p + 80] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
    // The half's scales 2 g, 2 g + 1 for g = p and p + 2: bytes 2 p, 2 p + 1, 2 p + 4, 2 p + 5 of its 8.
    u32 s01 = v[16 + 0], s45 = v[16 + 1];
    t.sc[r][2 * p] = (u8)(s01 >> (16 * p)), t.sc[r][2 * p + 1] = (u8)(s01 >> (16 * p + 8));
    t.sc[r][2 * p + 4] = (u8)(s45 >> (16 * p)), t.sc[r][2 * p + 5] = (u8)(s45 >> (16 * p + 8));
    if (p == 0) t.wd[r][0] = half_to_float(v[18]);
}

// Q3_K: chunk c is half h = c % 2 of block c / 2 (110 bytes, 2-byte aligned): hmask (32 bytes), qs (64), 12 bytes
// of six-bit scales, d. Value 32 g + l of the half (g < 4, l < 32) is (qs[32 h + l] >> 2 g) & 3, less 4 unless bit
// 4 h + g of hmask[l] is set, and has scale 2 g + l / 16 of the half's 8 (8 h + 2 g + l / 16 of the block's 16:
// the low nibble of byte 96 + i % 8 if i < 8, else its high nibble, and bits 2 (i / 4) of byte 104 + i % 4, less
// 32). Part p takes the groups g = 2 p and 2 p + 1.
static __device__ __forceinline__ void fetch_q3_k(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 110ull * (c / 2);
    u32 h = c % 2;
    words_wide<8>(b + 32 + 32 * h, v);
    words_wide<8>(b, v + 8);
    words_wide<3>(b + 96, v + 16);
    v[19] = le16(b + 108);
}
template <u32 M> static __device__ __forceinline__ void store_q3_k(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    const u32 o = 0x7C7C7C7Cu;
    u32 h = c % 2;
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8];
#pragma unroll
        for (u32 k = 0; k < 8; k++) {
            w[k] = minus(((v[k] >> (2 * g)) & 0x03030303u) | (((v[8 + k] >> (4 * h + g)) & 0x01010101u) << 2), o);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
#pragma unroll
        for (u32 s = 0; s < 2; s++) {
            u32 i = 8 * h + 2 * g + s;
            u32 low = (v[16 + (i % 8) / 4] >> (8 * (i % 4) + 4 * (i / 8))) & 0x0Fu;
            u32 high = (v[18] >> (8 * (i % 4) + 2 * (i / 4))) & 3u;
            t.sc[r][2 * g + s] = (u8)(signed char)((int)(low | (high << 4)) - 32);
        }
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[19]);
}

// IQ4_NL: blocks of 18 bytes, as Q4_0's (an f16 scale, 16 code bytes); value i < 16 is the KVALUES_IQ4NL value of
// the low nibble of code byte i, value 16 + i of the high nibble.
static __device__ __forceinline__ void fetch_iq4_nl(const u8* row, u32 c, u32 p, u32 nb, u32* v) {
    const u8* b = row + 72ull * c + 36 * p;
    FETCH_LEGACY(36, 18)
}
template <u32 M> static __device__ __forceinline__ void store_iq4_nl(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    u32 q0[4], q1[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) {
        q0[k] = (v[k] >> 16) | (v[k + 1] << 16);
        q1[k] = v[5 + k];
    }
    const u32 m = 0x0F0F0F0Fu;
    *(uint4*)&t.wt[r][64 * p] =
        make_uint4(iq4nl_bytes(q0[0] & m), iq4nl_bytes(q0[1] & m), iq4nl_bytes(q0[2] & m), iq4nl_bytes(q0[3] & m));
    *(uint4*)&t.wt[r][64 * p + 16] = make_uint4(iq4nl_bytes((q0[0] >> 4) & m), iq4nl_bytes((q0[1] >> 4) & m),
                                                iq4nl_bytes((q0[2] >> 4) & m), iq4nl_bytes((q0[3] >> 4) & m));
    *(uint4*)&t.wt[r][64 * p + 32] =
        make_uint4(iq4nl_bytes(q1[0] & m), iq4nl_bytes(q1[1] & m), iq4nl_bytes(q1[2] & m), iq4nl_bytes(q1[3] & m));
    *(uint4*)&t.wt[r][64 * p + 48] = make_uint4(iq4nl_bytes((q1[0] >> 4) & m), iq4nl_bytes((q1[1] >> 4) & m),
                                                iq4nl_bytes((q1[2] >> 4) & m), iq4nl_bytes((q1[3] >> 4) & m));
    t.wd[r][2 * p] = half_to_float(v[0] & 0xFFFFu);
    t.wd[r][2 * p + 1] = half_to_float(v[4] >> 16);
}

// IQ4_XS: chunk c is half h = c % 2 of block c / 2 (136 bytes, 8-byte aligned): d, scales_h (2 bytes), scales_l
// (4), qs (128). Sub-block ib = 4 h + g of the block (g < 4) is the half's 32 g ..: value j < 16 the KVALUES_IQ4NL
// value of the low nibble of qs[16 ib + j], j + 16 of the high nibble; its scale, for both its halves of 16, is the
// nibble ib % 2 of scales_l[ib / 2] with bits 2 ib of scales_h above it, less 32. Part p takes g = 2 p and 2 p + 1.
static __device__ __forceinline__ void fetch_iq4_xs(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 136ull * (c / 2);
    words_wide<8>(b + 8 + 64 * (c % 2) + 32 * p, v);
    words_wide<2>(b, v + 8);
}
template <u32 M> static __device__ __forceinline__ void store_iq4_xs(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
    const u32 m = 0x0F0F0F0Fu;
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, ib = 4 * (c % 2) + g;
        const u32* q = v + 4 * e;
        *(uint4*)&t.wt[r][32 * g] =
            make_uint4(iq4nl_bytes(q[0] & m), iq4nl_bytes(q[1] & m), iq4nl_bytes(q[2] & m), iq4nl_bytes(q[3] & m));
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(iq4nl_bytes((q[0] >> 4) & m), iq4nl_bytes((q[1] >> 4) & m),
                                                    iq4nl_bytes((q[2] >> 4) & m), iq4nl_bytes((q[3] >> 4) & m));
        u32 ls = ((v[9] >> (8 * (ib / 2) + 4 * (ib % 2))) & 0x0Fu) | (((v[8] >> (16 + 2 * ib)) & 3u) << 4);
        u8 s = (u8)(signed char)((int)ls - 32);
        t.sc[r][2 * g] = s;
        t.sc[r][2 * g + 1] = s;
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[8] & 0xFFFFu);
}

// Q2_K: chunk c is half h = c % 2 of block c / 2 (84 bytes, 4-byte aligned): 16 scale bytes, qs (64), d, dmin.
// Value 32 g + l of the half (g < 4, l < 32) is (qs[32 h + l] >> 2 g) & 3, with scale byte 8 h + 2 g + l / 16 of
// the block (its low nibble the scale, its high nibble the minimum), sub-block 2 g + l / 16 of the half's 8. Part
// p takes the groups g = 2 p and 2 p + 1.
static __device__ __forceinline__ void fetch_q2_k(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 84ull * (c / 2);
    u32 h = c % 2;
    words_wide<8>(b + 16 + 32 * h, v);
    words_wide<2>(b + 8 * h, v + 8);
    v[10] = le16(b + 80) | (le16(b + 82) << 16);
}
template <u32 M> static __device__ __forceinline__ void store_q2_k(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8];
#pragma unroll
        for (u32 k = 0; k < 8; k++) w[k] = (v[k] >> (2 * g)) & 0x03030303u;
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
#pragma unroll
        for (u32 s = 0; s < 2; s++) {
            u32 i = 2 * g + s, byte = (v[8 + i / 4] >> (8 * (i % 4))) & 255u;
            t.sc[r][i] = (u8)(byte & 15u);
            t.mw[r][8 * (c % 2) + i] = (u8)(byte >> 4);
        }
    }
    if (p == 0) {
        t.wd[r][0] = half_to_float(v[10] & 0xFFFFu);
        t.wd[r][1] = half_to_float(v[10] >> 16);
    }
}

// The IQ grid formats (iq.cuh): chunk c is half h = c % 2 of a block; sub-block 4 h + g of the block is the half's
// 32 g .., its two scales of 16 are 2 g and 2 g + 1 of the half's 8. Their bytes are scattered over the block, so
// fetch keeps only the block's address and store decodes from memory. Part p takes g = 2 p and 2 p + 1.
#define DEFINE_IQ_TILES(FORMAT, BYTES)                                                                \
    static __device__ __forceinline__ void fetch_##FORMAT(const u8* row, u32 c, u32, u32, u32* v) {   \
        u64 at = (u64)(row + (u64)(BYTES) * (c / 2));                                                 \
        v[0] = (u32)at, v[1] = (u32)(at >> 32);                                                       \
    }                                                                                                 \
    template <u32 M> static __device__ __forceinline__ void store_##FORMAT(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) { \
        const u8* b = (const u8*)(((u64)v[1] << 32) | v[0]);                                         \
        _Pragma("unroll") for (u32 e = 0; e < 2; e++) {                                               \
            u32 g = 2 * p + e, w[8];                                                                  \
            int sc[2];                                                                                \
            iq_sub_##FORMAT(b, 4 * (c % 2) + g, w, sc);                                               \
            *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);                           \
            *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);                      \
            t.sc[r][2 * g] = (u8)(signed char)sc[0];                                                  \
            t.sc[r][2 * g + 1] = (u8)(signed char)sc[1];                                              \
        }                                                                                             \
        if (p == 0) t.wd[r][0] = iq_d_##FORMAT(b);                                                    \
    }
// IQ3_S (110-byte blocks: d, qs[64], qh[8], signs[32], scales[4]; iq.cuh iq_sub_iq3_s) read ahead into registers like the
// K formats: this thread's two sub-blocks 4 h + 2 p and 4 h + 2 p + 1 hold 16 code bytes, 8 sign bytes, 2 high-bit bytes and
// one scale byte, all at even addresses (a block starts at a multiple of 110), taken in 16-bit loads while the previous
// chunk's products run, so that the decode in `store_iq3_s` waits for no memory. Words: v[0..3] codes, v[4..5] signs,
// v[6] the two high-bit bytes, v[7] the scale byte, v[8] d.
static __device__ __forceinline__ void fetch_iq3_s(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 110ull * (c / 2);
    u32 ib0 = 4 * (c % 2) + 2 * p;
    const u8* q = b + 2 + 8 * ib0;
    const u8* sg = b + 74 + 4 * ib0;
#pragma unroll
    for (u32 k = 0; k < 4; k++) v[k] = ld16(q + 4 * k) | (ld16(q + 4 * k + 2) << 16);
    v[4] = ld16(sg) | (ld16(sg + 2) << 16);
    v[5] = ld16(sg + 4) | (ld16(sg + 6) << 16);
    v[6] = ld16(b + 66 + ib0);
    v[7] = b[106 + ib0 / 2];
    v[8] = ld16(b);
}
template <u32 M> static __device__ __forceinline__ void store_iq3_s(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8];
        u32 h = (v[6] >> (8 * e)) & 255u;
#pragma unroll
        for (u32 l = 0; l < 4; l++) {
            u32 i0 = 8 * e + 2 * l, i1 = i0 + 1, j = 4 * e + l;
            u32 c0 = (v[i0 / 4] >> (8 * (i0 % 4))) & 255u, c1 = (v[i1 / 4] >> (8 * (i1 % 4))) & 255u;
            u32 g1 = IQ3S_GRID[c0 | ((h << (8 - 2 * l)) & 256u)];
            u32 g2 = IQ3S_GRID[c1 | ((h << (7 - 2 * l)) & 256u)];
            u32 sgn = (v[4 + j / 4] >> (8 * (j % 4))) & 255u;
            w[2 * l] = iq_signed4(g1, sgn);
            w[2 * l + 1] = iq_signed4(g2, sgn >> 4);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
        int sc = 1 + 2 * (int)((v[7] >> (4 * e)) & 15u);
        t.sc[r][2 * g] = (u8)(signed char)sc;
        t.sc[r][2 * g + 1] = (u8)(signed char)sc;
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[8] & 0xFFFFu);
}
// The other IQ grid formats, read ahead like IQ3_S (above): per thread the bytes of its sub-blocks 4 h + 2 p and 4 h + 2 p + 1
// (iq.cuh iq_sub_*), in 16-bit loads from even addresses, then decoded from registers. Each lays its words out as noted.
// Little-endian words of `n` 16-bit halves at `p`.
#define LOAD_WORDS(v, p, n) \
    _Pragma("unroll") for (u32 k = 0; k < (n); k++) (v)[k] = ld16((p) + 4 * k) | (ld16((p) + 4 * k + 2) << 16)
static __device__ __forceinline__ u32 byte_of(const u32* v, u32 i) { return (v[i / 4] >> (8 * (i % 4))) & 255u; }

// IQ2_XXS (66 bytes): per sub-block 8 bytes at 2 + 8 ib (a0: four code bytes, a1: signs and scale). v[0..3] the two
// sub-blocks' bytes, v[4] d.
static __device__ __forceinline__ void fetch_iq2_xxs(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 66ull * (c / 2);
    LOAD_WORDS(v, b + 2 + 8 * (4 * (c % 2) + 2 * p), 4);
    v[4] = ld16(b);
}
template <u32 M> static __device__ __forceinline__ void store_iq2_xxs(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8], a0 = v[2 * e], a1 = v[2 * e + 1];
        int sc = 2 * (int)(a1 >> 28) + 1;
#pragma unroll
        for (u32 l = 0; l < 4; l++) {
            u64 gr = IQ2XXS_GRID[(a0 >> (8 * l)) & 255u];
            u32 sg = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
            w[2 * l] = iq_signed4((u32)gr, sg);
            w[2 * l + 1] = iq_signed4((u32)(gr >> 32), sg >> 4);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
        t.sc[r][2 * g] = (u8)(signed char)sc;
        t.sc[r][2 * g + 1] = (u8)(signed char)sc;
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[4] & 0xFFFFu) * 0.125f;
}

// IQ2_XS (74 bytes): per sub-block four 16-bit codes at 2 + 8 ib, scales byte at 66 + ib. v[0..3] the codes of both
// sub-blocks, v[4] the two scale bytes, v[5] d.
static __device__ __forceinline__ void fetch_iq2_xs(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 74ull * (c / 2);
    u32 ib0 = 4 * (c % 2) + 2 * p;
    LOAD_WORDS(v, b + 2 + 8 * ib0, 4);
    v[4] = ld16(b + 66 + ib0);
    v[5] = ld16(b);
}
template <u32 M> static __device__ __forceinline__ void store_iq2_xs(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8], scales = (v[4] >> (8 * e)) & 255u;
#pragma unroll
        for (u32 l = 0; l < 4; l++) {
            u32 q = (v[2 * e + l / 2] >> (16 * (l % 2))) & 0xFFFFu;
            u64 gr = IQ2XS_GRID[q & 511u];
            u32 sg = KSIGNS_IQ2XS[q >> 9];
            w[2 * l] = iq_signed4((u32)gr, sg);
            w[2 * l + 1] = iq_signed4((u32)(gr >> 32), sg >> 4);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
        t.sc[r][2 * g] = (u8)(signed char)(2 * (int)(scales & 15u) + 1);
        t.sc[r][2 * g + 1] = (u8)(signed char)(2 * (int)(scales >> 4) + 1);
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[5] & 0xFFFFu) * 0.125f;
}

// IQ2_S (82 bytes): per sub-block 4 code bytes at 2 + 4 ib, 4 sign bytes at 34 + 4 ib, a high-bits byte at 66 + ib and a
// scales byte at 74 + ib. v[0..1] codes, v[2..3] signs, v[4] the two high-bits bytes, v[5] the two scales bytes, v[6] d.
static __device__ __forceinline__ void fetch_iq2_s(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 82ull * (c / 2);
    u32 ib0 = 4 * (c % 2) + 2 * p;
    LOAD_WORDS(v, b + 2 + 4 * ib0, 2);
    LOAD_WORDS(v + 2, b + 34 + 4 * ib0, 2);
    v[4] = ld16(b + 66 + ib0);
    v[5] = ld16(b + 74 + ib0);
    v[6] = ld16(b);
}
template <u32 M> static __device__ __forceinline__ void store_iq2_s(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8], qh = (v[4] >> (8 * e)) & 255u, scales = (v[5] >> (8 * e)) & 255u;
#pragma unroll
        for (u32 l = 0; l < 4; l++) {
            u64 gr = IQ2S_GRID[byte_of(v, 4 * e + l) | ((qh << (8 - 2 * l)) & 0x300u)];
            u32 sg = byte_of(v + 2, 4 * e + l);
            w[2 * l] = iq_signed4((u32)gr, sg);
            w[2 * l + 1] = iq_signed4((u32)(gr >> 32), sg >> 4);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
        t.sc[r][2 * g] = (u8)(signed char)(2 * (int)(scales & 15u) + 1);
        t.sc[r][2 * g + 1] = (u8)(signed char)(2 * (int)(scales >> 4) + 1);
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[6] & 0xFFFFu) * 0.125f;
}

// IQ3_XXS (98 bytes): per sub-block 8 code bytes at 2 + 8 ib and a 32-bit word of signs and scale at 66 + 4 ib. v[0..3]
// codes, v[4..5] the words, v[6] d.
static __device__ __forceinline__ void fetch_iq3_xxs(const u8* row, u32 c, u32 p, u32, u32* v) {
    const u8* b = row + 98ull * (c / 2);
    u32 ib0 = 4 * (c % 2) + 2 * p;
    LOAD_WORDS(v, b + 2 + 8 * ib0, 4);
    LOAD_WORDS(v + 4, b + 66 + 4 * ib0, 2);
    v[6] = ld16(b);
}
template <u32 M> static __device__ __forceinline__ void store_iq3_xxs(TilesM<M>& t, u32 r, u32 c, u32 p, const u32* v) {
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 g = 2 * p + e, w[8], a = v[4 + e];
        int sc = 2 * (int)(a >> 28) + 1;
#pragma unroll
        for (u32 l = 0; l < 4; l++) {
            u32 sg = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
            w[2 * l] = iq_signed4(IQ3XXS_GRID[byte_of(v, 8 * e + 2 * l)], sg);
            w[2 * l + 1] = iq_signed4(IQ3XXS_GRID[byte_of(v, 8 * e + 2 * l + 1)], sg >> 4);
        }
        *(uint4*)&t.wt[r][32 * g] = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)&t.wt[r][32 * g + 16] = make_uint4(w[4], w[5], w[6], w[7]);
        t.sc[r][2 * g] = (u8)(signed char)sc;
        t.sc[r][2 * g + 1] = (u8)(signed char)sc;
    }
    if (p == 0) t.wd[r][0] = half_to_float(v[6] & 0xFFFFu) * 0.25f;
}

DEFINE_IQ_TILES(iq1_s, 50)
DEFINE_IQ_TILES(iq1_m, 56)
DEFINE_IQ_TILES(tq1_0, 54)
DEFINE_IQ_TILES(tq2_0, 66)

template <u32 M> static __device__ __forceinline__ void store_zero_row(TilesM<M>& t, u32 r, u32 p) {
#pragma unroll
    for (u32 k = 0; k < 4; k++) *(uint4*)&t.wt[r][64 * p + 16 * k] = make_uint4(0, 0, 0, 0);
    t.wd[r][2 * p] = 0.0f;
    t.wd[r][2 * p + 1] = 0.0f;
    *(u32*)&t.sc[r][4 * p] = 0;
    *(u32*)&t.mw[r][4 * p] = 0;
    *(u32*)&t.mw[r][8 + 4 * p] = 0;
}

// ---- the packed activations of one chunk ----------------------------------------------------------------
//
// Every thread reads two pieces of 32 values (a token, a quarter of the chunk), pieces tid and tid + 128,
// and threads 0..63 a token's scales. A token past n reads nothing and stores zeros.

struct Xs {
    uint4 v[4];
    float4 d;
    // Q8_1: the chunk's 4 block sums.
    float4 s;
};

template <u32 TN>
// `layout`: 0 Q8_0 (a scale per block of 32), 1 Q8_K (one per block of 256), 2 Q8_1 (a scale and a sum per block of 32,
// in pairs: pack_q8_1).
static __device__ __forceinline__ void fetch_x(Xs& x, const signed char* qs, const float* dq, u32 cols, u32 n,
                                               u32 token0, u32 c, u32 nb, u32 layout) {
#pragma unroll
    for (u32 i = 0; i < 2; i++) {
        u32 piece = threadIdx.x + 2 * TN * i, tok = piece / 4, quarter = piece % 4;
        if (token0 + tok < n && quarter < nb) {
            const uint4* a = (const uint4*)(qs + (u64)(token0 + tok) * cols + CHUNK * c + 32 * quarter);
            x.v[2 * i] = a[0];
            x.v[2 * i + 1] = a[1];
        } else {
            x.v[2 * i] = make_uint4(0, 0, 0, 0);
            x.v[2 * i + 1] = make_uint4(0, 0, 0, 0);
        }
    }
    x.d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    x.s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u32 tok = threadIdx.x;
    if (tok < TN && token0 + tok < n) {
        if (layout == 2) {
            const float* d = dq + 2 * ((u64)(token0 + tok) * (cols / 32) + 4 * c);
            x.d.x = d[0], x.s.x = d[1];
            if (nb > 1) x.d.y = d[2], x.s.y = d[3];
            if (nb > 2) x.d.z = d[4], x.s.z = d[5];
            if (nb > 3) x.d.w = d[6], x.s.w = d[7];
        } else if (layout == 1) {
            x.d.x = dq[(u64)(token0 + tok) * (cols / 256) + c / 2];
        } else {
            // The chunk's scales; one by one where the token's run of them is not 16-byte aligned (rows
            // that are not whole chunks) or the chunk is not whole.
            const float* d = dq + (u64)(token0 + tok) * (cols / 32) + 4 * c;
            if (nb == 4 && cols % CHUNK == 0) {
                x.d = *(const float4*)d;
            } else {
                x.d.x = d[0];
                if (nb > 1) x.d.y = d[1];
                if (nb > 2) x.d.z = d[2];
                if (nb > 3) x.d.w = d[3];
            }
        }
    }
}

template <u32 TN>
// `sums`: 0 none; 1 each piece's sum of 32, at 4 (c % 2) + quarter of its block's 8 (Q4_K, Q5_K); 2 its two sums
// of 16, at 8 (c % 2) + 2 quarter and + 1 of its block's 16 (Q2_K); 3 the chunk's Q8_1 block sums, as floats (Q4_1,
// Q5_1).
static __device__ __forceinline__ void store_x(XTiles<TN>& t, const Xs& x, u32 c, u32 sums) {
#pragma unroll
    for (u32 i = 0; i < 2; i++) {
        u32 piece = threadIdx.x + 2 * TN * i, tok = piece / 4, quarter = piece % 4;
        *(uint4*)&t.xt[tok][32 * quarter] = x.v[2 * i];
        *(uint4*)&t.xt[tok][32 * quarter + 16] = x.v[2 * i + 1];
        if (sums == 2) {
            const uint4 a = x.v[2 * i], b = x.v[2 * i + 1];
            int s0 = dp4a(0x01010101, (int)a.x, 0);
            s0 = dp4a(0x01010101, (int)a.y, s0), s0 = dp4a(0x01010101, (int)a.z, s0);
            s0 = dp4a(0x01010101, (int)a.w, s0);
            int s1 = dp4a(0x01010101, (int)b.x, 0);
            s1 = dp4a(0x01010101, (int)b.y, s1), s1 = dp4a(0x01010101, (int)b.z, s1);
            s1 = dp4a(0x01010101, (int)b.w, s1);
            u32 at = 8 * (c % 2) + 2 * quarter;
            t.xlo[tok][at] = (u8)(s0 & 255);
            t.xhi[tok][at] = (signed char)(s0 >> 8);
            t.xlo[tok][at + 1] = (u8)(s1 & 255);
            t.xhi[tok][at + 1] = (signed char)(s1 >> 8);
        } else if (sums == 1) {
            // The piece is sub-block 4 h + quarter of its block; its sum, split into bytes.
            const uint4 a = x.v[2 * i], b = x.v[2 * i + 1];
            int s = dp4a(0x01010101, (int)a.x, 0);
            s = dp4a(0x01010101, (int)a.y, s), s = dp4a(0x01010101, (int)a.z, s);
            s = dp4a(0x01010101, (int)a.w, s), s = dp4a(0x01010101, (int)b.x, s);
            s = dp4a(0x01010101, (int)b.y, s), s = dp4a(0x01010101, (int)b.z, s);
            s = dp4a(0x01010101, (int)b.w, s);
            u32 at = 4 * (c % 2) + quarter;
            t.xlo[tok][at] = (u8)(s & 255);
            t.xhi[tok][at] = (signed char)(s >> 8);
        }
    }
    u32 tok = threadIdx.x;
    if (tok < TN) {
        t.xd[0][tok] = x.d.x;
        t.xd[1][tok] = x.d.y;
        t.xd[2][tok] = x.d.z;
        t.xd[3][tok] = x.d.w;
        if (sums == 3) *(float4*)&t.xlo[tok][0] = x.s;
    }
}

// ---- the tensor cores -------------------------------------------------------------------------------------

static __device__ __forceinline__ u32 shared_address(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// Four 8 x 16-byte matrices from shared memory, thread i giving the address of row i % 8 of matrix i / 8;
// thread i receives bytes 4 (i % 4) .. + 4 of row i / 4 of each.
static __device__ __forceinline__ void ldsm4(u32 addr, u32* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// d = a (16 x 32) times b (32 x 8), signed or unsigned bytes as named, exact in int32.
static __device__ __forceinline__ void mma_k32_s8(int* d, const u32* a, const u32* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
// The same, the sums added to c (exact in int32 while they stay within it).
static __device__ __forceinline__ void mma_k32_s8_from(int* d, const u32* a, const u32* b, int c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c));
}
static __device__ __forceinline__ void mma_k32_u8(int* d, const u32* a, const u32* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
// d = a (16 x 16) times b (16 x 8).
static __device__ __forceinline__ void mma_k16_s8(int* d, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
}
static __device__ __forceinline__ void mma_k16_u8u8(int* d, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
}
static __device__ __forceinline__ void mma_k16_u8s8(int* d, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// KIND 0: Q4_0, Q5_0, Q8_0, MXFP4, IQ4_NL (a float step per 32 columns); 1: Q4_K, Q5_K (codes unsigned, minimums);
// 2: Q6_K, Q3_K, IQ2_XS, IQ2_S, IQ1_M, TQ (signed values, integer scales per 16); 3: Q2_K (codes, scales and
// minimums per 16); 4: IQ4_XS, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S (signed values, scales per 32: half the tensor-core
// instructions of 2, the same integers); 5: NVFP4 (signed values, a float step per 16 columns, Q8_0 packing); 6: Q4_1,
// Q5_1 (codes, a float step with the minimum per 32 columns, Q8_1 packing).
// BIASED (KIND 0 only): the tensor cores start each block's sum from FLOAT_BIAS, so that it comes out as the bits of
// a float (a block's sum is below 32 * 128 * 128 = 2^19 in magnitude) and the integer addition of small_int_to_float
// is saved; the same values. DECISION: Q4_0 and MXFP4 (2026-12-07, prompts A/B on the RTX 5060 Ti: gemma-4-26b's Q4_0
// matrices 9% faster and its prompt 3%, gpt-oss's prompt 2%); not Q8_0 (Spark-X2.5's prompt 2% slower); Q5_0 and
// IQ4_NL not measured, so left as they were.
// The packed activations' layout a KIND reads (`fetch_x`).
#define X_LAYOUT(KIND) ((KIND) == 6 ? 2u : ((KIND) != 0 && (KIND) != 5 ? 1u : 0u))
#define DEFINE_MMA(FORMAT, KIND) DEFINE_MMA_BIASED(FORMAT, KIND, 0)
#define DEFINE_MMA_BIASED(FORMAT, KIND, BIASED)                                                               \
    /* The product of rows first_row + row0 .. of the weights with packed tokens token0 .., the block's tile */ \
    /* (token0, row0 from blockIdx.x, y); each result goes to out(r, t, value). */                            \
    template <u32 TN, u32 TM, typename Out>                                                                   \
    static __device__ __forceinline__ void mma_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,            \
                                                        const signed char* qs, const float* dq, u32 cols,     \
                                                        u32 n, u32 rows, Out out) {                           \
        __shared__ __align__(16) TilesM<TM> t;                                                                \
        __shared__ __align__(16) XTiles<TN> tx;                                                               \
        u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32, gid = lane / 4, tig = lane % 4;                 \
        u32 row0 = blockIdx.y * TM, token0 = blockIdx.x * TN;                                                 \
        /* This thread's part of the weights: row fr, part fp. */                                             \
        u32 fr = threadIdx.x / 2, fp = threadIdx.x % 2;                                                       \
        /* The first 2 TM threads read the weights, two to a row (all of them for TM 128: 256 threads). */     \
        bool fetcher = threadIdx.x < 2 * TM;                                                                  \
        bool row_in = fetcher && row0 + fr < rows;                                                            \
        const u8* wrow = w + (first_row + row0 + (row_in ? fr : 0)) * row_bytes;                              \
        u32 v[WORDS];                                                                                         \
        Xs x;                                                                                                 \
        /* Chunks of CHUNK columns, the last of a Q4_0, Q5_0 or Q8_0 row perhaps with fewer than 4 blocks: */ \
        /* nb_of(c) of them. K formats' rows are whole blocks of 256, so whole chunks. */                    \
        u32 chunks = (cols + CHUNK - 1) / CHUNK;                                                              \
        auto nb_of = [&](u32 c) { return min(4u, (cols - CHUNK * c) / 32); };                                 \
        if (row_in) fetch_##FORMAT(wrow, 0, fp, nb_of(0), v);                                                 \
        fetch_x<TN>(x, qs, dq, cols, n, token0, 0, nb_of(0), X_LAYOUT(KIND));                                \
        /* The warp's 16 MI rows rb .. and 32 tokens tb ..; its accumulators per (row tile, token tile).      \
           TN / 32 warps across the tokens, the rest down the rows: MI 2 for TM 64, 4 for TM 128. */          \
        constexpr u32 WARPS = TN == 64 ? 4 : 8, MI = TM / (WARPS / (TN / 32)) / 16;                         \
        u32 rb = 16 * MI * (warp / (TN / 32)), tb = 32 * (warp % (TN / 32));                                  \
        float acc[MI][4][4];                                                                                  \
        int sums[MI][4][4];                                                                                   \
        _Pragma("unroll") for (u32 i = 0; i < MI; i++) _Pragma("unroll") for (u32 j = 0; j < 4; j++)          \
            _Pragma("unroll") for (u32 e = 0; e < 4; e++) acc[i][j][e] = 0.0f, sums[i][j][e] = 0;     \
        /* ldmatrix addresses: thread lane gives row lane % 8 of matrix lane / 8. */                          \
        u32 mat = lane / 8, mrow = lane % 8;                                                                  \
        u32 a_at[MI], b_at[2];                                                                                \
        _Pragma("unroll") for (u32 i = 0; i < MI; i++)                                                        \
            a_at[i] = shared_address(&t.wt[rb + 16 * i + mrow + 8 * (mat % 2)][16 * (mat / 2)]);              \
        _Pragma("unroll") for (u32 i = 0; i < 2; i++)                                                         \
            b_at[i] = shared_address(&tx.xt[tb + 16 * i + 8 * (mat / 2) + mrow][16 * (mat % 2)]);              \
        for (u32 c = 0; c < chunks; c++) {                                                                    \
            u32 nb = nb_of(c);                                                                                \
            if (row_in) {                                                                                     \
                store_##FORMAT(t, fr, c, fp, v);                                                              \
            } else if (fetcher) {                                                                             \
                store_zero_row(t, fr, fp);                                                                    \
            }                                                                                                 \
            store_x<TN>(tx, x, c, (KIND) == 1 ? 1u : (KIND) == 3 ? 2u : (KIND) == 6 ? 3u : 0u);                  \
            __syncthreads();                                                                                  \
            if (c + 1 < chunks) {                                                                             \
                if (row_in) fetch_##FORMAT(wrow, c + 1, fp, nb_of(c + 1), v);                                 \
                fetch_x<TN>(x, qs, dq, cols, n, token0, c + 1, nb_of(c + 1), X_LAYOUT(KIND));                 \
            }                                                                                                 \
            _Pragma("unroll") for (u32 kk = 0; kk < 4; kk++) {                                                \
                /* A block past the row's end adds nothing, not even a zero (which would turn a -0 into +0). */ \
                if (kk >= nb) break;                                                                          \
                u32 a[MI][4], b[4][2];                                                                        \
                _Pragma("unroll") for (u32 i = 0; i < MI; i++) ldsm4(a_at[i] + 32 * kk, a[i]);               \
                ldsm4(b_at[0] + 32 * kk, &b[0][0]);                                                           \
                ldsm4(b_at[1] + 32 * kk, &b[2][0]);                                                           \
                _Pragma("unroll") for (u32 i = 0; i < MI; i++) {                                              \
                    u32 r0 = rb + 16 * i + gid, r1 = r0 + 8;                                                  \
                    if ((KIND) == 0) {                                                                        \
                        float w0 = t.wd[r0][kk], w1 = t.wd[r1][kk];                                           \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4];                                                                         \
                            float f[4];                                                                       \
                            if (BIASED) {                                                                     \
                                mma_k32_s8_from(d, a[i], b[j], FLOAT_BIAS);                                   \
                                _Pragma("unroll") for (u32 e = 0; e < 4; e++) f[e] = biased_int_to_float(d[e]); \
                            } else {                                                                          \
                                mma_k32_s8(d, a[i], b[j]);                                                    \
                                _Pragma("unroll") for (u32 e = 0; e < 4; e++) f[e] = small_int_to_float(d[e]); \
                            }                                                                                 \
                            float2 xd = *(const float2*)&tx.xd[kk][tb + 8 * j + 2 * tig];                      \
                            acc[i][j][0] = fmaf(w0 * xd.x, f[0], acc[i][j][0]);                               \
                            acc[i][j][1] = fmaf(w0 * xd.y, f[1], acc[i][j][1]);                               \
                            acc[i][j][2] = fmaf(w1 * xd.x, f[2], acc[i][j][2]);                               \
                            acc[i][j][3] = fmaf(w1 * xd.y, f[3], acc[i][j][3]);                               \
                        }                                                                                     \
                    } else if ((KIND) == 6) {                                                                 \
                        /* The minimum's term first, then the integer sum's: fma(dw * da, I, fma(mw, sa, y)). */ \
                        float w0 = t.wd[r0][kk], w1 = t.wd[r1][kk];                                           \
                        float m0 = *(const float*)&t.mw[r0][4 * kk], m1 = *(const float*)&t.mw[r1][4 * kk];   \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4];                                                                         \
                            mma_k32_s8(d, a[i], b[j]);                                                        \
                            u32 tok = tb + 8 * j + 2 * tig;                                                   \
                            float2 xd = *(const float2*)&tx.xd[kk][tok];                                      \
                            float sa0 = *(const float*)&tx.xlo[tok][4 * kk];                                  \
                            float sa1 = *(const float*)&tx.xlo[tok + 1][4 * kk];                              \
                            acc[i][j][0] = fmaf(w0 * xd.x, small_int_to_float(d[0]), fmaf(m0, sa0, acc[i][j][0])); \
                            acc[i][j][1] = fmaf(w0 * xd.y, small_int_to_float(d[1]), fmaf(m0, sa1, acc[i][j][1])); \
                            acc[i][j][2] = fmaf(w1 * xd.x, small_int_to_float(d[2]), fmaf(m1, sa0, acc[i][j][2])); \
                            acc[i][j][3] = fmaf(w1 * xd.y, small_int_to_float(d[3]), fmaf(m1, sa1, acc[i][j][3])); \
                        }                                                                                     \
                    } else if ((KIND) == 1) {                                                                 \
                        u32 s = 4 * (c % 2) + kk;                                                             \
                        int s0 = t.sc[r0][s], s1 = t.sc[r1][s];                                               \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4];                                                                         \
                            mma_k32_u8(d, a[i], b[j]);                                                        \
                            sums[i][j][0] += s0 * d[0], sums[i][j][1] += s0 * d[1];                           \
                            sums[i][j][2] += s1 * d[2], sums[i][j][3] += s1 * d[3];                           \
                        }                                                                                     \
                    } else if ((KIND) == 5) {                                                                 \
                        /* Two sub-blocks of 16 in each 32 columns, each with its own float step, in order. */ \
                        float w00 = *nvfp4_scales(t, r0, 2 * kk), w01 = *nvfp4_scales(t, r0, 2 * kk + 1);      \
                        float w10 = *nvfp4_scales(t, r1, 2 * kk), w11 = *nvfp4_scales(t, r1, 2 * kk + 1);      \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4], e[4];                                                                   \
                            mma_k16_s8(d, a[i][0], a[i][1], b[j][0]);                                         \
                            mma_k16_s8(e, a[i][2], a[i][3], b[j][1]);                                         \
                            float2 xd = *(const float2*)&tx.xd[kk][tb + 8 * j + 2 * tig];                      \
                            acc[i][j][0] = fmaf(w00 * xd.x, small_int_to_float(d[0]), acc[i][j][0]);          \
                            acc[i][j][0] = fmaf(w01 * xd.x, small_int_to_float(e[0]), acc[i][j][0]);          \
                            acc[i][j][1] = fmaf(w00 * xd.y, small_int_to_float(d[1]), acc[i][j][1]);          \
                            acc[i][j][1] = fmaf(w01 * xd.y, small_int_to_float(e[1]), acc[i][j][1]);          \
                            acc[i][j][2] = fmaf(w10 * xd.x, small_int_to_float(d[2]), acc[i][j][2]);          \
                            acc[i][j][2] = fmaf(w11 * xd.x, small_int_to_float(e[2]), acc[i][j][2]);          \
                            acc[i][j][3] = fmaf(w10 * xd.y, small_int_to_float(d[3]), acc[i][j][3]);          \
                            acc[i][j][3] = fmaf(w11 * xd.y, small_int_to_float(e[3]), acc[i][j][3]);          \
                        }                                                                                     \
                    } else if ((KIND) == 4) {                                                                 \
                        /* One scale per 32 columns: whole k32 products, as KIND 1 but signed. */            \
                        int s0 = (signed char)t.sc[r0][2 * kk], s1 = (signed char)t.sc[r1][2 * kk];           \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4];                                                                         \
                            mma_k32_s8(d, a[i], b[j]);                                                        \
                            sums[i][j][0] += s0 * d[0], sums[i][j][1] += s0 * d[1];                           \
                            sums[i][j][2] += s1 * d[2], sums[i][j][3] += s1 * d[3];                           \
                        }                                                                                     \
                    } else {                                                                                  \
                        int s00 = (signed char)t.sc[r0][2 * kk], s01 = (signed char)t.sc[r0][2 * kk + 1];     \
                        int s10 = (signed char)t.sc[r1][2 * kk], s11 = (signed char)t.sc[r1][2 * kk + 1];     \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            int d[4], e[4];                                                                   \
                            mma_k16_s8(d, a[i][0], a[i][1], b[j][0]);                                         \
                            mma_k16_s8(e, a[i][2], a[i][3], b[j][1]);                                         \
                            sums[i][j][0] += s00 * d[0] + s01 * e[0];                                         \
                            sums[i][j][1] += s00 * d[1] + s01 * e[1];                                         \
                            sums[i][j][2] += s10 * d[2] + s11 * e[2];                                         \
                            sums[i][j][3] += s10 * d[3] + s11 * e[3];                                         \
                        }                                                                                     \
                    }                                                                                         \
                }                                                                                             \
            }                                                                                                 \
            if ((KIND) != 0 && (KIND) != 5 && (KIND) != 6 && c % 2 == 1) {                                   \
                /* The end of a block of 256: its float step, in block order. */                              \
                _Pragma("unroll") for (u32 i = 0; i < MI; i++) {                                              \
                    u32 r0 = rb + 16 * i + gid, r1 = r0 + 8;                                                  \
                    float d0 = t.wd[r0][0], d1 = t.wd[r1][0];                                                 \
                    if ((KIND) == 3) {                                                                        \
                        /* Q2_K: M = the block's 16 minimums times its 16 sums of 16 activations, one k16      \
                           product on the tensor cores (low and high bytes of the sums apart), then the step. */ \
                        float m0 = t.wd[r0][1], m1 = t.wd[r1][1];                                             \
                        u32 am0 = *(const u32*)&t.mw[r0][4 * tig], am1 = *(const u32*)&t.mw[r1][4 * tig];     \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            u32 tok = tb + 8 * j + gid;                                                       \
                            u32 lo = *(const u32*)&tx.xlo[tok][4 * tig], hi = *(const u32*)&tx.xhi[tok][4 * tig]; \
                            int ml[4], mh[4];                                                                 \
                            mma_k16_u8u8(ml, am0, am1, lo);                                                   \
                            mma_k16_u8s8(mh, am0, am1, hi);                                                   \
                            float2 xd = *(const float2*)&tx.xd[0][tb + 8 * j + 2 * tig];                       \
                            _Pragma("unroll") for (u32 e = 0; e < 4; e++) {                                   \
                                float dw = e < 2 ? d0 : d1, dm = e < 2 ? m0 : m1;                             \
                                float da = e % 2 == 0 ? xd.x : xd.y;                                          \
                                int mins = ml[e] + 256 * mh[e];                                               \
                                float inner = fmaf(dw, int_to_float(sums[i][j][e]), -(dm * int_to_float(mins))); \
                                acc[i][j][e] = fmaf(da, inner, acc[i][j][e]);                                 \
                                sums[i][j][e] = 0;                                                            \
                            }                                                                                 \
                        }                                                                                     \
                    } else if ((KIND) == 1) {                                                                 \
                        /* M = the minimums times the sums of 32, on the tensor cores: k = the 8           \
                           sub-blocks, then 8 zeros; low and high bytes of the sums apart. */                 \
                        float m0 = t.wd[r0][1], m1 = t.wd[r1][1];                                             \
                        u32 am0 = tig < 2 ? *(const u32*)&t.mw[r0][4 * tig] : 0u;                             \
                        u32 am1 = tig < 2 ? *(const u32*)&t.mw[r1][4 * tig] : 0u;                             \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            u32 tok = tb + 8 * j + gid;                                                       \
                            u32 lo = tig < 2 ? *(const u32*)&tx.xlo[tok][4 * tig] : 0u;                        \
                            u32 hi = tig < 2 ? *(const u32*)&tx.xhi[tok][4 * tig] : 0u;                        \
                            int ml[4], mh[4];                                                                 \
                            mma_k16_u8u8(ml, am0, am1, lo);                                                   \
                            mma_k16_u8s8(mh, am0, am1, hi);                                                   \
                            float2 xd = *(const float2*)&tx.xd[0][tb + 8 * j + 2 * tig];                       \
                            _Pragma("unroll") for (u32 e = 0; e < 4; e++) {                                   \
                                float dw = e < 2 ? d0 : d1, dm = e < 2 ? m0 : m1;                             \
                                float da = e % 2 == 0 ? xd.x : xd.y;                                          \
                                int mins = ml[e] + 256 * mh[e];                                               \
                                float inner = fmaf(dw, int_to_float(sums[i][j][e]), -(dm * int_to_float(mins))); \
                                acc[i][j][e] = fmaf(da, inner, acc[i][j][e]);                                 \
                                sums[i][j][e] = 0;                                                            \
                            }                                                                                 \
                        }                                                                                     \
                    } else {                                                                                  \
                        _Pragma("unroll") for (u32 j = 0; j < 4; j++) {                                       \
                            float2 xd = *(const float2*)&tx.xd[0][tb + 8 * j + 2 * tig];                       \
                            _Pragma("unroll") for (u32 e = 0; e < 4; e++) {                                   \
                                float dw = e < 2 ? d0 : d1, da = e % 2 == 0 ? xd.x : xd.y;                    \
                                acc[i][j][e] = fmaf(dw * da, int_to_float(sums[i][j][e]), acc[i][j][e]);      \
                                sums[i][j][e] = 0;                                                            \
                            }                                                                                 \
                        }                                                                                     \
                    }                                                                                         \
                }                                                                                             \
            }                                                                                                 \
            __syncthreads();                                                                                  \
        }                                                                                                     \
        _Pragma("unroll") for (u32 i = 0; i < MI; i++) _Pragma("unroll") for (u32 j = 0; j < 4; j++)          \
            _Pragma("unroll") for (u32 e = 0; e < 4; e++) {                                                   \
            u32 r = row0 + rb + 16 * i + gid + (e >= 2 ? 8 : 0), tok = token0 + tb + 8 * j + 2 * tig + e % 2; \
            if (r < rows && tok < n) out(r, tok, acc[i][j][e]);                                               \
        }                                                                                                     \
    }                                                                                                         \
    extern "C" __global__ void __launch_bounds__(128, NARROW_BLOCKS(FORMAT))                                  \
        linear_mma_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, const signed char* qs,                 \
                            const float* dq, float* y, u32 cols, u32 n, u32 rows, u64 first_output,           \
                            u64 row_step, u64 token_step, const float* bias, u32 affine, u32 has_bias,        \
                            float scale) {                                                                    \
        mma_##FORMAT<64, 64>(w, first_row, row_bytes, qs, dq, cols, n, rows, [&](u32 r, u32 tok, float v) {   \
            if (affine) v = v * scale + (has_bias ? bias[r] : 0.0f);                                          \
            y[first_output + (u64)r * row_step + (u64)tok * token_step] = v;                                  \
        });                                                                                                   \
    }                                                                                                         \
    extern "C" __global__ void __launch_bounds__(256, WIDE_ROWS(FORMAT) == 128 ? 1 : 2)                      \
        linear_mma_wide_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, const signed char* qs,            \
                                 const float* dq, float* y, u32 cols, u32 n, u32 rows, u64 first_output,      \
                                 u64 row_step, u64 token_step, const float* bias, u32 affine, u32 has_bias,   \
                                 float scale) {                                                               \
        mma_##FORMAT<128, WIDE_ROWS(FORMAT)>(w, first_row, row_bytes, qs, dq, cols, n, rows,                 \
                                             [&](u32 r, u32 tok, float v) {                                     \
            if (affine) v = v * scale + (has_bias ? bias[r] : 0.0f);                                          \
            y[first_output + (u64)r * row_step + (u64)tok * token_step] = v;                                  \
        });                                                                                                   \
    }                                                                                                         \
    extern "C" __global__ void __launch_bounds__(128, NARROW_BLOCKS(FORMAT))                                  \
        linear_mma_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes, const u32* runs,  \
                                const signed char* qs, const float* dq, float* y, u64 ld, u32 cols, u32 rows,  \
                                const float* scales, u32 has_scales, u32 affine) {                            \
        u32 e = runs[3 * blockIdx.z], first = runs[3 * blockIdx.z + 1], m = runs[3 * blockIdx.z + 2];         \
        if (blockIdx.x * 64 >= m) return;                                                                     \
        float s = has_scales ? scales[e] : 1.0f;                                                              \
        u32 blocks = cols / ((KIND) == 0 || (KIND) == 5 || (KIND) == 6 ? 32 : 256);                            \
        /* Q8_1's scales and sums lie in pairs: two floats a block. */                                         \
        u64 per_block = (KIND) == 6 ? 2 : 1;                                                                  \
        mma_##FORMAT<64, 64>(w, (u64)e * expert_rows + row_offset, row_bytes, qs + (u64)first * cols,         \
                         dq + (u64)first * blocks * per_block, cols, m, rows, [&](u32 r, u32 tok, float v) {   \
                             y[(u64)(first + tok) * ld + r] = affine ? v * s + 0.0f : v;                       \
                         });                                                                                  \
    }

DEFINE_MMA_BIASED(q4_0, 0, 1)
DEFINE_MMA(q5_0, 0)
DEFINE_MMA_BIASED(q2_0, 0, 1)
DEFINE_MMA(q4_1, 6)
DEFINE_MMA(q5_1, 6)
DEFINE_MMA(q8_0, 0)
DEFINE_MMA(q4_k, 1)
DEFINE_MMA(q5_k, 1)
DEFINE_MMA(q6_k, 2)
DEFINE_MMA(q3_k, 2)
DEFINE_MMA(iq4_xs, 4)
DEFINE_MMA(iq4_nl, 0)
DEFINE_MMA(q2_k, 3)
DEFINE_MMA(iq2_xxs, 4)
DEFINE_MMA(iq2_xs, 2)
DEFINE_MMA(iq2_s, 2)
DEFINE_MMA(iq3_xxs, 4)
DEFINE_MMA(iq3_s, 4)
DEFINE_MMA(iq1_s, 4)
DEFINE_MMA(iq1_m, 2)
DEFINE_MMA(tq1_0, 2)
DEFINE_MMA(tq2_0, 2)
DEFINE_MMA_BIASED(mxfp4, 0, 1)
DEFINE_MMA(nvfp4, 5)
