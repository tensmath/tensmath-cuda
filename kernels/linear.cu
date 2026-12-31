// The matrix product on an NVIDIA GPU: y = x @ W.T with W in its stored format.
//
//   weight rows (as stored in the model file, quantised or float) -+
//                                                                  +-> linear_<format> -> one dot
//   activation rows (f32, one per token) --------------------------+    product per (row, token)
//
// This file is CUDA C. `tools/build_cuda_kernels.sh` compiles it to PTX, which is kept in the
// repository and is what the library loads; nobody needs a CUDA compiler to build or run it. A test
// compares the hash recorded in each PTX file with this file, so the two cannot drift apart unnoticed.
//
// It is compiled once for each format, into `linear/<format>.ptx`, and once for the kernels of no
// format, into `linear/common.ptx`. The library loads a format's file when weights of that format
// first arrive: the driver compiles PTX for its GPU the first time it sees it, and all the formats
// in one file took it a minute. So:
//
// * a format's kernels are instantiated in lines of their own: a macro of an upper-case name called
//   from the first column with the format first (`DEFINE_KERNELS(q4_k)`, `FAST_ENTRIES(q6_k)`), which
//   the build blanks for every other format (tools/compile_ptx.py, `--only`);
// * a kernel written out by hand is inside `#ifdef TENSMATH_FORMAT_<format>` (or `_common`);
// * nothing one format's kernels call may come from another format's line.
//
// THE RESULT IS DEFINED ELSEWHERE, AND THIS FILE MUST REPRODUCE IT BIT FOR BIT
//
// * The value of each weight is that of the reference decoders in tensmath's `src/quant/`.
//   The functions `weight_<format>` below are transcriptions of them.
// * The dot product is the one defined in tensmath's `src/dot.rs`: 32 running sums ("lanes"), one
//   fused multiply-add per value, and a fixed order of the final additions.
//
// `src/lib.rs` has tests that demand equality of bits with the CPU code for both. Two
// things in the build make that possible, and must stay:
//
// * `--fmad=false`: the compiler must not merge a multiplication and an addition into one fused
//   operation on its own. Where the definition has a fused multiply-add, the code calls `fmaf`.
// * No fast-math option of any kind.
//
// HOW THE WORK IS LAID OUT
//
// A "warp" is 32 threads that the GPU runs in lockstep. One warp computes the dot products of one
// weight row with up to TOKENS (8) rows of activations. Thread k of the warp keeps lane k of the
// definition, for each of those tokens:
//
//   lane k = fma(w[k], x[k], 0), then fma(w[32 + k], x[32 + k], ...), then w[64 + k] ...
//
// Each lane is a chain that has to run in order, but the 32 lanes are independent, so the 32
// threads run them side by side and each does cols / 32 steps. A step decodes one weight and uses
// it for every token of the warp's task: a prompt decodes each weight once per 8 tokens, not once
// per token. The final additions of the definition pair up lanes; the threads exchange their sums
// for that (`__shfl_down_sync`).
//
// A warp does several such tasks one after the other (`tasks_per_warp`), because starting a block
// of threads costs more than a short row does.
//
// For one token, the library uses linear_one_<format> (below), the same arithmetic with a single running
// sum per thread, which unrolls well. From four tokens on it uses linear_tiled_<format> (below): the same warp-and-lane
// arithmetic, fed from shared memory, where a block of threads stages a tile of decoded weights and
// of activations, so that each is fetched once per tile rather than once per row or per eight tokens.
// It is four to five times faster for a prompt (`time_the_matrix_kernel`), with the same bits. On an RTX
// 30 series card or later, from 32 tokens on (16 for rows shorter than 8,192 values), rows of whole groups
// of 128 values go to exact.cu instead: decode_lanes_<format> (below) decodes them once per product and
// linear_exact_f32 multiplies them, again with the same bits.
//
// The product with the dequantised weights is the reference result (tensmath's `dot.rs` and `src/quant/`).

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// ---- reading stored bytes ------------------------------------------------------------------------

// A little-endian u16 or u32 at any address (weights are not aligned in a model file).
// The two bytes at p as a little-endian number, in one load. p is 2-byte aligned at every call: the formats that
// use it have blocks of an even number of bytes with their 16-bit fields at even offsets, and a matrix's rows start
// at even offsets from its aligned start (MXFP4, whose blocks are 17 bytes, has no such field). Until 2026-11-19 this
// was two byte loads, and a format's scale was read that way for every value by kernels that wait for the load
// unit.
static __device__ __forceinline__ u32 le16(const u8* p) { return (u32)*(const u16*)p; }
static __device__ __forceinline__ u32 le32(const u8* p) { return le16(p) | (le16(p + 2) << 16); }

// IEEE half precision to single, exactly: the PTX conversion, which is exact for every value. (A NaN
// may come out with other payload bits than on the CPU; both are NaN.)
static __device__ __forceinline__ float half_to_float(u32 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"((u16)h));
    return x;
}

// bfloat16 to single: the 16 stored bits are the upper half. A signalling NaN is quieted, as in
// tensmath's `dtype::bf16_to_f32`.
static __device__ __forceinline__ float bfloat_to_float(u32 h) {
    u32 bits = h << 16;
    bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0;
    return __uint_as_float(is_nan ? (bits | 0x00400000u) : bits);
}

// ---- the value of weight i of a row, per format ----------------------------------------------------
//
// Each function returns value number `i` of the row that starts at `row`. A thread asks for its own
// lane's values only, so each call decodes one weight and looks up the scale of the block it is in.
// The arithmetic of each is the reference decoder's, operation for operation; the comments name it.

static __device__ __forceinline__ float weight_f32(const u8* row, u32 i) {
    return __uint_as_float(le32(row + 4ull * i));
}

static __device__ __forceinline__ float weight_f16(const u8* row, u32 i) {
    return half_to_float(le16(row + 2ull * i));
}

static __device__ __forceinline__ float weight_bf16(const u8* row, u32 i) {
    return bfloat_to_float(le16(row + 2ull * i));
}

// legacy::dequant_q4_0: blocks of 32 values in 18 bytes. y = (code - 8) * d; values 0..16 are the
// low nibbles of the 16 code bytes and values 16..32 their high nibbles.
static __device__ __forceinline__ float weight_q4_0(const u8* row, u32 i) {
    const u8* b = row + 18ull * (i / 32);
    u32 l = i % 32;
    float d = half_to_float(le16(b));
    u32 byte = b[2 + (l & 15)];
    int code = (int)(l < 16 ? (byte & 15u) : (byte >> 4));
    return (float)(code - 8) * d;
}

// legacy::dequant_q5_0: blocks of 32 values in 22 bytes. As Q4_0 with a fifth bit, bit l of the
// 32-bit word qh for value l, and y = (code - 16) * d.
static __device__ __forceinline__ float weight_q5_0(const u8* row, u32 i) {
    const u8* b = row + 22ull * (i / 32);
    u32 l = i % 32;
    float d = half_to_float(le16(b));
    u32 qh = le32(b + 2);
    u32 byte = b[6 + (l & 15)];
    u32 low = l < 16 ? (byte & 15u) : (byte >> 4);
    int code = (int)(low | (((qh >> l) & 1u) << 4));
    return (float)(code - 16) * d;
}

// small::dequant_mxfp4: blocks of 32 values in 17 bytes, `u8 e; u8 qs[16]`. y = KVALUES_FP4[code] *
// e8m0_half(e), values 0..16 the low nibbles and 16..32 the high (the codes are twice the E2M1 values, and
// the scale half of 2^(e - 127)). The product is exact: a small integer times a power of two. Blocks are
// 17 bytes, so only byte reads.
static __device__ __forceinline__ float e8m0_half(u32 e) {
    return __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
}
// KVALUES_FP4[code]: 0, 1, 2, 3, 4, 6, 8, 12 for codes 0..7, then 0 (not -0) and the others negated. The
// magnitudes are the nibbles of one constant, so no table is read from memory (a local array of 16 floats
// made the experts' product of a gpt-oss prompt 26 ms a launch).
static __device__ __forceinline__ float mxfp4_value(u32 code) {
    int magnitude = (int)((0xC8643210u >> (4 * (code & 7u))) & 15u);
    // An int of magnitude below 2^22 as float, exactly (small_int_to_float, defined below, written out here).
    return __int_as_float(0x4B400000 + ((code & 8u) ? -magnitude : magnitude)) - 12582912.0f;
}
static __device__ __forceinline__ float weight_mxfp4(const u8* row, u32 i) {
    const u8* b = row + 17ull * (i / 32);
    u32 l = i % 32;
    u32 byte = __ldcs(b + 1 + (l & 15));
    u32 code = l < 16 ? (byte & 15u) : (byte >> 4);
    return mxfp4_value(code) * e8m0_half(__ldcs(b));
}

// legacy::dequant_q8_0: blocks of 32 values in 34 bytes. y = code * d with signed 8-bit codes.
static __device__ __forceinline__ float weight_q8_0(const u8* row, u32 i) {
    const u8* b = row + 34ull * (i / 32);
    float d = half_to_float((u32)__ldcs(b) | ((u32)__ldcs(b + 1) << 8));
    return (float)(signed char)__ldcs(b + 2 + i % 32) * d;
}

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

// kquants::dequant_q4_k: blocks of 256 values in 144 bytes, in eight sub-blocks of 32.
// y = (d * scale) * code - (dmin * minimum): the multiplication, then the subtraction, each rounded.
// Sub-blocks 2j and 2j + 1 share 32 code bytes: the low nibbles are the first, the high the second.
static __device__ __forceinline__ float weight_q4_k(const u8* row, u32 i) {
    const u8* b = row + 144ull * (i / 256);
    u32 v = i % 256, sub = v / 32, l = v % 32;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    u32 scale, minimum;
    scale_min_k4(sub, b + 4, &scale, &minimum);
    float dl = d * (float)scale, ml = dmin * (float)minimum;
    u32 byte = b[16 + 32 * (sub / 2) + l];
    u32 code = (sub & 1u) ? (byte >> 4) : (byte & 15u);
    return dl * (float)code - ml;
}

// kquants::dequant_q5_k: blocks of 256 values in 176 bytes. As Q4_K with a fifth bit: byte l of qh
// holds the fifth bits of value l of all eight sub-blocks, sub-block s in bit s.
static __device__ __forceinline__ float weight_q5_k(const u8* row, u32 i) {
    const u8* b = row + 176ull * (i / 256);
    u32 v = i % 256, sub = v / 32, l = v % 32;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    u32 scale, minimum;
    scale_min_k4(sub, b + 4, &scale, &minimum);
    float dl = d * (float)scale, ml = dmin * (float)minimum;
    u32 byte = b[48 + 32 * (sub / 2) + l];
    u32 low = (sub & 1u) ? (byte >> 4) : (byte & 15u);
    u32 code = low + (((b[16 + l] >> sub) & 1u) << 4);
    return dl * (float)code - ml;
}

// kquants::dequant_q6_k: blocks of 256 values in 210 bytes, in two halves of 128. In each half, four
// groups of 32 six-bit codes: the low four bits are a nibble of ql (groups 0 and 2 from the first
// 32 bytes of the half, 1 and 3 from the next 32; groups 0 and 1 the low nibble, 2 and 3 the high),
// the high two bits are bit pair g of byte l of qh. y = (d * scale) * (code - 32), with one signed
// 8-bit scale per 16 values.
static __device__ __forceinline__ float weight_q6_k(const u8* row, u32 i) {
    const u8* b = row + 210ull * (i / 256);
    u32 v = i % 256, half = v / 128, w = v % 128, g = w / 32, l = w % 32;
    float d = half_to_float(le16(b + 208));
    u32 byte = b[64 * half + ((g & 1u) ? 32 : 0) + l];
    u32 low = g < 2 ? (byte & 15u) : (byte >> 4);
    u32 high = (b[128 + 32 * half + l] >> (2 * g)) & 3u;
    int code = (int)(low | (high << 4)) - 32;
    float scale = (float)(signed char)b[192 + 8 * half + 2 * g + l / 16];
    return d * scale * (float)code;
}

// ---- the values of one block, as one thread of a warp needs them ------------------------------------
//
// The kernels walk a row a block at a time. Thread `lane` of the warp needs, of each block, the values
// with index `lane` in each group of 32: one value of a block of 32, eight of a block of 256. The
// functions below compute exactly those, each with the arithmetic of `weight_<format>` above (and so
// of the reference decoder), but with what a whole block shares (its scales) worked out once.
//
// group_<format>(row, block, lane, v): v[g] = weight (block * BS + 32 * g + lane) of the row.

// Warps per block of the one-token kernels' launches (`WARPS_PER_BLOCK` in src/lib.rs), which
// one_<format> of the legacy formats sizes its shared memory by.
#define WARPS_PER_BLOCK_ONE 8
#define BS_f32 32
#define BS_f16 32
#define BS_bf16 32
#define BS_q4_0 32
#define BS_q5_0 32
#define BS_q8_0 32
#define BS_q4_k 256
#define BS_q5_k 256
#define BS_q6_k 256
#define BS_mxfp4 32
// The values decode_lanes_<format> gives one warp: 128, or a whole block of the K formats.
#define LANES_UNIT_f32 128
#define LANES_UNIT_f16 128
#define LANES_UNIT_bf16 128
#define LANES_UNIT_q4_0 128
#define LANES_UNIT_q5_0 128
#define LANES_UNIT_q8_0 128
#define LANES_UNIT_q4_k 256
#define LANES_UNIT_q5_k 256
#define LANES_UNIT_q6_k 256
#define LANES_UNIT_mxfp4 128

// How far linear_<format> unrolls its walk over the blocks of a row: four blocks of the 32-value
// formats, whose one load per block would otherwise wait in turn (measured: long rows 10 to 20% faster);
// none for the 256-value formats, which already decode eight values per step and lose speed when
// unrolled. Unrolling changes no order of additions.
#define UNROLL_f32 4
#define UNROLL_f16 4
#define UNROLL_bf16 4
#define UNROLL_q4_0 4
#define UNROLL_q5_0 4
#define UNROLL_q8_0 4
#define UNROLL_q4_k 1
#define UNROLL_q5_k 1
#define UNROLL_q6_k 1
#define UNROLL_mxfp4 4
// The same for linear_one_<format>, measured with weights read from memory (time_the_matrix_kernel):
// eight blocks of the 32-value formats (Q8_0 from 103 to 305 GB/s with this kernel), four for Q5_0,
// whose decoding is the limit, and none for the 256-value formats.
#define UNROLL_ONE_f32 8
#define UNROLL_ONE_f16 8
#define UNROLL_ONE_bf16 8
#define UNROLL_ONE_q4_0 8
#define UNROLL_ONE_q5_0 4
#define UNROLL_ONE_q8_0 8
#define UNROLL_ONE_q4_k 1
#define UNROLL_ONE_q5_k 1
#define UNROLL_ONE_q6_k 1
#define UNROLL_ONE_mxfp4 8
#define DO_PRAGMA(x) _Pragma(#x)
#define UNROLL(n) DO_PRAGMA(unroll n)

static __device__ __forceinline__ void group_f32(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_f32(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_f16(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_f16(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_bf16(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_bf16(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_q4_0(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_q4_0(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_q5_0(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_q5_0(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_q8_0(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_q8_0(row, 32 * blk + lane);
}

static __device__ __forceinline__ void group_mxfp4(const u8* row, u32 blk, u32 lane, float* v) {
    v[0] = weight_mxfp4(row, 32 * blk + lane);
}

// weight_q4_k for the eight sub-blocks of one block. One byte holds the values of sub-blocks 2j and
// 2j + 1 at position `lane`, so it is read once for both.
// The 16-byte head of a Q4_K or Q5_K block as four aligned 32-bit loads, where reading it byte by byte
// took about 28 loads per thread; a block is 144 or 176 bytes, a multiple of 16, and the weights start
// a GPU allocation, so its head is 16-byte aligned. Out of it, d and dmin, and the scale and minimum
// of each sub-block (scale_min_k4 on the same 12 bytes, now held in registers): dl[s] = d * scale and
// ml[s] = dmin * minimum, the products the reference decoder rounds.
static __device__ __forceinline__ void k4_head_words(u32 w0, u32 w1, u32 w2, u32 w3, float* dl, float* ml) {
    float d = half_to_float(w0 & 0xFFFFu), dmin = half_to_float(w0 >> 16);
    u32 words[3] = {w1, w2, w3};
    u8 q[12];
#pragma unroll
    for (u32 k = 0; k < 12; k++) {
        q[k] = (u8)(words[k / 4] >> (8 * (k % 4)));
    }
#pragma unroll
    for (u32 s = 0; s < 8; s++) {
        u32 scale, minimum;
        scale_min_k4(s, q, &scale, &minimum);
        dl[s] = d * (float)scale;
        ml[s] = dmin * (float)minimum;
    }
}

static __device__ __forceinline__ void k4_head(const u8* b, float* dl, float* ml) {
    const unsigned int* h = (const unsigned int*)b;
    k4_head_words(h[0], h[1], h[2], h[3], dl, ml);
}

static __device__ __forceinline__ void group_q4_k(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 144ull * blk;
    float dl[8], ml[8];
    k4_head(b, dl, ml);
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        u32 byte = b[16 + 32 * j + lane];
#pragma unroll
        for (u32 half = 0; half < 2; half++) {
            u32 code = half ? (byte >> 4) : (byte & 15u);
            v[2 * j + half] = dl[2 * j + half] * (float)code - ml[2 * j + half];
        }
    }
}

// weight_q5_k for the eight sub-blocks of one block; byte `lane` of qh holds all eight fifth bits.
static __device__ __forceinline__ void group_q5_k(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 176ull * blk;
    float dl[8], ml[8];
    k4_head(b, dl, ml);
    u32 qh = b[16 + lane];
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        u32 byte = b[48 + 32 * j + lane];
#pragma unroll
        for (u32 half = 0; half < 2; half++) {
            u32 sub = 2 * j + half;
            u32 low = half ? (byte >> 4) : (byte & 15u);
            u32 code = low + (((qh >> sub) & 1u) << 4);
            v[sub] = dl[sub] * (float)code - ml[sub];
        }
    }
}

// weight_q6_k for the eight groups of one block: two halves of four groups.
static __device__ __forceinline__ void group_q6_k(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 210ull * blk;
    float d = half_to_float(le16(b + 208));
#pragma unroll
    for (u32 half = 0; half < 2; half++) {
        u32 first = __ldcs(b + 64 * half + lane), second = __ldcs(b + 64 * half + 32 + lane);
        u32 qh = __ldcs(b + 128 + 32 * half + lane);
#pragma unroll
        for (u32 g = 0; g < 4; g++) {
            u32 byte = (g & 1u) ? second : first;
            u32 low = g < 2 ? (byte & 15u) : (byte >> 4);
            u32 high = (qh >> (2 * g)) & 3u;
            int code = (int)(low | (high << 4)) - 32;
            float scale = (float)(signed char)b[192 + 8 * half + 2 * g + lane / 16];
            v[4 * half + g] = d * scale * (float)code;
        }
    }
}

// ---- the formats with GPU kernels since 2026-11-17 --------------------------------------------------------
//
// Q4_1, Q5_1, Q2_K, Q3_K, the IQ formats and TQ1_0 / TQ2_0, which a model file chooses to fit a large model in
// little memory (Q3_K_M, Q2_K, IQ4_XS, IQ3_XXS, IQ2_M ...). Each weight_<format> below is its reference decoder
// in tensmath's src/quant/ (legacy.rs, kquants.rs, iquants.rs, small.rs), operation for operation, read a byte at a time:
// their blocks are not whole words (Q2_K is 84 bytes, IQ1_S 50). The 256-value formats' group_<format> asks
// weight_<format> for each of a lane's eight values, working out a block's scales again for each; that is the
// same arithmetic, so the same bits, and the cost of reading the weights a second time (decoding is cheap next to
// it for one token). The IQ formats read ggml's grids and sign tables, generated below.

#include "iq.cuh"
#include "griddep.cuh"

// Asks for the 128-byte line holding p in L2, without waiting for it.
static __device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// KVALUES_IQ4NL[code] for a code below 16, from the table's bytes held in four constant words: byte code & 7 of the
// first two words, or of the last two when bit 3 is set, read as a signed byte. The same integer, and so the same
// float, without a read from memory for each value.
static __device__ __forceinline__ int iq4nl_value(u32 code) {
    u32 lo = __byte_perm(KVALUES_IQ4NL_WORD0, KVALUES_IQ4NL_WORD1, code & 7u);
    u32 hi = __byte_perm(KVALUES_IQ4NL_WORD2, KVALUES_IQ4NL_WORD3, code & 7u);
    return (int)(signed char)((code & 8u) ? hi : lo);
}


// sign(s, j) of quant::mod: -1 if bit j of the sign byte s is set (KMASK_IQ2XS[j] = 1 << j), else 1.
static __device__ __forceinline__ float iq_sign(u32 s, u32 j) { return ((s >> j) & 1u) ? -1.0f : 1.0f; }
// Byte j of a grid entry (grid8 / grid4 of quant::mod: its little-endian bytes).
static __device__ __forceinline__ u32 byte_of64(u64 v, u32 j) { return (u32)(v >> (8 * j)) & 255u; }
static __device__ __forceinline__ u32 byte_of32(u32 v, u32 j) { return (v >> (8 * j)) & 255u; }

// legacy::dequant_q4_1: blocks of 32 in 20 bytes, `f16 d; f16 m; u8 qs[16]`. y = code * d + m.
static __device__ __forceinline__ float weight_q4_1(const u8* row, u32 i) {
    const u8* b = row + 20ull * (i / 32);
    u32 l = i % 32;
    float d = half_to_float(le16(b)), m = half_to_float(le16(b + 2));
    u32 byte = b[4 + (l & 15)];
    u32 code = l < 16 ? (byte & 15u) : (byte >> 4);
    return (float)code * d + m;
}

// legacy::dequant_q5_1: blocks of 32 in 24 bytes, `f16 d; f16 m; u8 qh[4]; u8 qs[16]`. As Q4_1 with a fifth bit,
// bit l of qh for value l.
static __device__ __forceinline__ float weight_q5_1(const u8* row, u32 i) {
    const u8* b = row + 24ull * (i / 32);
    u32 l = i % 32;
    float d = half_to_float(le16(b)), m = half_to_float(le16(b + 2));
    u32 qh = le32(b + 4);
    u32 byte = b[8 + (l & 15)];
    u32 code = (l < 16 ? (byte & 15u) : (byte >> 4)) | (((qh >> l) & 1u) << 4);
    return (float)code * d + m;
}

// kquants::dequant_q2_k: blocks of 256 in 84 bytes, `u8 scales[16]; u8 qs[64]; f16 d; f16 dmin`. Value v is in
// half n = v / 128; there, shift 2 j for j = (v % 128) / 32, the 16 values of sub-block `h` = (v % 32) / 16 read
// qs[32 n + 16 h + l]; its scale byte is the (8 n + 2 j + h)-th. y = dl * code - ml, dl = d * (s & 15),
// ml = dmin * (s >> 4).
static __device__ __forceinline__ float weight_q2_k(const u8* row, u32 i) {
    const u8* b = row + 84ull * (i / 256);
    u32 v = i % 256, n = v / 128, j = (v % 128) / 32, h = (v % 32) / 16, l = v % 16;
    float d = half_to_float(le16(b + 80)), dmin = half_to_float(le16(b + 82));
    u32 s = b[8 * n + 2 * j + h];
    float dl = d * (float)(s & 15u), ml = dmin * (float)(s >> 4);
    u32 code = (b[16 + 32 * n + 16 * h + l] >> (2 * j)) & 3u;
    return dl * (float)code - ml;
}

// kquants::dequant_q3_k: blocks of 256 in 110 bytes, `u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d`. Value v as
// in Q2_K; its high bit is bit 4 n + j of hmask[16 h + l], and a clear one subtracts 4. Scale k = 8 n + 2 j + h
// of the 16 six-bit scales: what the reference's aux words give for byte k, the low four bits from byte k % 8 of
// scales (its low nibble for k < 8, its high one beyond) and the high two from bits 2 (k / 4) of byte 8 + k % 4.
// y = dl * (low - high), dl = d * (scale - 32).
static __device__ __forceinline__ float weight_q3_k(const u8* row, u32 i) {
    const u8* b = row + 110ull * (i / 256);
    u32 v = i % 256, n = v / 128, j = (v % 128) / 32, h = (v % 32) / 16, l = v % 16;
    float d = half_to_float(le16(b + 108));
    u32 k = 8 * n + 2 * j + h;
    u32 lowsrc = b[96 + k % 8];
    u32 scale = (k < 8 ? (lowsrc & 15u) : (lowsrc >> 4)) | (((b[104 + k % 4] >> (2 * (k / 4))) & 3u) << 4);
    float dl = d * (float)((int)scale - 32);
    int low = (int)((b[32 + 32 * n + 16 * h + l] >> (2 * j)) & 3u);
    int high = (b[16 * h + l] & (1u << (4 * n + j))) ? 0 : 4;
    return dl * (float)(low - high);
}

// iquants::dequant_iq4_nl: blocks of 32 in 18 bytes, `f16 d; u8 qs[16]`; the nibbles index KVALUES_IQ4NL.
static __device__ __forceinline__ float weight_iq4_nl(const u8* row, u32 i) {
    const u8* b = row + 18ull * (i / 32);
    u32 l = i % 32;
    float d = half_to_float(le16(b));
    u32 byte = b[2 + (l & 15)];
    u32 code = l < 16 ? (byte & 15u) : (byte >> 4);
    return d * (float)iq4nl_value(code);
}

// iquants::dequant_iq4_xs: blocks of 256 in 136 bytes, `f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]`. Group
// ib = v / 32 has the six-bit scale ls (low four bits from scales_l, high two from scales_h); y = dl * value,
// dl = d * (ls - 32).
static __device__ __forceinline__ float weight_iq4_xs(const u8* row, u32 i) {
    const u8* b = row + 136ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = v % 32;
    float d = half_to_float(le16(b));
    u32 sh = le16(b + 2);
    int ls = (int)((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (int)(((sh >> (2 * ib)) & 3u) << 4);
    float dl = d * (float)(ls - 32);
    u32 byte = b[8 + 16 * ib + (l & 15)];
    u32 code = l < 16 ? (byte & 15u) : (byte >> 4);
    return dl * (float)iq4nl_value(code);
}

// iquants::dequant_iq2_xxs: blocks of 256 in 66 bytes, `f16 d; u16 qs[32]`. Group ib = v / 32 is the words a0, a1
// at 2 + 8 ib: byte l of a0 indexes IQ2XXS_GRID for its eight values l, the 7 bits at 7 l of a1 KSIGNS_IQ2XS, and
// its top four bits the scale: db = d * (0.5 + (a1 >> 28)) * 0.25, y = db * grid * sign.
static __device__ __forceinline__ float weight_iq2_xxs(const u8* row, u32 i) {
    const u8* b = row + 66ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 a0 = le32(b + 2 + 8 * ib), a1 = le32(b + 6 + 8 * ib);
    float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
    u32 g = byte_of64(IQ2XXS_GRID[(a0 >> (8 * l)) & 255u], j);
    u32 s = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
    return db * (float)g * iq_sign(s, j);
}

// iquants::dequant_iq2_xs: blocks of 256 in 74 bytes, `f16 d; u16 qs[32]; u8 scales[8]`. Each u16 a 9-bit index
// into IQ2XS_GRID and a 7-bit sign index; two four-bit scales a group, one for each 16 values.
static __device__ __forceinline__ float weight_iq2_xs(const u8* row, u32 i) {
    const u8* b = row + 74ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 sc = b[66 + ib];
    float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    u32 q = le16(b + 2 + 2 * (4 * ib + l));
    u32 g = byte_of64(IQ2XS_GRID[q & 511u], j);
    u32 s = KSIGNS_IQ2XS[q >> 9];
    return db * (float)g * iq_sign(s, j);
}

// iquants::dequant_iq2_s: blocks of 256 in 82 bytes, `f16 d; u8 qs[32]; u8 signs[32]; u8 qh[8]; u8 scales[8]`.
// 10-bit indices into IQ2S_GRID (the low eight bits in qs, the top two in qh), whole sign bytes.
static __device__ __forceinline__ float weight_iq2_s(const u8* row, u32 i) {
    const u8* b = row + 82ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 sc = b[74 + ib];
    float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    u32 index = (u32)b[2 + 4 * ib + l] | (((u32)b[66 + ib] << (8 - 2 * l)) & 0x300u);
    u32 g = byte_of64(IQ2S_GRID[index], j);
    u32 s = b[34 + 4 * ib + l];
    return db * (float)g * iq_sign(s, j);
}

// iquants::dequant_iq3_xxs: blocks of 256 in 98 bytes, `f16 d; u8 qs[96]`. qs[8 ib + 2 l] and qs[8 ib + 2 l + 1]
// index IQ3XXS_GRID for four values each; the word at 66 + 4 ib holds four sign indices and the scale:
// db = d * (0.5 + (a >> 28)) * 0.5.
static __device__ __forceinline__ float weight_iq3_xxs(const u8* row, u32 i) {
    const u8* b = row + 98ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 a = le32(b + 66 + 4 * ib);
    float db = d * (0.5f + (float)(a >> 28)) * 0.5f;
    u32 s = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
    u32 g = byte_of32(IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + j / 4]], j % 4);
    return db * (float)g * iq_sign(s, j);
}

// iquants::dequant_iq3_s: blocks of 256 in 110 bytes, `f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]`.
// Group G = v / 32: 9-bit indices into IQ3S_GRID (the ninth bit from qh[G]), whole sign bytes, and
// db = d * (1 + 2 s) with s the four-bit scale of G.
static __device__ __forceinline__ float weight_iq3_s(const u8* row, u32 i) {
    const u8* b = row + 110ull * (i / 256);
    u32 v = i % 256, G = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 sc = (b[106 + G / 2] >> (4 * (G % 2))) & 15u;
    float db = d * (float)(1 + 2 * (int)sc);
    u32 h = b[66 + G];
    u32 index = j < 4 ? ((u32)b[2 + 8 * G + 2 * l] | ((h << (8 - 2 * l)) & 256u))
                      : ((u32)b[2 + 8 * G + 2 * l + 1] | ((h << (7 - 2 * l)) & 256u));
    u32 g = byte_of32(IQ3S_GRID[index], j % 4);
    u32 s = b[74 + 4 * G + l];
    return db * (float)g * iq_sign(s, j);
}

// iquants::dequant_iq1_s: blocks of 256 in 50 bytes, `f16 d; u8 qs[32]; u16 qh[8]`. 11-bit indices into
// IQ1S_GRID, whose bytes are signed; y = dl * (grid + delta), dl = d * (2 ((h >> 12) & 7) + 1), delta -0.125 when
// the top bit of h is set, else 0.125 (IQ1S_DELTA).
static __device__ __forceinline__ float weight_iq1_s(const u8* row, u32 i) {
    const u8* b = row + 50ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    u32 h = le16(b + 34 + 2 * ib);
    float dl = d * (float)(2 * (int)((h >> 12) & 7u) + 1);
    float delta = (h & 0x8000u) ? -0.125f : 0.125f;
    u32 index = (u32)b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
    int g = (signed char)byte_of64(IQ1S_GRID[index], j);
    return dl * ((float)g + delta);
}

// iquants::dequant_iq1_m: blocks of 256 in 56 bytes, `u8 qs[32]; u8 qh[16]; u8 scales[8]`. The f16 scale d is
// the top four bits of each of the four u16 scale words; each group has two three-bit scales and each eight values
// their own delta sign (IQ1M_DELTA, 0.125).
static __device__ __forceinline__ float weight_iq1_m(const u8* row, u32 i) {
    const u8* b = row + 56ull * (i / 256);
    u32 v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    u32 s0 = le16(b + 48), s1 = le16(b + 50), s2 = le16(b + 52), s3 = le16(b + 54);
    float d = half_to_float((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    u32 word = le16(b + 48 + 2 * (ib / 2));
    u32 shift = 6 * (ib % 2) + (l < 2 ? 0 : 3);
    float dl = d * (float)(2 * (int)((word >> shift) & 7u) + 1);
    u32 h = b[32 + 2 * ib + l / 2];
    u32 index = (u32)b[4 * ib + l] | ((h << ((l % 2) ? 4 : 8)) & 0x700u);
    float delta = (h & ((l % 2) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    int g = (signed char)byte_of64(IQ1S_GRID[index], j);
    return dl * ((float)g + delta);
}

// small::dequant_tq1_0: blocks of 256 in 54 bytes, `u8 qs[48]; u8 qh[4]; f16 d`. Base-3 digits: digit n of
// byte q is ((q 3^n mod 256) * 3 >> 8) - 1. Values 0..160: digit v / 32 of qs[v % 32]; 160..240: digit u / 16 of
// qs[32 + u % 16]; 240..256: digit u / 4 of qh[u % 4]. y = trit * d.
static __device__ __forceinline__ float weight_tq1_0(const u8* row, u32 i) {
    const u8* b = row + 54ull * (i / 256);
    u32 v = i % 256, byte, n;
    if (v < 160) {
        byte = b[v % 32], n = v / 32;
    } else if (v < 240) {
        byte = b[32 + (v - 160) % 16], n = (v - 160) / 16;
    } else {
        byte = b[48 + (v - 240) % 4], n = (v - 240) / 4;
    }
    const u32 pow3[5] = {1, 3, 9, 27, 81};
    u32 q = (byte * pow3[n]) & 255u;
    int trit = (int)((q * 3) >> 8) - 1;
    return (float)trit * half_to_float(le16(b + 52));
}

// small::dequant_tq2_0: blocks of 256 in 66 bytes, `u8 qs[64]; f16 d`. Value v: code (qs[32 (v / 128) + v % 32]
// >> 2 ((v % 128) / 32)) & 3; y = (code - 1) * d.
static __device__ __forceinline__ float weight_tq2_0(const u8* row, u32 i) {
    const u8* b = row + 66ull * (i / 256);
    u32 v = i % 256;
    int code = (int)((b[32 * (v / 128) + v % 32] >> (2 * ((v % 128) / 32))) & 3u);
    return (float)(code - 1) * half_to_float(le16(b + 64));
}

// group_<format> of these formats: each of the lane's values asked of weight_<format>.
#define GROUP_BY_VALUE(FORMAT)                                                                      \
    static __device__ __forceinline__ void group_##FORMAT(const u8* row, u32 blk, u32 lane, float* v) { \
        _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                               \
            v[g] = weight_##FORMAT(row, BS_##FORMAT * blk + 32 * g + lane);                         \
        }                                                                                           \
    }
#define BS_q4_1 32
#define BS_q5_1 32
#define BS_iq4_nl 32
#define BS_q2_k 256
#define BS_q3_k 256
#define BS_iq4_xs 256
#define BS_iq3_xxs 256
#define BS_iq3_s 256
#define BS_iq2_xxs 256
#define BS_iq2_xs 256
#define BS_iq2_s 256
#define BS_iq1_s 256
#define BS_iq1_m 256
#define BS_tq1_0 256
#define BS_tq2_0 256
#define LANES_UNIT_q4_1 128
#define LANES_UNIT_q5_1 128
#define LANES_UNIT_iq4_nl 128
#define LANES_UNIT_q2_k 256
#define LANES_UNIT_q3_k 256
#define LANES_UNIT_iq4_xs 256
#define LANES_UNIT_iq3_xxs 256
#define LANES_UNIT_iq3_s 256
#define LANES_UNIT_iq2_xxs 256
#define LANES_UNIT_iq2_xs 256
#define LANES_UNIT_iq2_s 256
#define LANES_UNIT_iq1_s 256
#define LANES_UNIT_iq1_m 256
#define LANES_UNIT_tq1_0 256
#define LANES_UNIT_tq2_0 256
#define UNROLL_q4_1 4
#define UNROLL_q5_1 4
#define UNROLL_iq4_nl 4
#define UNROLL_q2_k 1
#define UNROLL_q3_k 1
#define UNROLL_iq4_xs 1
#define UNROLL_iq3_xxs 1
#define UNROLL_iq3_s 1
#define UNROLL_iq2_xxs 1
#define UNROLL_iq2_xs 1
#define UNROLL_iq2_s 1
#define UNROLL_iq1_s 1
#define UNROLL_iq1_m 1
#define UNROLL_tq1_0 1
#define UNROLL_tq2_0 1
#define UNROLL_ONE_q4_1 4
#define UNROLL_ONE_q5_1 4
#define UNROLL_ONE_iq4_nl 4
#define UNROLL_ONE_q2_k 1
#define UNROLL_ONE_q3_k 1
#define UNROLL_ONE_iq4_xs 1
#define UNROLL_ONE_iq3_xxs 1
#define UNROLL_ONE_iq3_s 1
#define UNROLL_ONE_iq2_xxs 1
#define UNROLL_ONE_iq2_xs 1
#define UNROLL_ONE_iq2_s 1
#define UNROLL_ONE_iq1_s 1
#define UNROLL_ONE_iq1_m 1
#define UNROLL_ONE_tq1_0 1
#define UNROLL_ONE_tq2_0 1
GROUP_BY_VALUE(q4_1)
GROUP_BY_VALUE(q5_1)
GROUP_BY_VALUE(iq4_nl)

// small::dequant_nvfp4 (since 2026-12-01): blocks of 64 values in 36 bytes, `u8 d[4]; u8 qs[32]`, four groups of 16
// values, group s with the scale ue4m3_half(d[s]); of a group's eight bytes the low nibbles are its values 0..8 and
// the high nibbles its values 8..16. y = KVALUES_FP4[code] * scale. small::ue4m3_half: 0 for the bytes 0 and 0x7F,
// else (exponent e = bits 3..6, mantissa m = bits 0..2) m * 2^-9 when e is 0 and (1 + m / 8) * 2^(e - 7) otherwise,
// halved. Every step of it is exact in float32, as is the product (an integer of at most 12 times one of at most 15
// times a power of two), so these are the reference's bits however they are reached: here m * 2^-10, or (8 + m) *
// 2^(e - 11) with the power of two built from its bits.
static __device__ __forceinline__ float ue4m3_half(u32 x) {
    u32 e = (x >> 3) & 15u, m = x & 7u;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    return e == 0u ? (float)m * 0.0009765625f : (float)(8u + m) * __uint_as_float((e + 116u) << 23);
}
static __device__ __forceinline__ float weight_nvfp4(const u8* row, u32 i) {
    const u8* b = row + 36ull * (i / 64);
    u32 l = i % 64, s = l / 16, j = l % 16;
    u32 byte = __ldcs(b + 4 + 8 * s + (j & 7u));
    u32 code = j < 8 ? (byte & 15u) : (byte >> 4);
    return mxfp4_value(code) * ue4m3_half(__ldcs(b + s));
}
#define BS_nvfp4 64
#define NVFP4_AHEAD 4
#define LANES_UNIT_nvfp4 128
#define UNROLL_nvfp4 2
#define UNROLL_ONE_nvfp4 4
GROUP_BY_VALUE(nvfp4)

// small::dequant_q2_0 (since 2026-12-07): blocks of 64 values in 18 bytes, `f16 d; u8 qs[16]`, four 2-bit codes a byte,
// the least significant first; y = (code - 1) * d, exact in float32 (d is a half, the factor -1 to 2). PrismML's
// Bonsai files (Hadamard-folded, `prism.hadamard.*`).
static __device__ __forceinline__ float weight_q2_0(const u8* row, u32 i) {
    const u8* b = row + 18ull * (i / 64);
    u32 j = i % 64;
    int code = (int)((__ldcs(b + 2 + j / 4) >> (2 * (j % 4))) & 3u);
    return (float)(code - 1) * half_to_float(le16(b));
}
#define BS_q2_0 64
#define LANES_UNIT_q2_0 128
#define UNROLL_q2_0 2
#define UNROLL_ONE_q2_0 4
GROUP_BY_VALUE(q2_0)

// small::dequant_q1_0 (since 2026-12-07): blocks of 128 values in 18 bytes, `f16 d; u8 qs[16]`; value j is d where bit
// j % 8 of byte j / 8 is set and -d where it is clear.
static __device__ __forceinline__ float weight_q1_0(const u8* row, u32 i) {
    const u8* b = row + 18ull * (i / 128);
    u32 j = i % 128;
    float d = half_to_float(le16(b));
    return ((__ldcs(b + 2 + j / 8) >> (j % 8)) & 1u) ? d : -d;
}
#define BS_q1_0 128
#define LANES_UNIT_q1_0 128
#define UNROLL_q1_0 1
#define UNROLL_ONE_q1_0 2
GROUP_BY_VALUE(q1_0)

// dtype::f8_e4m3_to_f32 (since 2026-12-04): one byte a value, OCP FP8 E4M3 (sign bit 7, exponent bits 3..6 with bias 7,
// mantissa bits 0..2): NaN for 0x7F and 0xFF (no infinities), m * 2^-9 when the exponent e is 0, else (1 + m / 8) *
// 2^(e - 7), negated with the sign bit. Every value is exact in float32, so these are the decoder's bits however they
// are reached: here (8 + m) * 2^(e - 10), the power of two built from its bits. The weight's `.scale` is the
// product's affine step, as NVFP4's is.
static __device__ __forceinline__ float weight_f8(const u8* row, u32 i) {
    u32 x = row[i], ax = x & 0x7Fu, e = ax >> 3, m = ax & 7u;
    if (ax == 0x7Fu) return __uint_as_float(0x7FC00000u);
    float v = e == 0u ? (float)m * 0.001953125f : (float)(8u + m) * __uint_as_float((e + 117u) << 23);
    return (x & 0x80u) ? -v : v;
}
#define BS_f8 32
#define LANES_UNIT_f8 128
#define UNROLL_f8 4
#define UNROLL_ONE_f8 8
GROUP_BY_VALUE(f8)

// The 256-value formats people use most, with what a lane's eight values of a block share read once: for lane k,
// value 32 g + k of the block is in the same place of each group g, so its bytes are at offsets known before the
// loop. The arithmetic of each value is weight_<format>'s, in the same order.

// Q2_K: lane k reads qs bytes 16 + 16 h + l and 48 + 16 h + l (h = k / 16, l = k % 16), one for each half, and
// the scale bytes 8 n + 2 j + h.
static __device__ __forceinline__ void group_q2_k(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 84ull * blk;
    u32 h = lane / 16, l = lane % 16;
    float d = half_to_float(le16(b + 80)), dmin = half_to_float(le16(b + 82));
#pragma unroll
    for (u32 n = 0; n < 2; n++) {
        u32 q = b[16 + 32 * n + 16 * h + l];
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            u32 s = b[8 * n + 2 * j + h];
            float dl = d * (float)(s & 15u), ml = dmin * (float)(s >> 4);
            v[4 * n + j] = dl * (float)((q >> (2 * j)) & 3u) - ml;
        }
    }
}

// Q3_K: lane k reads its hmask byte 16 h + l once, its two qs bytes, and the scale bytes of sub-blocks with its h.
static __device__ __forceinline__ void group_q3_k(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 110ull * blk;
    u32 h = lane / 16, l = lane % 16;
    float d = half_to_float(le16(b + 108));
    u32 hm = b[16 * h + l];
#pragma unroll
    for (u32 n = 0; n < 2; n++) {
        u32 q = b[32 + 32 * n + 16 * h + l];
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            u32 k = 8 * n + 2 * j + h;
            u32 lowsrc = b[96 + k % 8];
            u32 scale = (k < 8 ? (lowsrc & 15u) : (lowsrc >> 4)) | (((b[104 + k % 4] >> (2 * (k / 4))) & 3u) << 4);
            float dl = d * (float)((int)scale - 32);
            int low = (int)((q >> (2 * j)) & 3u);
            int high = (hm & (1u << (4 * n + j))) ? 0 : 4;
            v[4 * n + j] = dl * (float)(low - high);
        }
    }
}

// IQ4_XS: group g is the 32 values of scale g; lane k reads one code byte of each.
static __device__ __forceinline__ void group_iq4_xs(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 136ull * blk;
    float d = half_to_float(le16(b));
    u32 sh = le16(b + 2);
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        int ls = (int)((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        float dl = d * (float)(ls - 32);
        u32 byte = b[8 + 16 * ib + (lane & 15)];
        u32 code = lane < 16 ? (byte & 15u) : (byte >> 4);
        v[ib] = dl * (float)iq4nl_value(code);
    }
}

// The grid formats: lane k is value j = k % 8 of the eight given by index l = k / 8 of each group.
static __device__ __forceinline__ void group_iq2_xxs(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 66ull * blk;
    u32 l = lane / 8, j = lane % 8;
    float d = half_to_float(le16(b));
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 a1 = le32(b + 6 + 8 * ib);
        float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        u32 g = byte_of64(IQ2XXS_GRID[b[2 + 8 * ib + l]], j);
        u32 s = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
        v[ib] = db * (float)g * iq_sign(s, j);
    }
}

static __device__ __forceinline__ void group_iq2_xs(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 74ull * blk;
    u32 l = lane / 8, j = lane % 8;
    float d = half_to_float(le16(b));
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 sc = b[66 + ib];
        float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
        u32 q = le16(b + 2 + 2 * (4 * ib + l));
        u32 g = byte_of64(IQ2XS_GRID[q & 511u], j);
        v[ib] = db * (float)g * iq_sign(KSIGNS_IQ2XS[q >> 9], j);
    }
}

static __device__ __forceinline__ void group_iq2_s(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 82ull * blk;
    u32 l = lane / 8, j = lane % 8;
    float d = half_to_float(le16(b));
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 sc = b[74 + ib];
        float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
        u32 index = (u32)b[2 + 4 * ib + l] | (((u32)b[66 + ib] << (8 - 2 * l)) & 0x300u);
        u32 g = byte_of64(IQ2S_GRID[index], j);
        v[ib] = db * (float)g * iq_sign(b[34 + 4 * ib + l], j);
    }
}

static __device__ __forceinline__ void group_iq3_xxs(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 98ull * blk;
    u32 l = lane / 8, j = lane % 8;
    float d = half_to_float(le16(b));
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 a = le32(b + 66 + 4 * ib);
        float db = d * (0.5f + (float)(a >> 28)) * 0.5f;
        u32 s = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
        u32 g = byte_of32(IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + j / 4]], j % 4);
        v[ib] = db * (float)g * iq_sign(s, j);
    }
}

static __device__ __forceinline__ void group_iq3_s(const u8* row, u32 blk, u32 lane, float* v) {
    const u8* b = row + 110ull * blk;
    u32 l = lane / 8, j = lane % 8;
    float d = half_to_float(le16(b));
#pragma unroll
    for (u32 G = 0; G < 8; G++) {
        u32 sc = (b[106 + G / 2] >> (4 * (G % 2))) & 15u;
        float db = d * (float)(1 + 2 * (int)sc);
        u32 h = b[66 + G];
        u32 index = j < 4 ? ((u32)b[2 + 8 * G + 2 * l] | ((h << (8 - 2 * l)) & 256u))
                          : ((u32)b[2 + 8 * G + 2 * l + 1] | ((h << (7 - 2 * l)) & 256u));
        u32 g = byte_of32(IQ3S_GRID[index], j % 4);
        v[G] = db * (float)g * iq_sign(b[74 + 4 * G + l], j);
    }
}
GROUP_BY_VALUE(iq1_s)
GROUP_BY_VALUE(iq1_m)
GROUP_BY_VALUE(tq1_0)
GROUP_BY_VALUE(tq2_0)

// ---- the kernels ---------------------------------------------------------------------------------

// How many rows of activations one warp multiplies a weight row with at a time. Each thread keeps
// one running sum per token, so this is also a number of registers.
#define TOKENS 8

// Steps 2 to 5 of the dot product's definition, across the 32 threads of a warp: on return, thread 0
// holds the sum. After each line, thread k holds what the comment says for the k named; a thread
// beyond the named ones holds a sum nobody reads.
static __device__ __forceinline__ float reduce_lanes(float sum) {
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 8);   // k < 8 and 16 <= k < 24: acc[k] + acc[k+8]
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 16);  // k < 8: s8[k] = (acc[k] + acc[8+k]) + (acc[16+k] + acc[24+k])
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 4);   // k < 4: s4[k] = s8[k] + s8[k+4]
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 2);   // k < 2: s2[k] = s4[k] + s4[k+2]
    sum = sum + __shfl_down_sync(0xffffffffu, sum, 1);   // k = 0: s = s2[0] + s2[1]
    return sum;
}

// ---- a few tokens, their activations staged in shared memory ------------------------------------------
//
// The products of 2 to 15 tokens (speculative decoding checks a few proposed tokens at once) read every weight
// once for all the tokens. Read from global memory, the tokens' activations (16 KB a token for 4,096 columns)
// were fetched again by every warp, from L2 once four tokens no longer fit in L1: the kernels read weights at a
// quarter of memory's speed (Nsight Compute, Llama-3.1-8B, 2026-11-16). Here a block's warps copy FEW_COLS columns of
// all its tokens into shared memory together, then each warp walks its rows' blocks in those columns reading the
// activations from there; each sum still takes its values in column order, one fused multiply-add each.
// Llama-3.1-8B's exact call of 2 / 3 / 4 tokens: 17.5 / 23.4 / 26.9 ms -> 17.6 / 22.0 / 24.9 (one token 14.1);
// its Q4_K kernel 96 -> 60 us a launch, now held by its registers (121 a thread, a third of the warps an SM
// holds). Tried and dropped: __launch_bounds__(128, 6) on linear_few_quad (85 registers, spilled): 27.4 ms for 4.

// Columns of activations staged at a time: four blocks of the K formats, 32 of the others.
#define FEW_COLS 1024

// xs[k * FEW_COLS + j] = column c0 + j of token k (rows of `cols` floats from `token`), for k < tokens and
// j < FEW_COLS, 0 beyond the row: copied by the whole block, 16 bytes at a time. `token` must be 16-byte aligned
// and `cols` a multiple of 4.
static __device__ __forceinline__ void stage_tokens(const float* token, u32 cols, u32 c0, u32 tokens, float* xs) {
    for (u32 i = threadIdx.x; i < tokens * (FEW_COLS / 4); i += blockDim.x) {
        u32 k = i / (FEW_COLS / 4), j = i % (FEW_COLS / 4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c0 + 4 * j < cols) v = ((const float4*)(token + (u64)k * cols + c0))[j];
        ((float4*)xs)[i] = v;
    }
}

// Defines two kernels for one format.
//
// linear_<format>(w, first_row, row_bytes, x, y, cols, n, rows, tasks_per_warp, first_output)
//     y[first_output + r * n + t] = dot(weight row first_row + r, x row t), for r < rows and t < n.
//     `w` holds whole rows of `row_bytes` bytes; `x` holds n rows of `cols` f32; `y` gets rows * n
//     f32 from `first_output` on, the n values of a weight row together, which is the layout of the
//     CPU's `products`. `first_output` lets several matrices that share `x` write into one `y`.
//
//     A task is one weight row with up to TOKENS consecutive rows of x; there are
//     rows * ceil(n / TOKENS) tasks. Warp number v of the whole launch does tasks
//     v * tasks_per_warp .. (v + 1) * tasks_per_warp, as far as they exist. Launch with blocks of a
//     whole number of warps (a multiple of 32 threads) and enough blocks to cover every task.
//
// decode_<format>(w, out, count)
//     out[i] = weight i of the row at w, for i < count: the decoder alone, for the tests.
//     Launch with any block size; one thread per value.
//
// decode_lanes_rows_<format>(w, out, rows, units_per_row, blocks_per_row, row_bytes, pad)
//     The same for `rows` rows of `blocks_per_row` blocks (rows row_bytes apart), each padded to `units_per_row`
//     whole units: the values past a row's last block are `pad`. exact.cu takes rows of a multiple of 32 values
//     this way, padded to a multiple of 128: the weights with -0 and the activations with +0, so that each
//     padded step of a sum is fma(-0, +0, s), whose product is exactly -0, and -0 + s is s for every s (+0 when s
//     is +0, -0 when s is -0): no sum changes. Launch with blocks of whole warps and a warp for every unit.
//
// decode_lanes_<format>(w, out, units)
//     The values of whole rows of a multiple of 128 values in the order exact.cu reads them: in each group
//     of 128 columns, position 4k + j holds column 32j + k, so that thread k of a warp finds the four values
//     it takes from the group, in the definition's order, side by side. out[i] = weight c of the rows at w,
//     with c = i - i % 128 + 32 * (i % 4) + (i % 128) / 4, for i < units * LANES_UNIT_<format>: a unit is
//     128 values, or a block of 256 for the K formats, and one warp decodes it with group_<format>, as the
//     products do (thread k takes value k of each group of 32), and stores thread k's four values of each
//     group of 128 at once. decode_lanes_f32 also puts activations in this order. Launch with blocks of
//     whole warps and a warp for every unit.
#define DEFINE_KERNELS(FORMAT)                                                                      \
    extern "C" __global__ void linear_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,          \
                                                const float* x, float* y, u32 cols, u32 n,        \
                                                u32 rows, u32 tasks_per_warp, u64 first_output) {  \
        u32 lane = threadIdx.x % 32;                                                                \
        u64 warp = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                          \
        u32 token_groups = (n + TOKENS - 1) / TOKENS;                                               \
        u64 tasks = (u64)rows * token_groups;                                                       \
        u32 whole = cols - cols % 32;                                                               \
        /* Every thread of a warp has the same task numbers, so the warp stays in step. */          \
        for (u32 j = 0; j < tasks_per_warp; j++) {                                                  \
            u64 task = warp * tasks_per_warp + j;                                                   \
            if (task >= tasks) {                                                                    \
                break;                                                                              \
            }                                                                                       \
            u64 r = task / token_groups;                                                            \
            u32 first_token = (u32)(task % token_groups) * TOKENS;                                  \
            u32 tokens = min((u32)TOKENS, n - first_token);                                         \
            const u8* row = w + (first_row + r) * row_bytes;                                        \
            const float* token = x + (u64)first_token * cols;                                       \
            /* Step 1 of the definition: this thread's lane, for each token of the task. */         \
            float sum[TOKENS];                                                                      \
            for (u32 t = 0; t < TOKENS; t++) {                                                      \
                sum[t] = 0.0f;                                                                      \
            }                                                                                       \
            /* A block at a time; within it the same values in the same order as one at a time.  */ \
            /* Unrolled for the 32-value formats, so that the loads of later blocks are on their  */ \
            /* way while the sums wait (UNROLL_<format>).                                           */ \
            UNROLL(UNROLL_##FORMAT) for (u32 blk = 0; blk < whole / BS_##FORMAT; blk++) {          \
                float v[BS_##FORMAT / 32];                                                          \
                group_##FORMAT(row, blk, lane, v);                                                  \
                for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                                        \
                    u32 i = blk * BS_##FORMAT + 32 * g + lane;                                      \
                    for (u32 t = 0; t < tokens; t++) {                                              \
                        sum[t] = fmaf(v[g], token[(u64)t * cols + i], sum[t]);                      \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            for (u32 t = 0; t < tokens; t++) {                                                      \
                float s = reduce_lanes(sum[t]);                                                     \
                if (lane == 0) {                                                                    \
                    /* Step 6: the values beyond the last whole group of 32, in order. */           \
                    for (u32 i = whole; i < cols; i++) {                                            \
                        s = fmaf(weight_##FORMAT(row, i), token[(u64)t * cols + i], s);             \
                    }                                                                               \
                    y[first_output + r * n + first_token + t] = s;                                  \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    template <u32 T>                                                                                \
    static __device__ __forceinline__ void few_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,  \
                                                         const float* x, float* y, u32 cols, u32 n, \
                                                         u32 rows, u64 first_output) {              \
        u32 lane = threadIdx.x % 32;                                                                \
        u64 r = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                             \
        u32 first_token = blockIdx.y * T;                                                           \
        if (r >= rows || first_token >= n) {                                                        \
            return;                                                                                 \
        }                                                                                           \
        u32 tokens = min(T, n - first_token);                                                       \
        const u8* row = w + (first_row + r) * row_bytes;                                            \
        const float* token = x + (u64)first_token * cols;                                           \
        u32 whole = cols - cols % 32;                                                               \
        float sum[T];                                                                               \
        _Pragma("unroll") for (u32 t = 0; t < T; t++) {                                             \
            sum[t] = 0.0f;                                                                          \
        }                                                                                           \
        UNROLL(UNROLL_ONE_##FORMAT) for (u32 blk = 0; blk < whole / BS_##FORMAT; blk++) {          \
            float v[BS_##FORMAT / 32];                                                              \
            group_##FORMAT(row, blk, lane, v);                                                      \
            _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                          \
                u32 i = blk * BS_##FORMAT + 32 * g + lane;                                          \
                _Pragma("unroll") for (u32 t = 0; t < T; t++) {                                     \
                    if (t < tokens) {                                                               \
                        sum[t] = fmaf(v[g], token[(u64)t * cols + i], sum[t]);                      \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        _Pragma("unroll") for (u32 t = 0; t < T; t++) {                                             \
            if (t < tokens) {                                                                       \
                float s = reduce_lanes(sum[t]);                                                     \
                if (lane == 0) {                                                                    \
                    for (u32 i = whole; i < cols; i++) {                                            \
                        s = fmaf(weight_##FORMAT(row, i), token[(u64)t * cols + i], s);             \
                    }                                                                               \
                    y[first_output + r * n + first_token + t] = s;                                  \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void linear_few2_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,     \
                                                     const float* x, float* y, u32 cols, u32 n,   \
                                                     u32 rows, u64 first_output) {                \
        few_##FORMAT<2>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);               \
    }                                                                                               \
    extern "C" __global__ void linear_few4_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,     \
                                                     const float* x, float* y, u32 cols, u32 n,   \
                                                     u32 rows, u64 first_output) {                \
        few_##FORMAT<4>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);               \
    }                                                                                               \
    extern "C" __global__ void linear_few8_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,     \
                                                     const float* x, float* y, u32 cols, u32 n,   \
                                                     u32 rows, u64 first_output) {                \
        few_##FORMAT<8>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);               \
    }                                                                                               \
    template <u32 T>                                                                                \
    static __device__ __forceinline__ void few_staged_##FORMAT(const u8* w, u64 first_row,          \
                                                                u64 row_bytes, const float* x, float* y, \
                                                                u32 cols, u32 n, u32 rows,          \
                                                                u64 first_output) {                 \
        extern __shared__ float xs[];                                                               \
        u32 lane = threadIdx.x % 32;                                                                \
        u64 r = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                             \
        u32 first_token = blockIdx.y * T;                                                           \
        u32 tokens = min(T, n - first_token);                                                       \
        bool live = r < rows;                                                                       \
        const u8* row = w + (first_row + (live ? r : 0)) * row_bytes;                               \
        const float* token = x + (u64)first_token * cols;                                           \
        u32 whole = cols - cols % 32;                                                               \
        float sum[T];                                                                               \
        _Pragma("unroll") for (u32 t = 0; t < T; t++) sum[t] = 0.0f;                                \
        for (u32 c0 = 0; c0 < whole; c0 += FEW_COLS) {                                              \
            u32 chunk = min((u32)FEW_COLS, whole - c0);                                             \
            __syncthreads();                                                                        \
            stage_tokens(token, cols, c0, tokens, xs);                                              \
            __syncthreads();                                                                        \
            if (!live) continue;                                                                    \
            UNROLL(UNROLL_ONE_##FORMAT) for (u32 b = 0; b < chunk / BS_##FORMAT; b++) {             \
                float v[BS_##FORMAT / 32];                                                          \
                group_##FORMAT(row, c0 / BS_##FORMAT + b, lane, v);                                 \
                _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                      \
                    u32 j = b * BS_##FORMAT + 32 * g + lane;                                        \
                    _Pragma("unroll") for (u32 t = 0; t < T; t++) {                                 \
                        if (t < tokens) sum[t] = fmaf(v[g], xs[t * FEW_COLS + j], sum[t]);          \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        _Pragma("unroll") for (u32 t = 0; t < T; t++) {                                             \
            if (t < tokens) {                                                                       \
                float s = reduce_lanes(sum[t]);                                                     \
                if (lane == 0 && live) {                                                            \
                    for (u32 i = whole; i < cols; i++) {                                            \
                        s = fmaf(weight_##FORMAT(row, i), token[(u64)t * cols + i], s);             \
                    }                                                                               \
                    y[first_output + r * n + first_token + t] = s;                                  \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void linear_few_staged2_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                            const float* x, float* y, u32 cols, u32 n, \
                                                            u32 rows, u64 first_output) {           \
        few_staged_##FORMAT<2>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);        \
    }                                                                                               \
    extern "C" __global__ void linear_few_staged4_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                            const float* x, float* y, u32 cols, u32 n, \
                                                            u32 rows, u64 first_output) {           \
        few_staged_##FORMAT<4>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);        \
    }                                                                                               \
    extern "C" __global__ void linear_few_staged8_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                            const float* x, float* y, u32 cols, u32 n, \
                                                            u32 rows, u64 first_output) {           \
        few_staged_##FORMAT<8>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);        \
    }                                                                                               \
    extern "C" __global__ void decode_##FORMAT(const u8* w, float* out, u32 count) {              \
        u32 i = blockIdx.x * blockDim.x + threadIdx.x;                                              \
        if (i < count) {                                                                            \
            out[i] = weight_##FORMAT(w, i);                                                         \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void decode_lanes_##FORMAT(const u8* w, float* out, u32 units) {        \
        constexpr u32 U = LANES_UNIT_##FORMAT, PER = BS_##FORMAT / 32;                              \
        u32 lane = threadIdx.x % 32;                                                                \
        u32 unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                               \
        if (unit >= units) {                                                                        \
            return;                                                                                 \
        }                                                                                           \
        /* v[i] = value 32 i + lane of the unit. */                                                 \
        float v[U / 32];                                                                            \
        _Pragma("unroll") for (u32 b = 0; b < U / BS_##FORMAT; b++) {                               \
            group_##FORMAT(w, unit * (U / BS_##FORMAT) + b, lane, v + b * PER);                     \
        }                                                                                           \
        float4* o = (float4*)(out + (u64)unit * U);                                                 \
        _Pragma("unroll") for (u32 q = 0; q < U / 128; q++) {                                       \
            o[32 * q + lane] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);     \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void decode_lanes_rows_##FORMAT(const u8* w, float* out, u32 rows,      \
                                                           u32 units_per_row, u32 blocks_per_row,  \
                                                           u64 row_bytes, float pad) {             \
        constexpr u32 U = LANES_UNIT_##FORMAT, PER = BS_##FORMAT / 32, B = U / BS_##FORMAT;        \
        u32 lane = threadIdx.x % 32;                                                                \
        u64 task = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                          \
        if (task >= (u64)rows * units_per_row) {                                                   \
            return;                                                                                 \
        }                                                                                           \
        const u8* row = w + (task / units_per_row) * row_bytes;                                     \
        u32 unit = (u32)(task % units_per_row);                                                     \
        float v[U / 32];                                                                            \
        _Pragma("unroll") for (u32 b = 0; b < B; b++) {                                             \
            if (unit * B + b < blocks_per_row) {                                                    \
                group_##FORMAT(row, unit * B + b, lane, v + b * PER);                               \
            } else {                                                                                \
                _Pragma("unroll") for (u32 p = 0; p < PER; p++) v[b * PER + p] = pad;               \
            }                                                                                       \
        }                                                                                           \
        float4* o = (float4*)(out + task * U);                                                      \
        _Pragma("unroll") for (u32 q = 0; q < U / 128; q++) {                                       \
            o[32 * q + lane] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);     \
        }                                                                                           \
    }

// ---- one token, several matrices in one launch -------------------------------------------------------
//
// linear_one3_<format>, linear_quad3_<format>, linear_octo3_<format>(row_bytes, x, cols, then for each of
//     three parts: w, first_row, y, rows, bias, affine, has_bias, scale)
// linear_fast3_<format>(row_bytes, qs, dq, cols, the same three parts)
//     The one-token products of up to three matrices of the same format and width with the same x (Q, K
//     and V; gate and up), in one launch: block row blockIdx.y of the grid is part blockIdx.y, which runs
//     the single kernel's body on its own arguments (first_output 0; y already at the part's place). The
//     grid is as wide as the widest part needs; a part's blocks beyond its rows end at once, as the last
//     block of any launch does. The same bits as one launch a part; a small matrix (K and V of a small
//     model, a few hundred kilobytes) alone fills too little of the GPU to read at its speed.
#define PART_ARGS(i)                                                                                \
    const u8 *w##i, u64 first_row##i, float *y##i, u32 rows##i, const float *bias##i, u32 affine##i, \
        u32 has_bias##i, float scale##i
#define PART_ARGS3 PART_ARGS(0), PART_ARGS(1), PART_ARGS(2)
#define PICK(name) (blockIdx.y == 0 ? name##0 : blockIdx.y == 1 ? name##1 : name##2)
#define PICKED                                                                                      \
    const u8* w = PICK(w);                                                                          \
    u64 first_row = PICK(first_row);                                                                \
    float* y = PICK(y);                                                                             \
    u32 rows = PICK(rows);                                                                          \
    const float* bias = PICK(bias);                                                                 \
    u32 affine = PICK(affine), has_bias = PICK(has_bias);                                           \
    float scale = PICK(scale);

// ---- the kernel for one token ---------------------------------------------------------------------
//
// linear_one_<format>(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine, has_bias,
//                     scale)
//     linear_<format> for n = 1, with the same bits: y[first_output + r] = dot(weight row first_row + r,
//     x), then, when `affine`, finish's step v * scale + b with b = bias[first_row + r] (0 without
//     `has_bias`), so that a product for one token needs no finish launch after it. One warp per row, thread k keeping lane k of the definition. With a single running sum per
//     thread the walk over the row is straight code, which the compiler unrolls (UNROLL_ONE_<format>
//     blocks at a time) so that many loads are on their way at once; generating text is one token at a
//     time, and its speed is that of reading the weights.
//
//     Launch with blocks of a whole number of warps and at least `rows` warps in all.
//
// linear_one_moe_<format>(w, expert_rows, row_bytes, ids, x, x_step, y, y_step, cols, rows, scales, affine)
//     The same product for the experts a token chose, all in one launch: block row y of the grid is the
//     slot, whose expert ids[y] owns weight rows ids[y] * expert_rows ..; it reads x + y * x_step and
//     writes rows values from y + y * y_step, with, when `affine`, v * scale + 0, the scale scales[ids[y]]
//     (1 without `has_scales`): what linear_one_<format> and then finish compute for that expert's rows.
//     Launch with grid (ceil(rows / warps per block), slots).
#define DEFINE_ONE(FORMAT)                                                                          \
    DEFINE_ONE_BODY(FORMAT)                                                                         \
    DEFINE_ONE_ENTRIES(FORMAT)
#define DEFINE_ONE_BODY(FORMAT)                                                                     \
    static __device__ __forceinline__ void one_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                         const float* x, float* y, u32 cols,       \
                                                         u32 rows, u64 first_output,                \
                                                         const float* bias, u32 affine,             \
                                                         u32 has_bias, float scale) {               \
        u32 lane = threadIdx.x % 32;                                                                \
        u64 r = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                             \
        if (r >= rows) {                                                                            \
            return;                                                                                 \
        }                                                                                           \
        const u8* row = w + (first_row + r) * row_bytes;                                            \
        u32 whole = cols - cols % 32;                                                               \
        float sum = 0.0f;                                                                           \
        UNROLL(UNROLL_ONE_##FORMAT) for (u32 blk = 0; blk < whole / BS_##FORMAT; blk++) {          \
            float v[BS_##FORMAT / 32];                                                              \
            group_##FORMAT(row, blk, lane, v);                                                      \
            _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                          \
                sum = fmaf(v[g], x[blk * BS_##FORMAT + 32 * g + lane], sum);                        \
            }                                                                                       \
        }                                                                                           \
        float s = reduce_lanes(sum);                                                                \
        if (lane == 0) {                                                                            \
            /* Step 6: the values beyond the last whole group of 32, in order. */                   \
            for (u32 i = whole; i < cols; i++) {                                                    \
                s = fmaf(weight_##FORMAT(row, i), x[i], s);                                         \
            }                                                                                       \
            if (affine) {                                                                           \
                float b = has_bias ? bias[first_row + r] : 0.0f;                                    \
                s = s * scale + b;                                                                  \
            }                                                                                       \
            y[first_output + r] = s;                                                                \
        }                                                                                           \
    }
#define DEFINE_ONE_ENTRIES(FORMAT)                                                                  \
    extern "C" __global__ void linear_one_##FORMAT(const u8* w, u64 first_row, u64 row_bytes,      \
                                                    const float* x, float* y, u32 cols, u32 rows,  \
                                                    u64 first_output, const float* bias, u32 affine, \
                                                    u32 has_bias, float scale) {                   \
        one_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine, has_bias, \
                     scale);                                                                        \
    }                                                                                               \
    extern "C" __global__ void linear_one_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_bytes, \
                                                        const u32* ids, const float* x, u64 x_step,  \
                                                        float* y, u64 y_step, u32 cols, u32 rows,    \
                                                        const float* scales, u32 has_scales,         \
                                                        u32 affine) {                                \
        u32 slot = blockIdx.y, e = ids[slot];                                                       \
        float scale = has_scales ? scales[e] : 1.0f;                                                \
        one_##FORMAT(w, (u64)e * expert_rows, row_bytes, x + slot * x_step, y + slot * y_step, cols, \
                     rows, 0, y, affine, 0, scale);                                                 \
    }                                                                                               \
    extern "C" __global__ void linear_one3_##FORMAT(u64 row_bytes, const float* x, u32 cols, PART_ARGS3) { \
        PICKED                                                                                      \
        one_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, 0, bias, affine, has_bias, scale);  \
    }

// ---- the kernel for one token, for the formats with blocks of 32 values ------------------------------
//
// one_<format> for Q4_0, Q5_0 and Q8_0: the same products in the same order (lane k takes value k of each
// block, block after block), with another way of reading the blocks. Asked value by value, a block is
// read in pieces of one or two bytes by every thread, eight loads a value for Q5_0, and reading waits for
// them (Q5_0 at 120 GB/s). Here thread i reads all of block i, 32 blocks at a time, in two-byte words
// (every block of these formats is a whole number of them), and decodes it whole; the warp passes the
// values through shared memory, a block to a row (rows of 33, so that neither the writes nor the reads
// meet in a bank), and thread k reads back column k: value k of each block, in block order.
//
// The codes become floats by small_int_to_float, the same value (they are small integers) without the
// conversion unit, which takes a quarter of the time here otherwise.
//
// Each round's 16 values of x are loaded before its blocks are decoded (2026-11-15): a warp issues in order, and
// loaded inside the sum each held it up once a block (Qwen3-0.6B's Q8_0 products 13% faster a token).
// Tried and dropped: also fetching the next round's block words ahead, which needs 72 registers a thread
// where this takes 40, halving the blocks an SM holds: faster for gemma-4-E2B's large matrices, slower for
// the merged launches of small ones. Loading x ahead in linear_one_<format> and linear_quad_<format> gained
// nothing (the compiler already schedules those loads early).

// An int of magnitude below 2^22 as float, exactly: the bits 0x4B400000 + i are the float 1.5 * 2^23 + i,
// and the subtraction of 1.5 * 2^23 is exact.
static __device__ __forceinline__ float small_int_to_float(int i) {
    return __int_as_float(0x4B400000 + i) - 12582912.0f;
}

// half_<format>(words, half, v): values 16 half .. 16 half + 15 of the block at `words`, as block_<format>.
static __device__ __forceinline__ void half_q4_0(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[1 + j];
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 byte = (two >> (8 * e)) & 255u;
            v[2 * j + e] = small_int_to_float((int)(half ? (byte >> 4) : (byte & 15u)) - 8) * d;
        }
    }
}
static __device__ __forceinline__ void half_q5_0(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]);
    u32 qh = ((u32)b[1] | ((u32)b[2] << 16)) >> (16 * half);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[3 + j];
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 l = 2 * j + e, byte = (two >> (8 * e)) & 255u;
            u32 low = half ? (byte >> 4) : (byte & 15u);
            v[l] = small_int_to_float((int)(low | (((qh >> l) & 1u) << 4)) - 16) * d;
        }
    }
}
static __device__ __forceinline__ void half_q8_0(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[1 + 8 * half + j];
        v[2 * j] = small_int_to_float((signed char)(two & 255u)) * d;
        v[2 * j + 1] = small_int_to_float((signed char)(two >> 8)) * d;
    }
}

// MXFP4's 17-byte blocks are not whole two-byte words: the block's address comes as the others' do, and its
// 17 bytes are read as the five aligned 32-bit words around them (17 single-byte loads a block took 110 us a
// gpt-oss expert launch), shifted into place. That reads up to 3 bytes past a block: the weights end with
// WEIGHTS_SPARE (16) bytes of room (src/lib.rs). Values 16 half .. 16 half + 15: the low nibbles,
// then the high.
// w[i]: bytes 4 i .. 4 i + 3 of the 17-byte block at p (w[4] its last byte), from five aligned words.
static __device__ __forceinline__ void mxfp4_words(const u8* p, u32* w) {
    u64 at = (u64)p;
    const u32* aligned = (const u32*)(at & ~3ull);
    u32 shift = 8 * (u32)(at & 3);
    u32 raw[5];
#pragma unroll
    for (u32 i = 0; i < 5; i++) raw[i] = aligned[i];
#pragma unroll
    for (u32 i = 0; i < 4; i++) w[i] = __funnelshift_r(raw[i], raw[i + 1], shift);
    w[4] = raw[4] >> shift;
}
static __device__ __forceinline__ void half_mxfp4(const u16* words, u32 half, float* v) {
    u32 w[5];
    mxfp4_words((const u8*)words, w);
    float d = e8m0_half(w[0] & 255u);
#pragma unroll
    for (u32 j = 0; j < 16; j++) {
        u32 k = 1 + j, byte = (w[k / 4] >> (8 * (k % 4))) & 255u;
        v[j] = mxfp4_value(half ? (byte >> 4) : (byte & 15u)) * d;
    }
}

#define LEGACY_ROW 33
#define DEFINE_ONE_LEGACY(FORMAT, BYTES)                                                            \
    static __device__ __forceinline__ void one_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                         const float* x, float* y, u32 cols,       \
                                                         u32 rows, u64 first_output,                \
                                                         const float* bias, u32 affine,             \
                                                         u32 has_bias, float scale) {               \
        __shared__ float tr[16 * WARPS_PER_BLOCK_ONE][LEGACY_ROW];                                  \
        u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                       \
        u64 r = (u64)blockIdx.x * (blockDim.x / 32) + warp;                                         \
        if (r >= rows) {                                                                            \
            return;                                                                                 \
        }                                                                                           \
        const u8* row = w + (first_row + r) * row_bytes;                                            \
        float(*t)[LEGACY_ROW] = tr + 16 * warp;                                                     \
        u32 whole = cols - cols % 32, blocks = whole / 32;                                          \
        float sum = 0.0f;                                                                           \
        for (u32 b0 = 0; b0 < blocks; b0 += 16) {                                                   \
            u32 nb = min(16u, blocks - b0), mine = lane % 16, part = lane / 16;                     \
            /* This round's activations, asked for before the blocks are decoded: a warp issues in  */\
            /* order, and a value of x used as soon as it is loaded held the sums up at every block. */\
            float xv[16];                                                                           \
            _Pragma("unroll") for (u32 b = 0; b < 16; b++) {                                        \
                if (b < nb) xv[b] = x[32 * (b0 + b) + lane];                                        \
            }                                                                                       \
            if (mine < nb) {                                                                        \
                float v[16];                                                                        \
                half_##FORMAT((const u16*)(row + (u64)(BYTES) * (b0 + mine)), part, v);             \
                _Pragma("unroll") for (u32 e = 0; e < 16; e++) t[mine][16 * part + e] = v[e];       \
            }                                                                                       \
            __syncwarp();                                                                           \
            _Pragma("unroll") for (u32 b = 0; b < 16; b++) {                                        \
                if (b < nb) sum = fmaf(t[b][lane], xv[b], sum);                                     \
            }                                                                                       \
            __syncwarp();                                                                           \
        }                                                                                           \
        float s = reduce_lanes(sum);                                                                \
        if (lane == 0) {                                                                            \
            /* Step 6: the values beyond the last whole group of 32, in order. */                   \
            for (u32 i = whole; i < cols; i++) {                                                    \
                s = fmaf(weight_##FORMAT(row, i), x[i], s);                                         \
            }                                                                                       \
            if (affine) {                                                                           \
                float b = has_bias ? bias[first_row + r] : 0.0f;                                    \
                s = s * scale + b;                                                                  \
            }                                                                                       \
            y[first_output + r] = s;                                                                \
        }                                                                                           \
    }

// ---- one token, for the formats of 2026-11-17 ------------------------------------------------------------------
//
// one_<format> of the grid formats of 2026-11-17 (IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M). Asked value by value
// (DEFINE_ONE), each lane read its bytes one at a time and looked up a grid entry for every value, and the
// kernels were held by those instructions (Llama-3.2-1B IQ3_M: 192 tokens/s, llama.cpp 407). Here, as for the
// 32-value formats (DEFINE_ONE_LEGACY), the warp decodes whole pieces and passes them through shared memory: a
// round takes four blocks of the row, thread i decodes group i % 8 of block i / 8 (32 values: its bytes read once,
// each grid entry once for its eight or four values) into row i of the warp's table, and lane k then takes value
// k of each of the 32 rows, which are the round's groups in column order: the definition's order, the same bits.
//
// That pays for the grid formats, whose lookups it shares, and not for those with a code per value, which it
// leaves to one thread a block where a whole warp read them before. Measured on Llama-3.2-1B, all its matrices in
// one format (made with llama-quantize), generation in tokens/s, value by value / whole groups (2026-11-17):
// IQ3_XXS 146 / 241, IQ3_S 186 / 253, IQ2_XXS 149 / 266, IQ2_XS 180 / 254, IQ2_S 180 / 254, IQ1_S 207 / 268, IQ1_M
// 211 / 232; but Q2_K 322 / 285, Q3_K 308 / 250, IQ4_XS 278 / 271, even with the codes read in words. So these
// take the grid formats only; Q2_K, Q3_K, IQ4_XS and the ternary formats keep DEFINE_ONE's value by value.
//
// g32_<format>(b, g, v): the 32 values of group g of the block at b, as weight_<format> gives them.
static __device__ __forceinline__ void g32_iq2_xxs(const u8* b, u32 ib, float* v) {
    float d = half_to_float(le16(b));
    u32 a0 = le32(b + 2 + 8 * ib), a1 = le32(b + 6 + 8 * ib);
    float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        u64 grid = IQ2XXS_GRID[(a0 >> (8 * l)) & 255u];
        u32 s = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[8 * l + j] = db * (float)byte_of64(grid, j) * iq_sign(s, j);
    }
}
static __device__ __forceinline__ void g32_iq2_xs(const u8* b, u32 ib, float* v) {
    float d = half_to_float(le16(b));
    u32 sc = b[66 + ib];
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
        u32 q = le16(b + 2 + 2 * (4 * ib + l));
        u64 grid = IQ2XS_GRID[q & 511u];
        u32 s = KSIGNS_IQ2XS[q >> 9];
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[8 * l + j] = db * (float)byte_of64(grid, j) * iq_sign(s, j);
    }
}
static __device__ __forceinline__ void g32_iq2_s(const u8* b, u32 ib, float* v) {
    float d = half_to_float(le16(b));
    u32 sc = b[74 + ib], qh = b[66 + ib];
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        float db = d * (0.5f + (float)(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
        u64 grid = IQ2S_GRID[(u32)b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u)];
        u32 s = b[34 + 4 * ib + l];
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[8 * l + j] = db * (float)byte_of64(grid, j) * iq_sign(s, j);
    }
}
static __device__ __forceinline__ void g32_iq3_xxs(const u8* b, u32 ib, float* v) {
    float d = half_to_float(le16(b));
    u32 a = le32(b + 66 + 4 * ib);
    float db = d * (0.5f + (float)(a >> 28)) * 0.5f;
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        u32 s = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
        u32 g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l]], g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1]];
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            v[8 * l + j] = db * (float)byte_of32(g1, j) * iq_sign(s, j);
            v[8 * l + j + 4] = db * (float)byte_of32(g2, j) * iq_sign(s, j + 4);
        }
    }
}
static __device__ __forceinline__ void g32_iq3_s(const u8* b, u32 G, float* v) {
    float d = half_to_float(le16(b));
    u32 sc = (b[106 + G / 2] >> (4 * (G % 2))) & 15u;
    float db = d * (float)(1 + 2 * (int)sc);
    u32 h = b[66 + G];
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        u32 g1 = IQ3S_GRID[(u32)b[2 + 8 * G + 2 * l] | ((h << (8 - 2 * l)) & 256u)];
        u32 g2 = IQ3S_GRID[(u32)b[2 + 8 * G + 2 * l + 1] | ((h << (7 - 2 * l)) & 256u)];
        u32 s = b[74 + 4 * G + l];
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            v[8 * l + j] = db * (float)byte_of32(g1, j) * iq_sign(s, j);
            v[8 * l + j + 4] = db * (float)byte_of32(g2, j) * iq_sign(s, j + 4);
        }
    }
}
static __device__ __forceinline__ void g32_iq1_s(const u8* b, u32 ib, float* v) {
    float d = half_to_float(le16(b));
    u32 h = le16(b + 34 + 2 * ib);
    float dl = d * (float)(2 * (int)((h >> 12) & 7u) + 1);
    float delta = (h & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        u64 grid = IQ1S_GRID[(u32)b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[8 * l + j] = dl * ((float)(signed char)byte_of64(grid, j) + delta);
    }
}
static __device__ __forceinline__ void g32_iq1_m(const u8* b, u32 ib, float* v) {
    u32 s0 = le16(b + 48), s1 = le16(b + 50), s2 = le16(b + 52), s3 = le16(b + 54);
    float d = half_to_float((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    u32 word = le16(b + 48 + 2 * (ib / 2));
#pragma unroll
    for (u32 l = 0; l < 4; l++) {
        float dl = d * (float)(2 * (int)((word >> (6 * (ib % 2) + (l < 2 ? 0 : 3))) & 7u) + 1);
        u32 h = b[32 + 2 * ib + l / 2];
        u64 grid = IQ1S_GRID[(u32)b[4 * ib + l] | ((h << ((l % 2) ? 4 : 8)) & 0x700u)];
        float delta = (h & ((l % 2) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[8 * l + j] = dl * ((float)(signed char)byte_of64(grid, j) + delta);
    }
}

#define DEFINE_ONE_256(FORMAT, BYTES)                                                               \
    static __device__ __forceinline__ void one_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                         const float* x, float* y, u32 cols,       \
                                                         u32 rows, u64 first_output,                \
                                                         const float* bias, u32 affine,             \
                                                         u32 has_bias, float scale) {               \
        __shared__ float tr[32 * WARPS_PER_BLOCK_ONE][LEGACY_ROW];                                  \
        u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                       \
        u64 r = (u64)blockIdx.x * (blockDim.x / 32) + warp;                                         \
        if (r >= rows) {                                                                            \
            return;                                                                                 \
        }                                                                                           \
        const u8* row = w + (first_row + r) * row_bytes;                                            \
        float(*t)[LEGACY_ROW] = tr + 32 * warp;                                                     \
        u32 whole = cols - cols % 256, blocks = whole / 256;                                        \
        float sum = 0.0f;                                                                           \
        for (u32 b0 = 0; b0 < blocks; b0 += 4) {                                                    \
            u32 groups = 8 * min(4u, blocks - b0);                                                  \
            /* The round's activations first, as in DEFINE_ONE_LEGACY. */                           \
            float xv[32];                                                                           \
            _Pragma("unroll") for (u32 i = 0; i < 32; i++) {                                        \
                if (i < groups) xv[i] = x[256 * b0 + 32 * i + lane];                                \
            }                                                                                       \
            if (lane < groups) {                                                                    \
                float v[32];                                                                        \
                g32_##FORMAT(row + (u64)(BYTES) * (b0 + lane / 8), lane % 8, v);                    \
                _Pragma("unroll") for (u32 e = 0; e < 32; e++) t[lane][e] = v[e];                   \
            }                                                                                       \
            __syncwarp();                                                                           \
            _Pragma("unroll") for (u32 i = 0; i < 32; i++) {                                        \
                if (i < groups) sum = fmaf(t[i][lane], xv[i], sum);                                 \
            }                                                                                       \
            __syncwarp();                                                                           \
        }                                                                                           \
        float s = reduce_lanes(sum);                                                                \
        if (lane == 0) {                                                                            \
            for (u32 i = whole; i < cols; i++) {                                                    \
                s = fmaf(weight_##FORMAT(row, i), x[i], s);                                         \
            }                                                                                       \
            if (affine) {                                                                           \
                float b = has_bias ? bias[first_row + r] : 0.0f;                                    \
                s = s * scale + b;                                                                  \
            }                                                                                       \
            y[first_output + r] = s;                                                                \
        }                                                                                           \
    }

// half_<format> of the 32-value formats of 2026-11-17, for DEFINE_ONE_LEGACY: values 16 half .. 16 half + 15.
static __device__ __forceinline__ void half_q4_1(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]), m = half_to_float(b[1]);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[2 + j];
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 byte = (two >> (8 * e)) & 255u;
            v[2 * j + e] = small_int_to_float((int)(half ? (byte >> 4) : (byte & 15u))) * d + m;
        }
    }
}
static __device__ __forceinline__ void half_q5_1(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]), m = half_to_float(b[1]);
    u32 qh = ((u32)b[2] | ((u32)b[3] << 16)) >> (16 * half);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[4 + j];
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 l = 2 * j + e, byte = (two >> (8 * e)) & 255u;
            u32 low = half ? (byte >> 4) : (byte & 15u);
            v[l] = small_int_to_float((int)(low | (((qh >> l) & 1u) << 4))) * d + m;
        }
    }
}
static __device__ __forceinline__ void half_iq4_nl(const u16* b, u32 half, float* v) {
    float d = half_to_float(b[0]);
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        u32 two = b[1 + j];
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 byte = (two >> (8 * e)) & 255u;
            v[2 * j + e] = d * (float)iq4nl_value(half ? (byte >> 4) : (byte & 15u));
        }
    }
}

// ---- the tiled kernel, for products with many tokens ------------------------------------------------
//
// linear_tiled_<format>(w, first_row, row_bytes, x, y, cols, n, rows, first_output)
//     The same products into the same places as linear_<format>, with the same bits: each pair of a
//     weight row and a token is still one warp's work, thread k keeping lane k of the definition, and
//     every lane takes its values in the order of the columns. What changes is where the values come
//     from. A block of threads takes TILE_ROWS weight rows and TILE_TOKENS tokens; it decodes CHUNK
//     columns of its rows into shared memory once and copies the same columns of its tokens there,
//     and then each warp works through its WARP_ROWS x WARP_TOKENS pairs from there. So a weight is
//     decoded once per TILE_TOKENS tokens, and a value of x is read from memory once per TILE_ROWS
//     rows, where linear_<format> reads it once per row.
//
//     Launch with blocks of 32 * WARPS_TILED threads, grid (ceil(rows / TILE_ROWS),
//     ceil(n / TILE_TOKENS)).
//
// linear_tiled_moe_<format>(w, expert_rows, row_offset, row_bytes, runs, x, y, ld, cols, rows, scales,
//                           has_scales, affine)
//     The same products for the experts of a mixture, all in one launch: run z of `runs` (expert e, first, m:
//     three u32) multiplies rows row_offset .. row_offset + rows of expert e (whose rows start at e *
//     expert_rows) with rows first .. first + m of x, and writes them token by token, y[(first + t) * ld + r],
//     as v * scales[e] + 0 when `affine` (finish's step, with a scale of 1 without `has_scales`). Grid
//     (ceil(rows / TILE_ROWS), ceil(largest m / TILE_TOKENS), runs); a block past its run's tokens does nothing.
//
// linear_tiled_moe8_<format>, linear_tiled_moe4_<format>, linear_tiled_moe2_<format> (the same arguments)
//     The same for runs of at most 8, 4 or 2 tokens, on tiles of SMALL_TILE_ROWS rows by that many tokens: grid
//     (ceil(rows / SMALL_TILE_ROWS), 1, runs), blocks of 32 * WARPS_TILED threads, each warp two rows by all the
//     tile's tokens. The sums are the same (one warp's for each pair of a row and a token, in the same order).
//     A run of a few tokens on the tile of 16 multiplied up to 16 tokens' worth (the rest discarded), and half
//     its warps had no token of the run at all; the smaller tiles also use less shared memory, so that more
//     blocks are resident to cover the decoding's reads.
//     DECISION: tiles of 16 rows by 2, 4 and 8 tokens. Inkling-2 Q3_K_S exact, one call of k tokens, RTX 5060 Ti
//     (2026-12-04, median of 5, two passes): k = 24 / 64 / 128 / 512 took 209 / 339 / 505 / 1,570 ms on the tile of
//     16 alone; 161 / 279 / 443 / 1,515 with tiles of 4 and 8 (32 rows: 174 / - / 458 / 1,628; 8 rows: 173 / - /
//     460 / 1,531); 150 / 266 / 432 / - with the tile of 2 as well. A tile of 1 token gained about 1% more, a tile
//     of 16 rows by 16 tokens for runs of 9 to 16 under 1%, and for longer runs it lost 2 to 8%.
#define CHUNK 256
#define WARP_ROWS 8
#define WARP_TOKENS 8
#define WARP_GRID_ROWS 4
#define WARP_GRID_TOKENS 2
#define WARPS_TILED (WARP_GRID_ROWS * WARP_GRID_TOKENS)
#define TILE_ROWS (WARP_ROWS * WARP_GRID_ROWS)
#define TILE_TOKENS (WARP_TOKENS * WARP_GRID_TOKENS)
#define SMALL_TILE_ROWS 16
// A chunk must hold whole blocks of every format (256 values for the K formats).
static_assert(CHUNK % 256 == 0, "CHUNK must be a whole number of 256-value blocks");

#define DEFINE_TILED(FORMAT)                                                                        \
    /* The block's tile (row0, token0 from blockIdx.x, y): GR x GT warps, each of WR rows by WT tokens. Each */ \
    /* result goes to out(row, token, value).                                                                */ \
    template <u32 WR, u32 WT, u32 GR, u32 GT, typename Out>                                         \
    static __device__ __forceinline__ void tiled_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                          const float* x, u32 cols, u32 n, u32 rows, \
                                                          Out out) {                                \
        __shared__ float ws[WR * GR][CHUNK];                                                        \
        __shared__ float xs[WT * GT][CHUNK];                                                        \
        u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                       \
        u32 row0 = blockIdx.x * (WR * GR), token0 = blockIdx.y * (WT * GT);                         \
        /* This warp's pairs: rows wr0.. and tokens wt0.. of the tile. */                           \
        u32 wr0 = (warp / GT) * WR, wt0 = (warp % GT) * WT;                                         \
        u32 whole = cols - cols % 32;                                                               \
        float sum[WR][WT];                                                                          \
        for (u32 r = 0; r < WR; r++) {                                                              \
            for (u32 t = 0; t < WT; t++) {                                                          \
                sum[r][t] = 0.0f;                                                                   \
            }                                                                                       \
        }                                                                                           \
        for (u32 c0 = 0; c0 < whole; c0 += CHUNK) {                                                 \
            u32 len = min((u32)CHUNK, whole - c0);                                                  \
            /* The tile's weights for these columns: each warp decodes whole rows, a block of the */ \
            /* format at a time, as linear_<format> does. Rows past the matrix are left unread.   */ \
            for (u32 rr = warp; rr < WR * GR; rr += GR * GT) {                                      \
                if (row0 + rr < rows) {                                                             \
                    const u8* row = w + (first_row + row0 + rr) * row_bytes;                        \
                    for (u32 b = 0; b < len / BS_##FORMAT; b++) {                                   \
                        float v[BS_##FORMAT / 32];                                                  \
                        group_##FORMAT(row, c0 / BS_##FORMAT + b, lane, v);                         \
                        for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                                \
                            ws[rr][b * BS_##FORMAT + 32 * g + lane] = v[g];                         \
                        }                                                                           \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            /* The tile's tokens for these columns, a token per warp at a time; tokens past the     */ \
            /* last are not read.                                                                   */ \
            for (u32 t = warp; t < WT * GT; t += GR * GT) {                                         \
                if (token0 + t < n) {                                                               \
                    const float* src = x + (u64)(token0 + t) * cols + c0;                           \
                    for (u32 c = lane; c < len; c += 32) {                                          \
                        xs[t][c] = src[c];                                                          \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            __syncthreads();                                                                        \
            /* Step 1 of the definition, continued: lane k's columns of this chunk, in order. */    \
            _Pragma("unroll 4") for (u32 c = lane; c < len; c += 32) {                              \
                float wv[WR], xv[WT];                                                               \
                for (u32 r = 0; r < WR; r++) {                                                      \
                    wv[r] = ws[wr0 + r][c];                                                         \
                }                                                                                   \
                for (u32 t = 0; t < WT; t++) {                                                      \
                    xv[t] = xs[wt0 + t][c];                                                         \
                }                                                                                   \
                for (u32 r = 0; r < WR; r++) {                                                      \
                    for (u32 t = 0; t < WT; t++) {                                                  \
                        sum[r][t] = fmaf(wv[r], xv[t], sum[r][t]);                                  \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            __syncthreads();                                                                        \
        }                                                                                           \
        for (u32 r = 0; r < WR; r++) {                                                              \
            for (u32 t = 0; t < WT; t++) {                                                          \
                float s = reduce_lanes(sum[r][t]);                                                  \
                u32 row_i = row0 + wr0 + r, token = token0 + wt0 + t;                               \
                if (lane == 0 && row_i < rows && token < n) {                                       \
                    const u8* row = w + (first_row + row_i) * row_bytes;                            \
                    const float* xt = x + (u64)token * cols;                                        \
                    /* Step 6: the values beyond the last whole group of 32, in order. */           \
                    for (u32 i = whole; i < cols; i++) {                                            \
                        s = fmaf(weight_##FORMAT(row, i), xt[i], s);                                \
                    }                                                                               \
                    out(row_i, token, s);                                                           \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS_TILED)                                  \
        linear_tiled_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y,  \
                              u32 cols, u32 n, u32 rows, u64 first_output) {                        \
        tiled_##FORMAT<WARP_ROWS, WARP_TOKENS, WARP_GRID_ROWS, WARP_GRID_TOKENS>(                   \
            w, first_row, row_bytes, x, cols, n, rows,                                              \
            [&](u32 r, u32 t, float v) { y[first_output + (u64)r * n + t] = v; });                  \
    }                                                                                               \
    /* Run blockIdx.z of a mixture's `runs` (expert e, first, m) on tiles of GR x GT warps of WR rows by WT */ \
    /* tokens.                                                                                              */ \
    template <u32 WR, u32 WT, u32 GR, u32 GT>                                                       \
    static __device__ __forceinline__ void tiled_moe_##FORMAT(                                      \
        const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes, const u32* runs, const float* x, \
        float* y, u64 ld, u32 cols, u32 rows, const float* scales, u32 has_scales, u32 affine) {    \
        u32 e = runs[3 * blockIdx.z], first = runs[3 * blockIdx.z + 1], m = runs[3 * blockIdx.z + 2]; \
        if (blockIdx.y * (WT * GT) >= m) return;                                                    \
        float s = has_scales ? scales[e] : 1.0f;                                                    \
        tiled_##FORMAT<WR, WT, GR, GT>(w, (u64)e * expert_rows + row_offset, row_bytes,             \
                                       x + (u64)first * cols, cols, m, rows,                        \
                                       [&](u32 r, u32 t, float v) {                                 \
                                           y[(u64)(first + t) * ld + r] = affine ? v * s + 0.0f : v; \
                                       });                                                          \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS_TILED)                                  \
        linear_tiled_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes,      \
                                  const u32* runs, const float* x, float* y, u64 ld, u32 cols,      \
                                  u32 rows, const float* scales, u32 has_scales, u32 affine) {      \
        tiled_moe_##FORMAT<WARP_ROWS, WARP_TOKENS, WARP_GRID_ROWS, WARP_GRID_TOKENS>(               \
            w, expert_rows, row_offset, row_bytes, runs, x, y, ld, cols, rows, scales, has_scales,  \
            affine);                                                                                \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS_TILED)                                  \
        linear_tiled_moe8_##FORMAT(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes,     \
                                   const u32* runs, const float* x, float* y, u64 ld, u32 cols,     \
                                   u32 rows, const float* scales, u32 has_scales, u32 affine) {     \
        tiled_moe_##FORMAT<SMALL_TILE_ROWS / WARPS_TILED, 8, WARPS_TILED, 1>(                       \
            w, expert_rows, row_offset, row_bytes, runs, x, y, ld, cols, rows, scales, has_scales,  \
            affine);                                                                                \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS_TILED)                                  \
        linear_tiled_moe4_##FORMAT(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes,     \
                                   const u32* runs, const float* x, float* y, u64 ld, u32 cols,     \
                                   u32 rows, const float* scales, u32 has_scales, u32 affine) {     \
        tiled_moe_##FORMAT<SMALL_TILE_ROWS / WARPS_TILED, 4, WARPS_TILED, 1>(                       \
            w, expert_rows, row_offset, row_bytes, runs, x, y, ld, cols, rows, scales, has_scales,  \
            affine);                                                                                \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS_TILED)                                  \
        linear_tiled_moe2_##FORMAT(const u8* w, u64 expert_rows, u64 row_offset, u64 row_bytes,     \
                                   const u32* runs, const float* x, float* y, u64 ld, u32 cols,     \
                                   u32 rows, const float* scales, u32 has_scales, u32 affine) {     \
        tiled_moe_##FORMAT<SMALL_TILE_ROWS / WARPS_TILED, 2, WARPS_TILED, 1>(                       \
            w, expert_rows, row_offset, row_bytes, runs, x, y, ld, cols, rows, scales, has_scales,  \
            affine);                                                                                \
    }

DEFINE_KERNELS(f32)
DEFINE_KERNELS(f16)
DEFINE_KERNELS(bf16)
DEFINE_KERNELS(q4_0)
DEFINE_KERNELS(q5_0)
DEFINE_KERNELS(q8_0)
DEFINE_KERNELS(q4_k)
DEFINE_KERNELS(q5_k)
DEFINE_KERNELS(q6_k)
DEFINE_KERNELS(mxfp4)
DEFINE_KERNELS(q4_1)
DEFINE_KERNELS(q5_1)
DEFINE_KERNELS(iq4_nl)
DEFINE_KERNELS(q2_k)
DEFINE_KERNELS(q3_k)
DEFINE_KERNELS(iq4_xs)
DEFINE_KERNELS(iq3_xxs)
DEFINE_KERNELS(iq3_s)
DEFINE_KERNELS(iq2_xxs)
DEFINE_KERNELS(iq2_xs)
DEFINE_KERNELS(iq2_s)
DEFINE_KERNELS(iq1_s)
DEFINE_KERNELS(iq1_m)
DEFINE_KERNELS(tq1_0)
DEFINE_KERNELS(tq2_0)
DEFINE_KERNELS(nvfp4)
DEFINE_KERNELS(f8)
DEFINE_KERNELS(q2_0)
DEFINE_KERNELS(q1_0)

DEFINE_TILED(f32)
DEFINE_TILED(f16)
DEFINE_TILED(bf16)
DEFINE_TILED(q4_0)
DEFINE_TILED(q5_0)
DEFINE_TILED(q8_0)
DEFINE_TILED(q4_k)
DEFINE_TILED(q5_k)
DEFINE_TILED(q6_k)
DEFINE_TILED(mxfp4)
DEFINE_TILED(q4_1)
DEFINE_TILED(q5_1)
DEFINE_TILED(iq4_nl)
DEFINE_TILED(q2_k)
DEFINE_TILED(q3_k)
DEFINE_TILED(iq4_xs)
DEFINE_TILED(iq3_xxs)
DEFINE_TILED(iq3_s)
DEFINE_TILED(iq2_xxs)
DEFINE_TILED(iq2_xs)
DEFINE_TILED(iq2_s)
DEFINE_TILED(iq1_s)
DEFINE_TILED(iq1_m)
DEFINE_TILED(tq1_0)
DEFINE_TILED(tq2_0)
DEFINE_TILED(nvfp4)
DEFINE_TILED(f8)
DEFINE_TILED(q2_0)
DEFINE_TILED(q1_0)

DEFINE_ONE(f32)
DEFINE_ONE(f16)
DEFINE_ONE(bf16)
DEFINE_ONE_LEGACY(q4_0, 18)
DEFINE_ONE_ENTRIES(q4_0)
DEFINE_ONE_LEGACY(q5_0, 22)
DEFINE_ONE_ENTRIES(q5_0)
DEFINE_ONE_LEGACY(q8_0, 34)
DEFINE_ONE_ENTRIES(q8_0)
DEFINE_ONE(q4_k)
DEFINE_ONE(q5_k)
DEFINE_ONE(q6_k)

// ---- one token, F32 weights of few rows (a mixture's router) -------------------------------------------
//
// linear_one_staged_f32(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine, has_bias, scale)
//     linear_one_f32, the same bits: a block of 128 threads per row first copies the row and x into shared
//     memory, every load on its way at once, then its first warp runs the definition's lanes over the copies.
//     A router has a warp's work per row and few rows (LFM2's 32 x 2048), so linear_one_f32 had one warp on
//     each multiprocessor, nothing to hide a load's latency behind, and 64 steps that each waited on one
//     (9.5 us for 256 KB; Nsight: 15 of every 18 cycles waiting on a load).
//     Launch with grid (rows), blocks of 128 threads, 8 * cols bytes of dynamic shared memory.
// Columns a thread copies in 16-byte loads: 4 x 128 x 4 = 2048 columns in one go; wider rows (gpt-oss 2880) 8.
#define STAGED_PER_THREAD 8
#ifdef TENSMATH_FORMAT_f32
extern "C" __global__ void linear_one_staged_f32(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y,
                                                 u32 cols, u32 rows, u64 first_output, const float* bias,
                                                 u32 affine, u32 has_bias, float scale) {
    extern __shared__ float staged[];
    float* sw = staged;
    float* sx = staged + cols;
    u64 r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    const u8* row = w + (first_row + r) * row_bytes;
    if (cols % 4 == 0 && ((u64)row & 15) == 0 && ((u64)x & 15) == 0 && cols <= 4 * STAGED_PER_THREAD * 128) {
        // 16 bytes a load, all of a thread's loads first: STAGED_PER_THREAD of the row and of x each.
        float4 a[STAGED_PER_THREAD], b[STAGED_PER_THREAD];
#pragma unroll
        for (u32 j = 0; j < STAGED_PER_THREAD; j++) {
            u32 i = threadIdx.x + 128 * j;
            if (4 * i < cols) {
                a[j] = ((const float4*)row)[i];
                b[j] = ((const float4*)x)[i];
            }
        }
#pragma unroll
        for (u32 j = 0; j < STAGED_PER_THREAD; j++) {
            u32 i = threadIdx.x + 128 * j;
            if (4 * i < cols) {
                ((float4*)sw)[i] = a[j];
                ((float4*)sx)[i] = b[j];
            }
        }
    } else {
#pragma unroll 4
        for (u32 i = threadIdx.x; i < cols; i += blockDim.x) {
            sw[i] = weight_f32(row, i);
            sx[i] = x[i];
        }
    }
    __syncthreads();
    if (threadIdx.x >= 32) {
        return;
    }
    u32 lane = threadIdx.x, whole = cols - cols % 32;
    float sum = 0.0f;
#pragma unroll 8
    for (u32 blk = 0; blk < whole / 32; blk++) {
        sum = fmaf(sw[32 * blk + lane], sx[32 * blk + lane], sum);
    }
    float s = reduce_lanes(sum);
    if (lane == 0) {
        /* Step 6: the values beyond the last whole group of 32, in order. */
        for (u32 i = whole; i < cols; i++) {
            s = fmaf(sw[i], sx[i], s);
        }
        if (affine) {
            float b = has_bias ? bias[first_row + r] : 0.0f;
            s = s * scale + b;
        }
        y[first_output + r] = s;
    }
}
#endif
DEFINE_ONE_LEGACY(mxfp4, 17)
DEFINE_ONE_ENTRIES(mxfp4)

// ---- the fast mode: products with packed activations ---------------------------------------------------
//
// The fast mode does what llama.cpp's CPU backend does: each row of
// activations is packed into 8-bit blocks with one scale each (tensmath's src/packing.rs, which these
// packing kernels reproduce byte for byte), and a product sums integer products within each block and
// scales them in float32. The integer sums are exact; the float sums around them are in an order of this
// file's own, so the results are not those of the exact mode, nor the CPU's bit for bit.

// The sum of the four products of the signed bytes of a and b, plus c: PTX dp4a (sm_61 and later), written
// out because NVRTC leaves the __dp4a intrinsic unresolved.
static __device__ __forceinline__ int dp4a(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// IEEE single to half, rounded to nearest even.
static __device__ __forceinline__ float round_to_half(float x) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return half_to_float(h);
}

// packing::quantize_row_q8_0 ("ref"), one warp per block of 32 values: qs[i] = roundf(x[i] / d) with
// d = amax / 127 (multiplied by 1 / d), and d[b] the f32 value of d's f16 form.
#ifdef TENSMATH_FORMAT_common
extern "C" __global__ void pack_q8_0(const float* x, signed char* qs, u64 d_at, u64 blocks) {
    grid_start();
    float* d = (float*)((u8*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float dd = amax / 127.0f;
    float idv = dd != 0.0f ? 1.0f / dd : 0.0f;
    qs[b * 32 + lane] = (signed char)roundf(v * idv);
    if (lane == 0) d[b] = round_to_half(dd);
}
#endif

// packing::quantize_row_q8_k, one warp per block of 256 values: the first value of largest magnitude mx,
// iscale = -127 / mx, qs = min(127, rint(iscale * x)), d = 1 / iscale; a zero block for amax 0.
#ifdef TENSMATH_FORMAT_common
extern "C" __global__ void pack_q8_k(const float* x, signed char* qs, u64 d_at, u64 blocks) {
    grid_start();
    float* d = (float*)((u8*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    const float* blk = x + b * 256;
    float v[8];
    float amax = 0.0f;
    u32 at = 0xFFFFFFFFu;
    for (u32 k = 0; k < 8; k++) {
        v[k] = blk[32 * k + lane];
        if (fabsf(v[k]) > amax) {
            amax = fabsf(v[k]);
            at = 32 * k + lane;
        }
    }
    // The largest magnitude, and of the values that have it the first.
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
    float mx = blk[at];
    float iscale = -127.0f / mx;
    for (u32 k = 0; k < 8; k++) qs[b * 256 + 32 * k + lane] = (signed char)fminf(127.0f, rintf(iscale * v[k]));
    if (lane == 0) d[b] = 1.0f / iscale;
}
#endif

// packing::quantize_row_q8_1 ("ref"), one warp per block of 32: pack_q8_0's values and scale, and the block's sum
// s = f16round(fl32(sum * dd)) with sum the integer sum of the 32 values and dd the scale before its rounding. The
// scales and sums are written in pairs from byte d_at: d[2 b] the scale, d[2 b + 1] the sum, so that a product finds
// a block's two values together whatever rows of the packing it reads.
#ifdef TENSMATH_FORMAT_common
extern "C" __global__ void pack_q8_1(const float* x, signed char* qs, u64 d_at, u64 blocks) {
    grid_start();
    float* d = (float*)((u8*)qs + d_at);
    u32 lane = threadIdx.x % 32;
    u64 b = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float dd = amax / 127.0f;
    float idv = dd != 0.0f ? 1.0f / dd : 0.0f;
    int q = (int)roundf(v * idv);
    qs[b * 32 + lane] = (signed char)q;
    int sum = q;
    for (u32 o = 16; o > 0; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        d[2 * b] = round_to_half(dd);
        d[2 * b + 1] = round_to_half((float)sum * dd);
    }
}
#endif

// PackedRows::values: what packed activations stand for, out[i] = d[i / block] * q[i] (the dequantisation of
// Q8_0 and Q8_K), for count values. The fast mode's input for the formats llama.cpp packs but no integer kernel
// takes (Q2_K, Q3_K, the IQ and TQ formats): their exact product then reads these values, as on the CPU
// (`kernels::FastCpu::Dequantised`).
#ifdef TENSMATH_FORMAT_common
extern "C" __global__ void packed_values(const signed char* qs, u64 d_at, u32 block, float* out, u64 count) {
    const float* d = (const float*)((const u8*)qs + d_at);
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = d[i / block] * (float)qs[i];
}
#endif

// The fast products for 1 to FAST_TOKENS tokens: y[first_output + r * n + t] = the product of weight row
// first_row + r with packed row t (qs + t * cols, its scales dq + t * cols / block), then linear_one's affine
// step. For one token that is y[first_output + r], as linear_one_<format> writes; for more it is the layout of
// linear_<format>, which `finish` then lays out. One warp per weight row: each weight block is decoded once and
// multiplied with every token's packed values; the lanes' partial sums are added in a tree.
// Each kernel is compiled twice: linear_fast_<format> for one token (TOK 1, which keeps its registers for the
// loads) and linear_fast_many_<format> for up to FAST_TOKENS - 1 (TOK 16).
#define FAST_TOKENS 16

template <u32 TOK>
static __device__ __forceinline__ void fast_store(float* acc, float* y, u64 first_output, u32 n, const float* bias,
                                                  u64 first_row, u64 r, u32 lane, u32 affine, u32 has_bias,
                                                  float scale) {
#pragma unroll
    for (u32 t = 0; t < TOK; t++) {
        if (t < n) {
            float v = acc[t];
            for (u32 o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (affine) {
                float b = has_bias ? bias[first_row + r] : 0.0f;
                v = v * scale + b;
            }
            if (lane == 0) y[first_output + r * n + t] = v;
        }
    }
}

#define FAST_ARGS                                                                                   \
    const u8 *w, u64 first_row, u64 row_bytes, const signed char *qs, const float *dq, float *y,    \
        u32 cols, u32 rows, u32 n, u64 first_output, const float *bias, u32 affine, u32 has_bias,    \
        float scale
// FAST_ROW asks for the first 1 KB of the warp's weight row in L2 (eight 128-byte lines, lanes 0 to 7) before it
// waits for the kernel before it (grid_start): the weights are never written while a model runs, so under a
// dependent launch the row's start comes from memory while that kernel ends. The same values. DECISION (2026-12-11,
// tokens a second generated after about 400 and 4,000 tokens, two rounds): the whole row, Llama-3.1-8B 82.0 -> 80.4 and
// Phi-4-mini 159.4 -> 156.9 (lines fetched ahead left L2 before they were read), gemma-4-E2B 162.0 -> 164.0; the
// first 1 KB, Llama 82.0 -> 82.4 and 77.0 -> 77.3, gemma-4-E2B 162.0 -> 165.1 and 153.4 -> 156.4, Phi-4-mini 159.4 ->
// 160.3 and 141.4 -> 142.3.
#define FAST_ROW                                                                                    \
    u32 lane = threadIdx.x % 32;                                                                    \
    u64 r = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                                 \
    const u8* row = w + (first_row + r) * row_bytes;                                                \
    if (r < rows) {                                                                                 \
        if (lane < 8 && 128 * lane < row_bytes) prefetch_l2(row + 128 * lane);                     \
    }                                                                                               \
    grid_start();                                                                                   \
    if (r >= rows) return;                                                                          \
    float acc[TOK];                                                                                 \
    _Pragma("unroll") for (u32 t = 0; t < TOK; t++) acc[t] = 0.0f;
#define FAST_END fast_store<TOK>(acc, y, first_output, n, bias, first_row, r, lane, affine, has_bias, scale);
// For each token t < n: `qt` its packed values, `dt` its scales.
#define FOR_TOKENS(BLOCK)                                                                           \
    _Pragma("unroll") for (u32 t = 0; t < TOK; t++) if (t < n) {                                    \
        const signed char* qt = qs + (u64)t * cols;                                                 \
        const float* dt = dq + (u64)t * (cols / (BLOCK));

// The two entry points of a format's kernel.
#define FAST_PARAMS w, first_row, row_bytes, qs, dq, y, cols, rows, n, first_output, bias, affine, has_bias, scale
// linear_fast_moe_<format>(w, expert_rows, row_bytes, ids, qs, dq, q_step, d_step, y, y_step, cols, rows,
// scales, has_scales, affine): linear_fast_<format> for the experts a token chose, as linear_one_moe_<format> is for
// linear_one_<format>; slot y reads the packed row qs + y * q_step with its scales dq + y * d_step.
#define FAST_ENTRIES(FORMAT)                                                                        \
    extern "C" __global__ void linear_fast_##FORMAT(FAST_ARGS) { fast_##FORMAT<1>(FAST_PARAMS); }   \
    extern "C" __global__ void linear_fast_many_##FORMAT(FAST_ARGS) {                               \
        fast_##FORMAT<FAST_TOKENS>(FAST_PARAMS);                                                    \
    }                                                                                               \
    extern "C" __global__ void linear_fast_few2_##FORMAT(FAST_ARGS) { fast_##FORMAT<2>(FAST_PARAMS); } \
    extern "C" __global__ void linear_fast_few4_##FORMAT(FAST_ARGS) { fast_##FORMAT<4>(FAST_PARAMS); } \
    extern "C" __global__ void linear_fast_few8_##FORMAT(FAST_ARGS) { fast_##FORMAT<8>(FAST_PARAMS); } \
    extern "C" __global__ void linear_fast_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_bytes, \
                                                         const u32* ids, const signed char* qs,      \
                                                         const float* dq, u64 q_step, u64 d_step,    \
                                                         float* y, u64 y_step, u32 cols, u32 rows,   \
                                                         const float* scales, u32 has_scales,        \
                                                         u32 affine) {                               \
        grid_start(); /* before the ids, which the kernel before writes */                          \
        u32 slot = blockIdx.y, e = ids[slot];                                                       \
        float scale = has_scales ? scales[e] : 1.0f;                                                \
        fast_##FORMAT<1>(w, (u64)e * expert_rows, row_bytes, qs + slot * q_step, dq + slot * d_step, \
                         y + slot * y_step, cols, rows, 1, 0, y, affine, 0, scale);                  \
    }                                                                                               \
    extern "C" __global__ void linear_fast3_##FORMAT(u64 row_bytes, const signed char* qs, const float* dq, \
                                                      u32 cols, PART_ARGS3) {                       \
        PICKED                                                                                      \
        fast_##FORMAT<1>(w, first_row, row_bytes, qs, dq, y, cols, rows, 1, 0, bias, affine, has_bias, scale); \
    }

// Q4_K x Q8_K. Value i of sub-block s is d * sc[s] * q - dmin * m[s], so a sub-block's sum is
// d * sc * (sum of q * a) - dmin * m * (sum of a), both sums in integers (dp4a). A warp takes four blocks
// at a time, eight lanes each; lane i of a block takes code bytes 16 i .. 16 i + 15, which hold 16 values
// of sub-block 2 j (low nibbles) and 16 of sub-block 2 j + 1 (high nibbles), j = i / 2. Q5_K is the same
// with code bytes at 48 and the fifth bit of value i of sub-block s in bit s of qh byte i (bytes 16 .. 48).
#define DEFINE_FAST_K4(FORMAT, BYTES, CODES, FIFTH)                                                 \
    template <u32 TOK>                                                                              \
    static __device__ __forceinline__ void fast_##FORMAT(FAST_ARGS) {                               \
        FAST_ROW                                                                                    \
        u32 bo = lane / 8, i = lane % 8, j = i / 2, k = (i % 2) * 16;                               \
        for (u32 blk = bo; blk < cols / 256; blk += 4) {                                            \
            const u8* b = row + (u64)(BYTES) * blk;                                                 \
            uint4 head = *(const uint4*)b;                                                          \
            u32 words[3] = {head.y, head.z, head.w};                                                \
            u8 q[12];                                                                               \
            _Pragma("unroll") for (u32 x = 0; x < 12; x++) q[x] = (u8)(words[x / 4] >> (8 * (x % 4))); \
            u32 sc0, m0, sc1, m1;                                                                   \
            scale_min_k4(2 * j, q, &sc0, &m0);                                                      \
            scale_min_k4(2 * j + 1, q, &sc1, &m1);                                                  \
            uint4 code = *(const uint4*)(b + (CODES) + 32 * j + k);                                 \
            u32 c[4] = {code.x, code.y, code.z, code.w};                                            \
            u32 lo[4], hi[4];                                                                       \
            uint4 high = (FIFTH) ? *(const uint4*)(b + 16 + k) : make_uint4(0, 0, 0, 0);           \
            u32 qh[4] = {high.x, high.y, high.z, high.w};                                           \
            _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                         \
                lo[x] = (c[x] & 0x0F0F0F0Fu) | (((qh[x] >> (2 * j)) & 0x01010101u) << 4);          \
                hi[x] = ((c[x] >> 4) & 0x0F0F0F0Fu) | (((qh[x] >> (2 * j + 1)) & 0x01010101u) << 4); \
            }                                                                                       \
            float d = half_to_float(head.x & 0xFFFFu), dmin = half_to_float(head.x >> 16);          \
            FOR_TOKENS(256)                                                                         \
                const int4* a = (const int4*)(qt + 256ull * blk);                                   \
                int4 alo = a[(64 * j + k) / 16], ahi = a[(64 * j + 32 + k) / 16];                   \
                int al[4] = {alo.x, alo.y, alo.z, alo.w}, ah[4] = {ahi.x, ahi.y, ahi.z, ahi.w};     \
                int dl = 0, dh = 0, sl = 0, sh = 0;                                                 \
                _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                     \
                    dl = dp4a((int)lo[x], al[x], dl);                                               \
                    dh = dp4a((int)hi[x], ah[x], dh);                                               \
                    sl = dp4a(0x01010101, al[x], sl);                                               \
                    sh = dp4a(0x01010101, ah[x], sh);                                               \
                }                                                                                   \
                int s1 = dl * (int)sc0 + dh * (int)sc1, s2 = sl * (int)m0 + sh * (int)m1;           \
                acc[t] += dt[blk] * (d * (float)s1 - dmin * (float)s2);                             \
            }                                                                                       \
        }                                                                                           \
        FAST_END                                                                                    \
    }                                                                                               \
    FAST_ENTRIES(FORMAT)
DEFINE_FAST_K4(q4_k, 144, 16, 0)
DEFINE_FAST_K4(q5_k, 176, 48, 1)

// Q6_K x Q8_K. Value 128 h + 32 g + l is d * sc[(128 h + 32 g + l) / 16] * (q - 32), q from the nibble of
// ql[64 h + 32 (g & 1) + l] (low for g < 2) and bits 2 g of qh[32 h + l]. A warp takes four blocks at a time,
// eight lanes each; lane i takes positions l = 4 i .. 4 i + 3 of both halves and all four groups (32
// values, one scale per (h, g)).
// Blocks are 210 bytes, so only 2-byte aligned. The warp's four blocks are 840 bytes in a row: the warp reads the
// 16-byte lines that hold them (at most 54, two a lane), the next four's sent before this four's are used, and puts
// them in shared memory, where each lane reads its bytes. DECISION (2026-12-11): read from global memory 2 bytes at
// a time (a byte a load, 58 loads a lane a block), the loads filled the queue (Nsight Compute: lg_throttle 36 to 40%
// of the stalls) and Llama-3.1-8B's Q6_K products ran at 392 GB/s, llama.cpp's at 415. The same arithmetic in the
// same order: the same bits.
static __device__ __forceinline__ u32 le32_at(const u8* p) { return le16(p) | (le16(p + 2) << 16); }
#define Q6_STAGE_LINES 56
static __device__ __forceinline__ u32 le16_shared(const u8* p) { return *(const unsigned short*)p; }
static __device__ __forceinline__ u32 le32_shared(const u8* p) { return le16_shared(p) | (le16_shared(p + 2) << 16); }
template <u32 TOK>
static __device__ __forceinline__ void fast_q6_k(FAST_ARGS) {
    // A warp's lines, for blocks of up to 8 warps (fast.rs launches FAST_WARPS, 2).
    __shared__ __align__(16) uint4 stage[8][Q6_STAGE_LINES];
    FAST_ROW
    u32 bo = lane / 8, i = lane % 8, l = 4 * i, warp = threadIdx.x / 32;
    u32 nbk = cols / 256;
    // The lines holding blocks g0 .. g0 + 3 (fewer at the row's end): from `lines_at`, `count` of them; the blocks
    // start `skew` bytes into the first.
    const uint4* at = nullptr;
    u32 count = 0, skew = 0;
    auto span = [&](u32 g0) {
        const u8* start = row + 210ull * g0;
        u32 bytes = 210 * min(4u, nbk - g0);
        skew = (u32)((u64)start & 15u);
        at = (const uint4*)(start - skew);
        count = (skew + bytes + 15) / 16;
    };
    uint4 c0 = make_uint4(0, 0, 0, 0), c1 = make_uint4(0, 0, 0, 0);
    if (nbk > 0) {
        span(0);
        if (lane < count) c0 = at[lane];
        if (lane + 32 < count) c1 = at[lane + 32];
    }
    for (u32 g0 = 0; g0 < nbk; g0 += 4) {
        u32 here = count, here_skew = skew;
        if (lane < here) stage[warp][lane] = c0;
        if (lane + 32 < here) stage[warp][lane + 32] = c1;
        if (g0 + 4 < nbk) {
            span(g0 + 4);
            if (lane < count) c0 = at[lane];
            if (lane + 32 < count) c1 = at[lane + 32];
        }
        __syncwarp();
        u32 blk = g0 + bo;
        if (blk < nbk) {
            const u8* b = (const u8*)stage[warp] + here_skew + 210 * bo;
            u32 code[8];
            int sc[8];
#pragma unroll
            for (u32 h = 0; h < 2; h++) {
                u32 q0 = le32_shared(b + 64 * h + l), q1 = le32_shared(b + 64 * h + 32 + l);
                u32 qh = le32_shared(b + 128 + 32 * h + l);
#pragma unroll
                for (u32 g = 0; g < 4; g++) {
                    u32 byte = (g & 1u) ? q1 : q0;
                    u32 low = g < 2 ? (byte & 0x0F0F0F0Fu) : ((byte >> 4) & 0x0F0F0F0Fu);
                    code[4 * h + g] = low | (((qh >> (2 * g)) & 0x03030303u) << 4);
                    sc[4 * h + g] = (int)(signed char)b[192 + 8 * h + 2 * g + i / 4];
                }
            }
            float d = half_to_float(le16_shared(b + 208));
            FOR_TOKENS(256)
                const int* a = (const int*)(qt + 256ull * blk);
                int s = 0;
#pragma unroll
                for (u32 hg = 0; hg < 8; hg++) {
                    int av = a[(32 * hg + l) / 4];
                    s += (dp4a((int)code[hg], av, 0) - 32 * dp4a(0x01010101, av, 0)) * sc[hg];
                }
                acc[t] += d * dt[blk] * (float)s;
            }
        }
        __syncwarp();
    }
    FAST_END
}
FAST_ENTRIES(q6_k)

// Q3_K x Q8_K. Value 128 h + 32 g + l is d * (sc[8 h + 2 g + l / 16] - 32) * w, w = (qs[32 h + l] >> 2 g) & 3, less 4
// unless bit 4 h + g of hmask[l] is set (kquants::dequant_q3_k). As Q6_K: a warp takes four blocks at a time, eight
// lanes each, lane i positions l = 4 i .. 4 i + 3 of both halves and all four groups. Blocks are 110 bytes.
template <u32 TOK>
static __device__ __forceinline__ void fast_q3_k(FAST_ARGS) {
    FAST_ROW
    u32 bo = lane / 8, i = lane % 8, l = 4 * i;
    for (u32 blk = bo; blk < cols / 256; blk += 4) {
        const u8* b = row + 110ull * blk;
        u32 code[8];
        int sc[8];
        u32 hm = le32_at(b + l);
#pragma unroll
        for (u32 h = 0; h < 2; h++) {
            u32 q = le32_at(b + 32 + 32 * h + l);
#pragma unroll
            for (u32 g = 0; g < 4; g++) {
                code[4 * h + g] = ((q >> (2 * g)) & 0x03030303u) | (((hm >> (4 * h + g)) & 0x01010101u) << 2);
                u32 s = 8 * h + 2 * g + i / 4;
                u32 low = (b[96 + s % 8] >> (4 * (s / 8))) & 0x0Fu, high = (b[104 + s % 4] >> (2 * (s / 4))) & 3u;
                sc[4 * h + g] = (int)(low | (high << 4)) - 32;
            }
        }
        float d = half_to_float(le16(b + 108));
        FOR_TOKENS(256)
            const int* a = (const int*)(qt + 256ull * blk);
            int s = 0;
#pragma unroll
            for (u32 hg = 0; hg < 8; hg++) {
                int av = a[(32 * hg + l) / 4];
                s += (dp4a((int)code[hg], av, 0) - 4 * dp4a(0x01010101, av, 0)) * sc[hg];
            }
            acc[t] += d * dt[blk] * (float)s;
        }
    }
    FAST_END
}
FAST_ENTRIES(q3_k)

// IQ4_XS x Q8_K. Sub-block ib (32 values) has scale ls - 32 (iquants::dequant_iq4_xs); value j < 16 the
// KVALUES_IQ4NL value of the low nibble of qs[16 ib + j], j + 16 of the high nibble. A warp takes four blocks at a
// time, eight lanes each; lane i takes sub-block i.
template <u32 TOK>
static __device__ __forceinline__ void fast_iq4_xs(FAST_ARGS) {
    FAST_ROW
    u32 bo = lane / 8, i = lane % 8;
    for (u32 blk = bo; blk < cols / 256; blk += 4) {
        const u8* b = row + 136ull * blk;
        // Blocks of 136 bytes are 8-byte aligned, so the 16 code bytes are read as two halves.
        uint2 c0 = *(const uint2*)(b + 8 + 16 * i), c1 = *(const uint2*)(b + 16 + 16 * i);
        u32 c[4] = {c0.x, c0.y, c1.x, c1.y};
        int lo[4], hi[4];
#pragma unroll
        for (u32 x = 0; x < 4; x++) {
            lo[x] = (int)iq4nl_bytes(c[x] & 0x0F0F0F0Fu);
            hi[x] = (int)iq4nl_bytes((c[x] >> 4) & 0x0F0F0F0Fu);
        }
        u32 sh = le16(b + 2);
        int ls = (int)(((b[4 + i / 2] >> (4 * (i % 2))) & 0x0Fu) | (((sh >> (2 * i)) & 3u) << 4)) - 32;
        float d = half_to_float(le16(b));
        FOR_TOKENS(256)
            // The sub-block's 32 packed values in two 16-byte loads (as fast_q4_k reads them), not eight of 4
            // bytes: with several tokens the loads, not the weights, held the kernel (Llama-3.1-8B, 4 tokens:
            // 78 us against Q4_K's 47). The same sums in the same order.
            const int4* a = (const int4*)(qt + 256ull * blk + 32 * i);
            int4 alo = a[0], ahi = a[1];
            int al[4] = {alo.x, alo.y, alo.z, alo.w}, ah[4] = {ahi.x, ahi.y, ahi.z, ahi.w};
            int s = 0;
#pragma unroll
            for (u32 x = 0; x < 4; x++) {
                s = dp4a(lo[x], al[x], s);
                s = dp4a(hi[x], ah[x], s);
            }
            acc[t] += d * dt[blk] * (float)(s * ls);
        }
    }
    FAST_END
}
FAST_ENTRIES(iq4_xs)

// Q2_K x Q8_K. Value 128 h + 32 g + l is d * sc * q - dmin * m, q = (qs[32 h + l] >> 2 g) & 3, sc and m the low and
// high nibbles of scale byte 8 h + 2 g + l / 16 (kquants::dequant_q2_k). As Q3_K: a warp takes four blocks at a
// time, eight lanes each, lane i positions l = 4 i .. 4 i + 3 of both halves and all four groups. 84-byte blocks.
template <u32 TOK>
static __device__ __forceinline__ void fast_q2_k(FAST_ARGS) {
    FAST_ROW
    u32 bo = lane / 8, i = lane % 8, l = 4 * i;
    for (u32 blk = bo; blk < cols / 256; blk += 4) {
        const u8* b = row + 84ull * blk;
        u32 code[8];
        int sc[8], mn[8];
#pragma unroll
        for (u32 h = 0; h < 2; h++) {
            u32 q = *(const u32*)(b + 16 + 32 * h + l);
#pragma unroll
            for (u32 g = 0; g < 4; g++) {
                code[4 * h + g] = (q >> (2 * g)) & 0x03030303u;
                u32 byte = b[8 * h + 2 * g + i / 4];
                sc[4 * h + g] = (int)(byte & 15u);
                mn[4 * h + g] = (int)(byte >> 4);
            }
        }
        float d = half_to_float(le16(b + 80)), dmin = half_to_float(le16(b + 82));
        FOR_TOKENS(256)
            const int* a = (const int*)(qt + 256ull * blk);
            int s1 = 0, s2 = 0;
#pragma unroll
            for (u32 hg = 0; hg < 8; hg++) {
                int av = a[(32 * hg + l) / 4];
                s1 += dp4a((int)code[hg], av, 0) * sc[hg];
                s2 += dp4a(0x01010101, av, 0) * mn[hg];
            }
            acc[t] += dt[blk] * (d * (float)s1 - dmin * (float)s2);
        }
    }
    FAST_END
}
FAST_ENTRIES(q2_k)

// The IQ grid formats x Q8_K (iq.cuh's integer forms): a warp takes four blocks at a time, eight lanes each; lane i
// takes sub-block i, its two halves of 16 with their own scales.
#define DEFINE_FAST_IQ(FORMAT, BYTES)                                                               \
    template <u32 TOK>                                                                              \
    static __device__ __forceinline__ void fast_##FORMAT(FAST_ARGS) {                               \
        FAST_ROW                                                                                    \
        u32 bo = lane / 8, i = lane % 8;                                                            \
        for (u32 blk = bo; blk < cols / 256; blk += 4) {                                            \
            const u8* b = row + (u64)(BYTES) * blk;                                                 \
            u32 w[8];                                                                               \
            int sc[2];                                                                              \
            iq_sub_##FORMAT(b, i, w, sc);                                                           \
            float d = iq_d_##FORMAT(b);                                                             \
            FOR_TOKENS(256)                                                                         \
                const int* a = (const int*)(qt + 256ull * blk + 32 * i);                            \
                int s0 = 0, s1 = 0;                                                                 \
                _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                     \
                    s0 = dp4a((int)w[x], a[x], s0);                                                 \
                    s1 = dp4a((int)w[4 + x], a[4 + x], s1);                                         \
                }                                                                                   \
                acc[t] += d * dt[blk] * (float)(s0 * sc[0] + s1 * sc[1]);                           \
            }                                                                                       \
        }                                                                                           \
        FAST_END                                                                                    \
    }                                                                                               \
    FAST_ENTRIES(FORMAT)
DEFINE_FAST_IQ(iq2_xxs, 66)
DEFINE_FAST_IQ(iq2_xs, 74)
DEFINE_FAST_IQ(iq2_s, 82)
DEFINE_FAST_IQ(iq3_xxs, 98)
DEFINE_FAST_IQ(iq3_s, 110)
DEFINE_FAST_IQ(iq1_s, 50)
DEFINE_FAST_IQ(iq1_m, 56)
DEFINE_FAST_IQ(tq1_0, 54)
DEFINE_FAST_IQ(tq2_0, 66)

// IQ4_NL x Q8_0: as Q4_0 with the nibbles' KVALUES_IQ4NL values, a lane per block.
template <u32 TOK>
static __device__ __forceinline__ void fast_iq4_nl(FAST_ARGS) {
    FAST_ROW
    for (u32 blk = lane; blk < cols / 32; blk += 32) {
        const u8* b = row + 18ull * blk;
        const u16* c = (const u16*)(b + 2);
        int lo[4], hi[4];
#pragma unroll
        for (u32 x = 0; x < 4; x++) {
            u32 word = (u32)c[2 * x] | ((u32)c[2 * x + 1] << 16);
            lo[x] = (int)iq4nl_bytes(word & 0x0F0F0F0Fu);
            hi[x] = (int)iq4nl_bytes((word >> 4) & 0x0F0F0F0Fu);
        }
        float dw = half_to_float(le16(b));
        FOR_TOKENS(32)
            const int* a = (const int*)(qt + 32ull * blk);
            int s = 0;
#pragma unroll
            for (u32 x = 0; x < 4; x++) {
                s = dp4a(lo[x], a[x], s);
                s = dp4a(hi[x], a[4 + x], s);
            }
            acc[t] += dw * dt[blk] * (float)s;
        }
    }
    FAST_END
}
FAST_ENTRIES(iq4_nl)

// The four bits of `bits` as the bit 4 of four bytes (byte t gets bit t).
static __device__ __forceinline__ u32 spread4(u32 bits) {
    return ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) | ((bits & 8u) << 25);
}

// The 32-value formats: a lane per block (blocks k, k + 32, ...). Q8_0 x Q8_0: dw * da * (sum of q * a).
// Q4_0: values 0..15 the low nibbles, 16..31 the high, minus 8: dw * da * (sum of q * a - 8 * sum of a).
// Q5_0: as Q4_0 with the fifth bits of qh, minus 16.
template <u32 TOK>
static __device__ __forceinline__ void fast_q8_0(FAST_ARGS) {
    FAST_ROW
    for (u32 blk = lane; blk < cols / 32; blk += 32) {
        const u8* b = row + 34ull * blk;
        const u16* c = (const u16*)(b + 2);
        int wq[8];
#pragma unroll
        for (u32 x = 0; x < 8; x++) wq[x] = (int)((u32)c[2 * x] | ((u32)c[2 * x + 1] << 16));
        float dw = half_to_float(le16(b));
        FOR_TOKENS(32)
            const int* a = (const int*)(qt + 32ull * blk);
            int s = 0;
#pragma unroll
            for (u32 x = 0; x < 8; x++) s = dp4a(wq[x], a[x], s);
            acc[t] += dw * dt[blk] * (float)s;
        }
    }
    FAST_END
}
FAST_ENTRIES(q8_0)

#define DEFINE_FAST_Q4Q5(FORMAT, BYTES, CODES, FIFTH, OFFSET)                                       \
    template <u32 TOK>                                                                              \
    static __device__ __forceinline__ void fast_##FORMAT(FAST_ARGS) {                               \
        FAST_ROW                                                                                    \
        for (u32 blk = lane; blk < cols / 32; blk += 32) {                                          \
            const u8* b = row + (u64)(BYTES) * blk;                                                 \
            u32 qh = (FIFTH) ? (le16(b + 2) | (le16(b + 4) << 16)) : 0u;                            \
            const u16* c = (const u16*)(b + (CODES));                                               \
            int lo[4], hi[4];                                                                       \
            _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                         \
                u32 word = (u32)c[2 * x] | ((u32)c[2 * x + 1] << 16);                               \
                lo[x] = (int)((word & 0x0F0F0F0Fu) | spread4((qh >> (4 * x)) & 15u));               \
                hi[x] = (int)(((word >> 4) & 0x0F0F0F0Fu) | spread4((qh >> (16 + 4 * x)) & 15u));   \
            }                                                                                       \
            float dw = half_to_float(le16(b));                                                      \
            FOR_TOKENS(32)                                                                          \
                const int* a = (const int*)(qt + 32ull * blk);                                      \
                int s = 0, asum = 0;                                                                \
                _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                     \
                    s = dp4a(lo[x], a[x], s);                                                       \
                    s = dp4a(hi[x], a[4 + x], s);                                                   \
                    asum = dp4a(0x01010101, a[x], asum);                                            \
                    asum = dp4a(0x01010101, a[4 + x], asum);                                        \
                }                                                                                   \
                acc[t] += dw * dt[blk] * (float)(s - (OFFSET) * asum);                              \
            }                                                                                       \
        }                                                                                           \
        FAST_END                                                                                    \
    }                                                                                               \
    FAST_ENTRIES(FORMAT)
DEFINE_FAST_Q4Q5(q4_0, 18, 2, 0, 8)
DEFINE_FAST_Q4Q5(q5_0, 22, 6, 1, 16)

// Q4_1 and Q5_1 x Q8_1: a lane per block, the codes unsigned (Q5_1's fifth bits from qh, bytes 4 .. 8), and the
// block's step fma(dw * da, I, fma(mw, sa, y)) with its minimum mw (bytes 2 .. 4) and the packed block's sum sa. Q8_1's
// scales and sums lie in pairs (pack_q8_1): token t's are dq + 2 t (cols / 32).
#define DEFINE_FAST_MIN(FORMAT, BYTES, CODES, FIFTH)                                                \
    template <u32 TOK>                                                                              \
    static __device__ __forceinline__ void fast_##FORMAT(FAST_ARGS) {                               \
        FAST_ROW                                                                                    \
        for (u32 blk = lane; blk < cols / 32; blk += 32) {                                          \
            const u8* b = row + (u64)(BYTES) * blk;                                                 \
            u32 qh = (FIFTH) ? (le16(b + 4) | (le16(b + 6) << 16)) : 0u;                            \
            const u16* c = (const u16*)(b + (CODES));                                               \
            int lo[4], hi[4];                                                                       \
            _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                         \
                u32 word = (u32)c[2 * x] | ((u32)c[2 * x + 1] << 16);                               \
                lo[x] = (int)((word & 0x0F0F0F0Fu) | spread4((qh >> (4 * x)) & 15u));               \
                hi[x] = (int)(((word >> 4) & 0x0F0F0F0Fu) | spread4((qh >> (16 + 4 * x)) & 15u));   \
            }                                                                                       \
            float dw = half_to_float(le16(b)), mw = half_to_float(le16(b + 2));                     \
            _Pragma("unroll") for (u32 t = 0; t < TOK; t++) if (t < n) {                            \
                const signed char* qt = qs + (u64)t * cols;                                         \
                const float* dt = dq + (u64)t * 2 * (cols / 32);                                    \
                const int* a = (const int*)(qt + 32ull * blk);                                      \
                int s = 0;                                                                          \
                _Pragma("unroll") for (u32 x = 0; x < 4; x++) {                                     \
                    s = dp4a(lo[x], a[x], s);                                                       \
                    s = dp4a(hi[x], a[4 + x], s);                                                   \
                }                                                                                   \
                acc[t] = fmaf(dw * dt[2 * blk], (float)s, fmaf(mw, dt[2 * blk + 1], acc[t]));       \
            }                                                                                       \
        }                                                                                           \
        FAST_END                                                                                    \
    }                                                                                               \
    FAST_ENTRIES(FORMAT)
DEFINE_FAST_MIN(q4_1, 20, 4, 0)
DEFINE_FAST_MIN(q5_1, 24, 8, 1)

// Byte `i` of `codes` (four 2-bit codes, the first in the low bits) as four signed bytes, each the code less 1: the code's
// byte plus 0x7F never carries into the next, and its top bit turned gives -1, 0, 1, 2.
static __device__ __forceinline__ u32 q2_0_bytes(u32 codes, u32 i) {
    u32 v = (codes >> (8 * i)) & 255u;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    return (v + 0x7F7F7F7Fu) ^ 0x80808080u;
}

// Q2_0 x Q8_0: blocks of 64 values (18 bytes: an f16 scale, 16 code bytes, value j in bits 2 (j % 4) of byte j / 4), two lanes to a
// block, lane h its values 32 h .., so that a warp reads 16 blocks, 288 bytes in a row, per step: dw * da * (sum of w * a) for each
// packed block of 32. A block starts at an even byte: a lane reads the three whole words around its eight code bytes (at most 4 bytes
// past them: the matrix's, or the 16 spare bytes after it), and asks for its next block's before it decodes this one's.
template <u32 TOK>
static __device__ __forceinline__ void fast_q2_0(FAST_ARGS) {
    FAST_ROW
    const u32 h = lane % 2, blocks = cols / 64;
    u32 blk = lane / 2;
    struct Raw {
        u32 v[3], d;
    };
    auto fetch = [&](u32 k) {
        const u8* b = row + 18ull * k;
        const u32* p = (const u32*)((u64)(b + 2 + 8 * h) & ~3ull);
        return Raw{{__ldcs(p), __ldcs(p + 1), __ldcs(p + 2)}, (u32)__ldcs((const u16*)b)};
    };
    Raw now, next;
    if (blk < blocks) now = fetch(blk);
    for (; blk < blocks; blk += 16) {
        if (blk + 16 < blocks) next = fetch(blk + 16);
        bool half = ((u64)(row + 18ull * blk + 2 + 8 * h) & 2ull) != 0;
        u32 c0 = half ? ((now.v[0] >> 16) | (now.v[1] << 16)) : now.v[0];
        u32 c1 = half ? ((now.v[1] >> 16) | (now.v[2] << 16)) : now.v[1];
        int w[8];
#pragma unroll
        for (u32 i = 0; i < 4; i++) w[i] = (int)q2_0_bytes(c0, i), w[4 + i] = (int)q2_0_bytes(c1, i);
        float dw = half_to_float(now.d);
        FOR_TOKENS(32)
            const int4* a = (const int4*)(qt + 64ull * blk + 32 * h);
            int4 a0 = a[0], a1 = a[1];
            int s = dp4a(w[0], a0.x, 0);
            s = dp4a(w[1], a0.y, s);
            s = dp4a(w[2], a0.z, s);
            s = dp4a(w[3], a0.w, s);
            s = dp4a(w[4], a1.x, s);
            s = dp4a(w[5], a1.y, s);
            s = dp4a(w[6], a1.z, s);
            s = dp4a(w[7], a1.w, s);
            acc[t] += dw * dt[2 * blk + h] * (float)s;
        }
        now = next;
    }
    FAST_END
}
FAST_ENTRIES(q2_0)

// Four MXFP4 codes (one in each byte, 0..15) as their four KVALUES_FP4 values, signed bytes: the magnitudes
// 0, 1, 2, 3 | 4, 6, 8, 12 and their negations picked by byte permutes, the code's bit 3 choosing the sign.
static __device__ __forceinline__ u32 mxfp4_bytes(u32 q) {
    u32 t = q & 0x07070707u;
    u32 x = t | (t >> 4);
    u32 sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    u32 pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    u32 neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    u32 m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (pos & ~m) | (neg & m);
}

// MXFP4 x Q8_0 (MXFP4's packing is Q8_0): a lane per block, dw * da * (sum of w * a) with w the
// code's KVALUES_FP4 value and dw e8m0_half(e).
// DECISION (2026-12-12): kept. Four lanes to a block (each lane two aligned words and the exponent byte, the lanes'
// integer sums added by two shuffles, eight blocks of 136 contiguous bytes a warp step; the change that took NVFP4's
// generation from 67 to 80 tokens/s on Llama-3.1-8B) made gpt-oss-20b's generation slower, 140.2 -> 131.3 tokens/s,
// two rounds each, one session.
template <u32 TOK>
static __device__ __forceinline__ void fast_mxfp4(FAST_ARGS) {
    FAST_ROW
    for (u32 blk = lane; blk < cols / 32; blk += 32) {
        u32 w[5];
        mxfp4_words(row + 17ull * blk, w);
        int lo[4], hi[4];
#pragma unroll
        for (u32 x = 0; x < 4; x++) {
            u32 word = (w[x] >> 8) | (w[x + 1] << 24);  // code bytes 1 + 4 x .. 4 + 4 x
            lo[x] = (int)mxfp4_bytes(word & 0x0F0F0F0Fu);
            hi[x] = (int)mxfp4_bytes((word >> 4) & 0x0F0F0F0Fu);
        }
        float dw = e8m0_half(w[0] & 255u);
        FOR_TOKENS(32)
            const int* a = (const int*)(qt + 32ull * blk);
            int s = 0;
#pragma unroll
            for (u32 x = 0; x < 4; x++) {
                s = dp4a(lo[x], a[x], s);
                s = dp4a(hi[x], a[4 + x], s);
            }
            acc[t] += dw * dt[blk] * (float)s;
        }
    }
    FAST_END
}
FAST_ENTRIES(mxfp4)

// NVFP4 x Q8_0 (NVFP4's packing is Q8_0): blocks of 64 (36 bytes, nine words: the four UE4M3 scale bytes, then eight
// bytes for each sub-block of 16, whose low nibbles are its values 0..8 and high nibbles 8..16). Four lanes to a block,
// lane s its sub-block s, so that a warp reads eight blocks, 288 bytes in a row, per step: each sub-block dw * da *
// (sum of w * a), dw ue4m3_half(d[s]), w the code's KVALUES_FP4 value, da the scale of the packed block of 32 that
// holds it (2 blk + s / 2). A lane asks for its next block's words before it decodes this one's.
// DECISION (2026-12-12): a lane per block read the nine words of each block in nine loads 36 bytes apart across the
// warp; Llama-3.1-8B NVFP4 generated 69 tokens/s, llama.cpp 78.
template <u32 TOK>
static __device__ __forceinline__ void fast_nvfp4(FAST_ARGS) {
    FAST_ROW
    const u32 s = lane % 4, blocks = cols / 64;
    u32 blk = lane / 4;
    auto fetch = [&](u32 k, u32* v) {
        const u32* b = (const u32*)(row + 36ull * k);
        v[0] = __ldcs(b);
        v[1] = __ldcs(b + 1 + 2 * s);
        v[2] = __ldcs(b + 2 + 2 * s);
    };
    u32 now[3], next[3];
    if (blk < blocks) fetch(blk, now);
    for (; blk < blocks; blk += 8) {
        if (blk + 8 < blocks) fetch(blk + 8, next);
        int lo0 = (int)mxfp4_bytes(now[1] & 0x0F0F0F0Fu), lo1 = (int)mxfp4_bytes(now[2] & 0x0F0F0F0Fu);
        int hi0 = (int)mxfp4_bytes((now[1] >> 4) & 0x0F0F0F0Fu), hi1 = (int)mxfp4_bytes((now[2] >> 4) & 0x0F0F0F0Fu);
        float dw = ue4m3_half((now[0] >> (8 * s)) & 255u);
        FOR_TOKENS(32)
            int4 a = *(const int4*)(qt + 64ull * blk + 16 * s);
            int i = dp4a(lo0, a.x, 0);
            i = dp4a(lo1, a.y, i);
            i = dp4a(hi0, a.z, i);
            i = dp4a(hi1, a.w, i);
            acc[t] += dw * dt[2 * blk + s / 2] * (float)i;
        }
#pragma unroll
        for (u32 k = 0; k < 3; k++) now[k] = next[k];
    }
    FAST_END
}
FAST_ENTRIES(nvfp4)

// ---- one token, four running sums to a thread -------------------------------------------------------
//
// linear_quad_moe_<format>, linear_octo_moe_<format>(the arguments of linear_one_moe_<format>)
//     The same for the experts a token chose, as linear_one_moe_<format>: block row y of the grid is the slot.
//
// linear_quad_<format>(the arguments of linear_one_<format>)
//     The same products with the same bits, read another way. In linear_one_<format> a thread is one of
//     the definition's 32 running sums, so it reads its own byte of each group of codes and its own float
//     of each group of activations: sixteen loads of a few bytes for a block of Q4_K, and the product
//     waits on the unit that issues loads (Nsight Compute, 2026-11-13: that unit 65% busy and the busiest,
//     memory at 57% of what the card can read). Here a thread keeps sums 4t .. 4t + 3 of a row, t = 0 .. 7,
//     so that eight threads are a row and a warp four rows: it reads four codes in one word and four
//     activations in one 16-byte load. Each sum still takes its values in column order with one fused
//     multiply-add each, and steps 2 to 5 are the same additions: sums k and k + 8 are threads t and t + 2,
//     k and k + 16 threads t and t + 4, k and k + 4 threads 0 and 1, then the four sums of thread 0.
//
//     `x` must be 16-byte aligned. Launch with blocks of whole warps and a warp for every four rows.
//
//     For Q4_K and Q5_K, whose blocks are whole 32-bit words: 8192 x 2048 of Q4_K in 28 us where
//     linear_one_q4_k takes 35 (333 GB/s of the card's 448), Q5_K 38 for 40. The same was written and
//     measured for the other formats, with the same bits, and dropped: Q6_K and the float formats did not
//     gain (linear_one already reads them at 75 to 90% of what memory gives), and Q4_0, Q5_0 and Q8_0,
//     whose blocks are 2-byte aligned and take two 16-bit loads per word, lost 10 to 50%.
//
// fetch_<format>(row, block, t) reads what thread t needs of a block, and quad_<format>(raw, v) decodes it:
// v[g] = values 32g + 4t .. 32g + 4t + 3 of the block, each with the arithmetic of weight_<format>.

// What a thread reads of a block of Q4_K: its 16-byte head, and bytes 4t .. 4t + 3 of each of the four
// groups of 32 code bytes (group j holds sub-blocks 2j in the low nibbles and 2j + 1 in the high ones).
struct raw_q4_k {
    u32 head[4];
    u32 codes[4];
};
static __device__ __forceinline__ raw_q4_k fetch_q4_k(const u8* row, u32 blk, u32 t) {
    const u32* b = (const u32*)(row + 144ull * blk);
    raw_q4_k raw;
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        raw.head[j] = __ldcs(b + j);
        raw.codes[j] = __ldcs(b + 4 + 8 * j + t);
    }
    return raw;
}
static __device__ __forceinline__ void quad_q4_k(const raw_q4_k& raw, u32, float4* v) {
    float dl[8], ml[8];
    k4_head_words(raw.head[0], raw.head[1], raw.head[2], raw.head[3], dl, ml);
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        float c[8];
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            u32 byte = (raw.codes[j] >> (8 * i)) & 255u;
            c[i] = dl[2 * j] * (float)(byte & 15u) - ml[2 * j];
            c[4 + i] = dl[2 * j + 1] * (float)(byte >> 4) - ml[2 * j + 1];
        }
        v[2 * j] = make_float4(c[0], c[1], c[2], c[3]);
        v[2 * j + 1] = make_float4(c[4], c[5], c[6], c[7]);
    }
}

// Q5_K (weight_q5_k): as Q4_K, with bytes 4t .. 4t + 3 of qh, whose bit s is the fifth bit in sub-block s.
struct raw_q5_k {
    u32 head[4];
    u32 qh;
    u32 codes[4];
};
static __device__ __forceinline__ raw_q5_k fetch_q5_k(const u8* row, u32 blk, u32 t) {
    const u32* b = (const u32*)(row + 176ull * blk);
    raw_q5_k raw;
    raw.qh = b[4 + t];
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        raw.head[j] = b[j];
        raw.codes[j] = b[12 + 8 * j + t];
    }
    return raw;
}
static __device__ __forceinline__ void quad_q5_k(const raw_q5_k& raw, u32, float4* v) {
    float dl[8], ml[8];
    k4_head_words(raw.head[0], raw.head[1], raw.head[2], raw.head[3], dl, ml);
#pragma unroll
    for (u32 j = 0; j < 4; j++) {
        float c[8];
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            u32 byte = (raw.codes[j] >> (8 * i)) & 255u, fifth = (raw.qh >> (8 * i)) & 255u;
#pragma unroll
            for (u32 half = 0; half < 2; half++) {
                u32 sub = 2 * j + half;
                u32 low = half ? (byte >> 4) : (byte & 15u);
                u32 code = low + (((fifth >> sub) & 1u) << 4);
                c[4 * half + i] = dl[sub] * (float)code - ml[sub];
            }
        }
        v[2 * j] = make_float4(c[0], c[1], c[2], c[3]);
        v[2 * j + 1] = make_float4(c[4], c[5], c[6], c[7]);
    }
}

static __device__ __forceinline__ float4 shuffle_down4(float4 v, u32 by) {
    return make_float4(__shfl_down_sync(0xffffffffu, v.x, by), __shfl_down_sync(0xffffffffu, v.y, by),
                       __shfl_down_sync(0xffffffffu, v.z, by), __shfl_down_sync(0xffffffffu, v.w, by));
}

#define DEFINE_QUAD_AHEAD(FORMAT, AHEAD)                                                                 \
    static __device__ __forceinline__ void quad_rows_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                               const float* x, float* y, u32 cols, u32 rows, \
                                                               u64 first_output, const float* bias,   \
                                                               u32 affine, u32 has_bias, float scale) { \
        u32 lane = threadIdx.x % 32, t = lane % 8;                                                  \
        u64 r = ((u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4 + lane / 8;            \
        bool live = r < rows;                                                                       \
        const u8* row = w + (first_row + (live ? r : 0)) * row_bytes;                               \
        u32 whole = cols - cols % 32;                                                               \
        /* Step 1 of the definition for sums 4t .. 4t + 3: (AHEAD) blocks' bytes are asked for    */\
        /* before the first is decoded, so that the thread waits for memory once for all of them.   */\
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);                                           \
        u32 blocks = live ? whole / BS_##FORMAT : 0;                                                \
        for (u32 first = 0; first < blocks; first += (AHEAD)) {                                  \
            raw_##FORMAT raw[(AHEAD)];                                                           \
            _Pragma("unroll") for (u32 u = 0; u < (AHEAD); u++) {                                \
                if (first + u < blocks) raw[u] = fetch_##FORMAT(row, first + u, t);                 \
            }                                                                                       \
            _Pragma("unroll") for (u32 u = 0; u < (AHEAD); u++) {                                \
                if (first + u < blocks) {                                                           \
                    float4 v[BS_##FORMAT / 32];                                                     \
                    quad_##FORMAT(raw[u], t, v);                                                    \
                    const float4* xb = (const float4*)(x + (first + u) * BS_##FORMAT) + t;          \
                    _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {                  \
                        float4 xv = xb[8 * g];                                                      \
                        sum.x = fmaf(v[g].x, xv.x, sum.x);                                          \
                        sum.y = fmaf(v[g].y, xv.y, sum.y);                                          \
                        sum.z = fmaf(v[g].z, xv.z, sum.z);                                          \
                        sum.w = fmaf(v[g].w, xv.w, sum.w);                                          \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        /* Steps 2 and 3: sums k + 8 are two threads on, k + 16 four; thread t < 2 ends with s8.   */\
        float4 o = shuffle_down4(sum, 2);                                                           \
        sum = make_float4(sum.x + o.x, sum.y + o.y, sum.z + o.z, sum.w + o.w);                      \
        o = shuffle_down4(sum, 4);                                                                  \
        sum = make_float4(sum.x + o.x, sum.y + o.y, sum.z + o.z, sum.w + o.w);                      \
        /* Step 4: s4[k] = s8[k] + s8[k + 4], thread 0 with thread 1. */                            \
        o = shuffle_down4(sum, 1);                                                                  \
        sum = make_float4(sum.x + o.x, sum.y + o.y, sum.z + o.z, sum.w + o.w);                      \
        /* Step 5: s2[k] = s4[k] + s4[k + 2], then s = s2[0] + s2[1]. */                            \
        float s = (sum.x + sum.z) + (sum.y + sum.w);                                                \
        if (t == 0 && live) {                                                                       \
            /* Step 6: the values beyond the last whole group of 32, in order. */                   \
            for (u32 i = whole; i < cols; i++) {                                                    \
                s = fmaf(weight_##FORMAT(row, i), x[i], s);                                         \
            }                                                                                       \
            if (affine) {                                                                           \
                float b = has_bias ? bias[first_row + r] : 0.0f;                                    \
                s = s * scale + b;                                                                  \
            }                                                                                       \
            y[first_output + r] = s;                                                                \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_quad_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y,  \
                             u32 cols, u32 rows, u64 first_output, const float* bias, u32 affine,  \
                             u32 has_bias, float scale) {                                           \
        quad_rows_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine,   \
                           has_bias, scale);                                                        \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_quad_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_bytes, const u32* ids,      \
                                 const float* x, u64 x_step, float* y, u64 y_step, u32 cols,       \
                                 u32 rows, const float* scales, u32 has_scales, u32 affine) {      \
        u32 slot = blockIdx.y, e = ids[slot];                                                       \
        float scale = has_scales ? scales[e] : 1.0f;                                                \
        quad_rows_##FORMAT(w, (u64)e * expert_rows, row_bytes, x + slot * x_step, y + slot * y_step, \
                           cols, rows, 0, y, affine, 0, scale);                                     \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_quad3_##FORMAT(u64 row_bytes, const float* x, u32 cols, PART_ARGS3) {                \
        PICKED                                                                                      \
        quad_rows_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, 0, bias, affine, has_bias, scale); \
    }
// AHEAD, the blocks a thread asks for before it decodes the first, trades loads in flight against registers, and
// so against the blocks of the kernel a multiprocessor holds at once: a launch of a few more blocks than fit runs
// the rest as a second wave on idle multiprocessors.
// DECISION: each format's AHEAD is the best of a sweep on this GPU (2026-11-19, one token, weights from memory,
// mean GB/s over 2048, 4096 and 8192 rows of 2048 and 8192 columns: `time_one_token_rows`), and where the sweep
// was close, of generation on a model back to back:
//   Q4_K 4 (level with or above 3 on every shape; Llama-3.1-8B generating 71.5 tokens/s against 70.8, four models
//           of five faster)                               Q5_K 2 (311; 302 at 3, 272 at 4)
//   Q2_K 2 (222, and 227 at 4; a Q2_K file generating 387 tokens/s against 381)
//   Q3_K 3 (232; 230 at 2, 224 at 4)                      IQ4_XS 4 (283; 277 at 3, 259 at 2)
//   the IQ2 and IQ3 grid formats 1 (IQ3_S 211 against 173 at 2 and 3; IQ2_S 152 against 129 and 124)
//   IQ1_S 1 (111; 109 at 2, 107 at 3)                    IQ1_M 1 (118; 110, 105)
//   TQ1_0 2 (161; 132 at 1, 155 at 3)                     TQ2_0 2 (232; 214 at 1, 216 at 3)
DEFINE_QUAD_AHEAD(q4_k, 4)
DEFINE_QUAD_AHEAD(q5_k, 2)

// NVFP4 (weight_nvfp4): blocks of 64, whole words (36 bytes). Values 32 g + 4 t .. + 3 lie in sub-block s = 2 g + t / 4,
// at its values 4 (t % 4) .. + 3: the low nibbles of its code word t % 2 for t % 4 < 2, the high nibbles for the others.
// So a thread reads the scale word and one code word for each of the block's two groups, three loads for its eight
// values (linear_one_nvfp4 reads a code byte and a scale byte for each value).
// DECISION (2026-12-12, RTX 5060 Ti, `time_one_token_rows`, weights from memory, 512 to 14,336 rows of 4096 and 14,336
// columns): faster than linear_one_nvfp4 at every size (512 x 14,336: 68 us against 96; 14,336 x 4096: 293 GB/s against
// 98), so it runs from the first row (quad_from_rows). A first version kept MXFP4's sums t, t + 8, t + 16, t + 24
// (four code bytes and four single-float activation loads a block) and read 233 GB/s at best, slower than linear_one
// below 1,536 rows. AHEAD 4: 2 read 240 and 259 GB/s at the largest shapes, 8 the same as 4 but 3-13% slower at 2048
// rows.
struct raw_nvfp4 {
    u32 scales;
    u32 codes[2];
};
static __device__ __forceinline__ raw_nvfp4 fetch_nvfp4(const u8* row, u32 blk, u32 t) {
    const u32* b = (const u32*)(row + 36ull * blk);
    raw_nvfp4 raw;
    raw.scales = __ldcs(b);
#pragma unroll
    for (u32 g = 0; g < 2; g++) raw.codes[g] = __ldcs(b + 1 + 2 * (2 * g + t / 4) + t % 2);
    return raw;
}
static __device__ __forceinline__ void quad_nvfp4(const raw_nvfp4& raw, u32 t, float4* v) {
    u32 shift = ((t >> 1) & 1u) * 4;
#pragma unroll
    for (u32 g = 0; g < 2; g++) {
        u32 sub = 2 * g + t / 4;
        float d = ue4m3_half((raw.scales >> (8 * sub)) & 255u);
        u32 word = raw.codes[g] >> shift;
        v[g] = make_float4(mxfp4_value(word & 15u) * d, mxfp4_value((word >> 8) & 15u) * d,
                           mxfp4_value((word >> 16) & 15u) * d, mxfp4_value((word >> 24) & 15u) * d);
    }
}
DEFINE_QUAD_AHEAD(nvfp4, NVFP4_AHEAD)

// Q2_K (weight_q2_k): blocks of 84 bytes, whole words. A thread reads the 16 scale bytes, d and dmin, and of each
// half's 32 code bytes its own four, which hold its four values of all four groups of the half: seven loads for 32
// values, where linear_one_q2_k read a code byte, a scale byte and d and dmin for each value (Nsight Compute,
// 2026-11-19: the load unit 73 to 77% busy for these formats, memory at a third).
struct raw_q2_k {
    u32 scales[4];
    u32 codes[2];
    u32 dd;
};
static __device__ __forceinline__ raw_q2_k fetch_q2_k(const u8* row, u32 blk, u32 t) {
    const u32* b = (const u32*)(row + 84ull * blk);
    raw_q2_k raw;
#pragma unroll
    for (u32 k = 0; k < 4; k++) raw.scales[k] = __ldcs(b + k);
    raw.codes[0] = __ldcs(b + 4 + t);
    raw.codes[1] = __ldcs(b + 12 + t);
    raw.dd = __ldcs(b + 20);
    return raw;
}
static __device__ __forceinline__ void quad_q2_k(const raw_q2_k& raw, u32 t, float4* v) {
    float d = half_to_float(raw.dd & 0xFFFFu), dmin = half_to_float(raw.dd >> 16);
#pragma unroll
    for (u32 n = 0; n < 2; n++) {
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            u32 k = 8 * n + 2 * j + t / 4;
            u32 s = (raw.scales[k / 4] >> (8 * (k % 4))) & 255u;
            float dl = d * (float)(s & 15u), ml = dmin * (float)(s >> 4);
            float c[4];
#pragma unroll
            for (u32 i = 0; i < 4; i++) c[i] = dl * (float)((raw.codes[n] >> (8 * i + 2 * j)) & 3u) - ml;
            v[4 * n + j] = make_float4(c[0], c[1], c[2], c[3]);
        }
    }
}
DEFINE_QUAD_AHEAD(q2_k, 2)

// IQ4_XS (weight_iq4_xs): blocks of 136 bytes, whole words. Sub-block g's 16 code bytes hold values 0..16 in their
// low nibbles and 16..32 in their high ones, so thread t reads the word at byte 4 (t % 4) of each sub-block (its low
// nibbles for t < 4, its high ones beyond) and the block's first eight bytes: ten loads for 32 values.
struct raw_iq4_xs {
    u32 head[2];
    u32 codes[8];
};
static __device__ __forceinline__ raw_iq4_xs fetch_iq4_xs(const u8* row, u32 blk, u32 t) {
    const u32* b = (const u32*)(row + 136ull * blk);
    raw_iq4_xs raw;
    raw.head[0] = __ldcs(b);
    raw.head[1] = __ldcs(b + 1);
#pragma unroll
    for (u32 g = 0; g < 8; g++) raw.codes[g] = __ldcs(b + 2 + 4 * g + t % 4);
    return raw;
}
static __device__ __forceinline__ void quad_iq4_xs(const raw_iq4_xs& raw, u32 t, float4* v) {
    float d = half_to_float(raw.head[0] & 0xFFFFu);
    u32 sh = raw.head[0] >> 16, shift = t < 4 ? 0u : 4u;
#pragma unroll
    for (u32 g = 0; g < 8; g++) {
        int ls = (int)((raw.head[1] >> (8 * (g / 2) + 4 * (g % 2))) & 15u) | (int)(((sh >> (2 * g)) & 3u) << 4);
        float dl = d * (float)(ls - 32);
        float c[4];
#pragma unroll
        for (u32 i = 0; i < 4; i++) c[i] = dl * (float)iq4nl_value((raw.codes[g] >> (8 * i + shift)) & 15u);
        v[g] = make_float4(c[0], c[1], c[2], c[3]);
    }
}
DEFINE_QUAD_AHEAD(iq4_xs, 4)

// The four bytes at p, which is 2-byte aligned (blocks of 110 or 210 bytes): one load where p is a word's address,
// else two halves. A warp's four rows share the alignment unless a row is not a whole number of words.
static __device__ __forceinline__ u32 word_at2(const u8* p) {
    if (((u64)p & 2ull) == 0) return __ldcs((const u32*)p);
    return (u32)__ldcs((const u16*)p) | ((u32)__ldcs((const u16*)(p + 2)) << 16);
}

// Q3_K (weight_q3_k): blocks of 110 bytes. A thread reads its four bytes of hmask (the high bits of its values in
// both halves and all groups), its four code bytes of each half, the 12 scale bytes and d.
struct raw_q3_k {
    u32 hmask;
    u32 codes[2];
    u32 scales[3];
    u32 d;
};
static __device__ __forceinline__ raw_q3_k fetch_q3_k(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 110ull * blk;
    raw_q3_k raw;
    raw.hmask = word_at2(b + 4 * t);
    raw.codes[0] = word_at2(b + 32 + 4 * t);
    raw.codes[1] = word_at2(b + 64 + 4 * t);
#pragma unroll
    for (u32 k = 0; k < 3; k++) raw.scales[k] = word_at2(b + 96 + 4 * k);
    raw.d = __ldcs((const u16*)(b + 108));
    return raw;
}
static __device__ __forceinline__ void quad_q3_k(const raw_q3_k& raw, u32 t, float4* v) {
    float d = half_to_float(raw.d);
#pragma unroll
    for (u32 n = 0; n < 2; n++) {
#pragma unroll
        for (u32 j = 0; j < 4; j++) {
            u32 k = 8 * n + 2 * j + t / 4;
            u32 lowsrc = (raw.scales[(k % 8) / 4] >> (8 * (k % 4))) & 255u;
            u32 scale = (k < 8 ? (lowsrc & 15u) : (lowsrc >> 4)) | (((raw.scales[2] >> (8 * (k % 4) + 2 * (k / 4))) & 3u) << 4);
            float dl = d * (float)((int)scale - 32);
            float c[4];
#pragma unroll
            for (u32 i = 0; i < 4; i++) {
                int low = (int)((raw.codes[n] >> (8 * i + 2 * j)) & 3u);
                int high = ((raw.hmask >> (8 * i + 4 * n + j)) & 1u) ? 0 : 4;
                c[i] = dl * (float)(low - high);
            }
            v[4 * n + j] = make_float4(c[0], c[1], c[2], c[3]);
        }
    }
}
DEFINE_QUAD_AHEAD(q3_k, 3)

// The IQ2 and IQ3 grid formats (weight_iq2_xxs .. weight_iq3_s): y = db * grid byte * sign. Thread t's four values
// of a sub-block of 32 are half a grid entry (IQ2: entry t / 2 of the sub-block's four, its low or high four bytes;
// IQ3: entry t of its eight), with four of the entry's sign bits. Per sub-block a thread keeps that grid word, the
// four sign bits and the scale, and reads the block's indices a word at a time where they are words: about a load
// a value, where linear_one_<format> read the block's d, the sub-block's index and sign words and its own grid
// and sign entries for every value (the load unit 73 to 77% busy, memory at a fifth to a third).
struct raw_iq {
    u32 grid[8];
    // Per sub-block g, nibble g: the four sign bits, and the scale code.
    u32 signs;
    u32 scales;
    u32 d;
};
typedef raw_iq raw_iq2_xxs;
typedef raw_iq raw_iq2_xs;
typedef raw_iq raw_iq2_s;
typedef raw_iq raw_iq3_xxs;
typedef raw_iq raw_iq3_s;

static __device__ __forceinline__ raw_iq fetch_iq2_xxs(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 66ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq raw;
    raw.d = __ldcs((const u16*)b), raw.signs = 0, raw.scales = 0;
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 a0 = word_at2(b + 2 + 8 * ib), a1 = word_at2(b + 6 + 8 * ib);
        raw.grid[ib] = (u32)(IQ2XXS_GRID[(a0 >> (8 * l)) & 255u] >> (32 * hf));
        u32 sg = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
        raw.signs |= ((sg >> (4 * hf)) & 15u) << (4 * ib);
        raw.scales |= (a1 >> 28) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ raw_iq fetch_iq2_xs(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 74ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq raw;
    raw.d = __ldcs((const u16*)b), raw.signs = 0, raw.scales = 0;
    u32 sc[2] = {word_at2(b + 66), word_at2(b + 70)};
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 q = __ldcs((const u16*)(b + 2 + 2 * (4 * ib + l)));
        raw.grid[ib] = (u32)(IQ2XS_GRID[q & 511u] >> (32 * hf));
        u32 sg = KSIGNS_IQ2XS[q >> 9];
        raw.signs |= ((sg >> (4 * hf)) & 15u) << (4 * ib);
        u32 byte = (sc[ib / 4] >> (8 * (ib % 4))) & 255u;
        raw.scales |= (l < 2 ? (byte & 15u) : (byte >> 4)) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ raw_iq fetch_iq2_s(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 82ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq raw;
    raw.d = __ldcs((const u16*)b), raw.signs = 0, raw.scales = 0;
    u32 qh[2] = {word_at2(b + 66), word_at2(b + 70)}, sc[2] = {word_at2(b + 74), word_at2(b + 78)};
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 high = (qh[ib / 4] >> (8 * (ib % 4))) & 255u;
        u32 index = (u32)__ldcs(b + 2 + 4 * ib + l) | ((high << (8 - 2 * l)) & 0x300u);
        raw.grid[ib] = (u32)(IQ2S_GRID[index] >> (32 * hf));
        u32 sg = __ldcs(b + 34 + 4 * ib + l);
        raw.signs |= ((sg >> (4 * hf)) & 15u) << (4 * ib);
        u32 byte = (sc[ib / 4] >> (8 * (ib % 4))) & 255u;
        raw.scales |= (l < 2 ? (byte & 15u) : (byte >> 4)) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ raw_iq fetch_iq3_xxs(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 98ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq raw;
    raw.d = __ldcs((const u16*)b), raw.signs = 0, raw.scales = 0;
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 a = word_at2(b + 66 + 4 * ib);
        raw.grid[ib] = IQ3XXS_GRID[__ldcs(b + 2 + 8 * ib + 2 * l + hf)];
        u32 sg = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
        raw.signs |= ((sg >> (4 * hf)) & 15u) << (4 * ib);
        raw.scales |= (a >> 28) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ raw_iq fetch_iq3_s(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 110ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq raw;
    raw.d = __ldcs((const u16*)b), raw.signs = 0, raw.scales = 0;
    u32 qh[2] = {word_at2(b + 66), word_at2(b + 70)}, sc = word_at2(b + 106);
#pragma unroll
    for (u32 G = 0; G < 8; G++) {
        u32 h = (qh[G / 4] >> (8 * (G % 4))) & 255u;
        u32 index = (u32)__ldcs(b + 2 + 8 * G + 2 * l + hf) | ((h << ((hf ? 7 : 8) - 2 * l)) & 256u);
        raw.grid[G] = IQ3S_GRID[index];
        u32 sg = __ldcs(b + 74 + 4 * G + l);
        raw.signs |= ((sg >> (4 * hf)) & 15u) << (4 * G);
        raw.scales |= ((sc >> (8 * (G / 2) + 4 * (G % 2))) & 15u) << (4 * G);
    }
    return raw;
}
// quad_<format>: DB is the reference's db from `d` and the sub-block's scale code `sc`.
#define DEFINE_IQ_QUAD(FORMAT, DB)                                                                  \
    static __device__ __forceinline__ void quad_##FORMAT(const raw_iq& raw, u32, float4* v) {       \
        float d = half_to_float(raw.d);                                                             \
        _Pragma("unroll") for (u32 g = 0; g < 8; g++) {                                             \
            u32 sc = (raw.scales >> (4 * g)) & 15u, sg = (raw.signs >> (4 * g)) & 15u, w = raw.grid[g]; \
            float db = (DB);                                                                        \
            v[g] = make_float4(db * (float)(w & 255u) * iq_sign(sg, 0),                             \
                               db * (float)((w >> 8) & 255u) * iq_sign(sg, 1),                      \
                               db * (float)((w >> 16) & 255u) * iq_sign(sg, 2),                     \
                               db * (float)(w >> 24) * iq_sign(sg, 3));                             \
        }                                                                                           \
    }                                                                                               \
    DEFINE_QUAD_AHEAD(FORMAT, 1)
DEFINE_IQ_QUAD(iq2_xxs, d * (0.5f + (float)sc) * 0.25f)
DEFINE_IQ_QUAD(iq2_xs, d * (0.5f + (float)sc) * 0.25f)
DEFINE_IQ_QUAD(iq2_s, d * (0.5f + (float)sc) * 0.25f)
DEFINE_IQ_QUAD(iq3_xxs, d * (0.5f + (float)sc) * 0.5f)
DEFINE_IQ_QUAD(iq3_s, d * (float)(1 + 2 * (int)sc))

// IQ1_S and IQ1_M (weight_iq1_s, weight_iq1_m): y = dl * (grid byte + delta), the grid bytes signed (-1, 0, 1). Thread
// t's four values of a sub-block are half a grid entry, as for the IQ2 formats; per sub-block it keeps that grid
// word and, in a nibble, the three-bit scale and the delta's sign (bit 3).
struct raw_iq1 {
    u32 grid[8];
    u32 codes;
    u32 d;
};
typedef raw_iq1 raw_iq1_s;
typedef raw_iq1 raw_iq1_m;
static __device__ __forceinline__ raw_iq1 fetch_iq1_s(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 50ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq1 raw;
    raw.d = __ldcs((const u16*)b), raw.codes = 0;
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 h = __ldcs((const u16*)(b + 34 + 2 * ib));
        u32 index = (u32)__ldcs(b + 2 + 4 * ib + l) | (((h >> (3 * l)) & 7u) << 8);
        raw.grid[ib] = (u32)(IQ1S_GRID[index] >> (32 * hf));
        raw.codes |= ((h >> 12) & 15u) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ raw_iq1 fetch_iq1_m(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 56ull * blk;
    u32 l = t / 2, hf = t % 2;
    raw_iq1 raw;
    u32 s[4];
#pragma unroll
    for (u32 k = 0; k < 4; k++) s[k] = __ldcs((const u16*)(b + 48 + 2 * k));
    raw.d = (s[0] >> 12) | ((s[1] >> 8) & 0x00F0u) | ((s[2] >> 4) & 0x0F00u) | (s[3] & 0xF000u);
    raw.codes = 0;
#pragma unroll
    for (u32 ib = 0; ib < 8; ib++) {
        u32 word = s[ib / 2], shift = 6 * (ib % 2) + (l < 2 ? 0 : 3);
        u32 h = __ldcs(b + 32 + 2 * ib + l / 2);
        u32 index = (u32)__ldcs(b + 4 * ib + l) | ((h << ((l % 2) ? 4 : 8)) & 0x700u);
        raw.grid[ib] = (u32)(IQ1S_GRID[index] >> (32 * hf));
        u32 negative = (h & ((l % 2) ? 0x80u : 0x08u)) ? 8u : 0u;
        raw.codes |= (((word >> shift) & 7u) | negative) << (4 * ib);
    }
    return raw;
}
static __device__ __forceinline__ void quad_iq1(const raw_iq1& raw, float4* v) {
    float d = half_to_float(raw.d);
#pragma unroll
    for (u32 g = 0; g < 8; g++) {
        u32 code = (raw.codes >> (4 * g)) & 15u, w = raw.grid[g];
        float dl = d * (float)(2 * (int)(code & 7u) + 1);
        float delta = (code & 8u) ? -0.125f : 0.125f;
        float c[4];
#pragma unroll
        for (u32 i = 0; i < 4; i++) c[i] = dl * ((float)(int)(signed char)((w >> (8 * i)) & 255u) + delta);
        v[g] = make_float4(c[0], c[1], c[2], c[3]);
    }
}
static __device__ __forceinline__ void quad_iq1_s(const raw_iq1& raw, u32, float4* v) { quad_iq1(raw, v); }
static __device__ __forceinline__ void quad_iq1_m(const raw_iq1& raw, u32, float4* v) { quad_iq1(raw, v); }
DEFINE_QUAD_AHEAD(iq1_s, 1)
DEFINE_QUAD_AHEAD(iq1_m, 1)

// TQ2_0 (weight_tq2_0): value 128 h + 32 l + m is (qs[32 h + m] >> 2 l) & 3, less 1, times d. Thread t's four values of
// group g = 4 h + l are bits 2 l of code bytes 32 h + 4 t .. + 3: two words for the block, and d.
struct raw_tq2_0 {
    u32 codes[2];
    u32 d;
};
static __device__ __forceinline__ raw_tq2_0 fetch_tq2_0(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 66ull * blk;
    return raw_tq2_0{{word_at2(b + 4 * t), word_at2(b + 32 + 4 * t)}, __ldcs((const u16*)(b + 64))};
}
static __device__ __forceinline__ void quad_tq2_0(const raw_tq2_0& raw, u32, float4* v) {
    float d = half_to_float(raw.d);
#pragma unroll
    for (u32 g = 0; g < 8; g++) {
        float c[4];
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            int code = (int)((raw.codes[g / 4] >> (8 * i + 2 * (g % 4))) & 3u);
            c[i] = (float)(code - 1) * d;
        }
        v[g] = make_float4(c[0], c[1], c[2], c[3]);
    }
}
DEFINE_QUAD_AHEAD(tq2_0, 2)

// TQ1_0 (weight_tq1_0): values 32 g + 4 t + i. Groups 0 to 4 are digit g of code bytes 4 t .. (one word); groups 5
// and 6 digits (4 t + i) / 16 and 2 + (4 t + i) / 16 of bytes 32 + (4 t + i) % 16; group 7 digit 4 of bytes 32 + 4 t
// .. for t < 4, and digit t - 4 of bytes 48 .. 51 (qh) beyond. Three words and d.
struct raw_tq1_0 {
    u32 low, high, qh;
    u32 d;
};
static __device__ __forceinline__ raw_tq1_0 fetch_tq1_0(const u8* row, u32 blk, u32 t) {
    const u8* b = row + 54ull * blk;
    return raw_tq1_0{word_at2(b + 4 * t), word_at2(b + 32 + 4 * (t % 4)), word_at2(b + 48), __ldcs((const u16*)(b + 52))};
}
static __device__ __forceinline__ float tq1_value(u32 byte, u32 n, float d) {
    const u32 pow3[5] = {1, 3, 9, 27, 81};
    u32 q = (byte * pow3[n]) & 255u;
    int trit = (int)((q * 3) >> 8) - 1;
    return (float)trit * d;
}
static __device__ __forceinline__ void quad_tq1_0(const raw_tq1_0& raw, u32 t, float4* v) {
    float d = half_to_float(raw.d);
#pragma unroll
    for (u32 g = 0; g < 8; g++) {
        float c[4];
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            u32 k = 4 * t + i;
            u32 byte, n;
            if (g < 5) {
                byte = (raw.low >> (8 * i)) & 255u, n = g;
            } else if (g < 7) {
                byte = (raw.high >> (8 * i)) & 255u, n = 2 * (g - 5) + k / 16;
            } else if (t < 4) {
                byte = (raw.high >> (8 * i)) & 255u, n = 4;
            } else {
                byte = (raw.qh >> (8 * i)) & 255u, n = t - 4;
            }
            c[i] = tq1_value(byte, n, d);
        }
        v[g] = make_float4(c[0], c[1], c[2], c[3]);
    }
}
DEFINE_QUAD_AHEAD(tq1_0, 2)

// MXFP4 (weight_mxfp4), eight threads a row as above, but thread t keeps the definition's sums t, t + 8, t + 16 and
// t + 24: code byte t of a block holds values t (low nibble) and 16 + t (high), byte 8 + t values 8 + t and 24 + t,
// so a thread reads two bytes and the scale for its four values, where linear_one_mxfp4 reads a code and the scale
// for each (gpt-oss's experts, linear_one_moe_mxfp4: the multiprocessors 87% busy issuing those loads, memory at
// 41%). Step 2's s8[t] = (sum t + sum 8 + t) + (sum 16 + t + sum 24 + t) is then a thread's own; steps 3 to 5 are
// shuffles four, two and one threads down. Each sum still takes its values in column order, one fused
// multiply-add each, with weight_mxfp4's arithmetic: the same bits.
// Blocks asked for before the first is decoded (three words each). DECISION: 8. gpt-oss-20b generates 110.3
// tokens/s with it and 101.6 with 4, back to back (2026-11-19); weights from memory at its expert width read at 194,
// 252 and 282 GB/s (2880, 5760 and 11,520 rows of 2880 columns) against 184, 248 and 265.
#define MXFP4_AHEAD 8
static __device__ __forceinline__ void quad_rows_mxfp4(const u8* w, u64 first_row, u64 row_bytes, const float* x,
                                                       float* y, u32 cols, u32 rows, u64 first_output,
                                                       const float* bias, u32 affine, u32 has_bias, float scale) {
    u32 lane = threadIdx.x % 32, t = lane % 8;
    u64 r = ((u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4 + lane / 8;
    bool live = r < rows;
    const u8* row = w + (first_row + (live ? r : 0)) * row_bytes;
    u32 whole = cols - cols % 32;
    u32 blocks = live ? whole / 32 : 0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (u32 first = 0; first < blocks; first += MXFP4_AHEAD) {
        u32 e[MXFP4_AHEAD], p[MXFP4_AHEAD], q[MXFP4_AHEAD];
#pragma unroll
        for (u32 u = 0; u < MXFP4_AHEAD; u++) {
            if (first + u < blocks) {
                const u8* b = row + 17ull * (first + u);
                e[u] = __ldcs(b), p[u] = __ldcs(b + 1 + t), q[u] = __ldcs(b + 9 + t);
            }
        }
#pragma unroll
        for (u32 u = 0; u < MXFP4_AHEAD; u++) {
            if (first + u < blocks) {
                float d = e8m0_half(e[u]);
                const float* xb = x + 32ull * (first + u) + t;
                a0 = fmaf(mxfp4_value(p[u] & 15u) * d, xb[0], a0);
                a1 = fmaf(mxfp4_value(q[u] & 15u) * d, xb[8], a1);
                a2 = fmaf(mxfp4_value(p[u] >> 4) * d, xb[16], a2);
                a3 = fmaf(mxfp4_value(q[u] >> 4) * d, xb[24], a3);
            }
        }
    }
    float s = (a0 + a1) + (a2 + a3);
    s += __shfl_down_sync(0xffffffffu, s, 4);
    s += __shfl_down_sync(0xffffffffu, s, 2);
    s += __shfl_down_sync(0xffffffffu, s, 1);
    if (t == 0 && live) {
        for (u32 i = whole; i < cols; i++) s = fmaf(weight_mxfp4(row, i), x[i], s);
        if (affine) {
            float b = has_bias ? bias[first_row + r] : 0.0f;
            s = s * scale + b;
        }
        y[first_output + r] = s;
    }
}
#ifdef TENSMATH_FORMAT_mxfp4
extern "C" __global__ void __launch_bounds__(64)
    linear_quad_mxfp4(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 rows,
                      u64 first_output, const float* bias, u32 affine, u32 has_bias, float scale) {
    quad_rows_mxfp4(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine, has_bias, scale);
}
#endif
#ifdef TENSMATH_FORMAT_mxfp4
extern "C" __global__ void __launch_bounds__(64)
    linear_quad_moe_mxfp4(const u8* w, u64 expert_rows, u64 row_bytes, const u32* ids, const float* x, u64 x_step,
                          float* y, u64 y_step, u32 cols, u32 rows, const float* scales, u32 has_scales,
                          u32 affine) {
    u32 slot = blockIdx.y, e = ids[slot];
    float scale = has_scales ? scales[e] : 1.0f;
    quad_rows_mxfp4(w, (u64)e * expert_rows, row_bytes, x + slot * x_step, y + slot * y_step, cols, rows, 0, y,
                    affine, 0, scale);
}
#endif

// linear_few_quad<k>_<format>(the arguments of linear_few<k>_<format>)
//     linear_few<k>_<format> read as linear_quad_<format> reads: thread t of a row keeps sums 4t .. 4t + 3 of
//     each of up to k tokens (grid row blockIdx.y takes tokens k * blockIdx.y ..), so that a block's codes are
//     decoded once for all of them and an activation load brings four values; the activations staged in shared
//     memory FEW_COLS columns at a time (stage_tokens), k * FEW_COLS floats of dynamic shared memory. Each sum takes its values in
//     column order with one fused multiply-add each, and steps 2 to 6 are linear_quad's for each token: the
//     bits of linear_one_<format> for each token alone. `x` must be 16-byte aligned (and `cols` a multiple of 4,
//     as the K formats' rows are). Launch with blocks of FEW_QUAD_WARPS warps, a warp for every four rows.
// Steps 2 to 5 of linear_quad for each of the first `tokens` sums: thread 0 of a row ends with the sum in .x.
template <u32 T>
static __device__ __forceinline__ void few_quad_end(float4* sum, u32 tokens) {
#pragma unroll
    for (u32 k = 0; k < T; k++) {
        if (k < tokens) {
            float4 v = sum[k];
            float4 o = shuffle_down4(v, 2);
            v = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
            o = shuffle_down4(v, 4);
            v = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
            o = shuffle_down4(v, 1);
            v = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
            sum[k].x = (v.x + v.z) + (v.y + v.w);
        }
    }
}
#define DEFINE_FEW_QUAD(FORMAT)                                                                     \
    template <u32 T>                                                                                \
    static __device__ __forceinline__ void few_quad_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                              const float* x, float* y, u32 cols, u32 n, \
                                                              u32 rows, u64 first_output) {         \
        extern __shared__ float xs[];                                                               \
        u32 lane = threadIdx.x % 32, t = lane % 8;                                                  \
        u64 r = ((u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4 + lane / 8;            \
        u32 first_token = blockIdx.y * T;                                                           \
        u32 tokens = min(T, n - first_token);                                                       \
        bool live = r < rows;                                                                       \
        const u8* row = w + (first_row + (live ? r : 0)) * row_bytes;                               \
        const float* token = x + (u64)first_token * cols;                                           \
        u32 whole = cols - cols % 32;                                                               \
        constexpr u32 PER = FEW_COLS / BS_##FORMAT;                                                 \
        float4 sum[T];                                                                              \
        _Pragma("unroll") for (u32 k = 0; k < T; k++) sum[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); \
        for (u32 c0 = 0; c0 < whole; c0 += FEW_COLS) {                                              \
            u32 blocks = min((u32)FEW_COLS, whole - c0) / BS_##FORMAT;                              \
            /* The chunk's weight bytes asked for first, so that they arrive while the block stages. */\
            raw_##FORMAT raw[PER];                                                                  \
            _Pragma("unroll") for (u32 u = 0; u < PER; u++) {                                       \
                if (live && u < blocks) raw[u] = fetch_##FORMAT(row, c0 / BS_##FORMAT + u, t);      \
            }                                                                                       \
            __syncthreads();                                                                        \
            stage_tokens(token, cols, c0, tokens, xs);                                              \
            __syncthreads();                                                                        \
            _Pragma("unroll") for (u32 u = 0; u < PER; u++) {                                       \
                if (live && u < blocks) {                                                           \
                    float4 v[BS_##FORMAT / 32];                                                     \
                    quad_##FORMAT(raw[u], t, v);                                                    \
                    _Pragma("unroll") for (u32 k = 0; k < T; k++) {                                 \
                        if (k < tokens) {                                                           \
                            const float4* xb = (const float4*)(xs + k * FEW_COLS + u * BS_##FORMAT) + t; \
                            _Pragma("unroll") for (u32 g = 0; g < BS_##FORMAT / 32; g++) {          \
                                float4 xv = xb[8 * g];                                              \
                                sum[k].x = fmaf(v[g].x, xv.x, sum[k].x);                            \
                                sum[k].y = fmaf(v[g].y, xv.y, sum[k].y);                            \
                                sum[k].z = fmaf(v[g].z, xv.z, sum[k].z);                            \
                                sum[k].w = fmaf(v[g].w, xv.w, sum[k].w);                            \
                            }                                                                       \
                        }                                                                           \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        few_quad_end<T>(sum, tokens);                                                               \
        if (t == 0 && live) {                                                                       \
            _Pragma("unroll") for (u32 k = 0; k < T; k++) {                                        \
                if (k < tokens) {                                                                   \
                    float s = sum[k].x;                                                             \
                    for (u32 i = whole; i < cols; i++) {                                            \
                        s = fmaf(weight_##FORMAT(row, i), token[(u64)k * cols + i], s);             \
                    }                                                                               \
                    y[first_output + r * n + first_token + k] = s;                                  \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) linear_few_quad2_##FORMAT(                     \
        const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 n, u32 rows, \
        u64 first_output) {                                                                         \
        few_quad_##FORMAT<2>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);          \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) linear_few_quad4_##FORMAT(                     \
        const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 n, u32 rows, \
        u64 first_output) {                                                                         \
        few_quad_##FORMAT<4>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);          \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) linear_few_quad8_##FORMAT(                     \
        const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y, u32 cols, u32 n, u32 rows, \
        u64 first_output) {                                                                         \
        few_quad_##FORMAT<8>(w, first_row, row_bytes, x, y, cols, n, rows, first_output);          \
    }
DEFINE_FEW_QUAD(q4_k)
DEFINE_FEW_QUAD(q5_k)

// ---- one token, eight running sums to a thread: Q4_0 and Q5_0 ----------------------------------------
//
// linear_octo_<format>(the arguments of linear_one_<format>)
//     As linear_quad_<format>, for the two formats whose code bytes hold two values 16 columns apart (the
//     low nibble of byte l is value l, the high nibble value 16 + l): thread t = 0 .. 3 of a row keeps sums
//     4t .. 4t + 3 and 16 + 4t .. 16 + 4t + 3, so that four threads are a row and a warp eight rows, and one
//     word of codes gives a thread eight values. Blocks are read two at a time: a block is 18 or 22 bytes,
//     so that two are whole 32-bit words where the row is (rows of an even number of blocks; the others
//     keep linear_one_<format>). Steps 2 to 5: sums k and k + 8 are threads t and t + 2, k and k + 16 the
//     two halves of a thread, k and k + 4 threads 0 and 1, then the four sums of thread 0.
//
//     linear_one_<format> passes every value of these formats through shared memory, about 3.7 memory
//     instructions a value, and waits on their queue (Nsight Compute: memory at 44% for Q5_0).
//
// fetch_<format>(row, pair, t) and octo_<format>(raw, t, lo, hi): lo[b] = values 4t .. 4t + 3 and hi[b] =
// values 16 + 4t .. of block b of the pair, each with the arithmetic of weight_<format>.

static __device__ __forceinline__ float4 nibbles_q4_0(u32 codes, u32 shift, float d) {
    float c[4];
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        c[i] = small_int_to_float((int)((codes >> (8 * i + shift)) & 15u) - 8) * d;
    }
    return make_float4(c[0], c[1], c[2], c[3]);
}

struct raw_q4_0 {
    u32 w0, a0, a1, w4, b;
};
static __device__ __forceinline__ raw_q4_0 fetch_q4_0(const u8* row, u32 pair, u32 t) {
    const u32* w = (const u32*)(row + 36ull * pair);
    return raw_q4_0{__ldcs(w), __ldcs(w + t), __ldcs(w + t + 1), __ldcs(w + 4), __ldcs(w + 5 + t)};
}
static __device__ __forceinline__ void octo_q4_0(const raw_q4_0& raw, u32, float4* lo, float4* hi) {
    // The first block: d in bytes 0 and 1, code bytes 4t .. at byte 2 + 4t. The second, 18 bytes on: d in
    // bytes 18 and 19, code bytes 4t .. at byte 20 + 4t, a whole word.
    float d[2] = {half_to_float(raw.w0 & 0xFFFFu), half_to_float(raw.w4 >> 16)};
    u32 codes[2] = {(raw.a0 >> 16) | (raw.a1 << 16), raw.b};
#pragma unroll
    for (u32 b = 0; b < 2; b++) {
        lo[b] = nibbles_q4_0(codes[b], 0, d[b]);
        hi[b] = nibbles_q4_0(codes[b], 4, d[b]);
    }
}

static __device__ __forceinline__ float4 nibbles_q5_0(u32 codes, u32 shift, u32 fifth, float d) {
    float c[4];
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        u32 code = ((codes >> (8 * i + shift)) & 15u) | (((fifth >> i) & 1u) << 4);
        c[i] = small_int_to_float((int)code - 16) * d;
    }
    return make_float4(c[0], c[1], c[2], c[3]);
}

struct raw_q5_0 {
    u32 w0, w1, a0, a1, w5, w6, b;
};
static __device__ __forceinline__ raw_q5_0 fetch_q5_0(const u8* row, u32 pair, u32 t) {
    const u32* w = (const u32*)(row + 44ull * pair);
    return raw_q5_0{__ldcs(w), __ldcs(w + 1), __ldcs(w + 1 + t), __ldcs(w + 2 + t), __ldcs(w + 5), __ldcs(w + 6),
                    __ldcs(w + 7 + t)};
}
static __device__ __forceinline__ void octo_q5_0(const raw_q5_0& raw, u32 t, float4* lo, float4* hi) {
    // The first block: d in bytes 0 and 1, qh in bytes 2 to 5, code bytes 4t .. at byte 6 + 4t. The second,
    // 22 bytes on: d in bytes 22 and 23, qh in bytes 24 to 27, code bytes 4t .. at byte 28 + 4t.
    float d[2] = {half_to_float(raw.w0 & 0xFFFFu), half_to_float(raw.w5 >> 16)};
    u32 qh[2] = {(raw.w0 >> 16) | (raw.w1 << 16), raw.w6};
    u32 codes[2] = {(raw.a0 >> 16) | (raw.a1 << 16), raw.b};
#pragma unroll
    for (u32 b = 0; b < 2; b++) {
        lo[b] = nibbles_q5_0(codes[b], 0, qh[b] >> (4 * t), d[b]);
        hi[b] = nibbles_q5_0(codes[b], 4, qh[b] >> (16 + 4 * t), d[b]);
    }
}

static __device__ __forceinline__ float4 fma4(float4 a, float4 b, float4 c) {
    return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
}
static __device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// Pairs of blocks a thread asks for before it decodes the first. DECISION: 4 for every format. With weights from
// memory (2026-11-19, mean GB/s over 4096 to 16,384 rows, `time_one_token_rows`) 6 read faster for Q4_0 (306
// against 284), Q5_0 (315, 290) and IQ4_NL (307, 299), and 4 for Q4_1 and Q5_1; but on models, back to back, Q4_0
// at 6 generated slower on gemma-4-26B-A4B (90.2 tokens/s against 94.6: its matrices are experts, a few hundred
// rows each, which the sweep's large matrices do not represent) and level on Phi-3-mini, and IQ4_NL level
// No model here has Q5_0 matrices to check it on.
#define DEFINE_OCTO_AHEAD(FORMAT, AHEAD)                                                                         \
    static __device__ __forceinline__ void octo_rows_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, \
                                                               const float* x, float* y, u32 cols, u32 rows, \
                                                               u64 first_output, const float* bias,   \
                                                               u32 affine, u32 has_bias, float scale) { \
        u32 lane = threadIdx.x % 32, t = lane % 4;                                                  \
        u64 r = ((u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 + lane / 4;            \
        bool live = r < rows;                                                                       \
        const u8* row = w + (first_row + (live ? r : 0)) * row_bytes;                               \
        /* Step 1 of the definition for sums 4t .. 4t + 3 (lo) and 16 + 4t .. (hi). */              \
        float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;                                   \
        u32 pairs = live ? cols / 64 : 0;                                                           \
        for (u32 first = 0; first < pairs; first += (AHEAD)) {                                   \
            raw_##FORMAT raw[(AHEAD)];                                                           \
            _Pragma("unroll") for (u32 u = 0; u < (AHEAD); u++) {                                \
                if (first + u < pairs) raw[u] = fetch_##FORMAT(row, first + u, t);                  \
            }                                                                                       \
            _Pragma("unroll") for (u32 u = 0; u < (AHEAD); u++) {                                \
                if (first + u < pairs) {                                                            \
                    float4 vl[2], vh[2];                                                            \
                    octo_##FORMAT(raw[u], t, vl, vh);                                               \
                    const float4* xb = (const float4*)(x + 64 * (first + u)) + t;                   \
                    _Pragma("unroll") for (u32 b = 0; b < 2; b++) {                                 \
                        lo = fma4(vl[b], xb[8 * b], lo);                                            \
                        hi = fma4(vh[b], xb[8 * b + 4], hi);                                        \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        /* Step 2: sums k + 8 are two threads on. Step 3: sums k + 16 are the thread's other half. */ \
        lo = add4(lo, shuffle_down4(lo, 2));                                                        \
        hi = add4(hi, shuffle_down4(hi, 2));                                                        \
        float4 sum = add4(lo, hi);                                                                  \
        /* Step 4: s4[k] = s8[k] + s8[k + 4], thread 0 with thread 1. Step 5 in thread 0. */        \
        sum = add4(sum, shuffle_down4(sum, 1));                                                     \
        float s = (sum.x + sum.z) + (sum.y + sum.w);                                                \
        if (t == 0 && live) {                                                                       \
            if (affine) {                                                                           \
                float b = has_bias ? bias[first_row + r] : 0.0f;                                    \
                s = s * scale + b;                                                                  \
            }                                                                                       \
            y[first_output + r] = s;                                                                \
        }                                                                                           \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_octo_##FORMAT(const u8* w, u64 first_row, u64 row_bytes, const float* x, float* y,  \
                             u32 cols, u32 rows, u64 first_output, const float* bias, u32 affine,  \
                             u32 has_bias, float scale) {                                           \
        octo_rows_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, first_output, bias, affine,   \
                           has_bias, scale);                                                        \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_octo_moe_##FORMAT(const u8* w, u64 expert_rows, u64 row_bytes, const u32* ids,      \
                                 const float* x, u64 x_step, float* y, u64 y_step, u32 cols,       \
                                 u32 rows, const float* scales, u32 has_scales, u32 affine) {      \
        u32 slot = blockIdx.y, e = ids[slot];                                                       \
        float scale = has_scales ? scales[e] : 1.0f;                                                \
        octo_rows_##FORMAT(w, (u64)e * expert_rows, row_bytes, x + slot * x_step, y + slot * y_step, \
                           cols, rows, 0, y, affine, 0, scale);                                     \
    }                                                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                               \
        linear_octo3_##FORMAT(u64 row_bytes, const float* x, u32 cols, PART_ARGS3) {                \
        PICKED                                                                                      \
        octo_rows_##FORMAT(w, first_row, row_bytes, x, y, cols, rows, 0, bias, affine, has_bias, scale); \
    }
DEFINE_OCTO_AHEAD(q4_0, 4)
DEFINE_OCTO_AHEAD(q5_0, 4)

// Q4_1 (weight_q4_1): blocks of 20 bytes, so a pair is ten whole words: d and m, then 16 code bytes. A thread reads
// the two blocks' d and m and its code word of each: four loads for 16 values.
struct raw_q4_1 {
    u32 dm0, c0, dm1, c1;
};
static __device__ __forceinline__ raw_q4_1 fetch_q4_1(const u8* row, u32 pair, u32 t) {
    const u32* w = (const u32*)(row + 40ull * pair);
    return raw_q4_1{__ldcs(w), __ldcs(w + 1 + t), __ldcs(w + 5), __ldcs(w + 6 + t)};
}
static __device__ __forceinline__ float4 nibbles_q4_1(u32 codes, u32 shift, u32 fifth, float d, float m) {
    float c[4];
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        u32 code = ((codes >> (8 * i + shift)) & 15u) | (((fifth >> i) & 1u) << 4);
        c[i] = (float)code * d + m;
    }
    return make_float4(c[0], c[1], c[2], c[3]);
}
static __device__ __forceinline__ void octo_q4_1(const raw_q4_1& raw, u32, float4* lo, float4* hi) {
    u32 dm[2] = {raw.dm0, raw.dm1}, codes[2] = {raw.c0, raw.c1};
#pragma unroll
    for (u32 b = 0; b < 2; b++) {
        float d = half_to_float(dm[b] & 0xFFFFu), m = half_to_float(dm[b] >> 16);
        lo[b] = nibbles_q4_1(codes[b], 0, 0, d, m);
        hi[b] = nibbles_q4_1(codes[b], 4, 0, d, m);
    }
}
DEFINE_OCTO_AHEAD(q4_1, 4)

// Q5_1 (weight_q5_1): blocks of 24 bytes, a pair twelve whole words: d and m, qh (bit l the fifth bit of value l),
// then 16 code bytes.
struct raw_q5_1 {
    u32 dm0, qh0, c0, dm1, qh1, c1;
};
static __device__ __forceinline__ raw_q5_1 fetch_q5_1(const u8* row, u32 pair, u32 t) {
    const u32* w = (const u32*)(row + 48ull * pair);
    return raw_q5_1{__ldcs(w), __ldcs(w + 1), __ldcs(w + 2 + t), __ldcs(w + 6), __ldcs(w + 7), __ldcs(w + 8 + t)};
}
static __device__ __forceinline__ void octo_q5_1(const raw_q5_1& raw, u32 t, float4* lo, float4* hi) {
    u32 dm[2] = {raw.dm0, raw.dm1}, qh[2] = {raw.qh0, raw.qh1}, codes[2] = {raw.c0, raw.c1};
#pragma unroll
    for (u32 b = 0; b < 2; b++) {
        float d = half_to_float(dm[b] & 0xFFFFu), m = half_to_float(dm[b] >> 16);
        lo[b] = nibbles_q4_1(codes[b], 0, qh[b] >> (4 * t), d, m);
        hi[b] = nibbles_q4_1(codes[b], 4, qh[b] >> (16 + 4 * t), d, m);
    }
}
DEFINE_OCTO_AHEAD(q5_1, 4)

// IQ4_NL (weight_iq4_nl): Q4_0's blocks of 18 bytes, the nibbles KVALUES_IQ4NL's indices.
static __device__ __forceinline__ float4 nibbles_iq4_nl(u32 codes, u32 shift, float d) {
    float c[4];
#pragma unroll
    for (u32 i = 0; i < 4; i++) c[i] = d * (float)iq4nl_value((codes >> (8 * i + shift)) & 15u);
    return make_float4(c[0], c[1], c[2], c[3]);
}
typedef raw_q4_0 raw_iq4_nl;
static __device__ __forceinline__ raw_iq4_nl fetch_iq4_nl(const u8* row, u32 pair, u32 t) {
    return fetch_q4_0(row, pair, t);
}
static __device__ __forceinline__ void octo_iq4_nl(const raw_iq4_nl& raw, u32, float4* lo, float4* hi) {
    float d[2] = {half_to_float(raw.w0 & 0xFFFFu), half_to_float(raw.w4 >> 16)};
    u32 codes[2] = {(raw.a0 >> 16) | (raw.a1 << 16), raw.b};
#pragma unroll
    for (u32 b = 0; b < 2; b++) {
        lo[b] = nibbles_iq4_nl(codes[b], 0, d[b]);
        hi[b] = nibbles_iq4_nl(codes[b], 4, d[b]);
    }
}
DEFINE_OCTO_AHEAD(iq4_nl, 4)

// The one-token kernels of the formats of 2026-11-17 (above).
DEFINE_ONE_LEGACY(q4_1, 20)
DEFINE_ONE_ENTRIES(q4_1)
DEFINE_ONE_LEGACY(q5_1, 24)
DEFINE_ONE_ENTRIES(q5_1)
DEFINE_ONE_LEGACY(iq4_nl, 18)
DEFINE_ONE_ENTRIES(iq4_nl)
DEFINE_ONE_BODY(q2_k)
DEFINE_ONE_ENTRIES(q2_k)
DEFINE_ONE_BODY(q3_k)
DEFINE_ONE_ENTRIES(q3_k)
DEFINE_ONE_BODY(iq4_xs)
DEFINE_ONE_ENTRIES(iq4_xs)
DEFINE_ONE_256(iq3_xxs, 98)
DEFINE_ONE_ENTRIES(iq3_xxs)
DEFINE_ONE_256(iq3_s, 110)
DEFINE_ONE_ENTRIES(iq3_s)
DEFINE_ONE_256(iq2_xxs, 66)
DEFINE_ONE_ENTRIES(iq2_xxs)
DEFINE_ONE_256(iq2_xs, 74)
DEFINE_ONE_ENTRIES(iq2_xs)
DEFINE_ONE_256(iq2_s, 82)
DEFINE_ONE_ENTRIES(iq2_s)
DEFINE_ONE_256(iq1_s, 50)
DEFINE_ONE_ENTRIES(iq1_s)
DEFINE_ONE_256(iq1_m, 56)
DEFINE_ONE_ENTRIES(iq1_m)
DEFINE_ONE_BODY(tq1_0)
DEFINE_ONE_ENTRIES(tq1_0)
DEFINE_ONE_BODY(tq2_0)
DEFINE_ONE_ENTRIES(tq2_0)
DEFINE_ONE(nvfp4)
DEFINE_ONE(f8)
DEFINE_ONE(q2_0)
DEFINE_ONE(q1_0)
