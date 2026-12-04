// The exact mode's products for many tokens, on RTX 30 series cards or later: the bits of
// linear_tiled_<format> (linear.cu), which are the CPU's, two to four times faster from 32 tokens on.
// `tools/build_cuda_kernels.sh` compiles this file for compute_80 (cp.async); the library loads it only where the
// driver accepts it, and uses linear_tiled_<format> otherwise.
//
//   weight rows (stored format) --> decode_lanes_<format> (linear.cu) --> slab of float32 rows -+
//                                   once per product, a slab at a time, in the L2 cache          +-> linear_exact_f32
//   activation rows (f32) --------> decode_lanes_f32, once per call ---------------------------+
//
// THE RESULT IS DEFINED ELSEWHERE, AND THIS FILE MUST REPRODUCE IT BIT FOR BIT
//
// The values are the reference decoders' (decode_lanes_<format> uses the transcriptions in linear.cu). The
// dot product is that of tensmath's src/dot.rs: 32 running sums, sum k taking values k, k + 32, k + 64, ... in
// column order with one fused multiply-add each; then steps 2 to 5, a fixed tree of additions over the 32
// sums (reduce_lanes in linear.cu: offsets 8, 16, 4, 2, 1). Thread k of a warp keeps sum k of each pair of a
// weight row and a token that the warp computes, as in linear_tiled_<format>. Rows here are whole groups of
// 128 values, so there are no values past the last group of 32 (the definition's step 6).
//
// WHY IT IS FASTER. The tiled kernel decodes every weight again for each tile of 16 tokens, and loads and
// computes in turn. Here a weight is decoded once per product, and while the products of one stage of
// shared memory are added, the next stage is already being copied (cp.async), so the adding does not wait
// for memory. The rest is about the adding itself, which is held by shared memory: thread k of a warp needs
// values of its own (columns k, k + 32, ...), so no read serves a whole warp as in an ordinary matrix
// product. Three things keep that cost down:
//
// * Lane order. decode_lanes puts, in each group of 128 columns, thread k's four values side by side
//   (position 4k + j holds column 32j + k), so one 16-byte read gives a thread its next four columns of a
//   row, in order, where four 4-byte reads did; the activations go through the same reordering.
// * 16 x 8 pairs per warp: each value read serves 8 or 16 multiply-adds.
// * The sums of steps 2 to 5 as a reduce-scatter (`scatter`): at each of the definition's steps, lanes k and
//   k ^ offset each add their two sums of the same pair for half of the pairs they hold, and keep the result;
//   every addition is the definition's (addition commutes), 124 shuffles for 128 pairs where one reduction
//   per pair took 768.
//
// Measured (time_the_exact_variants, RTX 5060 Ti): about 6 TFLOPS for a plain cp.async pipeline with 8 x 8
// pairs per warp and a reduction per pair, 10 to 11 with the three.
//
// WHAT HOLDS IT NOW (measured with probe variants of this kernel and Nsight Compute's counters, 2026-11-13).
// Multiply-adds alone reach about 20 TFLOPS on this card. Its multiprocessors move about 0.54 wavefronts of
// shared memory per cycle (a wavefront is up to 128 bytes), and both the reads and the copies' stores queue
// for that: per 512 multiply-add instructions of a warp, 96 wavefronts of reads (24 reads of 16 bytes per
// thread) and 32 to 48 of copies, where the multiply-add rate would allow 77. That predicts 10 to 11.4
// TFLOPS, and the counters agree: an instruction is issued in half of the cycles, the warps waiting on the
// queue of memory instructions. Tried, and slower: the copies spread over the stage; the weights, the
// activations or both read straight from global memory through the L1 cache (5 to 8 TFLOPS); more stages;
// 8 x 8 pairs per warp with twice the warps.
//
// MEASURED AND DROPPED (2026-11-16): the weights as stored codes, decoded in registers, in place of the
// float32 slab. A prototype for Q8_0 copied each stage's stored bytes (cp.async, 8 bytes at a time), decoded
// each thread's four values as weight_q8_0 does, and gave the slab path's bits; on 4096 x 4096, 14336 x
// 4096 and 1024 x 1024 with 512 tokens it took 9.3 to 11.0 ms against the slab path's 7.3 (decoding
// included): with the codes rewritten in lane order per stage (8 x 16 or 16 x 8 pairs per warp), or read
// straight from the stored layout. The shared memory it saves is mostly the weights' copies, while the
// activations' reads, which it cannot shrink, are two thirds of the traffic; and decoding in the loop made
// the multiply-adds 64% of the instructions instead of 84%, with the multiply-add pipe busy 38% of the time
// instead of 55%. A per-format kernel would only pay where shared memory is relatively slower than here.
//
// linear_exact_f32(w, w_stride, x, x_stride, y, cols, n, rows, first_output, row_step, token_step, bias,
//                  affine, has_bias, scale)
//     y[first_output + r * row_step + t * token_step] = v, or v * scale + b when `affine` (b = bias[r], or 0
//     without `has_bias`: the step of `finish` in ops.cu, as the CPU applies it), where v = dot(w row r,
//     x row t) for r < rows, t < n: rows of `cols` values (a multiple of 128) in lane order, w rows w_stride
//     floats apart and x rows x_stride (multiples of 4), both buffers 16-byte aligned. With steps (n, 1) the
//     n values of a weight row lie together, the layout of linear_<format>; with steps (1, a token's row
//     length) a token's values do, which is what the next kernel reads, and no `finish` is needed. Grid
//     (ceil(n / 16), ceil(rows / 32)): the token tiles of a row tile are neighbours, so that they run together
//     and read its rows from the L2 cache. Blocks of 128 threads, with 48 KiB of dynamic shared memory (two
//     stages of 48 rows of 128 floats). Rows past `rows` and tokens past n are copied as zeros and their sums
//     are not written.
//
// linear_exact_f32_wide(...)
//     The same with tiles of 32 rows by 32 tokens: grid (ceil(n / 32), ceil(rows / 32)), blocks of 256
//     threads, 96 KiB of dynamic shared memory (three stages of 64 rows of 128 floats).

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ u32 shared_address(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// The asynchronous copies (cp.async.cg ... 16, bytes: 16 bytes from global to shared memory, of which `bytes`
// are read, 16 or 0, the rest zeros) are committed as a group per stage; cp_wait<N> waits until at most N
// groups are still in flight.
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <u32 N>
static __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// One step of the reduce-scatter below: lanes k and k ^ off add their sums of the same pair, lane k keeping
// the first half of its LEN values where bit `off` of k is 0 and the second half where it is 1 (now at v[0 ..
// LEN / 2]), and sending the other half to its partner.
template <u32 LEN>
static __device__ __forceinline__ void scatter(float* v, u32 lane, u32 off) {
    bool hi = lane & off;
#pragma unroll
    for (u32 i = 0; i < LEN / 2; i++) {
        float send = hi ? v[i] : v[i + LEN / 2];
        float keep = hi ? v[i + LEN / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
    }
}

// WR x WT pairs per warp, GR x GT warps per block, SC columns per stage (a multiple of 128), ST stages.
// The rows of w and x are in decode_lanes order (linear.cu), `cols` a multiple of 128. Each sum goes to
// out(row, token, value); a block whose tile skip(row0, TR, token0, TT) says nobody reads does nothing.
template <u32 WR, u32 WT, u32 GR, u32 GT, u32 SC, u32 ST, typename Out, typename Skip>
static __device__ __forceinline__ void exact_lanes(const float* w, u64 w_stride, const float* x, u64 x_stride,
                                                   u32 cols, u32 n, u32 rows, Out out, Skip skip) {
    constexpr u32 TR = WR * GR, TT = WT * GT, THREADS = 32 * GR * GT;
    constexpr u32 STAGE = (TR + TT) * SC;
    constexpr u32 PIECES_ROW = SC / 4, WP = TR * PIECES_ROW / THREADS, XP = TT * PIECES_ROW / THREADS;
    constexpr u32 PAIRS = WR * WT;
    static_assert(SC % 128 == 0, "whole groups of 128 columns per stage");
    static_assert(TR * PIECES_ROW % THREADS == 0 && TT * PIECES_ROW % THREADS == 0, "whole pieces per thread");
    static_assert(THREADS % PIECES_ROW == 0, "a thread's pieces share one column");
    static_assert(PAIRS % 32 == 0 && (PAIRS & (PAIRS - 1)) == 0, "a power of two of pairs, at least 32");
    // ST stages of STAGE floats: the launch gives 4 * ST * STAGE bytes of dynamic shared memory.
    extern __shared__ float4 shared_stages[];
    float* smem = (float*)shared_stages;
    u32 tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    u32 token0 = blockIdx.x * TT, row0 = blockIdx.y * TR;
    if (skip(row0, TR, token0, TT)) return;
    u32 wr0 = (warp / GT) * WR, wt0 = (warp % GT) * WT;
    u32 chunks = (cols + SC - 1) / SC;
    // This thread's copies: piece i of the weights is row tid / PIECES_ROW + i * THREADS / PIECES_ROW of the
    // tile, values col .. col + 4 of the chunk; the same for the tokens. Rows and tokens past the end read
    // nothing and get zeros.
    u32 col = 4 * (tid % PIECES_ROW);
    const float* wsrc[WP];
    const float* xsrc[XP];
    u32 wok = 0, xok = 0;
#pragma unroll
    for (u32 i = 0; i < WP; i++) {
        u32 r = tid / PIECES_ROW + i * (THREADS / PIECES_ROW);
        bool in = row0 + r < rows;
        wok |= (u32)in << i;
        wsrc[i] = w + (u64)(in ? row0 + r : 0) * w_stride + col;
    }
#pragma unroll
    for (u32 i = 0; i < XP; i++) {
        u32 t = tid / PIECES_ROW + i * (THREADS / PIECES_ROW);
        bool in = token0 + t < n;
        xok |= (u32)in << i;
        xsrc[i] = x + (u64)(in ? token0 + t : 0) * x_stride + col;
    }
    u32 dst0 = shared_address(smem) + 4 * ((tid / PIECES_ROW) * SC + col);
    auto load = [&](u32 c, u32 b) {
        u32 c0 = c * SC;
        bool cin = c0 + col < cols;
        u32 dst = dst0 + 4 * b * STAGE;
#pragma unroll
        for (u32 i = 0; i < WP; i++) {
            bool in = cin && (wok >> i & 1);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst + 4 * i * (THREADS / PIECES_ROW) * SC),
                         "l"(in ? wsrc[i] + c0 : w), "r"(in ? 16 : 0)
                         : "memory");
        }
#pragma unroll
        for (u32 i = 0; i < XP; i++) {
            bool in = cin && (xok >> i & 1);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst + 4 * (TR * SC + i * (THREADS / PIECES_ROW) * SC)),
                         "l"(in ? xsrc[i] + c0 : x), "r"(in ? 16 : 0)
                         : "memory");
        }
    };
    float sum[WR][WT];
#pragma unroll
    for (u32 r = 0; r < WR; r++)
#pragma unroll
        for (u32 t = 0; t < WT; t++) sum[r][t] = 0.0f;
#pragma unroll
    for (u32 s = 0; s < ST - 1; s++) {
        if (s < chunks) load(s, s);
        cp_commit();
    }
    // This thread's four values of the first group of the stage, in the warp's first row and first token.
    const float* wq = smem + wr0 * SC + 4 * lane;
    const float* xq = smem + TR * SC + wt0 * SC + 4 * lane;
    u32 stage = 0, next_stage = ST - 1;
    for (u32 c = 0; c < chunks; c++) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (c + ST - 1 < chunks) load(c + ST - 1, next_stage);
        cp_commit();
        next_stage = next_stage + 1 == ST ? 0 : next_stage + 1;
        const float* wp = wq + stage * STAGE;
        const float* xp = xq + stage * STAGE;
        stage = stage + 1 == ST ? 0 : stage + 1;
        u32 groups = min(SC, cols - c * SC) / 128;
#pragma unroll
        for (u32 q = 0; q < SC / 128; q++) {
            if (q == 0 || q < groups) {
                // Step 1 of the definition, continued: columns 128q + lane + 32j of the chunk, j = 0..3.
                float4 xv[WT];
#pragma unroll
                for (u32 t = 0; t < WT; t++) xv[t] = *(const float4*)(xp + t * SC + 128 * q);
#pragma unroll
                for (u32 r = 0; r < WR; r++) {
                    float4 wv = *(const float4*)(wp + r * SC + 128 * q);
#pragma unroll
                    for (u32 t = 0; t < WT; t++) sum[r][t] = fmaf(wv.x, xv[t].x, sum[r][t]);
#pragma unroll
                    for (u32 t = 0; t < WT; t++) sum[r][t] = fmaf(wv.y, xv[t].y, sum[r][t]);
#pragma unroll
                    for (u32 t = 0; t < WT; t++) sum[r][t] = fmaf(wv.z, xv[t].z, sum[r][t]);
#pragma unroll
                    for (u32 t = 0; t < WT; t++) sum[r][t] = fmaf(wv.w, xv[t].w, sum[r][t]);
                }
            }
        }
    }
    cp_wait<0>();
    // Steps 2 to 5 for all pairs at once, as a reduce-scatter: at each step of reduce_lanes (offsets 8, 16, 4,
    // 2, 1) lanes k and k ^ offset add their sums of the same pair, each for half of the pairs it still holds,
    // so that each addition is one of the definition's (addition commutes) and every lane does useful work.
    // Afterwards lane k holds PAIRS / 32 whole sums.
    float v[PAIRS];
#pragma unroll
    for (u32 p = 0; p < PAIRS; p++) v[p] = sum[p / WT][p % WT];
    scatter<PAIRS>(v, lane, 8);
    scatter<PAIRS / 2>(v, lane, 16);
    scatter<PAIRS / 4>(v, lane, 4);
    scatter<PAIRS / 8>(v, lane, 2);
    scatter<PAIRS / 16>(v, lane, 1);
    // The pairs lane k now holds: the halves it kept, step by step.
    u32 id = (lane & 8 ? PAIRS / 2 : 0) + (lane & 16 ? PAIRS / 4 : 0) + (lane & 4 ? PAIRS / 8 : 0) +
             (lane & 2 ? PAIRS / 16 : 0) + (lane & 1 ? PAIRS / 32 : 0);
#pragma unroll
    for (u32 i = 0; i < PAIRS / 32; i++) {
        u32 p = id + i, row_i = row0 + wr0 + p / WT, token = token0 + wt0 + p % WT;
        if (row_i < rows && token < n) out(row_i, token, v[i]);
    }
}

#define LANES(NAME, WR, WT, GR, GT, SC, ST, MINB)                                                          \
    extern "C" __global__ void __launch_bounds__(32 * GR * GT, MINB)                                     \
        NAME(const float* w, u64 w_stride, const float* x, u64 x_stride, float* y, u32 cols, u32 n, u32 rows, \
             u64 first_output, u64 row_step, u64 token_step, const float* bias, u32 affine, u32 has_bias,  \
             float scale) {                                                                              \
        exact_lanes<WR, WT, GR, GT, SC, ST>(                                                             \
            w, w_stride, x, x_stride, cols, n, rows,                                                     \
            [&](u32 row_i, u32 token, float value) {                                                     \
                /* `finish`'s step: two roundings, as the CPU's `v * s + b` (v * 1 + 0 turns -0 into +0). */ \
                if (affine) value = value * scale + (has_bias ? bias[row_i] : 0.0f);                     \
                y[first_output + (u64)row_i * row_step + (u64)token * token_step] = value;               \
            },                                                                                           \
            [](u32, u32, u32, u32) { return false; });                                                   \
    }

// The two shapes the library uses (`EXACT_SMALL` and `EXACT_WIDE` in src/lib.rs), the fastest of the
// variants measured (`time_the_exact_variants`): 16 x 8 pairs per warp, 2 x 2 warps (32 rows by 16 tokens),
// two stages (48 KiB), two blocks per multiprocessor; and for many tokens 8 x 16 pairs per warp, 4 x 2
// warps (32 rows by 32 tokens), three stages (96 KiB), one block per multiprocessor, which reads a third less
// from the L2 cache per multiply-add and is about 10% faster from 128 tokens on.
LANES(linear_exact_f32, 16, 8, 2, 2, 128, 2, 2)
LANES(linear_exact_f32_wide, 8, 16, 4, 2, 128, 3, 1)

// The scores of a prompt's attention (score[m] = kq_scale * dot(q_h, k_j), j = lo + m, the
// dot of tensmath's src/dot.rs), as products of this file: for each KV head (blockIdx.z), its cached keys are the
// rows and the (token, query head) units of its group of g query heads are the tokens, unit u = t * g + hh
// (query head kv * g + hh), both put in lane order by attention_lanes_keys and attention_lanes_queries
// (a caller's kernels) with each head of d values padded to dp, a multiple of 128. The padding adds nothing: a padded
// query value is -0 and a padded key +0, their product -0, and s + (-0) = s for every s, so each sum is that
// of the d values; d is a multiple of 32, so the definition has no values past its last group of 32 either.
// A score goes to scores[(t * n_head + kv * g + hh) * stride + key - lo] when lo <= key < hi for token t's
// run (`range`); a tile with no such pair is skipped. Shape and launch as linear_exact_f32_wide, grid
// (ceil(n * g / 32), ceil(keys / 32), n_head_kv).
extern "C" __global__ void __launch_bounds__(256, 1)
    attention_scores_exact(const float* kl, const float* ql, const u32* range, float* scores, u32 dp, u32 keys,
                           u32 n, u32 g, u32 n_head, float kq_scale, u64 stride) {
    u32 kv = blockIdx.z, units = n * g;
    exact_lanes<8, 16, 4, 2, 128, 3>(
        kl + (u64)kv * keys * dp, dp, ql + (u64)kv * units * dp, dp, dp, units, keys,
        [&](u32 key, u32 u, float v) {
            u32 t = u / g, hh = u % g, lo = range[2 * t], hi = range[2 * t + 1];
            if (key >= lo && key < hi) scores[((u64)t * n_head + kv * g + hh) * stride + (key - lo)] = kq_scale * v;
        },
        [&](u32 row0, u32 tr, u32 token0, u32 tt) {
            u32 first = token0 / g, last = min(units - 1, token0 + tt - 1) / g;
            for (u32 t = first; t <= last; t++) {
                u32 lo = range[2 * t], hi = range[2 * t + 1];
                if (lo < hi && lo < row0 + tr && row0 < hi) return false;
            }
            return true;
        });
}

// `attention_scores_exact` for heads of at most 128 values, streamed and laid out for short dot products. In
// attention_scores_exact a block computes one tile of 32 keys by 32 units with a single short dot product and
// then ends, waiting for its copies with nothing else to do; and with heads of 64 values the five steps of
// the reduce-scatter (with their selects) cost twice the multiply-adds. Here a block keeps one tile of 32
// (token, query head) units in shared memory and runs through the keys they see, KEY_SPAN at most
// (blockIdx.y), 16 at a time, each tile of keys copied (cp.async) two tiles ahead.
//
// Lane l of each group of 8 threads (a slot) keeps running sums l, l + 8, l + 16 and l + 24 of the
// definition for each of its slot's 4 keys by 4 units, so that step 2, (sum l + sum l + 8) + (sum l + 16 +
// sum l + 24), is its own; steps 3 to 5 (offsets 4, 2, 1) are a reduce-scatter among the slot's 8 lanes.
// For that the rows are in another lane order (attention_lanes_*, order 8): in each group of 32 values,
// position 4 l + j holds value 8 j + l, so that a 16-byte read gives lane l its four values of the group, in
// the order of its four sums. Warp w takes keys 8 (w / 4) .. + 8 and units 8 (w % 4) .. + 8 of the tiles, its
// slot s keys 4 (s / 2) .. + 4 and units 4 (s % 2) .. + 4 of those. Grid (ceil(n g / 32), ceil(keys /
// KEY_SPAN), n_head_kv), 256 threads, dynamic shared memory 4 (32 + 3 * 16) * 128 bytes; d a multiple of 32,
// at most 128.
#define STREAM_UNITS 32
#define STREAM_KEYS 16
#define STREAM_STAGES 3
#define STREAM_D 128
#define KEY_SPAN 256
extern "C" __global__ void __launch_bounds__(256, 2)
    attention_scores_stream(const float* kl, const float* ql, const u32* range, float* scores, u32 d, u32 keys,
                            u32 n, u32 g, u32 n_head, float kq_scale, u64 stride) {
    extern __shared__ float4 stream_stages[];
    float* qs = (float*)stream_stages;
    float* ks = qs + STREAM_UNITS * STREAM_D;
    u32 tid = threadIdx.x, lane = tid % 32, warp = tid / 32, l = lane % 8, slot = lane / 8;
    u32 kv = blockIdx.z, units = n * g, u0 = blockIdx.x * STREAM_UNITS;
    // The keys any unit of the tile sees, within this block's span.
    u32 first = u0 / g, last = min(units - 1, u0 + STREAM_UNITS - 1) / g;
    u32 klo = 0xFFFFFFFFu, khi = 0;
    for (u32 t = first; t <= last; t++) {
        u32 lo = range[2 * t], hi = range[2 * t + 1];
        if (lo < hi) klo = min(klo, lo), khi = max(khi, hi);
    }
    u32 span0 = blockIdx.y * KEY_SPAN;
    klo = max(klo, span0), khi = min(khi, span0 + KEY_SPAN);
    if (klo >= khi) return;
    u32 k_first = klo / STREAM_KEYS * STREAM_KEYS, tiles = (khi - k_first + STREAM_KEYS - 1) / STREAM_KEYS;
    const float* kbase = kl + (u64)kv * keys * d;
    const float* qbase = ql + (u64)kv * units * d;
    u32 pieces = d / 4;
    // Copies of rows of d floats, 16 bytes a piece; rows past the end are zeros.
    auto copy_rows = [&](float* dst, const float* src, u32 row0, u32 rows_total, u32 count) {
        u32 base = shared_address(dst);
        for (u32 p = tid; p < count * pieces; p += 256) {
            u32 r = p / pieces, c = 4 * (p % pieces);
            bool in = row0 + r < rows_total;
            const float* from = in ? src + (u64)(row0 + r) * d + c : src;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(base + 4 * (r * STREAM_D + c)),
                         "l"(from), "r"(in ? 16 : 0)
                         : "memory");
        }
    };
    copy_rows(qs, qbase, u0, units, STREAM_UNITS);
#pragma unroll
    for (u32 s = 0; s < STREAM_STAGES - 1; s++) {
        if (s < tiles) copy_rows(ks + s * STREAM_KEYS * STREAM_D, kbase, k_first + s * STREAM_KEYS, keys, STREAM_KEYS);
        cp_commit();
    }
    u32 key_off = 8 * (warp / 4) + 4 * (slot / 2), unit_off = 8 * (warp % 4) + 4 * (slot % 2);
    // This tile's unit rows, and (in the loop) key rows, at lane l's place in the first group.
    const float* qrow = qs + unit_off * STREAM_D + 4 * l;
    // The two results each lane keeps after the reduce-scatter are pairs id and id + 1 of its slot: the same
    // units for every tile of keys, so where they go is found once.
    u32 id = (l & 4 ? 8 : 0) + (l & 2 ? 4 : 0) + (l & 1 ? 2 : 0);
    u32 lo_of[2], hi_of[2], first_of[2];
    float* row_of[2];
#pragma unroll
    for (u32 e = 0; e < 2; e++) {
        u32 u = u0 + unit_off + (id + e) % 4, t = min(u, units - 1) / g, hh = u % g;
        // A unit past the end sees nothing.
        lo_of[e] = u < units ? max(range[2 * t], span0) : 1, hi_of[e] = u < units ? min(range[2 * t + 1], span0 + KEY_SPAN) : 0;
        row_of[e] = scores + ((u64)t * n_head + kv * g + hh) * stride;
        first_of[e] = range[2 * t];
    }
    for (u32 i = 0; i < tiles; i++) {
        cp_wait<STREAM_STAGES - 2>();
        __syncthreads();
        if (i + STREAM_STAGES - 1 < tiles) {
            u32 b = (i + STREAM_STAGES - 1) % STREAM_STAGES;
            copy_rows(ks + b * STREAM_KEYS * STREAM_D, kbase, k_first + (i + STREAM_STAGES - 1) * STREAM_KEYS, keys,
                      STREAM_KEYS);
        }
        cp_commit();
        const float* krow = ks + (i % STREAM_STAGES) * STREAM_KEYS * STREAM_D + key_off * STREAM_D + 4 * l;
        // sum[a][b][j]: running sum l + 8 j of key a and unit b of the slot.
        float sum[4][4][4];
#pragma unroll
        for (u32 a = 0; a < 4; a++)
#pragma unroll
            for (u32 b = 0; b < 4; b++)
#pragma unroll
                for (u32 j = 0; j < 4; j++) sum[a][b][j] = 0.0f;
        for (u32 c0 = 0; c0 < d; c0 += 32) {
            float4 qv[4], kv4[4];
#pragma unroll
            for (u32 b = 0; b < 4; b++) qv[b] = *(const float4*)(qrow + b * STREAM_D + c0);
#pragma unroll
            for (u32 a = 0; a < 4; a++) kv4[a] = *(const float4*)(krow + a * STREAM_D + c0);
#pragma unroll
            for (u32 a = 0; a < 4; a++)
#pragma unroll
                for (u32 b = 0; b < 4; b++) {
                    sum[a][b][0] = fmaf(kv4[a].x, qv[b].x, sum[a][b][0]);
                    sum[a][b][1] = fmaf(kv4[a].y, qv[b].y, sum[a][b][1]);
                    sum[a][b][2] = fmaf(kv4[a].z, qv[b].z, sum[a][b][2]);
                    sum[a][b][3] = fmaf(kv4[a].w, qv[b].w, sum[a][b][3]);
                }
        }
        // Step 2 here, steps 3 to 5 among the slot's lanes.
        float v[16];
#pragma unroll
        for (u32 p = 0; p < 16; p++) {
            const float* s4 = sum[p / 4][p % 4];
            v[p] = (s4[0] + s4[1]) + (s4[2] + s4[3]);
        }
        scatter<16>(v, lane, 4);
        scatter<8>(v, lane, 2);
        scatter<4>(v, lane, 1);
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
            u32 key = k_first + i * STREAM_KEYS + key_off + (id + e) / 4;
            if (key >= lo_of[e] && key < hi_of[e]) row_of[e][key - first_of[e]] = kq_scale * v[e];
        }
    }
    cp_wait<0>();
}
