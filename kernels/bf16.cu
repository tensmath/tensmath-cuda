// FAST MODE ONLY: the products of BF16 weights for many tokens on the tensor cores, which needs sm_80 (RTX 30
// series) or later. `tools/build_cuda_kernels.sh` compiles this file for compute_80; the library loads it only
// where the driver accepts it, and computes these products with the exact kernels otherwise.
//
// THIS FILE IS NOT BOUND TO THE CPU'S BITS. The fast mode's product of BF16 weights is llama.cpp's CPU code's: the
// activations rounded to bfloat16 (`pack_bf16` below, the rounding of ops.cu's `round_bf16`), then the sum
// of the products. A product of two bfloat16 values is exact in float32 (8 + 8 significant bits), so what
// differs from the CPU (`tensmath::packing`, then `tensmath::dot`'s order) is only how the products are added:
// mma.m16n8k16 adds 16 of them at a time in its own way and its float32 accumulator takes the chunks in column
// order. That is the same kind of difference as the GPU's fast kernels for fewer than 16 tokens (their own
// order of the same terms; docs/modes.md); `bf16_tensor_core_products_are_near_the_cpus` bounds it.
//
// LAYOUT OF A LAUNCH. A block of 4 warps (2 by 2) computes TM = 64 weight rows by TN = 64 tokens, a warp 32
// rows by 32 tokens (2 x 4 tiles of 16 by 8). It walks the columns TK = 64 at a time; each chunk of weights and
// tokens is copied straight into shared memory (cp.async) while the one before it is multiplied, rows padded
// by 8 halves so that ldmatrix meets no bank conflict. The grid's x is the tokens and y the rows, so that the
// blocks of the same rows run together and read their weights from memory once, then from the L2 cache
// (Llama-3.2-1B, 512 tokens: 48.8 ms with rows first, 31.4 with tokens first). Measured on Qwen3-0.6B and
// Llama-3.2-1B's 512-token prompts (RTX 5060 Ti, 2026-11-16): 14.3 and 28.3 ms of products against cuBLAS's
// 11.2 and 22.2 in llama.cpp; tried and slower: input read as float32 and converted in the kernel, 128 x 64
// and 128 x 128 tiles, 64 x 32 tiles, chunks of 32 with 3 or 4 stages. Every shape gives the same bits: the
// tile does not change the order of a sum.
//
// pack_bf16(x, y, count)
//     y[i] = x[i] rounded to bfloat16 (to nearest, ties to even, NaN made quiet; ops.cu's
//     round_bf16, kept as 16 bits): the input of linear_bf16_mma.
//
// linear_bf16_mma(w, first_row, row_bytes, x, y, cols, n, rows, first_output, row_step, token_step, bias,
//                 affine, has_bias, scale)
//     y[first_output + r * row_step + t * token_step] = v, or v * scale + b when `affine` (b = bias[r], or 0
//     without `has_bias`), where v = the sum over c of w[first_row + r][c] * x[t * cols + c], for r < rows,
//     t < n. `w`: rows of `row_bytes` bytes of bfloat16; `x`: n rows of cols bfloat16 (pack_bf16). Grid
//     (ceil(n / 64), ceil(rows / 64)), blocks of 128 threads; cols a multiple of 64, row_bytes of 16.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ u32 shared_address(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// Four 8 x 8 matrices of halves: thread i gives the address of row i % 8 of matrix i / 8.
static __device__ __forceinline__ void ldsm4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}

// c += A B: products of bfloat16, sums in float32.
static __device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void pack_bf16(const float* x, u16* y, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 u = __float_as_uint(x[i]);
    y[i] = (u & 0x7FFFFFFFu) > 0x7F800000u ? (u16)((u >> 16) | 0x40u) : (u16)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// 16 bytes from global to shared memory, of which `bytes` (16 or 0) are read and the rest are zeros; committed
// as a group per stage, and cp_wait<N> waits until at most N groups are in flight.
static __device__ __forceinline__ void cp16(void* dst, const void* src, u32 bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(dst)), "l"(src), "r"(bytes)
                 : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
static __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// The kernel, for MI x NJ tiles of 16 by 8 per warp, chunks of TK columns, STAGES chunks in shared memory.
template <int MI, int NJ, int TK, int STAGES>
static __device__ __forceinline__ void linear_bf16_pipelined(const u16* w, u64 first_row, u64 row_bytes,
                                                             const u16* xh, float* y, u32 cols, u32 n, u32 rows,
                                                             u64 first_output, u64 row_step, u64 token_step,
                                                             const float* bias, u32 affine, u32 has_bias,
                                                             float scale) {
    constexpr int TM = 32 * MI, TN = 16 * NJ, SK = TK + 8;
    constexpr int WP = TM * TK / 8 / 128, XP = TN * TK / 8 / 128;
    __shared__ __align__(16) u16 ws[STAGES][TM * SK];
    __shared__ __align__(16) u16 xs[STAGES][TN * SK];
    const u32 tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u32 r0 = blockIdx.y * TM, t0 = blockIdx.x * TN;
    const u32 wr = (warp / 2) * 16 * MI, wt = (warp % 2) * 8 * NJ;
    const char* wbase = (const char*)w + (first_row + r0) * row_bytes;
    const u32 chunks = cols / TK;

    auto issue = [&](u32 c) {
        if (c < chunks) {
            const int st = c % STAGES;
            const u32 k0 = c * TK;
#pragma unroll
            for (int j = 0; j < WP; j++) {
                u32 i = tid + 128 * j, row = i / (TK / 8), piece = i % (TK / 8);
                bool in = r0 + row < rows;
                cp16(&ws[st][row * SK + 8 * piece], in ? wbase + row * row_bytes + 2 * (k0 + 8 * piece) : (const char*)w,
                     in ? 16 : 0);
            }
#pragma unroll
            for (int j = 0; j < XP; j++) {
                u32 i = tid + 128 * j, tok = i / (TK / 8), piece = i % (TK / 8);
                bool in = t0 + tok < n;
                cp16(&xs[st][tok * SK + 8 * piece], in ? xh + (u64)(t0 + tok) * cols + k0 + 8 * piece : xh, in ? 16 : 0);
            }
        }
        cp_commit();
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
    for (int c = 0; c < STAGES - 1; c++) issue(c);
    for (u32 c = 0; c < chunks; c++) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        issue(c + STAGES - 1);
        const u16* wsc = ws[c % STAGES];
        const u16* xsc = xs[c % STAGES];
#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            u32 a[MI][4];
#pragma unroll
            for (int i = 0; i < MI; i++)
                ldsm4(a[i], &wsc[(wr + 16 * i + (lane % 8) + 8 * ((lane / 8) % 2)) * SK + kk + 8 * (lane / 16)]);
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                u32 b[4];
                ldsm4(b, &xsc[(wt + 8 * j + (lane % 8) + 8 * (lane / 16)) * SK + kk + 8 * ((lane / 8) % 2)]);
#pragma unroll
                for (int i = 0; i < MI; i++) {
                    mma(acc[i][j], a[i], b[0], b[1]);
                    mma(acc[i][j + 1], a[i], b[2], b[3]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                u32 r = r0 + wr + 16 * i + g + 8 * (e / 2), tok = t0 + wt + 8 * j + 2 * t + (e % 2);
                if (r < rows && tok < n) {
                    float v = acc[i][j][e];
                    if (affine) v = v * scale + (has_bias ? bias[r] : 0.0f);
                    y[first_output + r * row_step + tok * token_step] = v;
                }
            }
}

extern "C" __global__ void __launch_bounds__(128)
    linear_bf16_mma(const u16* w, u64 first_row, u64 row_bytes, const u16* x, float* y, u32 cols, u32 n, u32 rows,
                    u64 first_output, u64 row_step, u64 token_step, const float* bias, u32 affine, u32 has_bias,
                    float scale) {
    linear_bf16_pipelined<2, 4, 64, 2>(w, first_row, row_bytes, x, y, cols, n, rows, first_output, row_step,
                                       token_step, bias, affine, has_bias, scale);
}
