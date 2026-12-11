# Changes

## 0.2.4

- Faster products of many tokens (prompts) for Q4_K and Q5_K weights: the wide tensor-core kernel
  (`linear_mma_wide_<format>`, 128 tokens or more) takes blocks of 128 weight rows for them, so that all 256 threads
  read and unpack the weights (half of them did with blocks of 64). The same values. Llama-3.1-8B Q4_K_M's prompts are
  5% faster at 2,000 to 8,000 tokens, gemma-4-E2B Q5_K_M's 5% at 500, on an RTX 5060 Ti. The other formats keep
  blocks of 64 rows, which timed faster for them, and the choice between the wide and the narrow kernel was refitted
  for both (1,456 timed cases).
- Faster checks of proposed tokens for IQ4_XS weights: the fast products of 2 to 15 tokens read each token's packed
  values in two 16-byte loads, not eight of 4 bytes. The same values. On Llama-3.1-8B (IQ4_XS) a 4-token check went
  from 78 to 47 microseconds a launch, and replies drafted 3 tokens at a time from 101 to 137 tokens a second, as fast
  as Q4_K's.
- The Hadamard rotation (`Gpu::fwht`) takes its butterflies of span below 32 between the lanes of a warp, a block
  barrier only for the larger ones: the same values, fewer waits (chunks of 128: 2 barriers, not 7).
- The tests compare the wide tensor-core kernel with the CPU too (it was never taken at their sizes).

## 0.2.3

- Fast products of 9 to 15 tokens go to the tensor cores where the weights have their kernels (`TILES_FROM_TOKENS`,
  `Gpu::fast_takes_tiles`), not only from 16: the same values (the CPU's bits, as from 16), and checks of several
  proposed tokens faster. A reply repeating its prompt with 14 tokens proposed at a time went from 223 to 310 tokens a
  second on Llama-3.1-8B Q4_K_M, from 763 to 1,281 on Llama-3.2-1B in IQ4_XS, from 323 to 430 on gemma-4-E2B (Q8_0),
  on an RTX 5060 Ti; no format measured was slower. BF16 weights, and GPUs without the tensor-core kernels, keep
  the integer kernels up to 15 tokens.

## 0.2.2

- Q2_0 and Q1_0 weights on the GPU (PrismML's Bonsai files), in both modes: the exact products, and in the fast mode
  the packed activations, dequantised, with the exact products, as on the CPU. They were left on the CPU.
- The fast products of Q4_0 and MXFP4 weights for many tokens (`Gpu::products_fast`, `Gpu::products_moe_fast`) save
  an integer addition for each value: the same results, prompts 2 to 3% faster on gemma-4-26b (Q4_0) and gpt-oss-20b
  (MXFP4) on an RTX 5060 Ti. Q8_0's are unchanged, which this made slower.
- Products of many tokens (`Gpu::products_fast`) choose blocks of 64 or 128 tokens by which leaves the busiest
  multiprocessor less to do, where 128 were taken from 128 tokens on: the same results, prompts up to 4% faster
  (Spark-X2.5 4%, phi-3.5-mini 3%, ling-3.0-tiny 3%, Llama-3.1-8B 1% at about 520 tokens on an RTX 5060 Ti), none
  slower on the 20 models measured.

## 0.2.1

- A format's kernels are loaded when weights of that format are first used, from a file of their own, where every
  format's were loaded when the GPU was opened. The first run on a machine, when the driver compiles what it loads,
  waited a minute whatever the model; it now waits one to three seconds for each format used. The same kernels and
  results.
- The exact products of a mixture's experts (`Gpu::products_moe_exact`) run experts with 8 tokens or fewer on
  tiles of 2, 4 or 8 tokens, not 16: the same bits, 10 to 30% faster for calls of 24 to 128 tokens on mixtures
  with many experts (Inkling-2, gpt-oss-20b, DeepSeek-V2-Lite on an RTX 5060 Ti), 1 to 4% at 512 tokens.

## 0.2.0

The first published release.

- Weights of 27 formats kept in GPU memory as their file stores them, and their products with rows of activations
  in tensmath's two modes: exact (tensmath's bits) and fast (tensmath's fast mode; its bits on the tensor cores).
- The operations on rows: RMS norms, RoPE, the gated activations, soft cap, sums and scales, the Hadamard
  rotation.
- The kernels compiled to PTX in the repository: no CUDA toolkit to build or run.
- An extension slot and the shared kernel headers, for libraries with kernels of their own.
- The driver layer (`driver`): GPU memory (`GpuBuffer`, packed in an `Arena` for weights), copies, streams and
  events, page-locked host memory, kernels loaded from PTX and launched; a buffer pool and a memory budget.
