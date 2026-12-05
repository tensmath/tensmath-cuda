# Changes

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
