# Changes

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
