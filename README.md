# tensmath-cuda

[tensmath](https://github.com/tensmath/tensmath) on NVIDIA GPUs: the same results, to the bit.

tensmath defines the CPU arithmetic of running a language model: how each stored format decodes, the order of every
sum in a product, the rounding of the fast mode, the math functions. tensmath-cuda computes those results on an
NVIDIA GPU. A weight matrix is copied to the GPU's memory in the format its model file stores it in, and its
products with rows of activations are computed there, as are the operations on rows between the products.

- **Weights in their file's format:** F32, F16, BF16, FP8, and ggml's block formats (Q4_0 to Q8_0, Q2_K to Q6_K,
  the IQ and ternary formats, Q2_0 and Q1_0, MXFP4, NVFP4): 29 formats with kernels. Nothing is dequantised in memory.
- **Exact products:** each value is the bits of tensmath's dot product of the decoded row and the activations, on
  every GPU it supports (below).
- **Fast products:** tensmath's fast mode (llama.cpp's packed 8-bit activations and integer products per block);
  from 16 tokens on they run on the tensor cores (RTX 30 series and later) and give tensmath's bits there too.
- **4-bit products (RTX 50 series):** NVFP4 and MXFP4 weights with activations packed to the same format, on the 4-bit
  tensor cores, the experts of a mixture too; about three (NVFP4) or two (MXFP4) times as fast as the 8-bit products;
  a precision of its own, not reproducible bit for bit (the `fp4` module).
- **Operations on rows:** RMS norms, RoPE, the gated activations, soft cap, sums and scales, the Hadamard rotation,
  each the bits of tensmath's function.
- **No CUDA toolkit:** the kernels are in the repository compiled to PTX, which the NVIDIA driver compiles for the
  GPU it finds. Building needs only Rust; running needs the driver (525.60 or later).
- **A short first run:** the driver compiles a format's kernels the first time weights of that format are used on a
  machine, one to three seconds a format (logged at `info`), and keeps the result in its own cache: later runs load
  them in milliseconds.
- **The GPU itself included:** memory, copies, queues and kernel launches through the NVIDIA driver's library,
  opened at run time (the `driver` module), with a pool of reused buffers and a budget for weights. No other GPU
  crate is needed.
- **Made to build on:** a library with kernels of its own (a model's attention, its cache) loads them beside these,
  includes the same definitions, and launches them on the same buffers.

It is a library of kernels, not a model runner: it reads no files and knows no model.

```toml
[dependencies]
tensmath = "0.1"
tensmath-cuda = "0.2"
```

**GPUs.** It is written for NVIDIA GPUs from the RTX 20 series on (compute capability 7.5), with the tensor-core
kernels from the RTX 30 series on (8.0), and needs the NVIDIA driver 525.60 or later. So far it has been run on an
RTX 5060 Ti and an L4; the paths for GPUs older than the RTX 30 series have not been run on such a GPU yet. On Linux
it is tested; on Windows it builds (`nvcuda.dll` is the library it opens) and has not been run. A machine without a
GPU or driver builds and runs a program that uses it: `Gpu::open` then says why there is no GPU.

## An example

```rust,no_run
use tensmath::DTypeId;
use tensmath::linear::Precision;
use tensmath_cuda::{Gpu, GpuWeights};

# fn main() -> Result<(), tensmath_cuda::Error> {
let gpu = Gpu::open(0)?;
// Two rows of 32 weights as a GGUF file stores Q8_0 (34 bytes a row).
let bytes = vec![0u8; 2 * 34];
let weights = GpuWeights::upload(&gpu, DTypeId::GgmlQ8_0, &bytes, 34, 32)?.expect("room on the GPU");
// The products of both rows with one row of activations: tensmath's values, computed on the GPU.
let x = vec![1.0f32; 32];
let y = weights.products(0, 2, &x, 1, Precision::Exact)?;
assert_eq!(y.len(), 2);
# Ok(())
# }
```

## Every result is tensmath's

Each kernel transcribes a function of tensmath, operation for operation: the decoders of `src/quant/`, the dot
product of `dot.rs` (32 running sums of fused multiply-adds, combined in a fixed tree, which a warp of 32 threads
computes lane for lane), and `exp`, `tanh` and the others of `math.rs` in place of CUDA's. The kernels are compiled
with fused multiply-adds off except where the source calls for one. A test for every kernel runs it and the CPU
function on the same random inputs and compares the bits.

So a program can move a matrix between the CPU and the GPU, or keep some matrices on each, without a change in its
results.

## Building kernels of your own on it

`Gpu::extension` keeps a library's own kernels with the GPU, loaded once; `HEADERS` gives the definitions the
kernel sources share (the math functions, half precision, the sums), to compile them with; the operations here are
public methods of `Gpu`, and take and leave their values in GPU buffers.

## Checks

```bash
make check                       # formatting, clippy, docs and tests (a plain build and an optimised one)
tools/build_cuda_kernels.sh      # after changing a kernel: compiles kernels/*.cu to PTX again
```

On a machine with an NVIDIA GPU the tests compare every kernel with the CPU; without one they say so and pass, and
what is checked is that the compiled kernels are those of the sources beside them. Changing a kernel needs NVIDIA's
runtime compiler, which `tools/setup_cuda_compiler.sh` installs without root.

Comments follow `COMMENTING.md`.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

The lookup tables in `kernels/iq.cuh` are ggml's, under the MIT licence: NOTICE.md has its
copyright notice, which goes with them.
