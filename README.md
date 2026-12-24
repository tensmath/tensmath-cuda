# tensmath-cuda

[tensmath](https://github.com/tensmath/tensmath) on NVIDIA graphics cards, with the same answers down to the last bit.

tensmath is the arithmetic behind running a language model, on an ordinary processor. This does the same sums on a graphics card, which is a
lot faster. You can move a table of numbers between the two, or keep some on each, and the results don't change.

It's part of a spare time project I started to learn how language models work, by building every part of one.

It's only the arithmetic: it doesn't open files, and doesn't know what a model is. For that, see
[tenslib](https://github.com/tenslib/tenslib).

```toml
[dependencies]
tensmath = "0.2"
tensmath-cuda = "0.3"
```

## What it can do

- **Use weights as they are in the file:** F32, F16, BF16, FP8, and GGUF's block formats (Q4_0 to Q8_0, Q2_K to Q6_K, the IQ and ternary
  formats, Q2_0, Q1_0, MXFP4 and NVFP4). That's 29 formats, and none of them get unpacked in memory.
- **Exact products,** the same as tensmath's to the bit, on every card it supports.
- **Fast products,** which round one side to 8 bits first. From 16 tokens at a time they run on the tensor cores (RTX 30 series and later), and
  give tensmath's bits there too.
- **4-bit products on the RTX 50 series,** for NVFP4 and MXFP4 weights, including the experts of an MoE model. They're about three times
  (NVFP4) or twice (MXFP4) as fast as the 8-bit ones. These aren't the same bit for bit every time, so they have a mode of their own (the
  `fp4` module).
- **The steps in between:** RMS norms, rotary positions, the gated activations, soft cap, sums and scales, and the Hadamard rotation. These
  match tensmath to the bit as well.
- **Look after the card:** memory, copies, queues and starting kernels, with a pool of reused buffers and a limit for weights (the `driver`
  module). You don't need another library for that.

## What you need

- **To build it,** only Rust. You don't need the CUDA toolkit, as the kernels are already compiled to PTX.
- **To run it,** an RTX 20 series card or later, and an NVIDIA driver from 525.60 on.

A program that uses it still builds and runs on a computer without a card. `Gpu::open` tells you why there isn't one.

The first time you use a format on a computer, NVIDIA's driver compiles the kernels for your card, which takes one to three seconds. It keeps
them, so after that it's milliseconds.

I've run it on an RTX 5060 Ti and an L4. I don't have a card older than the RTX 30 series, so the code for those hasn't been tried on a real
one yet. If you have one, I'd love to know how it goes. Testing is on Linux, and I've also run it on Windows 11.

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

## How the answers stay the same

Each kernel does what one of tensmath's functions does, step by step, in the same order. The dot product, for example, keeps 32 running sums and
combines them in a fixed tree. That suits a graphics card, which runs 32 threads together. `exp`, `tanh` and the rest are tensmath's own versions,
not CUDA's. The compiler isn't allowed to merge a multiply and an add into one step unless the code asks for it.

Every kernel has a test that gives it and the processor's version the same random numbers, and compares the bits.

## Adding your own kernels

You can run kernels of your own on the same buffers. `Gpu::extension` keeps them with the card, loaded once. `HEADERS` has the definitions these
kernels share (the maths functions, half precision, the sums), for you to compile yours with. All the operations here are public methods of `Gpu`.
tenslib's attention is built this way.

## Working on it

```bash
make check                       # formatting, clippy, docs and tests (a plain build and an optimised one)
tools/build_cuda_kernels.sh      # after changing a kernel: compiles kernels/*.cu to PTX again
```

If you have an NVIDIA card, the tests compare every kernel with the processor. Without one they say so and pass, and only check that the compiled
kernels match their source.

To change a kernel you need NVIDIA's compiler. `tools/setup_cuda_compiler.sh` installs it, and doesn't need root. How comments are written is in
[COMMENTING.md](COMMENTING.md).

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
