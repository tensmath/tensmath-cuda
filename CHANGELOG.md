# Changes

## 0.3.3

- Q2_0's fast products are integer products, as tensmath 0.2.1 defines them: one to a few tokens (`linear_fast_q2_0`) and many on the tensor
  cores (`linear_mma_q2_0`, tensmath's bits), a mixture's experts among both. They were the exact product with rounded activations. On an
  RTX 5060 Ti one token's product of 8192 x 2048 takes 13 us where it took 49, its weights read at 373 GB/s.

## 0.3.2

- `Gpu::gather_packed` and `Gpu::gather_packed_fp4`: rows packed once, copied to where each expert of a mixture reads
  them (`gather_words`); the bytes that packing the copies gives (tests for every packing). On an RTX 5060 Ti a prompt
  of 3,900 tokens in tensrun's fast mode: Qwen3-30B-A3B (8 experts a token) 2,996 -> 3,480 tokens/s, gpt-oss-20b (4)
  5,147 -> 5,423.
- `Device::copy_within`: bytes of a buffer copied to another place in it.

## 0.3.1

- Weights filled and staged in parts. `GpuWeights::reserve` makes resident weights of a given shape with their
  memory unwritten, and `fill_rows` (`fill_rows_async` on a stream of the caller's) writes whole rows into them:
  a store whose rows are replaced while the rest is in use. `GpuWeights::stage_runs` (`stage_runs_async`) stages
  several runs of a tensor's rows one after another as one matrix, in one piece of the staging memory. Products of
  either are those of the same rows uploaded whole, bit for bit (tests for every format).

## 0.3.0

- Builds with tensmath 0.2.0. Q4_1 and Q5_1 in the fast mode, as tensmath 0.2.0 defines them: their activations packed as Q8_1 on the GPU
  (`pack_q8_1`, and `swiglu_pack_q8_1` fused with the SwiGLU; each block's scale and sum in pairs after the values),
  integer kernels for 1 to 15 tokens (`linear_fast_<format>`), and tensor-core products for more, dense and for a
  mixture's experts (`linear_mma_<format>`, `_wide_`, `_moe_`), which give tensmath's bits. They were computed exactly,
  their activations unpacked. gemma-4-26B-A4B, whose `ffn_down` (2,112 columns, no K format) is Q5_1 in llama-quantize's
  files, on an RTX 5060 Ti in tensrun's fast mode: prompts 6 to 9% faster (Q4_K_M with 3 blocks' experts in CPU memory:
  459 tokens 1,177 -> 1,261 tokens/s, 3,807 tokens 1,644 -> 1,790; an IQ4_XS mix wholly on the GPU 2,967 -> 3,182);
  generation unchanged.
- The packings (`Gpu::pack`, `Gpu::swiglu_packed`) and the exact products' activations laid out in lanes take their
  memory through `Gpu::scratch`, which recovers from a full GPU (the memory held for working memory, then the pools'
  kept buffers of other sizes). They took it from the pool directly: a request of a size the pool kept none of failed
  on a GPU filled to the edge (gemma-4-26B's F32 routers, 3,807-token prompts on a 16 GB card).
- Breaking, through tensmath 0.2.0: `Packing` has a third variant, `Q8_1`.

## 0.2.9

- Builds with tensmath 0.1.4 (the encoders with an importance matrix, and every remaining IQ format). No change to the
  kernels or the API.

## 0.2.8

- `compiling()`: whether the driver is compiling kernel code now, and the time spent compiling so far in the
  process, so that a program can say why it waits the first time it meets a GPU (or after a driver update).

## 0.2.7

- 4-bit products for MXFP4 weights on compute capability 12.x beside NVFP4's: `Gpu::pack_fp4` packs activations
  for either format (MXFP4: an E8M0 exponent per 32 values, the exponent's rounding decided exactly, E2M1 values) and
  `Gpu::product_fp4_laid` multiplies them on the block-scaled instruction's MXFP4 kind; MXFP4 rows may be any multiple
  of 64 values (gpt-oss's are 2,880), read as aligned words around their 17-byte blocks. 111 to 122 TOPS on an RTX
  5060 Ti against 62 to 66 for the 8-bit products.
- The experts of a mixture on the 4-bit products: `Gpu::products_moe_fp4`, every expert's run in one launch, as
  `Gpu::products_moe_fast` for the 8-bit products. gpt-oss-20b (MXFP4 experts) reads prompts at 6,256 tokens a second
  against 4,842 with 8-bit activations.
- Packed 4-bit rows keep each row's scale bytes padded to a multiple of 8 (`PackedFp4`), so that rows whose scale
  bytes are not a multiple of 8 are copied whole words at a time.
- NVFP4's fast products for one to fifteen tokens read four lanes to a block (a sub-block of 16 each), eight blocks
  of 288 contiguous bytes a warp step, and ask for the next block before decoding this one: Llama-3.1-8B NVFP4
  generates 80.2 tokens a second where it generated 67.0.
- NVFP4's exact products for one token take `linear_quad_nvfp4` (four of the 32 running sums a thread, one code word
  and the scale word per group of 32): the same bits, 2 to 3 times the read rate of `linear_one_nvfp4` (up to 299
  GB/s on an RTX 5060 Ti); Llama-3.1-8B NVFP4 generates 49.3 tokens a second in the exact mode where it generated 24.2.

## 0.2.6

- 4-bit products for NVFP4 weights on GPUs of compute capability 12.x (RTX 50 series), a precision of its own beside
  the exact and fast products (`fp4`): `Gpu::pack_nvfp4` packs activations to NVFP4 (a float scale per row, a UE4M3
  scale per 16 values chosen by the least squared error among five, E2M1 values; correctly rounded, so the same
  bytes on every such GPU) and `Gpu::product_fp4_laid` multiplies them with the weights as stored on the block-scaled
  FP4 tensor-core instruction, 138 to 160 TOPS on an RTX 5060 Ti against 40 to 46 for the 8-bit products of the same
  weights. Not reproducible bit for bit (the instruction's internal order is not documented); its results are within
  8e-8 of the largest output of the packed values' own product. `kernels/fp4.cu` is compiled for compute_120a with CUDA
  12.8's runtime compiler (`tools/setup_cuda_compiler.sh` now fetches it beside 12.0's) and loaded only on such GPUs.
- NVFP4 in the fast mode: `linear_fast_<format>` for 1 to 15 tokens (a lane per block of 64, each sub-block of 16
  summed with dp4a) and `linear_mma_nvfp4` (with its wide and experts' kernels) from 16 on, two 16-column tensor-core
  products per 32 columns with a float step each, giving tensmath's CPU bits. NVFP4's fast products took the exact
  kernels on packed and decoded activations before. Needs tensmath 0.1.2 (NVFP4's integer products).
- Faster norms for one token (generating): each norm asks for its weights in L2 before it waits for the kernel before
  it, and its last pass reads four values a thread before it uses them (`rms_norm_two` and `rms_norm_pair_add` read
  one at a time, each from memory). `rms_norm_two` 10.5 -> 4.6 us, `rms_norm_pair_add` 14.1 -> 8.2, `rms_norm` 5.2 ->
  4.1 on an RTX 5060 Ti; generation of gemma-4-26B-A4B 5.6% faster, gemma-4-E2B 2.1%. The same values.
  `rms_norm_two` and `rms_norm_pair_add` are also launched as dependent launches now.
- The buffer pool (`BufferPool`), when its cache is full, gives back its largest cached buffers to keep the one just
  returned, instead of freeing that one. After a long prompt had filled the cache with its own sizes, each generated
  token's buffers were allocated and freed every step, and each free waits for the GPU. Generation after 8,000 tokens:
  Spark-X2.5-4B 7% faster, gpt-oss-20b 5%, gemma-4-26B-A4B 2%; shorter contexts and prompts unchanged.

## 0.2.5

- Faster products of a few hundred tokens for Q6_K, Q3_K and Q8_0 weights: their narrow tensor-core kernels
  (`linear_mma_<format>` and `linear_mma_moe_<format>`) run three blocks a multiprocessor instead of four, so that
  each thread has 168 registers and the unpacked weights no longer crowd the tensor-core loop. The same values. The
  narrow kernel's time on Llama-3.1-8B's and Phi-4-mini's shapes: Q6_K 7% less, Q3_K 8%, Q8_0 2%; Llama-3.1-8B
  Q4_K_M's 448-token prompt 1.5% faster, gemma-4-E2B Q5_K_M's up to 1.7%, on an RTX 5060 Ti. The other formats timed
  faster at four and keep it.
- Faster one-token products (generating) for Q6_K weights: a warp reads its four blocks' bytes as whole 16-byte lines
  into shared memory, the next four's sent first, where it read each 2-byte-aligned word a byte at a time (58 loads a
  lane a block, which filled the load queue). Llama-3.1-8B's down projection 126 -> 123 us. The same values.
- Dependent launches on GPUs of compute capability 9.0 and later (RTX 40 and 50 series, H100): a kernel whose source
  marks where it starts to need the kernel before it (`grid_start()`, `kernels/griddep.cuh`) is launched with
  programmatic stream serialization, so that its launch and the start of its blocks overlap the end of the kernel
  before; it waits there before it reads or writes memory. The markers are PTX comments, which the library makes
  instructions when it loads a module on such a GPU, so the same PTX serves every GPU. Marked: the fast products for
  a few tokens, the packing, the norms, RoPE, the rotation and the small element-wise kernels. Generation 1 to 2.5%
  faster (gemma-4-E2B 158 -> 162 tokens a second after 400 tokens, Llama-3.1-8B 81.1 -> 82.1); prompts unchanged;
  the same values. `TENSMATH_CUDA_PDL=0` turns it off. `HEADERS` lists `griddep.cuh`.
- The fast products for a few tokens ask for the first 1 KB of each weight row in L2 before they wait for the kernel
  before them, so that under a dependent launch it comes from memory while that kernel ends: generation 0.3 to 2%
  faster (gemma-4-E2B 162 -> 165 tokens a second after 400 tokens). The same values.
- The fast kernels for a few tokens run blocks of 2 warps instead of 8, so that a matrix leaves less of a last, partly
  filled wave of blocks: generation 0.3 to 1% faster (gemma-4-E2B 1%). The same values.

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
