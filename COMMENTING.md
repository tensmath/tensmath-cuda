# Commenting standard

tensmath's commenting standard.

The people who maintain this code are humans who may never have read llama.cpp, transformers, or
the CUDA programming guide. Someone who knows Rust should be able to understand the code from its
comments: what each piece is for, why it is shaped the way it is, and which outside documents it
follows. The compiler checks some of these rules (see "Lints" below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # GGUF tensor-info section
//!
//! Reads the list of tensor descriptions that follows the key/value metadata in a GGUF file.
//! Each entry gives a tensor's name, its shape (in ggml's innermost-first order), its ggml type
//! code, and its offset inside the data section.
//!
//! ```text
//!   header -> kv section -> [ tensor infos ] -> padding -> data section
//!                            ^^^^^^^^^^^^^^ this module
//! ```
//!
//! Follows: ggml f6d944f6d5d3 `ggml/src/gguf.cpp`, `gguf_init_from_file_impl`.
//!
//! This module does not read tensor *data*; see `data.rs`. It does not decide whether a type can be
//! computed with; it only checks that the type code is known.
```

The header says four things:

1. What the module is for, in plain English.
2. Where it sits in the data flow. Use a small ASCII diagram for the larger modules.
3. Which upstream code or documents it implements, pinned to a commit.
4. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **Units and invariants**: bytes or elements; row-major or ggml `ne` order; whether an offset is from
  the start of the file or of the data section; alignment guarantees.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Safety`** for every `unsafe fn`: what the caller must guarantee.
- **`# Examples`** where a short example makes the use clearer than prose.

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Upstream citations name the source and its commit

When code transcribes upstream code (ggml, llama.cpp, another library), name it, pinned to a commit,
so a reader can open the same lines:

```rust
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-quants.c quantize_row_q8_0_ref: ...
```

State the definition itself in the comment as well: the reader should not need the upstream source
to know what the code computes. Where something is derived rather than stated upstream, say so.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: the CPU allocator aligns to 64 bytes. That is one cache line on x86-64 and on most
// ARM cores, and it is enough for AVX-512 loads. We rejected page alignment (4096) for small
// buffers because it wastes memory on the many tiny allocations a KV cache makes.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision
knowing what was weighed.

## 5. Maths before optimised code

A kernel's comment states the maths first:

```rust
/// RMS normalisation of one row:
///
/// ```text
///   y_i = x_i / sqrt( (1/n) * sum_j x_j^2 + eps ) * w_i
/// ```
```

Each kernel has a plain, scalar reference version that follows the formula line by line. Every
optimised version (SIMD, CUDA) is tested against that reference. The reference is the documentation:
read it to see what the fast version is supposed to compute.

## 6. Every `unsafe` block says why it is sound

```rust
// SAFETY: `ptr` came from `alloc` with this same `layout` (see `CpuBuffer::new`), and `self`
// is being dropped, so nothing else can use the pointer afterwards.
unsafe { std::alloc::dealloc(ptr, layout) };
```

## 7. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *block* is the smallest unit a ggml
  quantised type can be cut into").
- Keep comments true. When you change the code, change the comment in the same commit.

## 8. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A product is `*`, a size `2048 x 2048`, a sum `sum`, a range `2-5`, a section of a document `section 10`.
- A character the code handles (a tokenizer's space mark, a fullwidth bar in a model's markup) is written as Rust
  writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a fullwidth bar, a
non-breaking space) cannot be told from it by eye, cannot be typed or searched for by the next maintainer, and makes
code hosts warn that the file "contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes (a tokenizer's test text, a
chat template), and text a licence requires word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 9. Lints

Each crate's `Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_op_in_unsafe_fn` | deny | each unsafe operation gets its own `unsafe` block and `SAFETY` comment |
| `clippy::undocumented_unsafe_blocks` | deny | rule 6 |
| `clippy::missing_safety_doc` | deny | rule 2, `# Safety` |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
