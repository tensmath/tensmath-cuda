#!/usr/bin/env python3
"""Write ggml's lookup tables for the IQ formats into kernels/iq.cuh, from tensmath's.

The GPU decoders of the IQ formats (`weight_iq*` in linear.cu) read the same grids and sign tables as the CPU's
(tensmath's `quant::iquants`): tensmath's `src/generated/ggml_tables.rs`, found where Cargo has tensmath (`cargo
metadata`). They are written into iq.cuh, the header linear.cu and mma.cu include, between the lines
`// ---- generated from tensmath's src/generated/ggml_tables.rs` and `// ---- end of generated tables`, as
`__device__` arrays in global memory (constant memory would serialise a warp whose threads read different entries,
which is every read here).

The kernels are compiled a format to a file (tools/compile_ptx.py, `--only`), and the compiler writes every table
into every file, read or not (`static` does not change that): 124 KB of text in each of 48 files, 6 MB in all. So
in such a file a table is whole only for the formats that read it (TABLES below names them), and one element for the
rest, whose decoders still compile but are not in the file. A format that read a one-element table by mistake
would decode other values, which the library's tests of every format's decoder and products would show.

Usage (from the checkout):

    python3 -I tools/cuda_tables.py            rewrite the block (then run tools/build_cuda_kernels.sh)
    python3 -I tools/cuda_tables.py --check    exit 1 if the block is not what tensmath's tables give

`make check` runs the second.
"""

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA = os.path.join(ROOT, "kernels", "iq.cuh")
START = "// ---- generated from tensmath's src/generated/ggml_tables.rs"
END = "// ---- end of generated tables"
# The tables the decoders read, their CUDA element types, and the formats whose kernels read each (linear.cu's and
# mma.cu's names for them).
TABLES = [
    ("IQ2XXS_GRID", "u64", ["iq2_xxs"]),
    ("IQ2XS_GRID", "u64", ["iq2_xs"]),
    ("IQ2S_GRID", "u64", ["iq2_s"]),
    ("IQ3XXS_GRID", "u32", ["iq3_xxs"]),
    ("IQ3S_GRID", "u32", ["iq3_s"]),
    ("IQ1S_GRID", "u64", ["iq1_s", "iq1_m"]),
    ("KSIGNS_IQ2XS", "u8", ["iq2_xxs", "iq2_xs", "iq3_xxs"]),
]
# KVALUES_IQ4NL goes in as four constant words (below), which iq4nl_value reads with byte permutes.


def rust_table(text, name):
    m = re.search(r"pub static " + name + r": \[\w+; (\d+)\] = \[(.*?)\];", text, re.S)
    if not m:
        sys.exit(f"{RUST} has no table {name}")
    values = [v.strip() for v in m.group(2).replace("\n", " ").split(",") if v.strip()]
    if len(values) != int(m.group(1)):
        sys.exit(f"{name}: {len(values)} values, declared {m.group(1)}")
    return values


def tensmath_tables():
    """tensmath's src/generated/ggml_tables.rs, as Cargo resolves tensmath for this checkout."""
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--quiet"], cwd=ROOT, check=True, capture_output=True
        ).stdout
    )
    for package in meta["packages"]:
        if package["name"] == "tensmath":
            return os.path.join(os.path.dirname(package["manifest_path"]), "src", "generated", "ggml_tables.rs")
    sys.exit("cargo metadata names no tensmath package")


RUST = None


def block():
    global RUST
    RUST = tensmath_tables()
    text = open(RUST).read()
    lines = [
        START + "; do not edit",
    ]
    for name, ty, formats in TABLES:
        values = rust_table(text, name)
        suffix = "ull" if ty == "u64" else ("u" if ty == "u32" else "")
        cells = [v.replace("_", "") + suffix if v.startswith("0x") else v for v in values]
        # In a file of one format's kernels (tools/compile_ptx.py, `--only`) the table is whole for the formats
        # that read it, and one element for the others, whose decoders are compiled but left out of the file.
        wanted = " || ".join(f"defined(TENSMATH_FORMAT_{f})" for f in formats)
        lines.append(f"#if !defined(TENSMATH_ONE_FORMAT) || {wanted}")
        lines.append(f"__device__ const {ty} {name}[{len(values)}] = {{")
        per = 4 if ty == "u64" else (8 if ty == "u32" else 16)
        for i in range(0, len(cells), per):
            lines.append("    " + ", ".join(cells[i : i + per]) + ",")
        lines.append("};")
        lines.append("#else")
        lines.append(f"__device__ const {ty} {name}[1] = {{0}};")
        lines.append("#endif")
    # KVALUES_IQ4NL as four words of bytes as well, for iq4nl_value (byte permutes, no memory read).
    kv = [int(v) & 255 for v in rust_table(text, "KVALUES_IQ4NL")]
    for w in range(4):
        word = sum(kv[4 * w + k] << (8 * k) for k in range(4))
        lines.append(f"#define KVALUES_IQ4NL_WORD{w} 0x{word:08x}u")
    lines.append(END)
    return "\n".join(lines) + "\n"


def main():
    check = "--check" in sys.argv[1:]
    source = open(CUDA).read()
    m = re.search(re.escape(START) + r".*?" + re.escape(END) + r"\n", source, re.S)
    if not m:
        sys.exit(f"{CUDA} has no block between '{START}' and '{END}'")
    new = source[: m.start()] + block() + source[m.end() :]
    if check:
        if new != source:
            print("kernels/iq.cuh's lookup tables differ from tensmath's (run python3 -I tools/cuda_tables.py)")
            sys.exit(1)
        return
    if new != source:
        open(CUDA, "w").write(new)
        print("rewrote the tables in kernels/iq.cuh")
    else:
        print("up to date")


if __name__ == "__main__":
    main()
