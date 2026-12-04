# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt      the code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   tables   the IQ formats' lookup tables in kernels/iq.cuh are tensmath's (tools/cuda_tables.py)
#   clippy   clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc      the API docs build, with no broken links and no missing docs
#   test     the tests pass. On a machine with an NVIDIA GPU every kernel is compared with tensmath's CPU function
#            bit for bit; without one those tests say so and pass, and what is left is that the compiled kernels
#            (kernels/*.ptx) are those of the sources beside them
#
# Building needs no CUDA toolkit and no GPU. Changing a kernel does: tools/build_cuda_kernels.sh compiles the
# sources again (tools/setup_cuda_compiler.sh installs the compiler).

.PHONY: check fmt ascii tables clippy doc test targets

check: fmt ascii tables clippy doc test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' '*.cu' '*.cuh' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.py' '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

tables:
	python3 -I tools/cuda_tables.py --check

clippy:
	cargo clippy --all-targets -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

test:
	cargo test
	cargo test --release

# Not part of `check`: clippy for Windows, where the driver's library is nvcuda.dll (run by GitHub's workflow, which
# adds the target; locally `rustup target add x86_64-pc-windows-msvc` first).
targets:
	cargo clippy --target x86_64-pc-windows-msvc --all-targets -- -D warnings
