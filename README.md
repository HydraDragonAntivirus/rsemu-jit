# rsemu-jit

[![CI](https://github.com/rsemu/rsemu-jit/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-jit/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-jit.svg)](https://crates.io/crates/rsemu-jit)
[![docs.rs](https://img.shields.io/docsrs/rsemu-jit)](https://docs.rs/rsemu-jit)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

JIT backends (x86-64, AArch64, wasm) and the translation cache for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

```toml
[dependencies]
rsemu-ir = "0.2"
rsemu-jit = "0.2"
```

The block cache uses the guest program counter and a CPU-specific
translation key. This example caches a block that exits immediately,
then invalidates it as a CPU would after a write to the same page.

```rust
use rsemu_ir::BlockBuilder;
use rsemu_jit::BlockCache;

fn main() {
    let mut block = BlockBuilder::new(0x1000, 0);
    block.exit_tb();

    let mut cache = BlockCache::new();
    let id = cache.insert(0x1000, 0, 0x1000, 1, block.finish());
    assert_eq!(cache.lookup(0x1000, 0), Some(id));
    assert_eq!(cache.invalidate_page(0x1004), 1);
    assert!(cache.lookup(0x1000, 0).is_none());
}
```

The default features are `jit` and `std`. Select a code generator with
`jit-x86` (Linux x86-64), `jit-arm64` or `jit-wasm`. The cache and
dispatcher can also run with the IR interpreter.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-jit
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## License

MIT. See [LICENSE](LICENSE).
