# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-jit` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.2.6](https://github.com/rsemu/rsemu-jit/compare/v0.2.5...v0.2.6) - 2026-12-24

### Added

- *(jit)* enter a block the chain has entered before without a step

### Other

- *(jit)* keep jump bookkeeping out of a step for a host with no table
- *(jit)* make a flush the host takes whole in the block's own code
## [0.2.5](https://github.com/rsemu/rsemu-jit/compare/v0.2.4...v0.2.5) - 2026-12-13

### Fixed

- *(jit)* guard cached RAM writes on shared monitors
## [0.2.4](https://github.com/rsemu/rsemu-jit/compare/v0.2.3...v0.2.4) - 2026-12-13

### Other

- *(jit)* stop tracking slot bindings after the last read
## [0.2.3](https://github.com/rsemu/rsemu-jit/compare/v0.2.2...v0.2.3) - 2026-12-13

### Other

- build sibling crates only for components that need them
- publish releases using crates.io trusted publishing
- resolve links when building one feature at a time
- import APIs directly from their owning crates
- align contributor guidance with the split repositories
- show translation cache lookup and invalidation
## [0.2.2](https://github.com/rsemu/rsemu-jit/compare/v0.2.1...v0.2.2) - 2026-12-13

### Added

- expose the crate version for snapshot metadata
## [0.2.1](https://github.com/rsemu/rsemu-jit/compare/v0.2.0...v0.2.1) - 2026-12-12

### Other

- take the binary-translation and A64 code-generation notes from rsemu
- run the arm64 backend's tests on a native aarch64 runner
- point the usage snippet at the 0.2 series
- move the jit_dispatch bench here from rsemu
## [0.2.0](https://github.com/rsemu/rsemu-jit/compare/v0.1.0...v0.2.0) - 2026-12-11

### Other

- start the 0.2 series with rsemu-core 0.2
- ask for every rsemu crate at 0.2
## [0.1.0](https://github.com/rsemu/rsemu-jit/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
