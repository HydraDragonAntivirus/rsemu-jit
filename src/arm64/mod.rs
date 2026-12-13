//! The aarch64 host backend: [`Block`](rsemu_ir::Block) in, machine code out.
//!
//! `ROADMAP.md` §9 names "`aarch64` + `riscv64` backends" as a deliverable
//! after the x86-64 one, and this is the first half of it. Until it landed
//! rsemu had exactly **one** host backend, `cfg`-gated to x86-64 Linux, so
//! every Apple-silicon developer, every Arm server and this project's own
//! `aarch64 (weak memory)` CI job ran `engine = "jit-host"` and got the IR
//! interpreter — correct, and several times slower than the machine could go.
//!
//! # The five files, and which of them need an A64 machine
//!
//! | file | what it is | needs the host | `unsafe` |
//! | --- | --- | --- | --- |
//! | `emit` | an A64 assembler over a `Vec<u8>` | no | no |
//! | `compile` | one IR block lowered to that assembler, over the homes [`ir::linear_scan`](rsemu_ir::linear_scan) chose | no | no |
//! | `abi` | the context, the thunk table and the deferred bookkeeping | no | **yes** |
//! | `buf` | the W^X `mmap`/`mprotect` buffer, and A64's cache maintenance | **yes** | **yes** |
//! | `rt` | entering the code | **yes** | **yes** |
//!
//! **Three of the five compile everywhere**, and that is a deliberate
//! difference from [`jit::x86`](https://docs.rs/rsemu-jit/latest/rsemu_jit/x86/index.html), whose whole module is gated
//! to its host. Encoding an instruction and lowering a block are arithmetic on
//! integers; only *executing* the result needs the machine. Splitting it that
//! way means the encoding assertions, the refusal coverage and the register
//! allocator's invariant are checked on **every** CI job that turns the
//! feature on, including the x86-64 ones — which matters a great deal for a
//! backend whose functional tests can only run on one runner.
//!
//! The two that opt into `unsafe` plus `abi` are one subsystem — *the JIT
//! code buffer*, CLAUDE.md's second sanctioned site — and this adds **no new
//! site**: it is the same subsystem implemented for a second host, with the
//! same three obligations (map the memory, cross the boundary, and — new here
//! — make the bytes visible to instruction fetch). Everything else in this
//! module, and all of `ir/`, is safe Rust.
//!
//! # What is different from the x86-64 backend, and what is not
//!
//! Not different, and this is the point of having an IR at all: the register
//! allocator ([`ir::linear_scan`](rsemu_ir::linear_scan)), the deferred
//! bookkeeping and its region rule, the write-through that makes exceptions
//! precise, the canonical masking contract, the refusal seam, the `Ctx`
//! layout and the thunk table. A reader who knows one backend knows the shape
//! of the other.
//!
//! Different, and each because of the architecture rather than taste:
//!
//! * **Cache maintenance.** A64's instruction cache is not architecturally
//!   coherent with its data cache, so writing bytes and then `mprotect`ing
//!   them is *not* enough. `buf` runs the `DC CVAU` / `DSB` / `IC IVAU` /
//!   `DSB` / `ISB` sequence DDI 0487 requires, over the range that was
//!   written, once per seal. x86-64 needs none of it.
//! * **The barrier.** [`Opcode::FENCE`](rsemu_ir::Opcode::FENCE) is `DMB ISH`
//!   here and `MFENCE` there. On x86-64 the fence was buying one reordering
//!   back (store-then-load); here it is buying all of them, because A64 is
//!   weakly ordered. `docs/techniques/memory-models.md` is where that argument
//!   lives, and the `aarch64` CI job exists because of it.
//! * **Ten allocatable registers against seven**, seven of them callee-saved
//!   against three. See `compile`'s register table.
//! * **No immediate is free.** A 64-bit constant is up to four `MOVZ`/`MOVK`
//!   and a memory offset is a scaled 12-bit field, so the lowerings shift
//!   twice where x86 masks once and this backend *refuses* a block with more
//!   than 4095 temporaries instead of reaching a frame slot with a `disp32`.
//! * **Branchless where x86 branches**: an out-of-range shift is a `CSEL`
//!   rather than a compare and two jumps, and a `brcond` on a one-bit
//!   selector is a single `TBNZ`.
//!
//! # Where this is not available
//!
//! wasm has no writable-then-executable memory at all (`ROADMAP.md` §11.4),
//! and `buf` and `rt` need a host that can run A64 code. So they are
//! `cfg`-gated to aarch64 **Linux and macOS**, and turning the feature on
//! elsewhere costs a compile of the encoder and nothing else.
//!
//! The two hosts share everything but `buf`. On Linux it is the
//! `mmap`/`mprotect` window by raw syscall, with the cache maintenance spelled
//! out by hand. On macOS (`buf_macos.rs`, mounted under the same name so `rt`
//! cannot tell) the preferred mapping is `MAP_JIT`, whose W^X is a
//! per-*thread* toggle (`pthread_jit_write_protect_np`) rather than a
//! per-page protection; where the system does not offer that toggle (GitHub's
//! macOS runners do not) it falls back to an ordinary mapping and `mprotect`.
//! The cache maintenance is `sys_icache_invalidate`. All of it is reached
//! through libSystem, because Darwin's syscall numbers are not a stable ABI
//! and two of the calls are not syscalls at all. CLAUDE.md's `unsafe` section
//! records that exception; it is inside this same subsystem, not an eighth. A
//! hardened-runtime binary needs the `com.apple.security.cs.allow-jit`
//! entitlement for the `MAP_JIT` path, and where neither path is granted
//! `CodeBuf::new` answers `None` and the engine falls back to the interpreter
//! as on any other host without a backend.
//!
//! # What has been measured, and where
//!
//! This backend is written on an x86-64 machine, where it cannot execute a
//! single instruction it emits, so everything that runs generated code is in
//! `tests/executed.rs` and runs on the `aarch64 JIT` workflow's native arm64
//! runner, with `liftdiff`, the L4 lockstep suites and the board tests.
//!
//! The one throughput number is the ARMv7-M lift's, from that workflow
//! (`benches/v7m_dispatch.rs --no-step`, 5 M instructions, GitHub's
//! `ubuntu-24.04-arm`, guest Mcycles per wall second, `--bus mem`):
//!
//! | guest | interp | `jit` | `jit-host` | `jit-host` / interp |
//! | --- | ---: | ---: | ---: | ---: |
//! | alu | 47.3 | 15.2 | 411.2 | 8.7× |
//! | mem | 64.4 | 29.8 | 141.2 | 2.2× |
//! | call | 80.9 | 22.4 | 128.2 | 1.6× |
//! | mmio | 50.9 | 27.4 | 69.3 | 1.4× |
//! | div | 85.8 | 26.6 | 252.8 | 2.9× |
//! | dsp | 53.4 | 27.1 | 164.5 | 3.1× |
//! | systick | 44.5 | 15.3 | 342.4 | 7.7× |
//! | fp | 45.9 | 26.1 | 78.7 | 1.7× |
//!
//! Behind the firewall (`--bus fw`) the rows are the same but `mmio`, 30.5
//! against 35.9 (1.2×). `benches/jit_dispatch.rs` and
//! `benches/a64_dispatch.rs` are still gated on `jit-x86`.

pub mod abi;
pub mod compile;
pub mod emit;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[cfg_attr(docsrs, doc(cfg(target_arch = "aarch64")))]
pub mod buf;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[cfg_attr(docsrs, doc(cfg(target_arch = "aarch64")))]
#[path = "buf_macos.rs"]
pub mod buf;

#[cfg(all(any(target_os = "linux", target_os = "macos"), target_arch = "aarch64"))]
#[cfg_attr(docsrs, doc(cfg(target_arch = "aarch64")))]
pub mod rt;

#[cfg(test)]
mod tests;

pub use abi::{ChainFn, Ctx, Event, Vtable};
pub use compile::{
    Compiled, Exits, Refusal, Regs, Slots, compile, compile_for, compile_linked, compile_under,
    compile_with, compiles,
};

#[cfg(all(any(target_os = "linux", target_os = "macos"), target_arch = "aarch64"))]
pub use buf::{CodeBuf, DEFAULT_CAPACITY};
#[cfg(all(any(target_os = "linux", target_os = "macos"), target_arch = "aarch64"))]
pub use rt::{Engine, EngineStats, Linkage};
