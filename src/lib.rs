//! The translation runtime: the software TLB, the block cache, block chaining
//! and self-modifying-code detection.

// Keep the summary when this component is disabled. The links below need its API.
#![cfg(feature = "jit")]
//!
//! `ROADMAP.md` §9.1 closes with the list of *"the mechanisms that actually
//! produce speed"*, and is unusually direct about the order:
//!
//! > 1. **Software TLB** — per-CPU, direct-mapped (4096 entries), split by
//! >    access type, entry = `{ guest page tag, host addend | IO slot }`. […]
//! >    Everything else about the JIT is secondary to this.
//! > 2. **Translation block cache** keyed by `(guest PC, relevant CPU flags)`,
//! >    with **block chaining** […]
//! > 3. **Self-modifying code** — page dirty bitmap […]
//!
//! Those three are this module, and all three are reachable with
//! [`ir::Interp`](rsemu_ir::Interp) as the executor. **The fourth is now
//! here too**: [`x86`] and [`arm64`] are host code generators, and whichever
//! of them a build has slots in under [`Dispatcher`] — as `jit::host` — as a
//! different way to execute a [`Block`](rsemu_ir::Block), which is exactly
//! the shape this module was left in for it. A block one of them refuses runs
//! on the interpreter, so the two engines are alternatives rather than a
//! switch, and the interpreter stays the oracle either way.
//!
//! The first mechanism's *"inlined into generated code"* clause is
//! [`MemPlan`]'s job — what a host offers and what [`x86`] reads — and it is
//! reached from a real guest: `cpu::riscv::mmu`'s `Tlb::attach_shadow` puts one
//! of these tables inside the hart's own translation cache, so the two evict
//! together and an inlined load is a load whose walk has already been charged
//! for. [`FastMem`] has the argument; the interesting half of it is what a host
//! with a *guest* MMU owes on top of a bare one.
//!
//! The second mechanism is now finished rather than half-done.
//! [`BlockCache`] has patched exits since it existed, but *following* one
//! still meant returning to Rust and entering the successor through a fresh
//! context, a fresh thunk table and a fresh host frame. A **direct link** is
//! the patched exit reaching generated code: the predecessor jumps into the
//! successor, and only what a boundary genuinely owes — the tick allowance,
//! the safe point, the store drain, the epoch and the guest's own entry work —
//! happens in between, in one call back into [`Chain`]. What that is worth,
//! and what it is not worth, is in `docs/platforms/arm64-virt.md`.
//!
//! §9.1's **fourth** mechanism — *"superblocks / traces — merge across direct
//! branches, keep guest registers in host registers across block boundaries
//! within a trace"* — is not here, and that is where it belongs: merging is a
//! property of a *frontend* (`cpu::riscv::lift`'s `Shape`), and keeping
//! registers in temporaries across a merged boundary is a property of the
//! *backend* (`ir::interp`, "Materializing guest state"). What this module
//! owes it is two things, both of which are now true: a run reports the guest
//! instructions it **retired** rather than the ones its blocks cover, because a
//! trace has several exits; and the safe-point flag is still honoured within
//! one block, which is now a longer bound and a stated one.
//!
//! # Where this sits, and why it is `no_std`
//!
//! `ROADMAP.md` §0 puts `jit/` above the `std` line, alongside `host/` and
//! `accel/`, because emitting native code needs W^X `mmap` through raw
//! syscalls and emitting wasm needs an embedder import. **The TLB, the block
//! cache and the dispatcher need neither**, so they are `no_std + alloc` like
//! the IR they serve, and §11's bare-metal row — whose engine is the IR
//! interpreter — gets them too rather than being the one target that runs
//! everything cold. The `std` line moves in the files that need it, and those
//! are the two host backends — [`x86`] and [`arm64`], each behind its own
//! feature and `cfg`-gated to the one host it emits for. `jit::host` is the name
//! the dispatcher and the CPU engines reach whichever of them a build has by.
//!
//! The same split holds for `unsafe`. There is **none** in this module or in
//! its three `no_std` files; the one sanctioned opt-in in this subsystem is
//! the JIT *code buffer* (CLAUDE.md, "`unsafe`"), and it is confined to
//! [`x86::buf`], [`x86::rt`] and their `arm64` counterparts — mapping the
//! memory, and crossing into it. A second backend is the same sanctioned site
//! implemented for a second host, not an eighth one.
//!
//! Guest RAM is still reached by byte offset through
//! [`RamStore`](rsemu_core::space::RamStore) — never as a `&mut [u8]` — so
//! the TLB's "host addend" is an addend into a store, which is what keeps it
//! working when guest RAM is a `SharedArrayBuffer` (`ROADMAP.md` §11.2). The
//! *host address* an entry also carries is for generated code alone: computed
//! from [`RamStore::host_ptr`](rsemu_core::space::RamStore::host_ptr), and
//! zero on every page a backend may not touch that way. Generated code reads
//! through it, and — from the **store** set only — writes through it, which
//! that method's documentation permits to no one who does not then call
//! [`Tlb::note_fast_store`]: it marks the store's own dirty bitmap and names
//! the guest-physical page, the two things a bare `mov` skips.
//!
//! # One answer to "stale", shared by both caches
//!
//! The hard part of a translation cache is never the lookup. Two counters
//! decide staleness here, and the TLB and the block cache consult the same
//! two rather than inventing separate answers:
//!
//! | Counter | Bumped by | Invalidates |
//! | --- | --- | --- |
//! | [`Epoch::translation`] | `SFENCE.VMA`, a `satp` write, an `mstatus` change that alters translation — `Csrs::translation_gen`, the counter `cpu::riscv::lift`'s `Origin::Paged` already folds into [`Block::key`](rsemu_ir::Block::key) | every [`Tlb`] entry; cached blocks are **keyed** on it, so a stale block is unreachable rather than wrong |
//! | [`Epoch::topology`] | [`AddressSpace::generation`](rsemu_core::space::AddressSpace::generation) — a map, unmap, remap, reprotect or replace | every [`Tlb`] entry **and** every cached block |
//!
//! The second row is the one that is easy to get wrong, and it is a real hole
//! the frontend's key does not cover: `Origin::Bare` contributes *nothing* to
//! [`Block::key`](rsemu_ir::Block::key), so a machine-mode block lifted
//! through a mapping that is later unmapped, remapped or shadowed keys
//! identically to one lifted after. The block cache therefore flushes on a
//! topology bump ([`BlockCache::sync`]) rather than trusting the key, and
//! `a_topology_change_invalidates_every_cached_block` is the test that fails
//! if that goes away. Widening the key would have worked equally well;
//! flushing was chosen because that counter is already what every other
//! derived cache in the crate invalidates on (`ROADMAP.md` §4.1), and because
//! a retopology is rare enough that throwing the cache away is free.
//!
//! Neither counter covers a **rebase** — a cartridge bank switch slides an
//! alias's offset ~15 000 times a second and deliberately bumps nothing
//! (`core::space`, "Two kinds of change"). A [`Tlb`] entry over a rebasable
//! leaf would go silently stale, so the TLB refuses to cache one at all and
//! marks the page uncacheable instead; see [`Tlb::fill`].
//!
//! # Determinism
//!
//! A cache hit and a cache miss are indistinguishable to the guest, including
//! in cycle accounting (`ROADMAP.md` §0). Nothing here calls
//! [`IrHost::charge`](rsemu_ir::IrHost::charge): the TLB caches the *host*
//! resolution of an address the guest's own MMU has already translated and
//! charged for, and the block cache caches the result of lifting, which the
//! guest cannot observe at all. The guest-visible TLB — the one whose misses
//! cost a walk and therefore ticks — is the core's own (`cpu::riscv::mmu`),
//! and it is a different object on purpose.
//!
//! No iteration order here reaches the guest: the block cache's page index is
//! a [`BTreeMap`](alloc::collections::BTreeMap), its bucket chains are in
//! insertion order, and eviction is FIFO.
//!
//! # Soundness under threads
//!
//! Direct RAM hits skip the address space's read guard. [`Tlb::write`]
//! routes non-debug stores through the space when its exclusive monitor is
//! shared, so these hits take the same guards as uncached stores.
//!
//! Direct access is sound exactly as far as the safe-point
//! protocol reaches: a retopology from another thread must stop the world
//! ([`SafePoint::request`](rsemu_core::sched::SafePoint::request)) so that
//! every CPU has left its block before the mapping moves, and every CPU calls
//! [`Tlb::sync`] and [`BlockCache::sync`] at its next block boundary. A
//! [`Dispatcher`] carrying an [`ExitFlag`](rsemu_core::sched::ExitFlag)
//! unwinds at that same boundary, which is the other half. Never a signal —
//! wasm has none.
//!
//! [`x86`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/x86/index.html
//! [`arm64`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/arm64/index.html
//! [`Chain`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Chain.html
//! [`x86::buf`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/x86/buf/index.html
//! [`x86::rt`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/x86/rt/index.html

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

mod cache;
mod dispatch;
mod fast;
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
mod jump;
mod tlb;

#[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
#[cfg_attr(docsrs, doc(cfg(feature = "jit-x86")))]
pub mod x86;

/// The aarch64 host backend.
///
/// Gated on the **feature alone**, not on the host architecture, and that is
/// not an oversight: three of its five files — the encoder, the code generator
/// and the ABI layout — are arithmetic on integers rather than anything that
/// runs, so they compile and are tested on every host. Only `jit::arm64::buf` and
/// `jit::arm64::rt`, which map memory and enter it, carry a `target_arch` gate of
/// their own. `jit::x86` is gated whole because its encoder was written when
/// there was one backend and nothing else could exercise it.
#[cfg(feature = "jit-arm64")]
#[cfg_attr(docsrs, doc(cfg(feature = "jit-arm64")))]
pub mod arm64;

/// The WebAssembly backend.
///
/// Gated on the **feature alone**, like [`arm64`](https://docs.rs/rsemu-jit/latest/rsemu_jit/arm64/index.html) and for a stronger version
/// of the same reason: not one of its five files needs a particular host.
/// Encoding a module and lowering a block are arithmetic, and *executing* the
/// result is [`wasm::exec`], a wasm interpreter in safe Rust — so unlike the
/// two native backends, this one is not the `jit::host` of anything. It is
/// a backend a build can hold *alongside* a native one, and
/// [`Dispatcher::with_wasm`] is the seam it attaches at.
#[cfg(feature = "jit-wasm")]
#[cfg_attr(docsrs, doc(cfg(feature = "jit-wasm")))]
pub mod wasm;

/// Whichever host code generator this build actually has, under one name.
///
/// There are two backends now — [`x86`](https://docs.rs/rsemu-jit/latest/rsemu_jit/x86/index.html) and [`arm64`](https://docs.rs/rsemu-jit/latest/rsemu_jit/arm64/index.html) — and at most one of
/// them can be present, because each is gated on a `target_arch` no other
/// target satisfies. So a caller that wants *a* backend rather than a
/// particular one writes `jit::host::Engine`, and gets the x86-64 one on an
/// x86-64 Linux host with `jit-x86`, the aarch64 one on an aarch64 Linux or
/// macOS host with `jit-arm64`, and a compile error anywhere else — which is what the
/// `cfg` around the use site is for.
///
/// The two modules offer the same names deliberately: `Engine`, `EngineStats`,
/// `Regs`, `Slots`, `Refusal`, `Compiled`, `compile`, `compile_with`,
/// `compiles`, `CodeBuf`, `Ctx`, `Vtable`, `Event`. Nothing here is a trait and nothing is
/// dynamically dispatched; this is a *name*, resolved at compile time, so a
/// call through it costs exactly what a call through the concrete module
/// costs.
///
/// # Who names it, and why it is not a trait
///
/// [`Dispatcher`] holds `Option<host::Engine>`, and every `cpu::*::engine`
/// that attaches a backend builds one through this name. The `cfg` around
/// each of those sites is the same two-armed predicate — *"an x86-64 Linux
/// host with `jit-x86`, or an aarch64 Linux or macOS host with `jit-arm64`"* —
/// which is
/// exactly the condition under which this alias resolves, and it is written
/// out at every site rather than hidden behind a build script so that a reader
/// of any one of them can see what it says.
///
/// A trait was the obvious alternative and is the wrong tool twice over.
/// `x86::Engine::run` and `arm64::Engine::run` are generic in the host
/// (`run<H: IrHost + FastMem>`), because the thunk table a block calls into is
/// `Vtable::of::<H>()` — monomorphised per host type, resolved at compile
/// time. A generic method is not object-safe, so `dyn Backend` cannot express
/// it; a `Backend<H>` would make [`Dispatcher`] generic in `H`, and a
/// dispatcher is stored in a CPU's `Jit` where `H` is not nameable. And the
/// cost would land in the worst possible place: block entry is ~490 host
/// instructions, and `Dispatcher::execute` is on the path of every one of
/// them. Two implementations that no build can hold at once do not need
/// dynamic dispatch — they need a name, and this is it.
#[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
pub use x86 as host;

#[cfg(all(
    feature = "jit-arm64",
    any(target_os = "linux", target_os = "macos"),
    target_arch = "aarch64"
))]
#[cfg_attr(docsrs, doc(cfg(feature = "jit-arm64")))]
#[doc = "Whichever host code generator this build actually has, under one name."]
pub use arm64 as host;

pub use cache::{BlockCache, BlockId, CacheStats, CodeRef, DEFAULT_CAPACITY, EXITS};
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
pub use dispatch::{Chain, Step};
pub use dispatch::{
    DirtyPages, DispatchStats, Dispatcher, Entry, Frontend, Run, Stop, StoreLog, Translation,
};
pub use fast::{FastMem, MemPlan, SlotPlan, SlotStorePlan, TickCells, TickPlan};
pub use tlb::{
    Context, DEFAULT_ENTRIES, Epoch, FastSet, PAGE_MASK, PAGE_SIZE, STAMP_BITS, Tlb, TlbStats,
    executable_run,
};
