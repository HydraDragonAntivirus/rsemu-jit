//! The dispatcher: the loop that keeps a guest inside translated code.
//!
//! Lift on a miss, cache under `(pc, key)`, patch the exit to its successor,
//! and go round again without leaving for the interpreter. This is where the
//! three mechanisms in [`jit`](super) meet, and it is deliberately the only
//! place that knows the order they run in.
//!
//! # What is generic, and what a guest supplies
//!
//! Nothing here knows what a RISC-V is. A guest supplies a [`Frontend`] —
//! which world it is in ([`Frontend::key`], [`Frontend::epoch`]), how to lift
//! one block ([`Frontend::translate`]), what a block owes before it runs
//! ([`Frontend::enter`]), and which slot the guest PC lands in at a block exit
//! ([`Frontend::pc_slot`]) — and an [`IrHost`](rsemu_ir::IrHost) that also
//! implements [`StoreLog`], so guest writes can be matched against cached
//! translations.
//!
//! [`Frontend::enter`] is the one that makes chaining reachable, and it is
//! worth saying why a *cache* needed a hook at all. Following a patched exit
//! skips the hash lookup, which was never the expensive part; what it really
//! skips is everything a caller does *between* two `Dispatcher::run` calls.
//! But a guest whose instruction fetch translates owes that translation on
//! every block execution — a cached block that skipped it would cost fewer
//! ticks than the uncached one it replaced — so before this hook existed the
//! only honest budget was one block, and `DispatchStats::chained` was zero in
//! every run of a real guest. Now it is called once per block iteration, the
//! chained ones included.
//!
//! # A link: when the patched exit reaches generated code
//!
//! The paragraph above is about *chaining*, which is a cache lookup skipped.
//! A **link** is the same edge taken by the host processor: the predecessor's
//! compiled code jumps into the successor's, and the Rust frame the block was
//! entered through is never unwound. That is direct block linking, the
//! technique every production translator uses — Bala, Duesterwald and
//! Banerjia's Dynamo (PLDI 2000) calls it *fragment linking*, and Smith and
//! Nair's *Virtual Machines* (2005) §2.6 sets it out as "translation chaining"
//! — and `ROADMAP.md` §9.1's second mechanism is only half done without it.
//!
//! What it removes is not the hash lookup. It is the **re-entry**: a
//! twenty-eight-field context, a thunk table, a six-register prologue and its
//! epilogue, and the dispatcher's own call into an engine, once per block.
//!
//! What it may **not** remove is everything else this loop does at a boundary,
//! and that is the whole design. [`Chain`] is where those checks moved, in the
//! order this loop makes them, and its documentation is the list. Two of them
//! are the ones a naive link gets wrong: a chain that never returns to Rust
//! cannot be preempted, so [`IrHost::spent`](rsemu_ir::IrHost::spent) and the
//! [`ExitFlag`] are asked at every linked boundary too; and a block a guest
//! store invalidated must not be jumped into, so stores are drained against
//! the cache *before* the successor is chosen.
//!
//! A link is refused — and the run comes back here — whenever the successor
//! needs something a chain may not do: lifting, compiling, or a longer
//! temporary frame. [`DispatchStats::linked`] counts the ones that were taken,
//! separately from [`DispatchStats::chained`], because the two were the same
//! number for as long as chaining meant only a lookup skipped.
//!
//! # A jump: the boundary a chain has crossed before
//!
//! A link still makes the step. It is a call from generated code into
//! [`Chain::step`], and everything in the list above happens in it; what it
//! saves is the unwinding around it. For most guests that is the right
//! place to stop, because the step is where a guest's own entry work is
//! charged. But a host whose entry work is *validation* rather than
//! accounting — source bytes compared, a mode bit read — makes the same
//! step to the same answer every time a call returns or a switch
//! dispatches, and an exit to a run-time target has more successors than a
//! block has patched exits ([`EXITS`](crate::EXITS)), so each of those is a
//! hash lookup as well.
//!
//! For a host that says so ([`FastMem::jumps`]), a backend keeps a small
//! direct-mapped table of the blocks the chain has stepped to, and a
//! block's exit reaches a leaf that asks the host one question
//! ([`FastMem::jump_key`]) and probes it; a hit enters the successor with no
//! step. What keeps that the same run is divided three ways — the host
//! answers for everything a step would have asked of it or of the
//! frontend, the chain for the block cache ([`Chain::take_stale`]) and its
//! own budget, the engine for its code — and `jit::jump`'s module docs are
//! the argument. [`Dispatcher::jumped`] counts them; every one is also a
//! linked block in [`DispatchStats`].
//!
//! # Why self-modifying code is reported rather than intercepted
//!
//! A guest store goes through [`IrHost::store`](rsemu_ir::IrHost::store),
//! which the dispatcher never sees, and putting the block cache behind a lock
//! so the store path could reach it would put a lock on the one path that
//! cannot afford one. So a host **accumulates** the guest-physical pages it
//! wrote ([`DirtyPages`] is a ready-made accumulator) and the dispatcher
//! drains them at each block boundary.
//!
//! Draining at a boundary rather than at the store is the granularity RISC-V
//! asks for, and now the *only* one available: the ISA requires a `FENCE.I`
//! between a store to instruction memory and executing it, so a store's effect
//! on **later** blocks is all it promises. That used to be belt and braces —
//! the lifter ended a block at its first access, so nothing after a store in
//! the same block existed to be modified — and superblocks spend the braces: a
//! trace runs to its end on the bytes it was lifted from, and a store it made
//! into its own page invalidates it for the *next* execution. A guest that
//! wants otherwise owes a `FENCE.I`. An x86 frontend needs the check *within*
//! a block — x86 makes coherent instruction caches architectural — and will
//! need a finer hook than this one; that is recorded here rather than
//! discovered later.
//!
//! # Two budgets, in two currencies
//!
//! [`Dispatcher::run`] takes a budget in **blocks**, which is the dispatcher's
//! own and bounds the loop. It is not the budget a CPU core has: a core is
//! handed a quantum in *ticks*, and until this paragraph existed the only way
//! to spend one safely was for a frontend to prove, at every boundary, that
//! the block it was about to enter could not overrun what was left — a block
//! runs to a terminator once started, so its **worst case** had to fit.
//!
//! Measured on `pc64` — nine hundred guest seconds of a 6.6 kernel — that
//! guard was 2.02% of all guest instructions, three times everything outside
//! the lifted subset put together, and it could not be tightened: admitted
//! blocks were bounded at a mean of 185 ticks and refused ones at 1 636
//! against a mean 827 left, so it is a small population of fat blocks and not
//! ordinary blocks caught in a tail.
//!
//! The second currency is therefore the host's.
//! [`IrHost::spent`](rsemu_ir::IrHost::spent) is asked here at each block
//! boundary and by the backends at each guest instruction boundary, and a
//! `true` stops the run with [`Stop::Spent`] — at an instruction boundary,
//! with the guest's state published, exactly where a core's own interpreter
//! would have stopped. A frontend can then admit a block it is not sure fits,
//! which is the whole of it: the guard stops refusing, and a block that
//! overruns leaves instead.
//!
//! The default answer is `false`, so a host that says nothing gets the
//! behaviour it had: a run bounded only by blocks — and that default costs
//! **0.29%** of host instructions, measured by callgrind over the same 120
//! guest seconds of `pc64`, which is the `test`/`jcc` `jit::x86` now emits
//! after each region's flush.
//!
//! What it buys, on the same board and the same nine hundred guest seconds the
//! table above profiled: **95.4% of guest instructions retiring inside a block
//! becomes 97.3%**, the interpreted remainder falls from 83.5 M to 49.1 M, and
//! the run goes from a median 89.4 s of wall clock to 76.3 s over three
//! interleaved reps. Under callgrind, on a 120-second window where the guard
//! is the only thing still refusing blocks, adopting it is **−9.4%** of host
//! instructions.
//!
//! Two things a host must get right before it may say `true`, both of which
//! were found by a guest that stopped booting rather than by a test:
//! [`IrHost::spent`](rsemu_ir::IrHost::spent) states them.
//!
//! # Safe points
//!
//! A [`Dispatcher`] carrying an [`ExitFlag`] tests it at each block boundary
//! and stops with [`Stop::Exit`]. That is §4.7's protocol exactly: a
//! generation counter plus a per-CPU flag checked at block boundaries, never a
//! signal, because wasm has none.
//!
//! A trace has *fewer* boundaries than the basic blocks it replaces, so the
//! delay before a raised flag is honoured is bounded by a frontend's own
//! instruction limit rather than by a basic block's length — sixty-four guest
//! instructions for the RISC-V frontend. That is the price of merging, it is
//! bounded, and it is checked by
//! `a_raised_exit_flag_stops_within_one_block_however_long_the_block_is`.

use alloc::vec::Vec;

use crate::cache::{BlockCache, BlockId, CacheStats};
use crate::fast::FastMem;
use crate::tlb::{Epoch, PAGE_MASK, PAGE_SIZE};
use rsemu_core::error::Result;
use rsemu_core::sched::ExitFlag;
use rsemu_ir::{Block, Fault, Interp, IrHost, Opcode, Outcome, RegSlot};

#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
use ::core::marker::PhantomData;

#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
use crate::cache::CodeRef;
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
use crate::host::{Engine, Linkage};
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
use rsemu_core::error::Error;

/// One freshly lifted block, and what the cache needs to know about it.
#[derive(Debug)]
pub struct Translation {
    /// The block.
    pub block: Block,
    /// The guest-**physical** page its bytes were read from.
    ///
    /// Physical, not virtual: a guest write is matched against this, and a
    /// write arrives at a physical address. A block never leaves the page it
    /// started on, so one page is the whole answer.
    pub page: u64,
    /// How many guest instructions the block covers.
    ///
    /// Zero means the frontend could not lift the instruction at the entry PC,
    /// and the dispatcher stops with [`Stop::Untranslatable`] rather than
    /// spinning on a block that cannot advance the PC.
    ///
    /// A **static** count, and not the one [`Run::insns`] reports: a
    /// superblock covers every instruction on the path it inlined, and a run
    /// that leaves through a side exit retires fewer of them. What retired is
    /// counted by [`Interp::boundaries`](rsemu_ir::Interp::boundaries).
    pub insns: usize,
}

/// What a frontend says when a block boundary is reached.
///
/// The answer to [`Frontend::enter`]. `Leave` is not an error and not a fault:
/// it is a guest whose *next* block should not run — the instruction at that
/// PC is outside the lifted subset, or the block's worst case does not fit
/// what is left of the caller's budget, or entering it trapped. The dispatcher
/// stops with [`Stop::Declined`], and what that means is the frontend's own
/// business; for a CPU core it means its own interpreter takes over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    /// Execute the block at this PC.
    Ready,
    /// Do not. Stop the run here, with the guest at this PC.
    Leave,
}

/// What a dispatcher needs from a guest.
///
/// Generic over the host, and *only* so that [`Frontend::enter`] can be handed
/// it. Entering a block is a hart action — it translates the entry fetch, it
/// may walk a page table, it charges for the walk and it can trap — and the
/// state all four of those need belongs to the [`IrHost`], not to the lifter.
/// Every other method ignores the parameter, which is why a frontend with
/// nothing to do at a boundary reads `impl<H> Frontend<H> for …`.
pub trait Frontend<H: ?Sized> {
    /// The counters this guest's translations are stale against.
    ///
    /// Read at **every** block boundary, not once per [`Dispatcher::run`], so
    /// a stop-the-world retopology is observed before the next block rather
    /// than after the chain that followed it. It is therefore on the hot path:
    /// answer it with an atomic load, not with a lock or a walk.
    fn epoch(&mut self) -> Epoch;

    /// Everything a block owes *before* it runs, on every execution.
    ///
    /// Called once per block iteration — including the chained ones, which is
    /// the whole reason it exists. A translated block skips its own entry
    /// fetch, but a guest whose fetch *translates* still owes that translation
    /// every time the block runs: a cached block that skipped it would cost
    /// fewer ticks than the uncached one it replaced, and the two engines
    /// would stop agreeing on the cycle counter (`ROADMAP.md` §0). Without a
    /// hook here a dispatcher can only be driven one block at a time, which is
    /// what gave up §9's second mechanism — `chained: 0` in every run of a
    /// real guest, on the one machine the JIT exists for.
    ///
    /// It runs **after** the budget and safe-point checks and **before**
    /// [`Frontend::key`], so a frontend may compute the key here out of what
    /// the entry resolved to. The RISC-V engine does exactly that: a block is
    /// keyed on the physical page its entry translation just produced.
    ///
    /// The default is [`Entry::Ready`]. A guest with nothing to do at a
    /// boundary says so by not implementing this.
    ///
    /// # Errors
    ///
    /// Whatever the frontend says. A dispatcher does not try to recover — an
    /// ordinary guest condition is [`Entry::Leave`] rather than an error.
    fn enter(&mut self, pc: u64, host: &mut H) -> Result<Entry> {
        let _ = (pc, host);
        Ok(Entry::Ready)
    }

    /// The rest of the cache key beside the guest PC — the value the frontend
    /// puts in [`Block::key`](rsemu_ir::Block::key).
    fn key(&mut self) -> u64;

    /// The slot a block leaves the guest PC in at its exit boundary.
    fn pc_slot(&self) -> RegSlot;

    /// Lift the block at `pc`.
    ///
    /// # Errors
    ///
    /// Whatever the frontend says. A dispatcher does not try to recover.
    fn translate(&mut self, pc: u64) -> Result<Translation>;
}

/// A host that reports which guest-physical pages its stores touched.
///
/// The self-modifying-code half of the contract. A host that cannot write
/// guest memory implements this as an empty method.
pub trait StoreLog {
    /// Hand over the pages stored to since the last call, and forget them.
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64));
}

/// A ready-made accumulator a host can embed to satisfy [`StoreLog`].
///
/// Records pages, not addresses, and de-duplicates against the most recent —
/// a guest memcpy walks one page for hundreds of stores, and a list with one
/// entry per store would be the expensive part of the mechanism.
#[derive(Debug, Clone, Default)]
pub struct DirtyPages {
    pages: Vec<u64>,
}

impl DirtyPages {
    /// An empty log.
    #[must_use]
    pub fn new() -> DirtyPages {
        DirtyPages::default()
    }

    /// Record a store of `len` bytes at guest-physical `phys`.
    #[inline]
    pub fn note(&mut self, phys: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = phys & !PAGE_MASK;
        let last = phys.saturating_add(len - 1) & !PAGE_MASK;
        let mut page = first;
        loop {
            if self.pages.last() != Some(&page) {
                self.pages.push(page);
            }
            if page >= last {
                break;
            }
            page = page.saturating_add(PAGE_SIZE);
        }
    }

    /// Whether anything has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
}

impl StoreLog for DirtyPages {
    #[inline]
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        // Said first, because it is the answer at most block boundaries: a
        // block that stored nothing has nothing to drain, and a `Drain` over
        // an empty vector is still a `Drain` — a struct built, a length
        // zeroed and a destructor run, once per block, to visit no pages.
        if self.pages.is_empty() {
            return;
        }
        for page in self.pages.drain(..) {
            sink(page);
        }
    }
}

/// Why a run stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stop {
    /// The block budget ran out. The guest is mid-flight and the PC is live.
    Budget,
    /// The **tick** budget ran out: [`IrHost::spent`](rsemu_ir::IrHost::spent)
    /// answered `true`, either at a block boundary or inside a block.
    ///
    /// A different currency from [`Stop::Budget`], and a different owner: the
    /// count of blocks is the dispatcher's, and the ticks are the host's, so
    /// only the host can say when they are gone. The guest is left at
    /// [`Run::pc`], which is a guest instruction boundary that has not
    /// started, and everything before it has retired.
    Spent,
    /// The safe-point flag was raised (`ROADMAP.md` §4.7).
    Exit,
    /// A guest access faulted. The guest's own fault path takes it from here.
    Fault(Fault),
    /// The block reached an op this backend does not implement.
    Unsupported {
        /// The op.
        op: Opcode,
        /// Its index in the block.
        at: usize,
    },
    /// The frontend could not lift the instruction at this PC, so the guest's
    /// own interpreter has to execute it.
    Untranslatable {
        /// The guest PC.
        pc: u64,
    },
    /// [`Frontend::enter`] answered [`Entry::Leave`]: the block at
    /// [`Run::pc`] was not entered, and why is the frontend's own business.
    Declined,
}

/// What a run did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    /// The guest PC to resume at.
    pub pc: u64,
    /// How many blocks executed.
    pub blocks: usize,
    /// How many guest instructions those blocks **retired**.
    ///
    /// Counted from the boundaries the backend actually passed, not summed
    /// from [`Translation::insns`]: a trace that leaves through a side exit
    /// retires fewer instructions than it covers, and a block that faulted
    /// retires everything before the faulting instruction and no more. A
    /// caller that steps an oracle this many times — the differential harness
    /// does — gets a wrong answer from the static number and a right one from
    /// this.
    pub insns: usize,
    /// Why it stopped.
    pub stop: Stop,
}

/// What a dispatcher has been asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatchStats {
    /// Blocks executed.
    pub blocks: u64,
    /// Blocks reached by following a patched exit.
    pub chained: u64,
    /// Blocks reached by a hash lookup.
    pub looked_up: u64,
    /// Blocks entered by a **direct link**: a jump from the predecessor's own
    /// compiled code, with no return to this loop at all.
    ///
    /// A subset of [`DispatchStats::chained`], and the one that says whether
    /// the patch reached generated code. A block is counted here only when
    /// everything a boundary owes was answered inside the chain — see
    /// [`Chain`](https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Chain.html) — so the difference between the two is exactly the population
    /// a link could not serve: a successor not yet compiled, one compiled in
    /// an older code-buffer generation, or one needing a longer temporary
    /// frame than the chain is standing on.
    pub linked: u64,
    /// Blocks translated.
    pub translated: u64,
    /// Blocks invalidated by a guest store.
    pub smc: u64,
    /// Times the epoch moved and the caches were resynchronised.
    pub resyncs: u64,
    /// Blocks executed as compiled host code rather than interpreted.
    ///
    /// The two engines are indistinguishable to the guest, so this is a
    /// statistic and never a behaviour — but a backend whose coverage is
    /// unmeasured is a backend whose coverage rots, which is why it is
    /// counted rather than assumed.
    pub compiled: u64,
    /// Of [`DispatchStats::linked`], the blocks that went back to their own
    /// entry without a call at all — a backend's direct self-link
    /// ([`FastMem::links`](crate::FastMem::links)).
    pub self_linked: u64,
}

/// A block boundary a chain got past and could not follow.
///
/// The reason this is not simply "go round the loop again": by the time a
/// chain gives up, [`Frontend::enter`] has already run for `pc` — it had to,
/// because [`Frontend::key`] is answered out of what the entry resolved to —
/// and on a guest whose fetch translates that is a page-table walk, charged in
/// ticks. Going round the top of the loop would charge it a second time, which
/// is the shape of bug `cpu::arm::a64::engine` documents at its own prologue.
/// So [`Dispatcher::run`] resumes *below* the boundary work with whatever the
/// chain already established.
#[derive(Debug, Clone, Copy)]
struct Resumed {
    /// The guest PC the entry work was done for.
    pc: u64,
    /// What [`Frontend::key`] answered there.
    key: u64,
    /// The predecessor a link would be patched from.
    from: Option<BlockId>,
    /// The block the cache held, and whether a patched exit found it.
    ///
    /// `None` means the cache had none and the loop must lift one. `Some`
    /// means the hit is counted and the predecessor patched already.
    found: Option<(BlockId, bool)>,
}

/// What executing one block — or a whole chain of them — did.
#[derive(Debug)]
struct Ran {
    /// The last block's outcome.
    outcome: Outcome,
    /// How many blocks executed.
    blocks: usize,
    /// What they retired.
    insns: usize,
    /// Whether the boundary after the last block has been dealt with here.
    ///
    /// True only for a chain: the drain, the epoch, the entry work and the
    /// lookup all happen inside generated code, and the loop must not do them
    /// again. `resumed` and `stopped` are what came of them.
    closed: bool,
    /// The boundary the chain stopped at, when it stopped at one it could not
    /// follow.
    resumed: Option<Resumed>,
    /// The chain ending the whole run, and where the guest is.
    stopped: Option<(Stop, u64)>,
}

/// The policy behind a direct link: what happens at a block boundary reached
/// **inside** generated code.
///
/// `ROADMAP.md` §9.1's second mechanism carried to its end. The block cache
/// has patched exits since it existed, but following one still meant returning
/// to Rust and entering the successor through `Dispatcher::execute` — a
/// context of twenty-eight fields, a thunk table, a prologue and an epilogue
/// per block, measured at ~490 host instructions against a mean block of 10.8
/// guest instructions on an AArch64 Linux boot. A link makes the successor a
/// jump from the predecessor's own code, and this type is everything that jump
/// may not skip.
///
/// # What a link must not break
///
/// Every one of these is a check [`Dispatcher::run`]'s loop makes at a block
/// boundary, and [`Chain::step`] makes them in the same order for the same
/// reasons:
///
/// * **The tick allowance.** [`IrHost::spent`] decides where a quantum ends,
///   and a chain that never returned to Rust could not be preempted. It is
///   asked here, at every boundary, exactly where the loop asks it.
/// * **The safe point.** A raised [`ExitFlag`] is honoured within one block
///   (see the module docs) — including a block reached by a link.
/// * **Invalidation.** A guest store is drained against the cache *before* the
///   successor is chosen, so a block a store invalidated is never jumped to;
///   and the epoch is read at every boundary, so a retopology flushes the
///   cache before the link that would otherwise have followed it.
/// * **Staleness.** A [`CodeRef`] from before a code-buffer reset names
///   whatever took its place, so a link is refused unless the reference
///   carries the generation the engine is serving.
/// * **Determinism.** Nothing above is skipped and nothing is reordered, so a
///   linked chain retires exactly what an unlinked one does: the same faults
///   at the same instructions, the same tick counts, the same oracle.
///
/// # What it may not do
///
/// **Translate, compile, or grow the temporary frame.** All three would run
/// while the engine is executing: compiling can reset the code buffer under
/// the code that called this, and growing the frame moves it out from under
/// the register holding its address. A successor needing any of them is not
/// linked to — the chain stops there, and the loop, which may do all three,
/// enters it the ordinary way.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[derive(Debug)]
pub struct Chain<'a, F: ?Sized, H: ?Sized> {
    cache: &'a mut BlockCache,
    front: &'a mut F,
    stats: &'a mut DispatchStats,
    exit: Option<&'a ExitFlag>,
    /// What the engine's code buffer looks like for as long as this runs.
    link: Linkage,
    /// The slot a block leaves the guest PC in.
    pc_slot: RegSlot,
    /// How many blocks the caller's budget still allows.
    remaining: usize,
    /// The block currently executing.
    id: BlockId,
    /// Blocks this chain executed.
    blocks: usize,
    /// What they retired.
    insns: usize,
    /// The boundary it could not follow.
    resumed: Option<Resumed>,
    /// The run it ended outright.
    stopped: Option<(Stop, u64)>,
    /// What [`Frontend::enter`] said, when it said an error.
    err: Option<Error>,
    /// The block the last [`Step::Go`] named, as the cache held it when that
    /// step returned. See [`Chain::entered`].
    entered: *const Block,
    /// Whether a step removed a block from the cache since
    /// [`Chain::take_stale`] last asked.
    stale: bool,
    /// Blocks entered through a backend's jump table
    /// ([`Dispatcher::jumped`]).
    jumps: &'a mut u64,
    _host: PhantomData<*mut H>,
}

/// What [`Chain::step`] answers.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Leave generated code. The [`Chain`] holds why.
    Leave,
    /// Jump to a successor's chain entry.
    Go {
        /// The block there.
        id: BlockId,
        /// Its compiled code.
        code: CodeRef,
        /// The host address of its chain entry.
        entry: u64,
    },
}

#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
impl<F, H> Chain<'_, F, H>
where
    F: Frontend<H> + ?Sized,
    H: IrHost + StoreLog + FastMem + ?Sized,
{
    /// The slot a block leaves the guest PC in, for the backend that has to
    /// read an `exit_tb`'s successor out of it.
    #[inline]
    #[must_use]
    pub fn pc_slot(&self) -> RegSlot {
        self.pc_slot
    }

    /// The block an id names, for the backend that has to point its context at
    /// one.
    #[inline]
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.cache.block(id)
    }

    /// How many more blocks the block now running may go back to its own
    /// entry without a [`Chain::step`] — a backend's direct self-link — or
    /// zero where it may not at all.
    ///
    /// A step at that block's exit would count the block against the
    /// caller's budget, ask the exit flag and the host, look the successor
    /// up and ask the frontend about it. The link is the step's answer when
    /// none of that can say no: the budget is what this returns, the host
    /// says so through [`FastMem::link_room`], the frontend through
    /// [`FastMem::links`], and the successor is the block itself. The exit
    /// flag is the one question a block cannot ask without a call, so a
    /// chain with one has no links.
    #[inline]
    #[must_use]
    pub fn link_budget(&self) -> u64 {
        if self.exit.is_some() {
            return 0;
        }
        // The block that is about to run is one more, as `step` counts it.
        self.remaining.saturating_sub(self.blocks + 1) as u64
    }

    /// Count `blocks` direct self-links of the block now running, which
    /// retired `insns` guest instructions between them, as the
    /// [`Chain::step`] each of them stood in for would have.
    #[inline]
    pub fn linked(&mut self, blocks: u64, insns: u64) {
        let blocks = usize::try_from(blocks).unwrap_or(usize::MAX);
        self.stats.blocks += blocks as u64;
        self.stats.chained += blocks as u64;
        self.stats.compiled += blocks as u64;
        self.stats.linked += blocks as u64;
        self.stats.self_linked += blocks as u64;
        self.blocks = self.blocks.saturating_add(blocks);
        self.insns = self
            .insns
            .saturating_add(usize::try_from(insns).unwrap_or(usize::MAX));
    }

    /// Count `blocks` entered through a backend's jump table since the last
    /// [`Chain::step`], the last of them `id`, which is the block now
    /// running; the blocks left that way retired `insns` guest instructions
    /// between them. Each is counted as the step it stood in for would have
    /// counted it: a block reached by a link.
    ///
    /// The backend calls this ahead of the next [`Chain::step`], which has
    /// to know which block it is closing.
    #[inline]
    pub fn jumped(&mut self, blocks: u64, insns: u64, id: BlockId) {
        *self.jumps += blocks;
        self.stats.blocks += blocks;
        self.stats.chained += blocks;
        self.stats.compiled += blocks;
        self.stats.linked += blocks;
        self.blocks = self
            .blocks
            .saturating_add(usize::try_from(blocks).unwrap_or(usize::MAX));
        self.insns = self
            .insns
            .saturating_add(usize::try_from(insns).unwrap_or(usize::MAX));
        self.id = id;
    }

    /// Whether a [`Chain::step`] has removed blocks from the cache since
    /// this was last asked — a guest store into translated code, or an
    /// epoch that moved. A backend that remembers blocks by address
    /// forgets them when this says so.
    #[inline]
    pub fn take_stale(&mut self) -> bool {
        ::core::mem::take(&mut self.stale)
    }

    /// The block the last [`Step::Go`] named, where the cache holds it.
    ///
    /// [`Chain::block`] with the visit to the slot already made:
    /// [`Chain::step`] had the block in hand when it decided to go there, and
    /// a backend that asks again pays for a second bounds test, vacancy test
    /// and stamp compare to be told what the step already knew.
    ///
    /// A raw pointer because the borrow it came from ended with the step.
    /// It names a live [`Block`] from the moment a step answers
    /// [`Step::Go`] until the next call to [`Chain::step`] — nothing else
    /// reaches the cache while a chain is running, a step never inserts, and
    /// the only thing that removes a block is the drain at the top of the
    /// *next* step. Null before the first `Go`, and stale — not to be read —
    /// after any step that answered [`Step::Leave`].
    #[inline]
    #[must_use]
    pub fn entered(&self) -> *const Block {
        self.entered
    }

    /// One block boundary, reached inside generated code.
    ///
    /// `next` is where the guest is going, or `None` when the block did not
    /// reach a terminator — a fault, or the tick allowance — and `retired` is
    /// what that block retired. Answers with the successor to jump to, or
    /// [`Step::Leave`].
    ///
    /// This is [`Dispatcher::run`]'s loop body from *"guest stores land before
    /// the next block is chosen"* through the link patch, **moved**: the same
    /// work in the same order, which is the point. See the type's docs.
    pub fn step(&mut self, next: Option<u64>, retired: usize, host: &mut H) -> Step {
        self.stats.blocks += 1;
        self.blocks += 1;
        self.insns += retired;

        // Guest stores land before the next block is chosen, so a block
        // invalidated by one is never served afterwards — and never jumped to,
        // which is the same rule one level down.
        let cache = &mut *self.cache;
        let mut hit = 0usize;
        host.drain_dirty(&mut |page| hit += cache.note_write(page, 1));
        // A block that wrote into its own page is gone, and the id that named
        // it may already have been reused, so it cannot be a link's
        // predecessor.
        //
        // Asked only when the drain removed something, because that is the
        // only time the answer can be *no*. The block this chain is standing
        // on was resident when it was entered — `Engine::run_chained` and the
        // `Step::Go` arm below both had it in hand — and between there and
        // here the only code that ran was the block's own, which cannot reach
        // the cache. So with nothing invalidated it is resident still, and
        // looking it up to be told so was a visit to the slot per block for a
        // question a store into translated code is the one thing that changes.
        // A flush is the other way a block goes, and that clears `from`
        // itself, below.
        //
        // A local, and not a field of the chain. It is decided afresh at the
        // top of every step and read by nothing outside one, so as a field it
        // was three stores here and a reload after `Frontend::enter` — a call
        // the compiler has to assume can reach anything behind a pointer —
        // to carry a value from one statement of this function to another.
        let mut from = if hit == 0 {
            Some(self.id)
        } else {
            self.stats.smc += hit as u64;
            self.stale = true;
            self.cache.block(self.id).is_some().then_some(self.id)
        };

        let Some(pc) = next else {
            return Step::Leave;
        };
        if self.blocks >= self.remaining {
            self.stopped = Some((Stop::Budget, pc));
            return Step::Leave;
        }
        if self.exit.is_some_and(ExitFlag::raised) {
            self.stopped = Some((Stop::Exit, pc));
            return Step::Leave;
        }
        if host.spent() {
            self.stopped = Some((Stop::Spent, pc));
            return Step::Leave;
        }
        if self.cache.sync(self.front.epoch()) {
            self.stats.resyncs += 1;
            self.stale = true;
            from = None;
        }
        match self.front.enter(pc, host) {
            Ok(Entry::Ready) => {}
            Ok(Entry::Leave) => {
                self.stopped = Some((Stop::Declined, pc));
                return Step::Leave;
            }
            Err(e) => {
                // Not a guest condition, so it ends the run — but it ends it
                // through the caller, which is the only place a `Result` can
                // be returned from once the loop is inside generated code.
                self.err = Some(e);
                self.stopped = Some((Stop::Declined, pc));
                return Step::Leave;
            }
        }
        let key = self.front.key();
        // The patched exit first, and everything the link needs from the
        // block behind it in the same visit to its slot
        // ([`BlockCache::follow_resident`]). A miss falls back to the hash
        // lookup and patches the predecessor, exactly as the loop does.
        let (id, chained) = if let Some(f) = from
            && let Some((id, block, code)) = self.cache.follow_resident(f, pc, key)
        {
            self.stats.chained += 1;
            if let Some(code) = code
                && code.generation == self.link.generation
                && block.temp_count() <= self.link.temps
            {
                self.stats.compiled += 1;
                self.stats.linked += 1;
                self.id = id;
                self.entered = ::core::ptr::from_ref(block);
                return Step::Go {
                    id,
                    code,
                    entry: self.link.base.wrapping_add(code.chain),
                };
            }
            (id, true)
        } else if let Some(id) = self.cache.lookup(pc, key) {
            self.stats.looked_up += 1;
            if let Some(f) = from {
                self.cache.link(f, pc, id);
            }
            // Compiled, in the generation this engine is serving — a
            // reference from before a code-buffer reset names whatever took
            // its place, and the engine cannot be asked, because it is
            // running. And short enough for the frame every block of a chain
            // shares, which cannot be grown from here: growing it moves it,
            // and the running code holds its address in a register.
            //
            // Spelled as `if`s rather than as a chain of `Option` combinators
            // because a closure that captures `self` is not inlined into a
            // thunk generated code enters through a function pointer: as
            // `Option::filter` this cost 27 host instructions per block entry
            // on an AArch64 Linux boot, against the compares it is. The arm
            // above makes the same three tests for the same three reasons.
            if let Some((block, Some(code))) = self.cache.resident(id)
                && code.generation == self.link.generation
                && block.temp_count() <= self.link.temps
            {
                self.stats.compiled += 1;
                self.stats.linked += 1;
                self.id = id;
                self.entered = ::core::ptr::from_ref(block);
                return Step::Go {
                    id,
                    code,
                    entry: self.link.base.wrapping_add(code.chain),
                };
            }
            (id, false)
        } else {
            // Nothing cached: lifting is the loop's job, not this one's.
            self.resumed = Some(Resumed {
                pc,
                key,
                from,
                found: None,
            });
            return Step::Leave;
        };
        self.resumed = Some(Resumed {
            pc,
            key,
            from,
            found: Some((id, chained)),
        });
        Step::Leave
    }
}

/// The loop that keeps a guest inside translated code.
#[derive(Debug)]
pub struct Dispatcher {
    cache: BlockCache,
    interp: Interp,
    /// The host code generator, when there is one and it has been given.
    ///
    /// `None` is the whole of the portable path: every block is interpreted,
    /// which is what `no_std`, wasm and any host without a backend do.
    #[cfg(any(
        all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    backend: Option<Engine>,
    /// The WebAssembly code generator, when one has been given.
    ///
    /// A second `Option` rather than a variant of the first, because the two
    /// are not the same kind of thing: a native backend exists only where its
    /// host does, and this one exists wherever the feature is on. They are
    /// still **alternatives** — see [`Dispatcher::with_wasm`], which clears
    /// the other — because a [`CodeRef`](crate::CodeRef) means something
    /// different to each and the block cache holds one per block.
    #[cfg(feature = "jit-wasm")]
    wasm: Option<crate::wasm::Engine>,
    exit: Option<ExitFlag>,
    stats: DispatchStats,
    /// Blocks entered through a backend's jump table. Beside
    /// [`DispatchStats`] rather than in it: every one of them is counted
    /// there too, as the linked block it is.
    jumps: u64,
}

impl Dispatcher {
    /// A dispatcher over a default-sized cache.
    #[must_use]
    pub fn new() -> Dispatcher {
        Dispatcher::with_cache(BlockCache::new())
    }

    /// A dispatcher over `cache`.
    #[must_use]
    pub fn with_cache(cache: BlockCache) -> Dispatcher {
        Dispatcher {
            cache,
            interp: Interp::new(),
            #[cfg(any(
                all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
                all(
                    feature = "jit-arm64",
                    any(target_os = "linux", target_os = "macos"),
                    target_arch = "aarch64"
                )
            ))]
            backend: None,
            #[cfg(feature = "jit-wasm")]
            wasm: None,
            exit: None,
            stats: DispatchStats::default(),
            jumps: 0,
        }
    }

    /// Compile blocks on their first execution instead of after
    /// [`crate::cache::TIER_UP`] of them — see [`BlockCache::eager`]. For
    /// tests that assert on the compiled path.
    #[must_use]
    pub fn eager(mut self) -> Dispatcher {
        self.cache = self.cache.eager();
        self
    }

    /// The same dispatcher, compiling blocks with `engine` where it can.
    ///
    /// A block the engine refuses runs on [`Interp`](rsemu_ir::Interp), and
    /// the two are indistinguishable to the guest — same registers, same
    /// memory, same faults, same ticks, in the same order — which is the claim
    /// both differential harnesses check. So this is a speed knob and never a
    /// semantic one.
    #[cfg(any(
        all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "jit-x86", feature = "jit-arm64"))))]
    #[must_use]
    pub fn with_backend(mut self, engine: Engine) -> Dispatcher {
        self.backend = Some(engine);
        // What the last backend would not take says nothing about this one.
        self.cache.forget_refusals();
        self
    }

    /// The host code generator, if this dispatcher has one.
    #[cfg(any(
        all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
        all(
            feature = "jit-arm64",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "jit-x86", feature = "jit-arm64"))))]
    #[inline]
    #[must_use]
    pub fn backend(&self) -> Option<&Engine> {
        self.backend.as_ref()
    }

    /// The same dispatcher, compiling blocks to WebAssembly with `engine`.
    ///
    /// An alternative to [`Dispatcher::with_backend`](https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Dispatcher.html#method.with_backend) and not an addition:
    /// a block's [`CodeRef`](crate::CodeRef) is stored once in the block
    /// cache and means something different to each backend, so attaching this
    /// one **clears** a native one that was already there rather than leaving
    /// two readers of the same handle. A caller that wants a native backend
    /// should not have asked for this one.
    ///
    /// A block the engine refuses runs on [`Interp`](rsemu_ir::Interp), and
    /// the two are indistinguishable to the guest — same registers, same
    /// memory, same faults, same ticks, in the same order — which is the claim
    /// `tests/riscv_virt_engines.rs` checks across all four engines.
    #[cfg(feature = "jit-wasm")]
    #[cfg_attr(docsrs, doc(cfg(feature = "jit-wasm")))]
    #[must_use]
    pub fn with_wasm(mut self, engine: crate::wasm::Engine) -> Dispatcher {
        #[cfg(any(
            all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        {
            self.backend = None;
        }
        self.wasm = Some(engine);
        // What the last backend would not take says nothing about this one.
        self.cache.forget_refusals();
        self
    }

    /// The WebAssembly code generator, if this dispatcher has one.
    #[cfg(feature = "jit-wasm")]
    #[cfg_attr(docsrs, doc(cfg(feature = "jit-wasm")))]
    #[inline]
    #[must_use]
    pub fn wasm(&self) -> Option<&crate::wasm::Engine> {
        self.wasm.as_ref()
    }

    /// The same dispatcher, unwinding when `flag` is raised.
    #[must_use]
    pub fn with_exit_flag(mut self, flag: ExitFlag) -> Dispatcher {
        self.exit = Some(flag);
        self
    }

    /// The block cache, for statistics and for a caller that invalidates.
    #[inline]
    #[must_use]
    pub fn cache(&self) -> &BlockCache {
        &self.cache
    }

    /// The block cache, mutably.
    #[inline]
    pub fn cache_mut(&mut self) -> &mut BlockCache {
        &mut self.cache
    }

    /// What this dispatcher has been asked to do.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> DispatchStats {
        self.stats
    }

    /// Of [`DispatchStats::linked`], the blocks entered with no
    /// [`Chain::step`](https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Chain.html)
    /// at all: a backend's jump table, for a host that answers
    /// [`FastMem::jumps`].
    #[inline]
    #[must_use]
    pub fn jumped(&self) -> u64 {
        self.jumps
    }

    /// The cache's own statistics.
    #[inline]
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Run at most `budget` blocks from `pc`.
    ///
    /// And at most as many ticks as the host says it has:
    /// [`IrHost::spent`](rsemu_ir::IrHost::spent) ends the run with
    /// [`Stop::Spent`], at a block boundary here or at a guest instruction
    /// boundary inside a block. A run always executes at least one block and a
    /// block always retires at least one guest instruction, whatever that
    /// method says — see the module docs for why that is not a rounding error
    /// but the property a core's two engines agree through.
    ///
    /// # Errors
    ///
    /// Whatever [`Frontend::translate`] or
    /// [`Interp::run`](rsemu_ir::Interp::run) said. Neither is recoverable
    /// here: a frontend that cannot lift says so with `insns == 0`, and a
    /// backend error is a malformed block.
    ///
    /// # Panics
    ///
    /// Never: every block reached through the cache is one this run inserted
    /// or found, and both are checked.
    pub fn run<F, H>(
        &mut self,
        front: &mut F,
        host: &mut H,
        mut pc: u64,
        budget: usize,
    ) -> Result<Run>
    where
        F: Frontend<H> + ?Sized,
        H: IrHost + StoreLog + FastMem,
    {
        let pc_slot = front.pc_slot();
        let mut from: Option<BlockId> = None;
        let mut blocks = 0usize;
        let mut insns = 0usize;
        // Set when a chain stopped at a boundary it had already done the entry
        // work for. See [`Resumed`]: going round the top of the loop would
        // charge that work twice.
        let mut resumed: Option<Resumed> = None;

        let stop = loop {
            // The cache key for this boundary, and — when a chain resolved it
            // already — the block it found.
            let (key, mut ready) = match resumed.take() {
                Some(r) => {
                    pc = r.pc;
                    from = r.from;
                    (r.key, r.found)
                }
                None => {
                    if blocks >= budget {
                        break Stop::Budget;
                    }
                    if self.exit.as_ref().is_some_and(ExitFlag::raised) {
                        break Stop::Exit;
                    }
                    // The tick budget, at a block boundary. Skipped for the
                    // first block of a run, and that is the same rule
                    // [`Interp`](rsemu_ir::Interp) applies to the first
                    // boundary of a block: a caller whose own interpreter
                    // always retires one guest instruction per call must not
                    // be handed a run that retired none, or the two stop
                    // agreeing about how far a quantum got. So a run executes
                    // at least one block, a block retires at least one
                    // instruction, and after that the host decides.
                    if blocks > 0 && host.spent() {
                        break Stop::Spent;
                    }
                    // Per block, not per run. A guest store can remap an
                    // address space, a store ends its block, and a chained
                    // successor would otherwise be served out of a cache
                    // lifted through the topology that store replaced — a
                    // window that did not exist while a run was one block
                    // long. The predecessor goes with it: a flush retires
                    // every id, so following a link from before one would
                    // reach whatever took the slot.
                    if self.cache.sync(front.epoch()) {
                        self.stats.resyncs += 1;
                        from = None;
                    }
                    // What this block owes before it exists as far as this
                    // loop is concerned: the entry translation, and whatever
                    // else the guest decides at a boundary. It is inside the
                    // loop rather than before it because a *chained* successor
                    // owes exactly the same thing, and a dispatcher that only
                    // charged the first block would make a chain cheaper than
                    // the blocks it replaced.
                    if front.enter(pc, host)? == Entry::Leave {
                        break Stop::Declined;
                    }
                    (front.key(), None)
                }
            };
            // A chain that already looked this up also already counted the hit
            // and patched the predecessor, so neither happens twice.
            let patched = ready.is_some();
            let (id, chained) = match ready.take() {
                Some(found) => found,
                None => match from.and_then(|f| self.cache.follow(f, pc, key)) {
                    Some(id) => (id, true),
                    None => match self.cache.lookup(pc, key) {
                        Some(id) => {
                            self.stats.looked_up += 1;
                            (id, false)
                        }
                        None => {
                            let t = front.translate(pc)?;
                            self.stats.translated += 1;
                            if t.insns == 0 {
                                break Stop::Untranslatable { pc };
                            }
                            (self.cache.insert(pc, key, t.page, t.insns, t.block), false)
                        }
                    },
                },
            };
            if patched {
            } else if chained {
                self.stats.chained += 1;
            } else if let Some(f) = from {
                // The patch. Next time this predecessor exits to this PC it
                // reaches the successor with no lookup at all.
                self.cache.link(f, pc, id);
            }

            // Compiled if there is a backend and it takes this block, and
            // interpreted otherwise. The two are indistinguishable to the
            // guest, including in cycle accounting, so `retired` is read off
            // whichever ran rather than off a fixed engine — a run that read
            // the wrong one would tell an oracle to step the wrong number of
            // times, which is the bug the retired count exists to avoid.
            //
            // And it may be more than one block: a compiled block whose
            // successor is compiled too jumps straight to it, and everything
            // this loop does at a boundary is done by [`Chain::step`] instead.
            let ran = self.execute(front, id, host, pc_slot, budget - blocks)?;
            blocks += ran.blocks;
            insns += ran.insns;

            if let Some(r) = ran.resumed {
                resumed = Some(r);
                continue;
            }
            if let Some((stop, at)) = ran.stopped {
                pc = at;
                break stop;
            }
            if !ran.closed {
                self.stats.blocks += 1;
                // Guest stores land before the next block is chosen, so a
                // block invalidated by one is never served afterwards.
                let cache = &mut self.cache;
                let mut hit = 0usize;
                host.drain_dirty(&mut |page| hit += cache.note_write(page, 1));
                self.stats.smc += hit as u64;
                let survived = self.cache.block(id).is_some();
                match ran.outcome {
                    Outcome::Exit => pc = host.read_slot(pc_slot) as u64,
                    Outcome::Goto { pc: next } | Outcome::Lookup { pc: next } => pc = next,
                    // The block left part-way through, at a guest instruction
                    // boundary it published its state at. The chain ends here
                    // whatever the block budget still allows: the ticks are
                    // gone, and the next block would spend ticks the caller
                    // does not have.
                    //
                    // **The one mutation survivor of this change**, and it is
                    // stated rather than tested away. Deleting the `break`
                    // leaves every test passing, because the loop then goes
                    // round once, reads the epoch, and stops at the top with
                    // the same `Stop::Spent` at the same PC —
                    // `Frontend::enter` is never reached, so nothing is
                    // charged and nothing is translated. The two are
                    // equivalent *exactly while*
                    // [`IrHost::spent`](rsemu_ir::IrHost::spent)'s
                    // monotonicity holds, which is the contract that method
                    // states and cannot check. This break is what makes the
                    // equivalence not matter.
                    Outcome::Spent { pc: at } => {
                        pc = at;
                        break Stop::Spent;
                    }
                    Outcome::Fault(f) => break Stop::Fault(f),
                    Outcome::Unsupported { op, at } => break Stop::Unsupported { op, at },
                }
                // A block that wrote into its own page is gone, and the id
                // that named it may already have been reused, so it cannot be
                // the predecessor of the next link.
                from = survived.then_some(id);
                continue;
            }

            // A chain whose last block did not reach a terminator. Its own
            // outcome is the answer, and the boundary work is already done.
            match ran.outcome {
                Outcome::Spent { pc: at } => {
                    pc = at;
                    break Stop::Spent;
                }
                Outcome::Fault(f) => break Stop::Fault(f),
                Outcome::Unsupported { op, at } => break Stop::Unsupported { op, at },
                // Unreachable: a chain that reached a terminator either
                // followed it or recorded why it could not, both of which are
                // handled above. Stopping is the conservative answer, and the
                // guest is at a boundary either way.
                Outcome::Exit => {
                    pc = host.read_slot(pc_slot) as u64;
                    break Stop::Budget;
                }
                Outcome::Goto { pc: next } | Outcome::Lookup { pc: next } => {
                    pc = next;
                    break Stop::Budget;
                }
            }
        };

        Ok(Run {
            pc,
            blocks,
            insns,
            stop,
        })
    }

    /// Execute the block `id` names — and everything a link takes it on to —
    /// and say what happened.
    ///
    /// The one place that chooses an engine. A backend that takes the block
    /// runs it; anything else — no backend, a refusal, a code handle that a
    /// buffer reset invalidated — interprets, which is `ROADMAP.md` §9's
    /// *"degrades in speed rather than failing to run"* applied one level down,
    /// to a block rather than to a host.
    ///
    /// A compiled block is entered through `Engine::run_chained`, so it may
    /// jump straight on to a compiled successor without unwinding. What that
    /// costs here is the [`Chain`] it has to build; what it costs the caller is
    /// that the boundary after the last block may already have been dealt with
    /// — see [`Ran::closed`].
    fn execute<F, H>(
        &mut self,
        front: &mut F,
        id: BlockId,
        host: &mut H,
        pc_slot: RegSlot,
        remaining: usize,
    ) -> Result<Ran>
    where
        F: Frontend<H> + ?Sized,
        H: IrHost + StoreLog + FastMem,
    {
        #[cfg(any(
            all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        {
            // Destructured, because compiling reads the block out of the cache
            // while the engine is borrowed mutably, and the two are different
            // fields of the same struct.
            let Dispatcher {
                cache,
                backend,
                stats,
                exit,
                jumps,
                ..
            } = self;
            if let Some(engine) = backend.as_mut() {
                // Not hot yet: interpret this run. A block executed once — an
                // unpacker's freshly written payload, say — costs far more to
                // compile than to interpret, and nothing will run that
                // machine code again.
                let live_code = cache.code(id).filter(|c| engine.is_live(*c));
                let compile_now = live_code.is_none() && !cache.refused(id) && cache.hot(id);
                let temps = cache
                    .block(id)
                    .expect("a block just found or just inserted is resident")
                    .temp_count();
                let mut refused = false;
                let code = match live_code {
                    Some(code) => Some(code),
                    // Asked once already, and the answer is a property of the
                    // block.
                    None if !compile_now => None,
                    None => {
                        // For the host this block is about to run against:
                        // one that keeps its slots in an array is compiled
                        // code that reads them there. The answer is a
                        // property of the host's *type* in every engine in
                        // the tree, so it does not move between two compiles
                        // — and where it somehow did, the backend declines to
                        // enter the block rather than misread it.
                        engine.set_slots(if host.slot_plan().is_some() {
                            crate::host::Slots::InPlace
                        } else {
                            crate::host::Slots::Called
                        });
                        // And for how it lets an exit leave them: a host that
                        // promises a slot write is a store into its array is
                        // compiled exits that make the store themselves,
                        // rather than a call per guest register the block
                        // wrote — and, where it answers `FastMem::links`,
                        // a block that is a whole loop goes round without
                        // one. Both backends take both.
                        engine.set_exits(match host.slot_store_plan() {
                            Some(plan) => crate::host::Exits::Stored {
                                slots: u32::try_from(plan.len).unwrap_or(u32::MAX),
                            },
                            None => crate::host::Exits::Published,
                        });
                        engine.set_links(host.links());
                        engine.set_defer_loads(host.defers_loads());
                        // And where it counts its ticks, for a flush made in
                        // the block's own code. Offsets from this host, which
                        // is the one the block is about to run against.
                        let cells = host.tick_plan().and_then(|p| p.cells(&*host));
                        engine.set_ticks(cells);
                        #[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
                        {
                            let base = (&raw const *host).cast::<u8>() as usize;
                            let off_of = |ptr: *mut u64| -> Option<i32> {
                                i32::try_from((ptr.cast::<u8>() as usize).checked_sub(base)?).ok()
                            };
                            let fl = host
                                .fast_load_plan()
                                .and_then(|(clocks, ptr)| Some((clocks, off_of(ptr)?)));
                            engine.set_fast_load(fl);
                            let fs = host.fast_store_plan().and_then(
                                |(clocks, bl, vp, tg)| {
                                    Some((clocks, off_of(bl)?, off_of(vp)?, off_of(tg)?))
                                },
                            );
                            engine.set_fast_store(fs);
                        }
                        let block = cache
                            .block(id)
                            .expect("a block just found or just inserted is resident");
                        match engine.compile(block) {
                            Ok(code) => Some(code),
                            // A refusal is not an error — the block is
                            // interpreted — but it *is* recorded against the
                            // block, because a compile attempt is tens of
                            // thousands of host instructions and an op the
                            // backend does not lower is refused identically
                            // every time. A full code buffer is the one
                            // answer that is about the buffer rather than the
                            // block, so that one is asked again.
                            Err(refusal) => {
                                refused = !matches!(refusal, crate::host::Refusal::CodeBufferFull);
                                None
                            }
                        }
                    }
                };
                if refused {
                    cache.set_refused(id);
                }
                if let Some(code) = code {
                    cache.set_code(id, code);
                    // The temporary frame the whole chain shares, grown here
                    // because this is the last point at which growing it is
                    // safe: from a boundary inside generated code it would
                    // move out from under the register holding its address.
                    engine.reserve_temps(temps);
                    let mut chain = Chain {
                        link: engine.linkage(),
                        cache,
                        front,
                        stats,
                        exit: exit.as_ref(),
                        pc_slot,
                        remaining: remaining.max(1),
                        id,
                        blocks: 0,
                        insns: 0,
                        resumed: None,
                        stopped: None,
                        err: None,
                        entered: ::core::ptr::null(),
                        stale: false,
                        jumps,
                        _host: PhantomData,
                    };
                    if let Some(outcome) = engine.run_chained(id, code, host, &mut chain) {
                        // This block; `Chain::step` counts each one a link
                        // took it on to.
                        chain.stats.compiled += 1;
                        let Chain {
                            blocks,
                            insns,
                            resumed,
                            stopped,
                            err,
                            ..
                        } = chain;
                        let outcome = outcome?;
                        if let Some(e) = err {
                            return Err(e);
                        }
                        return Ok(Ran {
                            outcome,
                            blocks,
                            insns,
                            closed: true,
                            resumed,
                            stopped,
                        });
                    }
                }
            }
        }
        #[cfg(feature = "jit-wasm")]
        {
            // The wasm backend has no chain and no link: an instantiated
            // module's branches cannot be patched, so every exit returns here
            // (`ROADMAP.md` §11.4). That makes this arm a drop-in for the
            // interpreter below rather than a second copy of the one above —
            // one block, one outcome, `closed: false`.
            let Dispatcher {
                cache, wasm, stats, ..
            } = self;
            if let Some(engine) = wasm.as_mut() {
                let mut refused = false;
                let code = {
                    let block = cache
                        .block(id)
                        .expect("a block just found or just inserted is resident");
                    match cache.code(id).filter(|c| engine.is_live(*c)) {
                        Some(code) => Some(code),
                        None if cache.refused(id) => None,
                        // Recorded against the block, as the native arm above
                        // records it and for the same reason. Every refusal
                        // this backend has is a property of the block — it
                        // has no code buffer to fill — so every one is kept.
                        None => {
                            let code = engine.compile(block).ok();
                            refused = code.is_none();
                            code
                        }
                    }
                };
                if refused {
                    cache.set_refused(id);
                }
                if let Some(code) = code {
                    cache.set_code(id, code);
                    let block = cache.block(id).expect("still resident");
                    if let Some(outcome) = engine.run(block, code, host) {
                        stats.compiled += 1;
                        return Ok(Ran {
                            outcome: outcome?,
                            blocks: 1,
                            insns: engine.boundaries().saturating_sub(1) as usize,
                            closed: false,
                            resumed: None,
                            stopped: None,
                        });
                    }
                }
            }
        }
        #[cfg(not(any(
            all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        )))]
        // No native backend on this target, so nothing chains and nothing
        // links: these three describe a chain and there is none to describe.
        let _ = (&*front, pc_slot, remaining);
        let block = self
            .cache
            .block(id)
            .expect("a block just found or just inserted is resident");
        let outcome = self.interp.run(block, host)?;
        Ok(Ran {
            outcome,
            blocks: 1,
            insns: self.interp.boundaries().saturating_sub(1) as usize,
            closed: false,
            resumed: None,
            stopped: None,
        })
    }
}

impl Default for Dispatcher {
    fn default() -> Dispatcher {
        Dispatcher::new()
    }
}

#[cfg(test)]
mod tests;
