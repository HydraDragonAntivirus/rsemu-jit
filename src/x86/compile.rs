//! The code generator: one [`Block`] in, one function's worth of x86-64 out.
//!
//! Safe Rust. It produces a `Vec<u8>` and a table of [`MemOp`] descriptors;
//! [`buf`](super::buf) is what makes those bytes executable and
//! [`rt`](super::rt) is what enters them.
//!
//! # The machine this compiles to
//!
//! **Temporaries live where [`linear_scan`](rsemu_ir::linear_scan) puts them**, which is
//! `ROADMAP.md` §9's pipeline finished: *"register allocation (linear scan) →
//! host backend"*. A temporary with a host register is read and written there
//! and never touches memory; one the allocator could not place keeps its slot
//! in the `u64` frame the [`Ctx`](super::rt::Ctx) points at, and is loaded and
//! stored exactly as the whole backend used to work. [`Regs::Frame`] switches
//! the allocator off and is that earlier backend, kept runnable as the control
//! every differential and both benchmarks compare against.
//!
//! ## Precise state at a fault, which is where the allocator gets interesting
//!
//! §9: *"when a load faults halfway through a translated block, the guest must
//! observe exactly the architectural state its ISA specifies"*, and the design
//! it names for that is a side table keyed by host code offset, so the runtime
//! can materialize architectural state from wherever the allocator left it.
//!
//! **This backend does not need one, and the reason is a measurement rather
//! than a preference.** A temporary an [`InsnStart`](rsemu_ir::InsnStart)
//! names is *written through*: it goes to its host register and to its frame
//! slot, once, at its definition, and stays right for the rest of the block
//! because the IR is SSA. The exception path then reads the frame exactly as
//! it always did — `rt`'s `publish` is unchanged — and reconstructs the same
//! state the interpreter would have had. Everything the boundaries do **not**
//! name is dead the moment its last reader has run, and never reaches memory
//! at all.
//!
//! The alternative was tried on paper and is worse *here*, which is the part
//! worth writing down. A side table lets the write-through go, but only if the
//! value is still in a register when the fault happens — so every temporary a
//! boundary names has to stay live until the boundary's extent ends, not until
//! its last reader. On `cpu::riscv::lift` a boundary's live map names **every
//! shadowed guest register**: a trace of the benchmark's `alu-loop` has 85
//! temporaries, 57 of them named at some boundary, over three callee-saved
//! host registers. Extending 57 intervals to overlap would spill all but three
//! of them, which is the write-through's cost paid as a spill plus a reload.
//! The table becomes the right trade when a frontend names few registers per
//! boundary or a host has thirty-two of them; it is not this frontend on this
//! host, and [`Allocation::frame_backed`] is where the decision is stated.
//!
//! ## Deferred bookkeeping, which is where the guest instructions went
//!
//! A lifted RV64I trace is mostly bookkeeping: 130 of its 215 IR instructions
//! were call sites, because every guest instruction is an
//! [`Opcode::INSN_START`] and an [`Opcode::CHARGE`] and both used to be a
//! thunk call with a fistful of context stores around it. Neither emits a
//! single byte now. They are **replayed** instead, by
//! [`rt`](super::rt)'s `flush_thunk` — one call per *region* — and a region is
//! usually the whole block.
//!
//! What makes a static range the right answer is a property of the block
//! rather than an assumption about it. A flush is emitted ahead of every
//! instruction whose lowering can let the host observe anything — a load, a
//! store, a slot read, a fence — ahead of every terminator, ahead of every
//! [`Opcode::BRCOND`], and ahead of every instruction a `brcond` targets. Each
//! of those also **starts** a region. So no branch and no branch target lies
//! strictly inside a region, every path that reaches a flush entered its
//! region at the top, and the events in `[region, here)` are exactly the ones
//! that ran. A branch lands *after* the flush at its target — that is
//! what `Compiler::starts` records — so the taken path arrives with nothing
//! pending and the fall-through arrives having replayed the range the branch
//! skipped.
//!
//! **A slot read is the one of those that can stop being one.** Against a
//! host that keeps its guest state in an array and says so
//! ([`FastMem::slot_plan`](crate::FastMem::slot_plan)), a block is
//! compiled under [`Slots::InPlace`] and a read that cannot publish is two
//! `mov`s out of that array: no call, so nothing for the host to observe, so
//! no flush ahead of it and no region ended at it. `reads_in_place` is the
//! condition and the argument. Measured on the two Linux boots in
//! `benches/`, the read thunk was 4.7% and 5.2% of all host instructions and
//! is gone from both profiles; the whole runs fell 5.6% and 5.8%.
//!
//! Nothing is reordered, and nothing is batched for a host that has not asked
//! for it (`rt`'s module docs say which hosts have, and what they promised):
//! the replay makes the same
//! calls, with the same arguments, in the same order `ir::Interp` makes them,
//! and it writes the same context fields — [`Ctx::ticks`](super::rt::Ctx),
//! `retired`, `boundaries`, `boundary_pc`, `mark`, `committed`, `published`.
//! A fault therefore still reports the interpreter's exact tick count: the
//! faulting access is a call site, so its region was replayed *before* the
//! access was attempted, and `retired` is the charged count as of the last
//! boundary the run actually passed.
//!
//! The three things generated code still writes itself are `committed`, which
//! a store and a volatile load set after their flush, and the two counters
//! `fast_hits` and `fast_writes`. That is the whole of a guest instruction's
//! per-instruction cost now: nothing.
//!
//! A fourth is per *exit* rather than per instruction, and only against a
//! host that asked for it: under [`Exits::Stored`] a terminator stores its
//! boundary's live mapping into the host's own slot array and sets
//! `published`, which is `rt`'s `publish` emitted where it would have been
//! called. `Compiler::publish_exit` has the three conditions under which the
//! boundary is known well enough to do that, and what happens otherwise —
//! the call, exactly as before.
//!
//! ### Direct self-links
//!
//! A block that leaves through [`Opcode::GOTO_TB`] to its own entry — a loop
//! that is one block — can go round again without leaving generated code:
//! [`compile_linked`], for a host that answers
//! [`FastMem::links`](crate::FastMem::links). Every round otherwise
//! costs the exit's flush (the host is handed the round's run) and the chain
//! thunk (the dispatcher's step at the boundary), and when the block reaches
//! nothing else in the host, every one of those calls only says *yes, go
//! round*. The link asks once and counts instead:
//!
//! * **Which blocks.** The terminator is a `goto_tb` naming the entry, the
//!   exit stores its boundary itself ([`Exits::Stored`]), and nothing in the
//!   block reaches the host — no access, no slot read by a call, no helper,
//!   no fence, no `brcond` but the one below — so the exit's flush is the
//!   block's only call,
//!   over every event it has, with a summary. Between two rounds, then,
//!   generated code touches only the temporary frame, the slot array and the
//!   context.
//! * **What is asked.** At the end of a round, ahead of the exit's flush,
//!   [`off::LINK_ROOM`] is compared with what one round charges. It starts
//!   each chained entry unasked, and the first round asks
//!   ([`Vtable::link`](super::rt::Vtable::link)): the chain's block budget,
//!   and [`FastMem::link_room`](crate::FastMem::link_room), the host's
//!   headroom with nothing pending at an entry. More room than the round
//!   charges means the round's run would have been taken whole and the
//!   allowance is not spent at the boundary it goes back through — the two
//!   questions the flush and the step would have asked — and the budget
//!   means the step would not have ended the chain on its count.
//! * **What is owed.** A round taken this way adds one to [`off::OWED`] and
//!   [`off::LINKED`] and jumps back to the chain entry, having stored the
//!   exit boundary as the exit would; the per-block context fields are left
//!   as entry made them, since no flush ran. When a round's link is not
//!   taken, the block hands the host every owed run first, in order
//!   ([`Vtable::hand_over`](super::rt::Vtable::hand_over)), then flushes and
//!   leaves as it always did; the chain thunk counts the owed steps before it
//!   makes its own. What the host is handed is therefore exactly what the
//!   rounds' flushes would have handed it, later — and nothing reached it in
//!   between, which is the second half of what `links` promises.
//!
//! * **A conditional back edge.** A loop that ends `subs; bne` to its own
//!   start lifts as its body, a `brcond` that jumps over the taken side when
//!   the loop does not go round, and the taken side ending in the `goto_tb`
//!   (the fall-through carries on after it). That block has two flushes on
//!   the round's path, the `brcond`'s over the body and the exit's over the
//!   taken side, so the `brcond`'s is **moved onto both of its edges**: on
//!   the taken side it is made after the link was not taken, ahead of the
//!   exit's; on the other, in a pad the branch lands on, which hands over
//!   what is owed, flushes and jumps where the branch would have landed.
//!   Nothing between the branch and either new place calls anything, so the
//!   replay still runs before anything the host could observe, and the
//!   allocator, told of a call ahead of the `brcond`, has kept everything
//!   live across it out of the volatile registers already. A round then owes
//!   the host two stretches, the body's and the exit's, both summarised, and
//!   is handed over as both; its room test is against what the two charge.
//!
//! The exit flag is the one question a round cannot answer without a call,
//! so a chain with one has no links ([`Chain::link_budget`](crate::dispatch::Chain::link_budget)).
//!
//! ### Loads that do not leave
//!
//! An access is a region boundary because its slow path calls the host, and
//! so a load the inlined probe serves used to pay a flush ahead of it and a
//! call after it ([`vt::FAST_TICK`]) for one tick. For a host that answers
//! [`FastMem::defers_loads`](crate::FastMem::defers_loads) — one for
//! which a hit's tick, its position published and its stop asked are nothing
//! but that tick, which the host keeps true near its own deadlines — such a
//! load is no boundary ([`compile_deferring`]): its tick is a
//! [`Event::Charge`] of one in its place in the region's events, which the
//! region's flush replays with the rest, and a hit makes no call at all.
//! Nothing a load does on a hit can be observed but its value, so a flush
//! that later stops at a boundary ahead of it abandons it as it abandons any
//! temporary.
//!
//! A miss takes the host's path, and the region's events have to be where
//! they would have been: the slow path replays the region up to the access's
//! charge ([`Vtable::flush_to`](super::rt::Vtable::flush_to)), leaves if that
//! replay stops, makes the access through the host — which charges its own
//! tick — and marks the region's flush to start past the charge
//! ([`Ctx::resume`](super::rt::Ctx::resume)). A multiple load that faults
//! part-way needs to know which of its words generated code served, which a
//! hit records in [`Ctx::fast_loaded`](super::rt::Ctx::fast_loaded) by its
//! place in the instruction, and the run hands to the host
//! ([`FastMem::fast_loads`](crate::FastMem::fast_loads)).
//!
//! ### A flush that does not leave
//!
//! What is left of the bookkeeping is the flush itself: a call at every
//! access, every branch and its target, and every exit. For a host that
//! answers [`IrHost::headroom`](rsemu_ir::IrHost::headroom) nearly all of
//! them take the range whole — `flush_thunk` compares the headroom with the
//! summary's `need`, writes seven context fields from the summary, and calls
//! [`IrHost::stretch`](rsemu_ir::IrHost::stretch) — which is fifty-odd host
//! instructions to add a constant to a counter. On a guest whose blocks are
//! three instructions long with a conditional branch in most of them, that
//! was an eighth of everything executed.
//!
//! A host for which a stretch *is* that addition can say where its counter
//! is ([`FastMem::tick_plan`](crate::FastMem::tick_plan)), and the block
//! then makes the whole-range path in its own code ([`compile_ticking`],
//! `Compiler::flush_in_place`): the headroom compared, the count advanced,
//! the same seven fields written, every value but the headroom an immediate
//! since the summary is known here. A range with no summary is the call it
//! was; a range with one whose host is short of room, or which a deferred
//! load's miss has part replayed, branches to that same call out of line,
//! and the thunk asks all of it again. So which ranges are taken whole, what
//! a walked range tells the host and where a block leaves are decided where
//! they always were, by the same comparisons on the same numbers.
//!
//! The cells are named by their offset from the host, which generated code
//! already holds ([`off::HOST`]), so code compiled this way is run only
//! against a host whose cells are at those offsets
//! ([`Compiled::ticks_in_place`]; `rt::Engine` checks it at every entry).
//!
//! ### The flush answers, and generated code has to listen
//!
//! One thing has been added back, and it is per *region* rather than per guest
//! instruction: a flush returns whether
//! [`IrHost::spent`](rsemu_ir::IrHost::spent) stopped the replay at a
//! boundary, and `Compiler::flush` follows the call with a `test` and a
//! `jcc` to a pad that leaves with `status::SPENT`. That is what lets a caller
//! hand a block a tick budget it might not fit instead of refusing it one it
//! probably would have — `jit::dispatch`'s "Two budgets, in two currencies" —
//! and the whole of what it costs is **0.24%** of host instructions, measured
//! by callgrind over 120 guest seconds of `pc64`. It is emitted only after a
//! flush that could answer non-zero; see `Plan::can_stop`.
//!
//! ### What `benches/x86_dispatch.rs` says about it, and why it is not that
//!
//! `load-heavy` — a flush at nearly every guest instruction — loses **15%**
//! of its `+allocated` column to this, reproducibly, across three interleaved
//! reps. It is worth writing down what that is *not*, because the obvious
//! reading is wrong twice over.
//!
//! Callgrind puts the whole benchmark at 136 711 887 302 instructions before
//! this change and 136 699 086 843 after — **flat**. And the earlier version
//! of this code, which emitted the check after *every* flush and therefore
//! executes strictly more instructions than what shipped, benches `load-heavy`
//! at 92 Mi/s where what shipped gets 83. Fewer instructions, slower row.
//!
//! So the row is measuring where its loop's bytes landed, not what they do:
//! this backend emits no alignment padding, so nine bytes added to one block
//! move every later block in the buffer, and a small hot loop that crosses a
//! fetch-window or uop-cache boundary loses far more than the bytes cost. The
//! number that answers "what does this cost" is the one taken on a real guest
//! where compiled execution dominates, and that number is 0.24%.
//!
//! What the replay may throw away when it stops is the rest of its region, and
//! that is sound for the reason the region exists: no call site lies inside
//! one, so the instructions between the boundary it stopped at and the flush
//! point wrote nothing but temporaries the block is now abandoning. The
//! pending boundary's own live temporaries are not among them — a temporary is
//! defined once — which is the same fact the fault path already rests on.
//!
//! ### What it costs, which is in the allocator
//!
//! A flush is a call in the *gap* ahead of an instruction, so a value whose
//! **last use** is that instruction's operand — a branch condition, a load's
//! address — needs a callee-saved register where rule 2's "strictly between"
//! deliberately let it keep a volatile one, and there are three of those.
//!
//! `benches/jit_dispatch.rs` never pays it: RV64I traces gained 1.11–1.50×,
//! and the allocator's own margin over [`Regs::Frame`] went **up**, because
//! the bookkeeping it used to be measured through is gone. Where it could
//! bite is `benches/x86_dispatch.rs`'s `branchy` and `load-heavy`, which put a
//! `brcond` or an access at nearly every guest instruction. Measured twice
//! against the same baseline, those two came out at 0.94–0.95× and at
//! 1.02–1.07×, which is the machine's spread rather than a number: call them
//! flat, and note that `alu-loop`, `memcpy` and `chain` gained 1.06–1.26× in
//! both runs. The mechanism is real even where the measurement is not, so it
//! is written down rather than assumed away.
//!
//! Moving a `brcond`'s flush onto the branch's **taken edge**, as an
//! out-of-line pad, would take the gap call off the condition's interval and
//! is the obvious next thing to try. It is not obviously a win, which is why
//! it is a measurement and not a patch: in a superblock the taken edge is the
//! one that stays in the trace, so the pad would land on the hot path.
//!
//! Values are held **canonically masked to their type**, exactly as
//! `ir::Interp` holds them: an `i32` temporary never carries bits above 32 and
//! an `i1` never carries bits above 1. Every op therefore assumes canonical
//! inputs and masks its own output exactly once, which is the same contract
//! the oracle keeps and the reason the two can be compared value for value.
//!
//! # The register assignment
//!
//! | register | holds |
//! | --- | --- |
//! | `rbx` | the [`Ctx`](super::rt::Ctx) |
//! | `r12` | the temporary frame |
//! | `r14` | the thunk table |
//! | `rax` `rcx` `rdx` `rsi` `rdi` | scratch |
//! | `rbp` `r13` `r15` | allocated to intervals that cross a call |
//! | `r8` `r9` `r10` `r11` | allocated to intervals that do not |
//!
//! The three pinned ones are callee-saved, so a thunk call cannot lose them.
//! `r15` used to hold the TLB's load set for the whole block and `r13` used to
//! be the scratch that survived a call; both now go to the allocator, because
//! three callee-saved registers instead of one is the difference between an
//! allocation that can hold a guest register across a boundary and one that
//! cannot. What that cost is written down where it is paid: the inlined probe
//! reloads its set from the context, and parks a value across the call that
//! follows it — the loaded word across `note_fast_load`, the guest address
//! across `note_fast_store`.
//!
//! Seven registers is the ceiling, and it is worth knowing why it is so low.
//! Generated code still calls into the host at every `get_slot`, on every
//! access, and at each region's flush, so anything that outlives one of those
//! needs a callee-saved register, and System V has six of which two are
//! already the context and the frame. The ceiling has not moved; what moved is
//! how many calls a block has, which the deferred bookkeeping cut from two per
//! guest instruction to roughly one per block.
//!
//! # Constants
//!
//! The IR has no immediate operands: a guest `addi` is a `mov` of the
//! immediate into a temporary and an `add` of two temporaries, and a flag is a
//! `setcond` against a temporary holding zero. Lowered literally, every one of
//! those is a host register for the constant and a `mov` to fill it, and a
//! frontend that shares one zero across a block (`cpu::arm::a64::lift` does)
//! holds a register for the length of the block — across every call in it,
//! which means one of the three saved ones.
//!
//! So a temporary whose only definition is a `mov` of an immediate is *known*
//! (`constants`), and two things follow:
//!
//! * **A reader that has an immediate form takes it** — the right-hand side of
//!   `add`/`sub`/`and`/`or`/`xor` and of every comparison where the value fits
//!   a sign-extended `imm32`, and the amount of every shift and rotate. A
//!   constant shift amount is the one that matters most: whether it is in
//!   range is known at compile time, so the compare and the two branches
//!   described under "Out-of-range shifts" below are not emitted at all.
//! * **A constant no boundary names has no home.** It is offered to
//!   [`linear_scan_except`], takes no register and no frame slot, and emits
//!   nothing where it is defined; a reader with no immediate form loads it
//!   into the scratch register it would have copied it into anyway.
//!
//! A constant an [`InsnStart`](rsemu_ir::InsnStart) names is architectural
//! state — a guest `li` — and keeps a home like any other temporary; its
//! readers still take the immediate. Under [`Regs::Frame`] nothing is absent,
//! and the immediate forms are used all the same.
//!
//! Measured by callgrind over `benches/a64_linux_boot.rs`'s default span
//! (154 233 793 guest instructions, the same 14 267 494 blocks before and
//! after): host instructions executed **inside generated code** went from
//! 3 450 994 429 to 3 115 622 058, **−9.7%**, and the whole boot from
//! 37 772 092 408 to 37 453 968 085, −0.84% — the second number is small
//! because generated code is a tenth of that profile, and it is the honest
//! one. Compiling got 21% dearer per block (`compile_with`'s own instructions,
//! 130.7 M to 158.6 M over 8 885 blocks) and that is inside the total.
//!
//! # Out-of-range shifts
//!
//! [`Opcode::SHL`], [`Opcode::SHR`] and [`Opcode::SAR`] are undefined in the
//! IR when the amount reaches the type's width, and `ir::Interp` — the oracle
//! — deliberately takes the *mathematical* answer rather than the
//! mask-the-count behaviour x86-64 gives for free, so that a frontend which
//! forgot its guard diverges instead of being quietly rescued. This backend
//! therefore emits the compare and the branch rather than taking the free
//! behaviour: agreeing with the oracle is the requirement, and "the host does
//! it differently for nothing" is precisely the divergence the interpreter's
//! choice exists to expose.
//!
//! # Baseline instructions only
//!
//! No `popcnt`, no `lzcnt`, no `tzcnt`, no BMI — see [`emit`](super::emit).
//! Population count is the SWAR sequence and the zero counts are `BSR`/`BSF`
//! with an explicit zero case, so the generated code runs on any x86-64.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::PAGE_MASK;
use crate::TickCells;
use crate::tlb::FastSet;
use rsemu_core::value::Width;
use rsemu_ir::{
    Allocation, Block, CallSites, Cond, Home, Inst, Liveness, MemOp, MemSpace, Opcode, RegBanks,
    Sign, Temp, Type, bitfield_parts, linear_scan_except,
};

use super::emit::{Alu, Asm, Cc, Fixup, Reg, Shift};
use super::rt::{Event, off, status, vt};

/// Why a block was not compiled.
///
/// Never an error: the IR interpreter is always the fallback
/// (`ROADMAP.md` §9, "Backends"), so a refusal costs speed on that block and
/// nothing else. Every variant names something specific, because "the JIT did
/// not take it" with no reason attached is how a backend's coverage silently
/// rots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// An opcode this backend does not lower. See [`compiles`].
    Op(Opcode),
    /// A type this backend does not hold in a host register: anything wider
    /// than 64 bits, and both float types — tier-1 floating point is a helper
    /// call, and helper calls are refused too.
    Type(Type),
    /// The block is shaped in a way the compiler will not take: a branch that
    /// is not forward, a missing terminator, an operand count that does not
    /// match the op, a bitfield outside its type.
    Shape(&'static str),
    /// The code buffer had no room, even after being reset.
    CodeBufferFull,
}

impl ::core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        match self {
            Refusal::Op(op) => write!(f, "no lowering for `{op}`"),
            Refusal::Type(ty) => write!(f, "no host register holds an `{ty}`"),
            Refusal::Shape(what) => write!(f, "{what}"),
            Refusal::CodeBufferFull => f.write_str("the code buffer is full"),
        }
    }
}

/// Whether this backend lowers `op`.
///
/// The union of what the RISC-V, x86 and A64 frontends emit, plus the
/// neighbours that cost nothing once their family is in. What is *not* here,
/// and why:
///
/// * **The atomics** — a guest atomic has to reach the host's atomic, and
///   `IrHost::rmw` is the seam that does it. Inlining one means deciding the
///   host memory model in generated code, which is `ROADMAP.md` §9.1's sixth
///   mechanism and not this one. [`Opcode::FENCE`] used to sit here with
///   them and no longer does: a fence carries no address, no value and no
///   result, so there is nothing about it for a seam to decide — see its
///   lowering.
/// * **`call_helper` that is not pure** — arbitrary Rust, and a barrier for
///   the register mapping (`ir`'s decision 4), which would owe a flush, a
///   publish and a commit ahead of it; nothing emits one. A **pure** one
///   ([`HELPER_PURE`](rsemu_ir::HELPER_PURE)) is compiled — `compiles`
///   answers for the opcode, and the lowering refuses the other kind — as a
///   call that is no region boundary: `cpu::arm::v7m::lift`'s soft-float and
///   DSP arithmetic.
/// * **`phi`** — cannot be executed as defined, in this backend or the
///   interpreter (`ir`'s "Known gaps").
/// * **`addc`/`subb`, `mulhsu`** — no frontend in the tree emits one.
///   Lowering an op nothing exercises would mean shipping untested code
///   generation, which is worse than shipping none: the differential harnesses
///   cannot reach it. `div` and `rem` were on this list until
///   `cpu::arm::v7m::lift` emitted them for `UDIV`/`SDIV`, and its `liftdiff`
///   is what reaches them now.
#[must_use]
pub fn compiles(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::MOV
            | Opcode::GET_SLOT
            | Opcode::EXT_S
            | Opcode::EXT_Z
            | Opcode::TRUNC
            | Opcode::BSWAP
            | Opcode::DEPOSIT
            | Opcode::EXTRACT
            | Opcode::ADD
            | Opcode::SUB
            | Opcode::MUL
            | Opcode::NEG
            | Opcode::MULU2
            | Opcode::MULS2
            | Opcode::DIV_S
            | Opcode::DIV_U
            | Opcode::REM_S
            | Opcode::REM_U
            | Opcode::AND
            | Opcode::OR
            | Opcode::XOR
            | Opcode::NOT
            | Opcode::ANDC
            | Opcode::SHL
            | Opcode::SHR
            | Opcode::SAR
            | Opcode::ROTL
            | Opcode::ROTR
            | Opcode::ROTLC
            | Opcode::ROTRC
            | Opcode::CLZ
            | Opcode::CTZ
            | Opcode::POPCOUNT
            | Opcode::SETCOND
            | Opcode::MOVCOND
            | Opcode::BRCOND
            | Opcode::LD
            | Opcode::ST
            | Opcode::FENCE
            | Opcode::GOTO_TB
            | Opcode::EXIT_TB
            | Opcode::LOOKUP_AND_GOTO
            | Opcode::CHARGE
            | Opcode::INSN_START
            | Opcode::CALL_HELPER
    )
}

/// One block's worth of host code, and the descriptors it points at.
///
/// The [`MemOp`] table is a `Box<[MemOp]>` whose element addresses are baked
/// into the code as immediates, so it must not move once compilation has
/// finished. A `Box`'s allocation does not move when the `Box` does, which is
/// why it is a box and not a `Vec` field — a `Vec` that were ever pushed to
/// would reallocate under the generated code.
#[derive(Debug)]
pub struct Compiled {
    code: Vec<u8>,
    /// Never read from Rust after compilation — and that is the point. Its
    /// element *addresses* are immediates in the code above, so what this
    /// field does is keep the allocation alive for as long as the code that
    /// points into it. Dropping it would leave the generated `mov rsi, imm64`
    /// naming freed memory.
    #[allow(dead_code)]
    mems: Box<[MemOp]>,
    /// The block's deferred bookkeeping, in instruction order.
    ///
    /// A `Box<[Event]>` for the same reason [`Compiled::mems`] is one: the
    /// runtime is handed a pointer into it and a range, and a `Vec` that were
    /// ever pushed to would move the allocation under a running block.
    events: Box<[Event]>,
    /// Where the register allocator put every temporary.
    ///
    /// Carried forward because the *runtime* needs it and cannot re-derive it:
    /// after a run, a temporary that lived only in a host register is gone,
    /// and reading its frame slot would hand back whatever the frame happens
    /// to hold there — nothing, since the frame is no longer cleared between
    /// blocks (`rt::Engine::run`). Every temporary a boundary names is
    /// [`frame_backed`](Allocation::frame_backed) by construction — that is
    /// what keeps `ROADMAP.md` §9's precise exceptions exact.
    alloc: Allocation,
    offset: u64,
    /// Where this block's **chain entry** sits, relative to its own first
    /// byte: immediately past the prologue.
    ///
    /// A block entered by a call runs the prologue and gets a host frame; a
    /// block entered by a *link* inherits the frame its predecessor is
    /// standing in, so it must start here instead. See
    /// [`Compiler::epilogue`]'s chain pad.
    chain: u64,
    /// Whether any slot read in this code is made in place.
    in_place: bool,
    /// One more than the highest slot any exit of this code stores for
    /// itself, or zero when none does. See [`Exits::Stored`].
    stored: u32,
    /// The host tick cells some flush of this code advances for itself, if
    /// any does. See [`Compiler::flush_in_place`].
    ticks: Option<TickCells>,
}

impl Compiled {
    /// How many of the host's slots, from zero, this code may write in place
    /// at an exit — so it may only be run against a host whose
    /// [`FastMem::slot_store_plan`](crate::FastMem::slot_store_plan)
    /// covers that many. Zero for code that publishes through the call.
    #[inline]
    #[must_use]
    pub fn stores_slots(&self) -> u32 {
        self.stored
    }

    /// The host tick cells this code advances for itself
    /// ([`FastMem::tick_plan`](crate::FastMem::tick_plan)), so it may only
    /// be run against a host whose cells are those. `None` for code that
    /// makes every flush through the call.
    #[inline]
    #[must_use]
    pub fn ticks_in_place(&self) -> Option<TickCells> {
        self.ticks
    }

    /// Whether this code reads a guest state slot out of the host's own
    /// array, and so may only be run against a host that published one.
    #[inline]
    #[must_use]
    pub fn reads_slots_in_place(&self) -> bool {
        self.in_place
    }

    /// The machine code.
    #[inline]
    #[must_use]
    pub fn code(&self) -> &[u8] {
        &self.code
    }

    /// Where it was placed in the code buffer.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Where its chain entry was placed in the code buffer.
    ///
    /// The address a linked predecessor jumps to. Absolute within the buffer,
    /// like [`Compiled::offset`], because that is the form the block cache
    /// carries and the chain thunk adds a base to.
    #[inline]
    #[must_use]
    pub fn chain_entry(&self) -> u64 {
        self.offset + self.chain
    }

    /// The bookkeeping a flush replays, which the runtime hands generated code
    /// a range into.
    #[inline]
    #[must_use]
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// The same block, recorded as living at `offset`.
    #[must_use]
    pub fn at(mut self, offset: u64) -> Compiled {
        self.offset = offset;
        // The code is copied into the buffer, and nothing reads it again.
        self.code = Vec::new();
        self
    }

    /// Where the allocator put `temp`.
    ///
    /// Exposed so that a test can check the *invariant* rather than only its
    /// consequences: a value that outlives a call and sits in a register the
    /// callee may destroy is wrong even on the runs where the callee happens
    /// not to destroy it, and that is not a property a differential can be
    /// relied on to show — see
    /// `no_value_that_outlives_a_call_is_left_where_a_call_can_destroy_it`.
    #[inline]
    #[must_use]
    pub fn home(&self, temp: Temp) -> Home {
        self.alloc.home(temp)
    }

    /// Whether this code writes `temp`'s value into the frame, which is the
    /// only place Rust can read it from after the run.
    #[inline]
    #[must_use]
    pub fn frame_backed(&self, temp: Temp) -> bool {
        self.alloc.frame_backed(temp)
    }

    /// How many temporaries the allocator kept in host registers.
    #[must_use]
    pub fn in_registers(&self) -> usize {
        self.alloc.in_registers()
    }

    /// How many descriptors it carries, for tests.
    #[cfg(test)]
    #[must_use]
    pub fn mem_count(&self) -> usize {
        self.mems.len()
    }
}

/// Where a compiled block keeps its temporaries.
///
/// A switch rather than a constant for two reasons, and neither is taste.
/// [`Regs::Frame`] is the **control** every differential in this backend runs
/// against — the same block, the same host, the same everything, with the
/// allocator switched off — which is what turns "the two engines agree" into
/// "the allocator did not change the answer". And it is the column
/// `benches/jit_dispatch.rs` and `benches/x86_dispatch.rs` compare against,
/// because a register allocator whose win is asserted rather than measured is
/// a register allocator nobody can tell has regressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Regs {
    /// Every temporary lives in the frame: the backend as it stood before the
    /// allocator, kept runnable.
    Frame,
    /// Linear scan over the block's live intervals — [`linear_scan`](rsemu_ir::linear_scan).
    #[default]
    Scan,
}

/// How a compiled block reads a guest state slot.
///
/// A property of the **host** a block will run against, decided before the
/// block is compiled, because it changes what the block *is*: a slot read
/// that is a call is a place the host can observe, so the bookkeeping pending
/// ahead of it has to be replayed first and nothing that outlives it may sit
/// in a register a call destroys. A slot read that is two `mov`s is neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Slots {
    /// Every [`Opcode::GET_SLOT`] calls
    /// [`IrHost::read_slot`](rsemu_ir::IrHost::read_slot). Always correct,
    /// and the only choice for a host with no
    /// [`FastMem::slot_plan`](crate::FastMem::slot_plan).
    #[default]
    Called,
    /// A read that cannot publish — see `Compiler::unbound` — loads the slot
    /// out of the array the host published, with no call and no flush ahead
    /// of it. Code compiled this way **must not be run against a host that
    /// publishes no array**; [`Engine`](super::rt::Engine) refuses to.
    InPlace,
}

/// How a compiled block materializes guest state when it is left through a
/// terminator.
///
/// A property of the **host**, like [`Slots`], and decided before the block
/// is compiled for the same reason: it changes what the block's exits *are*.
///
/// Leaving a block publishes the exit boundary's live mapping — every guest
/// register the block wrote is still in a temporary, and has to reach the
/// host before anything can look. `rt`'s `publish` does that in Rust, one
/// [`IrHost::write_slot`](rsemu_ir::IrHost::write_slot) per register, from a
/// loop over the boundary's record. Under [`Exits::Stored`] the block does it
/// itself, in the same order, with a load from the temporary frame and a
/// store into the host's array per register, and marks the boundary published
/// so the run-time's own publish finds nothing left to do.
///
/// Only an exit whose boundary is known where the code is emitted, and only
/// where every slot it names is one the host covered — see
/// `Compiler::publish_exit`. Every other way out of a block, and every other
/// exit, publishes through the call exactly as before: a fault, a spent
/// allowance, a terminator a branch lands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Exits {
    /// The run-time publishes, through the call. Always correct, and the only
    /// choice for a host with no
    /// [`FastMem::slot_store_plan`](crate::FastMem::slot_store_plan).
    #[default]
    Published,
    /// An exit stores its boundary's live mapping into the array the host
    /// published. Code compiled this way **must not be run against a host
    /// whose array is shorter than the slots it stores**;
    /// [`Engine`](super::rt::Engine) refuses to.
    Stored {
        /// How many slots, from zero, the host's promise covers —
        /// [`SlotStorePlan::len`](crate::SlotStorePlan::len). An exit
        /// naming a slot at or past this publishes through the call.
        slots: u32,
    },
}

/// Compile `block`, or say why not.
///
/// # Errors
///
/// [`Refusal`], naming the op, type or shape that stopped it.
pub fn compile(block: &Block) -> Result<Compiled, Refusal> {
    compile_with(block, Regs::default())
}

/// The same, with the register allocator switched.
///
/// # Errors
///
/// [`Refusal`], naming the op, type or shape that stopped it.
pub fn compile_with(block: &Block, regs: Regs) -> Result<Compiled, Refusal> {
    compile_for(block, regs, Slots::Called)
}

/// The same, for a host whose slots are read as `slots` says.
///
/// # Errors
///
/// [`Refusal`], naming the op, type or shape that stopped it.
pub fn compile_for(block: &Block, regs: Regs, slots: Slots) -> Result<Compiled, Refusal> {
    compile_under(block, regs, slots, Exits::Published)
}

/// The same, for a host whose slots are read as `slots` says and written at
/// an exit as `exits` says.
///
/// # Errors
///
/// [`Refusal`], naming the op, type or shape that stopped it.
pub fn compile_under(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
) -> Result<Compiled, Refusal> {
    compile_linked(block, regs, slots, exits, false)
}

/// [`compile_under`] for a host that answers
/// [`FastMem::links`](crate::FastMem::links) or not: with `links`, a
/// block that goes back to its own entry may do it without a call — see the
/// module docs' "Direct self-links".
///
/// # Errors
///
/// As [`compile`].
pub fn compile_linked(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
    links: bool,
) -> Result<Compiled, Refusal> {
    compile_deferring(block, regs, slots, exits, links, false)
}

/// [`compile_linked`] for a host that answers
/// [`FastMem::defers_loads`](crate::FastMem::defers_loads) or not: with
/// `defer`, a load the inlined probe serves leaves generated code not at all
/// — see the module docs' "Loads that do not leave".
///
/// # Errors
///
/// As [`compile`].
pub fn compile_deferring(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
    links: bool,
    defer: bool,
) -> Result<Compiled, Refusal> {
    compile_ticking(block, regs, slots, exits, links, defer, None)
}

/// [`compile_deferring`] for a host that published a
/// [`FastMem::tick_plan`](crate::FastMem::tick_plan) or not: with
/// `ticks`, a flush the host would be handed whole is made in the block's
/// own code — see the module docs' "A flush that does not leave".
///
/// # Errors
///
/// As [`compile`].
pub fn compile_ticking(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
    links: bool,
    defer: bool,
    ticks: Option<TickCells>,
) -> Result<Compiled, Refusal> {
    compile_ticking_fast_load(block, regs, slots, exits, links, defer, ticks, None)
}

/// [`compile_ticking`] with an optional inline fast-load plan
/// `(clocks, bus_locked_offset)`.
pub fn compile_ticking_fast_load(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
    links: bool,
    defer: bool,
    ticks: Option<TickCells>,
    fast_load: Option<(u64, i32)>,
) -> Result<Compiled, Refusal> {
    compile_ticking_fast(block, regs, slots, exits, links, defer, ticks, fast_load, None)
}

/// [`compile_ticking_fast_load`] with an optional inline fast-store 1-entry
/// page cache plan `(clocks, bus_locked_off, last_vpage_off, last_tag_off)`.
#[allow(clippy::too_many_arguments)]
pub fn compile_ticking_fast(
    block: &Block,
    regs: Regs,
    slots: Slots,
    exits: Exits,
    links: bool,
    defer: bool,
    ticks: Option<TickCells>,
    fast_load: Option<(u64, i32)>,
    fast_store: Option<(u64, i32, i32, i32)>,
) -> Result<Compiled, Refusal> {
    let mut compiler = Compiler::new(block, regs, slots, defer, fast_load.map_or(1, |(c, _)| c))?;
    compiler.exit_policy = exits;
    compiler.links = links;
    compiler.ticks = ticks;
    compiler.fast_load = fast_load;
    compiler.fast_store = fast_store;
    compiler.run()
}

/// The host registers a temporary may live in, by [`Reg`] number.
///
/// Three saved and four volatile out of sixteen, and the arithmetic is worth
/// stating because it is the whole ceiling on what the allocator can do here.
/// System V gives six callee-saved registers; `rbx` holds the context and
/// `r12` the frame, `r14` holds the thunk table because a call happens two or
/// three times per guest instruction and reloading it each time costs more
/// than the register is worth, and the remaining three are these. `rax`,
/// `rcx`, `rdx`, `rsi` and `rdi` stay fixed scratch: the lowerings for
/// `popcount`, `bswap`, `deposit` and the inlined TLB probe each need three or
/// four registers they may destroy, and `rcx` is the only register a variable
/// shift can take its count from.
pub(super) const SAVED: [u8; 3] = [Reg::Rbp as u8, Reg::R13 as u8, Reg::R15 as u8];

/// The registers a thunk call may destroy, which the allocator gives only to
/// intervals that do not span one.
pub(super) const VOLATILE: [u8; 4] = [Reg::R8 as u8, Reg::R9 as u8, Reg::R10 as u8, Reg::R11 as u8];

/// A register number back into a [`Reg`].
///
/// Only the numbers [`SAVED`] and [`VOLATILE`] contain can reach here, and an
/// allocation naming anything else is a bug in this file rather than in a
/// guest — so the fallback is `rax`, which every lowering already treats as
/// destroyed, rather than a panic in generated-code emission.
const fn reg_of(n: u8) -> Reg {
    match n {
        5 => Reg::Rbp,
        8 => Reg::R8,
        9 => Reg::R9,
        10 => Reg::R10,
        11 => Reg::R11,
        13 => Reg::R13,
        15 => Reg::R15,
        _ => Reg::Rax,
    }
}

/// Whether this backend's lowering of `op` calls into the host *after*
/// reading its operands and *before* writing its results.
///
/// One of the two inputs [`linear_scan`](rsemu_ir::linear_scan) cannot check for itself, so it is one
/// expression that can be read against the lowerings — and
/// `the_call_map_the_allocator_is_given_matches_what_the_lowerings_emit`
/// asserts it against the emitted bytes rather than against this list.
///
/// `charge` and `insn_start` are **not** here any more, and that is not an
/// omission: neither emits an instruction. Their call is the region's flush,
/// which is [`CallSites::before`] instead, because it runs ahead of the
/// instruction it is attached to rather than inside it.
///
/// [`Opcode::FENCE`] is not here either, and for the opposite reason: it
/// emits an instruction but not a *call*. It still starts a region — see
/// [`plan`] — so the allocator hears about it through the same
/// [`CallSites::before`] array.
const fn calls_inside(op: Opcode) -> bool {
    matches!(
        op,
        // Every access has a slow path with a call on it, whether or not the
        // fast path is taken at run time, and the fast path has its own call
        // to `note_fast_load`. A slot read is a call unless it is one
        // `reads_in_place` names, which every caller of this asks as well.
        // A pure helper is a call and nothing more.
        Opcode::LD | Opcode::ST | Opcode::GET_SLOT | Opcode::CALL_HELPER
    )
}

/// Whether `op`'s call is one the host can observe anything through, and so
/// a point [`plan`] ends a region at: every call [`calls_inside`] names but
/// a pure helper's, which the host answers from its operands alone. Only pure
/// helpers are compiled (`Compiler::helper`), so the opcode is the answer.
const fn observed_call(op: Opcode) -> bool {
    calls_inside(op) && !matches!(op, Opcode::CALL_HELPER)
}

/// The deferred bookkeeping of one block, and where each region of it is
/// replayed.
#[derive(Debug)]
struct Plan {
    /// Every [`Opcode::CHARGE`] and [`Opcode::INSN_START`] the block contains,
    /// in instruction order — the array [`Event`] documents.
    events: Vec<Event>,
    /// `at[i]` is the half-open range of [`Plan::events`] a flush emitted in
    /// the gap ahead of instruction `i` replays, and `None` when no flush is
    /// emitted there — the common case, because a region with nothing in it
    /// has nothing to replay.
    at: Vec<Option<(u32, u32)>>,
    /// For a load made with its bookkeeping deferred
    /// ([`Compiler::defer_loads`]): the range of the flush that will replay
    /// the region it is in, and where in that range its own one-tick charge
    /// is — `(lo, k)`. Its slow path replays `lo .. k` itself
    /// ([`Vtable::flush_to`](super::rt::Vtable::flush_to)), makes the
    /// access through the host, and leaves the region's flush to start at
    /// `k + 1`.
    access: Vec<Option<(u32, u32)>>,
}

impl Plan {
    /// Whether replaying `lo .. hi` can end the block.
    ///
    /// It can only where the range holds a boundary a run may *leave* at, and
    /// [`rt`](super::rt)'s `flush_thunk` leaves at no other kind of event and
    /// at no exit boundary. A flush over a range of nothing but charges is
    /// therefore known to answer zero, and the `test` and `jcc` after it are
    /// dead code in a block that is mostly this call.
    ///
    /// Both mutations of this predicate that make it *less* selective survive
    /// every test, and that is the shape of the thing rather than a hole:
    /// emitting a check that can never fire is correct and only slower, so
    /// nothing observable distinguishes it. What is not survivable is dropping
    /// a check that can — `a_compiled_block_leaves_at_exactly_the_boundary_the_interpreter_leaves_at`
    /// catches that immediately.
    fn can_stop(&self, lo: u32, hi: u32) -> bool {
        self.events[lo as usize..hi as usize]
            .iter()
            .any(|e| matches!(e, Event::Boundary { exit: false, .. }))
    }
}

/// Collect a block's bookkeeping and decide where to replay it.
///
/// See the module docs for why a static range is exactly what ran. The rule is
/// one pass: an instruction is a **region boundary** when it can let the host
/// observe something ([`observed_call`] or [`Opcode::FENCE`]), when it is a
/// terminator, when it is a `brcond`, or when a `brcond` targets it. At a
/// boundary the pending range is flushed if it holds anything, and a new
/// region starts at that instruction whether or not anything was flushed —
/// dropping an empty range loses nothing, and it is what keeps the two sides
/// of a branch agreeing about where their region began.
///
/// [`Opcode::FENCE`] is the one entry that is a region boundary without being
/// a *call* site, and it is [`calls_inside`]'s two arrays' worth of
/// difference: it emits no call, so the allocator hears about it only through
/// [`CallSites::before`], which is derived from [`Plan::at`] and therefore
/// picks it up for free. Two things go wrong without it, and both are the
/// same mistake — a fence executing out of order against the bookkeeping that
/// architecturally precedes it. `Ctx::committed` is written by the fence and
/// then *overwritten* by the replay of an [`Opcode::INSN_START`] that came
/// before it, so a `Retry` fault later in the same guest instruction would be
/// reported restartable when `Interp` reports it not; and the flush is where
/// a spent tick allowance unwinds a guest instruction, so a fence emitted
/// ahead of it would have been performed on behalf of an instruction that
/// never started.
///
/// # Errors
///
/// [`Refusal`] for a charge with no tick count or a boundary marker that
/// points at no record. Refused here rather than replayed as a charge of zero
/// or a boundary that never happens: the interpreter reports such a block as
/// an error, and the two engines have to agree about that too.
fn plan(
    block: &Block,
    in_place: &[bool],
    deferred: &[bool],
    load_clocks: u64,
) -> Result<Plan, Refusal> {
    let insts = block.insts();
    let n = insts.len();
    let mut target = vec![false; n];
    for inst in insts {
        if inst.op == Opcode::BRCOND
            && let Some(slot) = target.get_mut(inst.aux as usize)
        {
            *slot = true;
        }
    }
    let mut events: Vec<Event> = Vec::new();
    let mut at = vec![None; n];
    let mut access = vec![None; n];
    let mut region = 0u32;
    for (i, inst) in insts.iter().enumerate() {
        let op = inst.op;
        if deferred[i] {
            // Not a region boundary: the access's tick is an event of its
            // own, in its place, which the hit path leaves to the region's
            // flush and the slow path replays up to and skips.
            access[i] = Some(events.len() as u32);
            events.push(Event::Charge(load_clocks));
            continue;
        }
        // A slot read made in place is not a call and lets the host observe
        // nothing, so it is an ordinary instruction inside its region.
        if target[i]
            || (observed_call(op) && !in_place[i])
            || op == Opcode::FENCE
            || op == Opcode::BRCOND
            || op.is_terminator()
        {
            let here = events.len() as u32;
            if here > region {
                at[i] = Some((region, here));
            }
            region = here;
        }
        match op {
            Opcode::CHARGE => {
                let ticks = inst
                    .imm
                    .ok_or(Refusal::Shape("a charge needs a tick count"))?
                    .bits() as u64;
                // Fuse into the boundary just ahead of it where all three
                // hold, and emit an event of its own where they do not.
                //
                // * `ticks != 0`, so a `charge(0)` stays a call of its own and
                //   a host counting calls sees the same count.
                // * `events.len() > region`, so the last event was pushed
                //   *inside this region* and no flush point lies between the
                //   two. This is the condition a `brcond` targeting the charge
                //   breaks: the target starts a new region, `region` moves up
                //   to here, and the charge is then reachable by a path that
                //   never ran the boundary.
                // * that last event is a boundary whose slot is still free, so
                //   a second charge for one guest instruction stays a second
                //   call, in order, after the first.
                //
                // Nothing else in this file changes, `Plan::can_stop` least of
                // all: fusion removes charges and never a boundary, so the
                // ranges that can end a block are exactly the ranges that
                // could before.
                let open = events.len() > region as usize;
                match events.last_mut() {
                    Some(Event::Boundary { ticks: slot, .. })
                        if open && ticks != 0 && *slot == 0 =>
                    {
                        *slot = ticks;
                    }
                    _ => events.push(Event::Charge(ticks)),
                }
            }
            Opcode::INSN_START => {
                block
                    .marks()
                    .get(inst.aux as usize)
                    .ok_or(Refusal::Shape("the boundary marker points at no record"))?;
                events.push(Event::Boundary {
                    mark: inst.aux,
                    // Read here because the replay cannot: it is handed a
                    // range of events and never sees an instruction index.
                    // `ir::Interp` asks the same question of `insts[at + 1]`.
                    exit: insts.get(i + 1).is_some_and(|next| next.op.is_terminator()),
                    // Filled in by the charge that follows, if one does.
                    ticks: 0,
                });
            }
            _ => {}
        }
    }
    // One event per instruction at most, and `Compiler::new` has already
    // refused a block whose instruction count does not fit in an `i32`, so
    // every index a flush carries is a `u32` that fits.
    summarise(&events, at, access)
}

/// Put a one-event summary ahead of every flush range that can take one, and
/// move the ranges to match.
///
/// The second half of [`plan`], kept apart from the first because the first
/// is where the *meaning* of a range is decided and this only describes what
/// was decided. A range is summarised when [`summary`] can say, in sixteen
/// bits each, what replaying all of it would have charged; `flush_thunk` then
/// takes such a range in one step whenever the host has the headroom for it,
/// and walks it exactly as before when it has not. Either way the range
/// generated code names begins at the summary, so nothing but two numbers
/// changes in what is emitted.
///
/// # Errors
///
/// [`Refusal`] when the lengthened table no longer indexes in a `u32`, which
/// takes a block of over a billion instructions.
fn summarise(
    events: &[Event],
    mut at: Vec<Option<(u32, u32)>>,
    mut access: Vec<Option<u32>>,
) -> Result<Plan, Refusal> {
    let too_long = |_| Refusal::Shape("the block is too long");
    let mut out: Vec<Event> = Vec::with_capacity(events.len() + events.len() / 2);
    // Where each region's range went: `(old lo, old hi, new lo, shift)`.
    let mut moved: Vec<(usize, usize, u32, usize)> = Vec::new();
    // Ranges are handed out in instruction order and never overlap — each
    // starts where the one before it ended, or later — so one pass moves all
    // of them.
    let mut copied = 0usize;
    for slot in &mut at {
        let Some((lo, hi)) = *slot else { continue };
        let (lo, hi) = (lo as usize, hi as usize);
        out.extend_from_slice(&events[copied..lo]);
        let start = u32::try_from(out.len()).map_err(too_long)?;
        if let Some(head) = summary(&events[lo..hi]) {
            out.push(head);
        }
        moved.push((lo, hi, start, out.len() - lo));
        out.extend_from_slice(&events[lo..hi]);
        copied = hi;
        *slot = Some((start, u32::try_from(out.len()).map_err(too_long)?));
    }
    out.extend_from_slice(&events[copied..]);
    // A deferred access's charge, found in the range that replays it. One
    // that no flush replays cannot be: a region with an event in it is
    // flushed at its end. Refused rather than trusted if it ever were.
    let mut placed = vec![None; access.len()];
    for (slot, old) in placed.iter_mut().zip(access.iter_mut()) {
        let Some(k) = old.take() else { continue };
        let k = k as usize;
        let Some(&(_, _, lo, shift)) = moved.iter().find(|(a, b, ..)| *a <= k && k < *b) else {
            return Err(Refusal::Shape("a deferred access outside every flush"));
        };
        *slot = Some((lo, u32::try_from(k + shift).map_err(too_long)?));
    }
    Ok(Plan {
        events: out,
        at,
        access: placed,
    })
}

/// What replaying the whole of `range` charges, as the event that says so —
/// or `None` for a range that is replayed event by event only.
///
/// `None` for a range with no boundary in it (there is nothing to batch: the
/// replay is the charges), for one whose counts do not fit the summary's
/// sixteen bits, for one whose marks are not consecutive records — the
/// summary names the last and leaves the one before it to be found beside
/// it — and for one holding a `charge(0)`. The last is not
/// squeamishness: a `charge(0)` moves no tick and still sets
/// `Ctx::committed`, so "a charge followed the last boundary" would stop
/// being readable off the tick count, which is how the batched replay reads
/// it.
///
/// `need` counts **every** boundary a run may leave at, the block's first
/// among them, although the replay never asks at that one. That only ever
/// sends a range to the event loop that could have been batched — a block
/// entered with its allowance already gone — and never the reverse.
fn summary(range: &[Event]) -> Option<Event> {
    // Ticks charged by the events seen so far.
    let mut total = 0u16;
    let mut need = 0u16;
    let mut before = 0u16;
    let (mut count, mut last) = (0u16, 0u32);
    for event in range {
        match *event {
            Event::Charge(0) | Event::Head { .. } => return None,
            Event::Charge(ticks) => total = total.checked_add(u16::try_from(ticks).ok()?)?,
            Event::Boundary { mark, exit, ticks } => {
                if count != 0 && mark.checked_sub(1) != Some(last) {
                    return None;
                }
                if !exit {
                    need = total.checked_add(1)?;
                }
                before = total;
                last = mark;
                count = count.checked_add(1)?;
                total = total.checked_add(u16::try_from(ticks).ok()?)?;
            }
        }
    }
    (count != 0).then_some(Event::Head {
        need,
        before,
        after: total - before,
        count,
        last,
    })
}

/// Which instructions of `block` are slot reads this backend makes **in
/// place** — out of the array the host published — rather than by a call.
///
/// None under [`Slots::Called`]. Under [`Slots::InPlace`], every
/// [`Opcode::GET_SLOT`] whose slot no boundary *ahead of it* binds.
///
/// The condition is the whole of the soundness argument.
/// [`IrHost::read_slot`](rsemu_ir::IrHost::read_slot) is not all a slot read
/// does: `rt`'s `get_slot_thunk` first **publishes** when the pending
/// boundary's live mapping names the slot, because the host's copy is then
/// stale. A read made in place skips that thunk, so it may be made only where
/// the thunk would have found nothing to publish — and that is decidable from
/// the block. Control flow is forward only, so every boundary a run has
/// passed on its way to an instruction is an [`Opcode::INSN_START`] at a lower
/// index, whichever path it took, and the pending one is among them. If none
/// of *those* names the slot, the pending one does not. It is conservative in
/// the other direction on purpose: a boundary on a path the read is not
/// reached by still counts.
///
/// A frontend that keeps [`InsnStart::live`](rsemu_ir::InsnStart)'s
/// invariant reads a slot only while no boundary has bound it — once one has,
/// it holds the temporary — so in practice this is every read, and
/// `ir::hoist_slot_reads` refuses to move one for which it is not.
///
/// What such a read then *is*, is an ordinary instruction: it calls nothing,
/// the host cannot observe it, and the value it produces is the one the call
/// would have returned at the same point — the array is written only by
/// [`IrHost::write_slot`](rsemu_ir::IrHost::write_slot), which runs inside a
/// thunk, by the host inside an access, and by an exit that stores its own
/// boundary ([`Exits::Stored`]), after which no instruction of the block
/// runs; the first two are where they were and the third is past every read.
/// So `plan` does not end a region at one, and the allocator is not told it
/// is a call.
fn reads_in_place(block: &Block, slots: Slots, slot_read_end: usize) -> Vec<bool> {
    let insts = block.insts();
    let mut out = vec![false; insts.len()];
    if slots != Slots::InPlace {
        return out;
    }
    // The slots bound so far, sorted. A sorted `Vec` rather than a map: a
    // block binds a few dozen at most, and nothing may hash where the answer
    // decides what code is emitted (`ROADMAP.md` §0).
    let mut bound: Vec<u16> = Vec::new();
    // Slot reads tend to be hoisted to the start of a trace. A later
    // boundary can have a large live map, but none of its bindings can
    // shadow a read that has already happened.
    for (i, inst) in insts[..slot_read_end].iter().enumerate() {
        match inst.op {
            Opcode::INSN_START => {
                if let Some(mark) = block.marks().get(inst.aux as usize) {
                    for &(slot, _) in &mark.live {
                        if let Err(at) = bound.binary_search(&slot.0) {
                            bound.insert(at, slot.0);
                        }
                    }
                }
            }
            Opcode::GET_SLOT => {
                out[i] = bound.binary_search(&((inst.aux & 0xffff) as u16)).is_err();
            }
            _ => {}
        }
    }
    out
}

/// The `mem` table, collected before anything is emitted so its addresses are
/// final.
fn descriptors(block: &Block) -> Box<[MemOp]> {
    let mut out = Vec::new();
    for inst in block.insts() {
        if matches!(inst.op, Opcode::LD | Opcode::ST)
            && let Some(mem) = inst.mem
        {
            out.push(mem);
        }
    }
    out.into_boxed_slice()
}

/// What each temporary holds, for the ones that hold a compile-time constant.
///
/// `Some(v)` exactly when the temporary's **only** definition in the block is
/// a `mov` of an immediate, and `v` is that immediate as [`Compiler::write`]
/// would have stored it: masked to the instruction's type and then to the
/// temporary's own. A temporary assigned twice is not one of these — the block
/// is malformed and [`verify`](rsemu_ir::verify) says so, but nothing obliges
/// a caller to have run it, and `ir::Interp` would simply keep the later
/// value.
///
/// This is the whole of what this backend knows about constants. It is not
/// constant *propagation*: nothing is folded through an `add`. It is what
/// lets the instruction that reads an immediate take it as one — see
/// [`Compiler::imm`] — and what lets the temporary itself go without a
/// register.
fn constants(block: &Block) -> Vec<Option<u64>> {
    let mut defs = vec![0u8; block.temp_count()];
    let mut consts = vec![None; block.temp_count()];
    for (i, inst) in block.insts().iter().enumerate() {
        for dst in [inst.dst, inst.dst2].into_iter().flatten() {
            if let Some(n) = defs.get_mut(dst.index()) {
                *n = n.saturating_add(1);
            }
        }
        if inst.op != Opcode::MOV || !block.srcs(i).is_empty() {
            continue;
        }
        let (Some(dst), Some(imm)) = (inst.dst, inst.imm) else {
            continue;
        };
        let Some(dst_ty) = block.type_of(dst) else {
            continue;
        };
        // The shapes `Compiler::write` refuses are left alone, so the `mov`
        // is still lowered and still refused there.
        if check_type(inst.ty).is_err()
            || check_type(dst_ty).is_err()
            || dst_ty.bits() > inst.ty.bits()
        {
            continue;
        }
        if let Some(slot) = consts.get_mut(dst.index()) {
            *slot = Some(imm.bits() as u64 & type_mask(inst.ty) & type_mask(dst_ty));
        }
    }
    for (slot, n) in consts.iter_mut().zip(&defs) {
        if *n != 1 {
            *slot = None;
        }
    }
    consts
}

/// The mask [`Compiler::mask`] applies for `ty`, as a number.
const fn type_mask(ty: Type) -> u64 {
    match ty {
        Type::I1 => 1,
        Type::I32 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

/// `value` as the sign-extended 32-bit immediate an `op r/m64, imm32` takes,
/// when it is one.
const fn simm32(value: u64) -> Option<i32> {
    let v = value as i64;
    if v >= i32::MIN as i64 && v <= i32::MAX as i64 {
        Some(v as i32)
    } else {
        None
    }
}

struct Compiler<'a> {
    block: &'a Block,
    asm: Asm,
    mems: Box<[MemOp]>,
    /// Where every temporary lives.
    alloc: Allocation,
    /// What each temporary is known to hold, where that is known at compile
    /// time — see [`constants`].
    consts: Vec<Option<u64>>,
    /// The next descriptor to hand out, in the order [`descriptors`] collected.
    next_mem: usize,
    /// Where each IR instruction's code begins — **after** any flush emitted
    /// ahead of it, because that is where a branch has to land.
    starts: Vec<usize>,
    /// The deferred bookkeeping and where it is replayed, from [`plan`].
    plan: Plan,
    /// Which instructions are slot reads made in place rather than by a call.
    /// See [`reads_in_place`].
    in_place: Vec<bool>,
    /// Branches whose target is an IR instruction index.
    branches: Vec<(Fixup, usize)>,
    /// Jumps to the epilogue.
    exits: Vec<Fixup>,
    /// Jumps to the pad that leaves with [`status::SPENT`], one per flush.
    spent: Vec<Fixup>,
    /// Where the chain entry ended up — set once, by [`Compiler::run`].
    chain: u64,
    /// How this block's exits materialize guest state.
    exit_policy: Exits,
    /// One more than the highest slot an exit emitted so far stores in place.
    stored: u32,
    /// Whether the host this is compiled for answers
    /// [`FastMem::links`](crate::FastMem::links).
    links: bool,
    /// The self-link this block was found to have, if any.
    link: Option<Link>,
    /// A conditional back edge's branch, bound to its fall-through pad once
    /// the block's instructions are emitted.
    fall: Option<Fixup>,
    /// Each load's place among its guest instruction's loads, from zero.
    load_index: Vec<u8>,
    /// The slots this block reads through [`Opcode::GET_SLOT`]. A linked
    /// round only has to publish these into the host's array before going
    /// back to the chain entry: they are the only slots the next round's
    /// generated code reads from `Ctx::slots`, and the slow path still
    /// publishes the whole exit boundary when the link is not taken.
    entry_slots: Vec<u16>,
    /// The host's tick cells, where it published them: a flush is then made
    /// in place ([`Compiler::flush_in_place`]).
    ticks: Option<TickCells>,
    /// Whether any flush was.
    ticked: bool,
    /// Optional inline fast-load plan `(clocks, bus_locked_offset)`.
    fast_load: Option<(u64, i32)>,
    /// Optional inline fast-store plan `(clocks, bus_locked_off, last_vpage_off, last_tag_off)`.
    fast_store: Option<(u64, i32, i32, i32)>,
    /// The calls the flushes made in place fall back to, emitted past the
    /// block's last instruction.
    stubs: Vec<Stub>,
    /// Straight-line region tracking for eliminating redundant stores to
    /// `ctx.committed`.
    committed_set: bool,
}

/// The out-of-line half of a flush made in place: the branches that reach
/// it, the range the call replays, and where it returns to.
#[derive(Debug)]
struct Stub {
    from: Vec<Fixup>,
    lo: u32,
    hi: u32,
    back: usize,
}

/// The last byte of the encoding of the guest instruction `mark` begins, or
/// `None` for an exit boundary, which says so by carrying `next_pc == pc`.
#[inline]
fn end_of(mark: &rsemu_ir::InsnStart) -> Option<u64> {
    let len = mark.next_pc.wrapping_sub(mark.pc);
    (len != 0).then(|| mark.pc.wrapping_add(len - 1))
}

/// A flush range's summary, as [`Compiler::flush_in_place`] needs it: the
/// [`Event::Head`] and the PC of the boundary it names.
#[derive(Debug, Clone, Copy)]
struct Whole {
    need: u16,
    before: u16,
    after: u16,
    count: u16,
    last: i32,
    pc: u64,
    end: Option<u64>,
    prev: Option<Option<u64>>,
}

/// A direct self-link ([`Compiler::self_link`]): the `goto_tb` back to the
/// entry at `at`, what one round charges and retires, and where a
/// conditional back edge's branch is.
#[derive(Debug, Clone, Copy)]
struct Link {
    at: usize,
    ticks: u32,
    cond: Option<CondLink>,
}

/// The branch of a loop whose back edge is conditional: the `brcond` at
/// `br`, which jumps to `target` past the `goto_tb` when the loop does not
/// go round; the summarised range `body` the flush ahead of it replays,
/// which is moved onto both of its edges; and where the exit's own
/// summary is.
#[derive(Debug, Clone, Copy)]
struct CondLink {
    br: usize,
    target: usize,
    body: (u32, u32),
    exit_head: u32,
}

/// The stack this backend reserves below its saved registers.
///
/// Forty bytes: eight for a load thunk's out-parameter, eight for
/// [`PARKED`], and twenty-four of padding that keeps `rsp` sixteen-byte
/// aligned at every `call`, which the System V AMD64 ABI requires and a
/// violation of which shows up as a fault inside some unrelated library's SSE
/// prologue rather than here.
const FRAME: i32 = 0x28;

/// Where the inlined load parks its value across `note_fast_load`.
///
/// It used to be `r13`, and `r13` is now a register the allocator hands out —
/// three callee-saved registers instead of two is a third more of the only
/// bank that can hold a value across a call, and the fast path pays two stack
/// accesses for it on a path that already has a dozen instructions.
const PARKED: i32 = 8;

impl<'a> Compiler<'a> {
    fn new(
        block: &'a Block,
        regs: Regs,
        slots: Slots,
        defer: bool,
        load_clocks: u64,
    ) -> Result<Compiler<'a>, Refusal> {
        // A temporary's frame slot is reached with a 32-bit displacement.
        if block
            .temp_count()
            .checked_mul(8)
            .is_none_or(|n| i32::try_from(n).is_err())
        {
            return Err(Refusal::Shape("the block has too many temporaries"));
        }
        // Every instruction index reaches generated code as an immediate —
        // a fault's `at`, a flush's range — so the whole block has to fit in
        // one.
        if i32::try_from(block.insts().len()).is_err() {
            return Err(Refusal::Shape("the block is too long"));
        }
        // Straight-line SSA, checked here and not only in `ir::verify`.
        //
        // This is the one rule of the verifier's that the *backend* now
        // depends on rather than merely benefits from: `rt::Engine::run` keeps
        // one temporary frame across every block it runs and does not clear
        // it, so a frame slot read before this block wrote it is an earlier
        // block's value rather than a zero — and the interpreter, which does
        // clear, would answer zero. `Dispatcher` does not verify, and
        // `compile` is public, so trusting a frontend to have been verified
        // would make that divergence reachable from outside this file.
        //
        // A refusal rather than an error: the interpreter runs the block
        // instead, exactly as for an op with no lowering. It costs one
        // `Vec<bool>` per *translation*, of which a nine-hundred-second `pc64`
        // boot makes 145 060 against 368 M block executions.
        let mut slot_read_end = 0;
        let mut defined = vec![false; block.temp_count()];
        for i in 0..block.insts().len() {
            if block
                .srcs(i)
                .iter()
                .any(|t| !defined.get(t.index()).copied().unwrap_or(false))
            {
                return Err(Refusal::Shape("a temporary is read before it is assigned"));
            }
            let inst = &block.insts()[i];
            if inst.op == Opcode::GET_SLOT {
                slot_read_end = i + 1;
            }
            for dst in [inst.dst, inst.dst2].into_iter().flatten() {
                if let Some(slot) = defined.get_mut(dst.index()) {
                    *slot = true;
                }
            }
        }
        let in_place = reads_in_place(block, slots, slot_read_end);
        // Which loads defer their bookkeeping, and each load's place among
        // its guest instruction's loads.
        let mut deferred = vec![false; block.insts().len()];
        let mut load_index = vec![0u8; block.insts().len()];
        let mut nth = 0u8;
        for (i, inst) in block.insts().iter().enumerate() {
            match inst.op {
                Opcode::INSN_START => nth = 0,
                Opcode::LD => {
                    load_index[i] = nth;
                    nth = nth.saturating_add(1);
                    deferred[i] = defer && inst.mem.as_ref().is_some_and(Self::inlinable);
                }
                _ => {}
            }
        }
        let plan = plan(block, &in_place, &deferred, load_clocks)?;
        let consts = constants(block);
        let alloc = match regs {
            Regs::Frame => Allocation::none(block),
            Regs::Scan => {
                let live = Liveness::compute(block);
                let inside: Vec<bool> = block
                    .insts()
                    .iter()
                    .zip(&in_place)
                    .map(|(i, &pure)| calls_inside(i.op) && !pure)
                    .collect();
                let before: Vec<bool> = plan.at.iter().map(Option::is_some).collect();
                // A constant needs no home: every read of one is an immediate
                // or a `mov` of one. The allocator declines the offer where a
                // boundary names the temporary, and `Allocation::absent` is
                // what the lowerings ask.
                let known: Vec<bool> = consts.iter().map(Option::is_some).collect();
                linear_scan_except(
                    block,
                    &live,
                    &RegBanks {
                        saved: &SAVED,
                        volatile: &VOLATILE,
                    },
                    &CallSites {
                        inside: &inside,
                        before: &before,
                    },
                    &known,
                )
            }
        };
        let mut entry_slots: Vec<u16> = block
            .insts()
            .iter()
            .filter(|i| i.op == Opcode::GET_SLOT)
            .map(|i| (i.aux & 0xffff) as u16)
            .collect();
        entry_slots.sort_unstable();
        entry_slots.dedup();
        Ok(Compiler {
            block,
            asm: Asm::new(),
            mems: descriptors(block),
            alloc,
            consts,
            next_mem: 0,
            starts: Vec::with_capacity(block.insts().len()),
            plan,
            in_place,
            branches: Vec::new(),
            exits: Vec::new(),
            spent: Vec::new(),
            chain: 0,
            exit_policy: Exits::Published,
            stored: 0,
            links: false,
            link: None,
            fall: None,
            load_index,
            entry_slots,
            ticks: None,
            ticked: false,
            fast_load: None,
            fast_store: None,
            stubs: Vec::new(),
            committed_set: false,
        })
    }

    fn run(mut self) -> Result<Compiled, Refusal> {
        let insts = self.block.insts();
        if !insts.last().is_some_and(|i| i.op.is_terminator()) {
            return Err(Refusal::Shape("the block does not end in a terminator"));
        }
        self.prologue();
        // Past the prologue, which a block reached by a link must not run
        // again: it is standing in the frame its predecessor built, and a
        // second set of pushes would grow the host stack once per guest
        // branch.
        self.chain = self.asm.here() as u64;
        let mut link = self.self_link();
        if let Some(l) = link {
            let has_mem = insts[..l.at]
                .iter()
                .any(|i| matches!(i.op, Opcode::LD | Opcode::ST));
            if !self.emit_fast_loop(l) && has_mem {
                link = None;
            }
        }
        self.link = link;
        for (at, inst) in insts.iter().enumerate() {
            if let Some(link) = link
                && link.at == at
            {
                self.link(link);
            }
            // Before the position a branch lands on, so the taken path skips
            // the range it did not execute — see the module docs. A
            // conditional back edge's own flush is made on both of its
            // edges instead (`Compiler::link`, `Compiler::fall_pad`).
            if let Some((lo, hi)) = self.plan.at[at]
                && link.and_then(|l| l.cond).is_none_or(|c| c.br != at)
            {
                self.flush(lo, hi);
                self.committed_set = false;
            }
            if self.branches.iter().any(|&(_, target)| target == at) {
                self.committed_set = false;
            }
            self.starts.push(self.asm.here());
            self.inst(at, inst)?;
        }
        // Past the last terminator, which every path leaves through, so
        // nothing falls into the pad.
        if let (Some(link), Some(fall)) = (link, self.fall.take()) {
            self.fall_pad(link, fall);
        }
        self.flush_stubs();
        self.epilogue();
        for (fixup, target) in ::core::mem::take(&mut self.branches) {
            let at = self.starts[target];
            self.asm.bind_to(fixup, at);
        }
        Ok(Compiled {
            code: self.asm.finish(),
            mems: self.mems,
            events: self.plan.events.into_boxed_slice(),
            alloc: self.alloc,
            offset: 0,
            chain: self.chain,
            in_place: self.in_place.contains(&true),
            stored: self.stored,
            ticks: self.ticks.filter(|_| self.ticked),
        })
    }

    // ---- frame ---------------------------------------------------------

    fn prologue(&mut self) {
        for r in [Reg::Rbx, Reg::Rbp, Reg::R12, Reg::R13, Reg::R14, Reg::R15] {
            self.asm.push(r);
        }
        self.asm.alu_ri(Alu::Sub, Reg::Rsp, FRAME);
        self.asm.mov_rr(Reg::Rbx, Reg::Rdi);
        self.asm.mov_rm(Reg::R12, Reg::Rbx, off::TEMPS);
        self.asm.mov_rm(Reg::R14, Reg::Rbx, off::VT);
        // `r15` used to hold the TLB's load set for the whole block and now
        // belongs to the allocator; the inlined probe loads it from the
        // context instead, which is one `mov` on a path with a dozen.
    }

    fn epilogue(&mut self) {
        // The pad every flush's "the allowance is spent" edge lands on. One
        // per block rather than one per flush, and it falls straight through
        // into the epilogue below, so what a taken edge costs is the `jcc`
        // that took it. Emitted only where something jumps here, so a block
        // with no flush in it is byte-for-byte what it was.
        if !self.spent.is_empty() {
            for f in ::core::mem::take(&mut self.spent) {
                self.asm.bind(f);
            }
            self.asm.mov_ri(Reg::Rax, status::SPENT);
        }
        for f in ::core::mem::take(&mut self.exits) {
            self.asm.bind(f);
        }
        self.chain_pad();
        self.asm.alu_ri(Alu::Add, Reg::Rsp, FRAME);
        for r in [Reg::R15, Reg::R14, Reg::R13, Reg::R12, Reg::Rbp, Reg::Rbx] {
            self.asm.pop(r);
        }
        self.asm.ret();
    }

    /// The direct link: ask the dispatcher for the successor's code and jump
    /// to it, or fall through into the frame teardown below.
    ///
    /// Every way out of a block arrives here with its [`status`] in `rax` —
    /// the three terminators, the spent pad above, and the fault sequence —
    /// and the reason it is *every* way out rather than the two that can chain
    /// is that the thunk is what closes the block off: it publishes the exit
    /// boundary, drains the guest's stores against the block cache and counts
    /// what retired. A fault that skipped it would leave that undone, and the
    /// caller would have to know which of two shapes it got back.
    ///
    /// [`Ctx::chain`](super::rt::Ctx::chain) being zero is a caller that has
    /// not enabled linking — `Engine::run` rather than `Engine::run_chained`,
    /// which is what this backend's own benchmarks and its differential use —
    /// and then the whole of it is a store, a load, a `test`, a taken `jcc`
    /// and a load: five instructions once per block exit.
    fn chain_pad(&mut self) {
        self.asm.mov_mr(Reg::Rbx, off::OUT_STATUS, Reg::Rax);
        // Inline cache-line FastJump probe for EXIT (0), GOTO (1), LOOKUP (2):
        // avoids the Rust `jump_thunk` call on hot block-to-block transitions.
        self.asm.alu_ri(Alu::Cmp, Reg::Rax, status::LOOKUP as i32);
        let slow_status = self.asm.jcc(Cc::A);
        self.asm.alu_mi(Alu::Cmp, Reg::Rbx, off::PUBLISHED, 0);
        let slow_unpub = self.asm.jcc(Cc::E);
        self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::FAST_JUMP_TABLE);
        self.asm.test_rr(Reg::Rsi, Reg::Rsi);
        let slow_table = self.asm.jcc(Cc::E);
        self.asm.mov_rm(Reg::Rcx, Reg::Rbx, off::FAST_JUMP_BUDGET);
        self.asm.test_rr(Reg::Rcx, Reg::Rcx);
        let slow_budget = self.asm.jcc(Cc::E);
        // Guard: host.used < host.limit && byte [host + dirty_off] == 0.
        self.asm.mov_rm(Reg::Rdi, Reg::Rbx, off::HOST);
        self.asm.mov_rr(Reg::Rdx, Reg::Rdi);
        self.asm.alu_rm(Alu::Add, Reg::Rdx, Reg::Rbx, off::FAST_JUMP_USED_OFF);
        self.asm.mov_rm(Reg::Rax, Reg::Rdx, 0);
        self.asm.mov_rr(Reg::Rdx, Reg::Rdi);
        self.asm.alu_rm(Alu::Add, Reg::Rdx, Reg::Rbx, off::FAST_JUMP_LIMIT_OFF);
        self.asm.alu_rm(Alu::Cmp, Reg::Rax, Reg::Rdx, 0);
        let slow_limit = self.asm.jcc(Cc::Ae);
        self.asm.mov_rr(Reg::Rdx, Reg::Rdi);
        self.asm.alu_rm(Alu::Add, Reg::Rdx, Reg::Rbx, off::FAST_JUMP_DIRTY_OFF);
        self.asm.cmp_mi8(Reg::Rdx, 0, 0);
        let slow_dirty = self.asm.jcc(Cc::Ne);
        // Load target PC: slots[pc_slot] for status::EXIT (0), else OUT_PC.
        self.asm.alu_mi(Alu::Cmp, Reg::Rbx, off::OUT_STATUS, 0);
        let exit_pc = self.asm.jcc(Cc::E);
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::OUT_PC);
        let have_pc = self.asm.jmp();
        self.asm.bind(exit_pc);
        self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::SLOTS);
        self.asm.alu_rm(Alu::Add, Reg::Rdx, Reg::Rbx, off::FAST_JUMP_PC_OFF);
        self.asm.mov_rm(Reg::Rax, Reg::Rdx, 0);
        self.asm.bind(have_pc);
        // Index: ((pc >> 1) ^ (pc >> 11)) & 255, stride = 64 (FastJump).
        self.asm.mov_rr(Reg::Rdx, Reg::Rax);
        self.asm.shift_ri(Shift::Shr, Reg::Rdx, 1);
        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
        self.asm.shift_ri(Shift::Shr, Reg::Rcx, 11);
        self.asm.alu_rr(Alu::Xor, Reg::Rdx, Reg::Rcx);
        self.asm.alu_ri(Alu::And, Reg::Rdx, 255);
        self.asm.shift_ri(Shift::Shl, Reg::Rdx, 6);
        self.asm.alu_rr(Alu::Add, Reg::Rsi, Reg::Rdx);
        // Verify entry.pc == pc && entry.generation == fast_jump_gen.
        self.asm.alu_rm(Alu::Cmp, Reg::Rax, Reg::Rsi, 0);
        let slow_pc = self.asm.jcc(Cc::Ne);
        self.asm.mov_rm(Reg::Rcx, Reg::Rbx, off::FAST_JUMP_GEN);
        self.asm.alu_rm(Alu::Cmp, Reg::Rcx, Reg::Rsi, 8);
        let slow_gen = self.asm.jcc(Cc::Ne);
        // HIT: update host.frame, Ctx metadata, counters, and jump to target.
        self.asm.mov_rr(Reg::Rdx, Reg::Rdi);
        self.asm.alu_rm(Alu::Add, Reg::Rdx, Reg::Rbx, off::FAST_JUMP_FRAME_OFF);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 56);
        self.asm.mov_mr(Reg::Rdx, 0, Reg::Rcx);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 24);
        self.asm.mov_mr(Reg::Rbx, off::BLOCK, Reg::Rcx);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 32);
        self.asm.mov_mr(Reg::Rbx, off::EVENTS, Reg::Rcx);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 40);
        self.asm.mov_mr(Reg::Rbx, off::EVENT_COUNT, Reg::Rcx);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 48);
        self.asm.mov_mr(Reg::Rbx, off::BOUNDARY_PC, Reg::Rcx);
        // retired = boundaries.saturating_sub(1)
        self.asm.mov_rm(Reg::Rcx, Reg::Rbx, off::BOUNDARIES);
        self.asm.test_rr(Reg::Rcx, Reg::Rcx);
        let no_sub = self.asm.jcc(Cc::E);
        self.asm.alu_ri(Alu::Sub, Reg::Rcx, 1);
        self.asm.bind(no_sub);
        self.asm.alu_mr(Alu::Add, Reg::Rbx, off::FAST_JUMP_INSNS, Reg::Rcx);
        self.asm.alu_mi(Alu::Add, Reg::Rbx, off::FAST_JUMP_PENDING, 1);
        self.asm.mov_mr(Reg::Rbx, off::FAST_JUMP_LAST_PC, Reg::Rax);
        self.asm.alu_mi(Alu::Sub, Reg::Rbx, off::FAST_JUMP_BUDGET, 1);
        self.asm.alu_mi(Alu::Add, Reg::Rbx, off::BLOCKS_RUN, 1);
        self.asm.mov_mi(Reg::Rbx, off::TICKS, 0);
        self.asm.mov_mi(Reg::Rbx, off::RETIRED, 0);
        self.asm.mov_mi(Reg::Rbx, off::BOUNDARIES, 0);
        self.asm.mov_mi(Reg::Rbx, off::MARK, -1);
        self.asm.mov_mi(Reg::Rbx, off::COMMITTED, 0);
        self.asm.mov_mi(Reg::Rbx, off::LINK_ROOM, -1);
        self.asm.mov_mi(Reg::Rbx, off::RESUME, 0);
        self.asm.mov_rm(Reg::Rcx, Reg::Rsi, 16);
        self.asm.jmp_r(Reg::Rcx);
        for f in [
            slow_status,
            slow_unpub,
            slow_table,
            slow_budget,
            slow_limit,
            slow_dirty,
            slow_pc,
            slow_gen,
        ] {
            self.asm.bind(f);
        }
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::CHAIN);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let off_ = self.asm.jcc(Cc::E);
        self.ctx_to_rdi();
        self.asm.call_r(Reg::Rax);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let end = self.asm.jcc(Cc::E);
        // The successor's chain entry. `rbx`, `r12`, `r14` and `rsp` are
        // already what its body expects — the same context, the same temporary
        // frame, the same thunk table and the same frame depth — which is the
        // whole of why a link is a jump and not a call. The thunk guarantees
        // the frame is long enough for the block it names; it cannot grow one,
        // because growing it would move it under the code now running.
        self.asm.jmp_r(Reg::Rax);
        self.asm.bind(off_);
        self.asm.bind(end);
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::OUT_STATUS);
    }

    /// Materialize the exit boundary's live mapping from the block's own
    /// code, where that boundary is known here — [`Exits::Stored`].
    ///
    /// Called at the top of a terminator's lowering, which is *after* the
    /// flush `run` emitted in the gap ahead of it. That flush replayed events
    /// `lo .. hi`, and the last boundary among them is the one the context
    /// now names as pending and unpublished — the one `rt`'s `publish` would
    /// materialize the moment this block is left. So this emits that publish:
    /// the same slots, from the same frame cells, in the same order, and then
    /// the same `published = 1`, after which the run-time's own publish is a
    /// test and a return.
    ///
    /// **Three conditions, and each is a case that publishes through the call
    /// instead.** None is an optimisation waived; each is a place the
    /// argument above does not hold.
    ///
    /// * *The terminator has a flush of its own with a boundary in it.* With
    ///   no flush here, or one of nothing but charges, the pending boundary
    ///   was announced by an earlier flush, and which one depends on the path
    ///   taken to get here.
    /// * *No branch lands on the terminator.* A `brcond` lands **after** the
    ///   flush at its target (the module docs), so a run arriving that way
    ///   never replayed `lo .. hi` and its pending boundary is not the one in
    ///   that range. Branches are forward only, so every one that could land
    ///   here has been emitted by now and is in [`Compiler::branches`].
    /// * *Every slot the boundary names is below the host's limit, and every
    ///   temporary it names is frame-backed.* The first is the host's promise
    ///   and nothing here may write past it; the second is what
    ///   [`Allocation::frame_backed`] guarantees for a boundary's temporaries,
    ///   asked rather than assumed because a register home may have been
    ///   handed to another value since the temporary's last reader ran, and
    ///   the frame cell is the one copy that is still right.
    ///
    /// A flush that answers *spent* never gets here: its `jcc` leaves for the
    /// pad first, with the boundary it stopped at unpublished, and the
    /// run-time publishes that one.
    fn publish_exit(&mut self, at: usize) -> bool {
        self.publish_exit_only(at, None)
    }

    /// [`Compiler::publish_exit`] for a self-link's fast path: the exit
    /// boundary is stored as the one the block has, but only the slots named
    /// by `only` — the slots the next round reads from the host's array. The
    /// rest stay in their temporary frame cells, and the slow path
    /// (`Compiler::flush` plus the terminator's own `publish_exit`) stores
    /// them when the link is not taken. Passing `None` stores every slot.
    fn publish_exit_only(&mut self, at: usize, only: Option<&[u16]>) -> bool {
        let Exits::Stored { slots: limit } = self.exit_policy else {
            return false;
        };
        let Some((lo, hi)) = self.plan.at[at] else {
            return false;
        };
        if self.branches.iter().any(|&(_, target)| target == at) {
            return false;
        }
        let pending = self.plan.events[lo as usize..hi as usize]
            .iter()
            .rev()
            .find_map(|event| match *event {
                Event::Boundary { mark, .. } => Some(mark),
                _ => None,
            });
        let Some(record) = pending.and_then(|mark| self.block.marks().get(mark as usize)) else {
            return false;
        };
        let temps = self.block.temp_count();
        let publish = |slot: u16| only.is_none_or(|set| set.binary_search(&slot).is_ok());
        if record.live.iter().any(|&(slot, temp)| {
            publish(slot.0)
                && (u32::from(slot.0) >= limit
                    || temp.index() >= temps
                    || !self.alloc.frame_backed(temp))
        }) {
            return false;
        }
        let mut need_store = false;
        let is_identity = |slot: u16, temp: Temp| -> bool {
            self.block.insts().iter().any(|i| {
                i.op == Opcode::GET_SLOT
                    && i.dst == Some(temp)
                    && (i.aux & 0xffff) as u16 == slot
            })
        };
        for &(slot, temp) in &record.live {
            if !publish(slot.0) {
                continue;
            }
            if is_identity(slot.0, temp) {
                continue;
            }
            if !need_store {
                self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::SLOTS);
                need_store = true;
            }
            // The frame cell rather than `load_temp`: see the third condition.
            self.asm.mov_rm(Reg::Rax, Reg::R12, Self::frame(temp));
            self.asm.mov_mr(Reg::Rsi, i32::from(slot.0) * 8, Reg::Rax);
            self.stored = self.stored.max(u32::from(slot.0) + 1);
        }
        if only.is_none() {
            self.asm.mov_mi(Reg::Rbx, off::PUBLISHED, 1);
        }
        true
    }

    /// Emit a register-resident, dead-flag-free fast loop for a conditional
    /// self-link block ahead of the full body.
    ///
    /// Runs up to `LINK_ROOM` completed iterations in host registers using only
    /// the backward live slice feeding `brcond` and the next round's
    /// `entry_slots`. Any exiting iteration (condition breaks the loop or
    /// `rounds` reaches zero) stores the committed `entry_slots` and remaining
    /// `LINK_ROOM` and falls through into the full body, which executes the
    /// final round with complete flags and boundary bookkeeping.
    fn emit_fast_loop(&mut self, link: Link) -> bool {
        let Some(cond) = link.cond else {
            return false;
        };
        let Exits::Stored { slots: limit } = self.exit_policy else {
            return false;
        };
        let at = link.at;
        let br = cond.br;
        if br >= at || self.branches.iter().any(|&(_, target)| target == at) {
            return false;
        }
        if self.block.insts()[br + 1..at]
            .iter()
            .any(|i| matches!(i.op, Opcode::LD | Opcode::ST))
        {
            return false;
        }
        let Some((lo, hi)) = self.plan.at[at] else {
            return false;
        };
        let pending = self.plan.events[lo as usize..hi as usize]
            .iter()
            .rev()
            .find_map(|event| match *event {
                Event::Boundary { mark, .. } => Some(mark),
                _ => None,
            });
        let Some(record) = pending.and_then(|mark| self.block.marks().get(mark as usize)) else {
            return false;
        };
        let insts = self.block.insts();
        let entry_slots = &self.entry_slots;
        let mut exit_pairs: Vec<(u16, Temp)> = Vec::new();
        for &(slot, temp) in &record.live {
            if entry_slots.binary_search(&slot.0).is_ok() {
                exit_pairs.push((slot.0, temp));
            }
        }
        if exit_pairs.is_empty()
            || exit_pairs
                .iter()
                .any(|&(slot, _)| u32::from(slot) >= limit)
        {
            return false;
        }
        let written_slot = |slot: u16| record.live.iter().any(|&(s, _)| s.0 == slot);
        let mut carried_slots: Vec<u16> = exit_pairs.iter().map(|&(s, _)| s).collect();
        carried_slots.sort_unstable();
        carried_slots.dedup();

        let n_temps = self.block.temp_count();
        let mut live_exit = vec![false; n_temps];
        for &(_, t) in &exit_pairs {
            if t.index() < n_temps {
                live_exit[t.index()] = true;
            }
        }
        let mut live = live_exit.clone();
        for &s in self.block.srcs(br) {
            if s.index() < n_temps {
                live[s.index()] = true;
            }
        }

        let mut def_of: Vec<Option<usize>> = vec![None; n_temps];
        for (i, inst) in insts[..br].iter().enumerate() {
            if let Some(d) = inst.dst
                && d.index() < n_temps
            {
                def_of[d.index()] = Some(i);
            }
        }

        let mut folded_br: Option<(Temp, Temp, Cc, usize)> = None;
        let br_srcs = self.block.srcs(br);
        let br_bit = if br_srcs.len() == 1 {
            Some((br_srcs[0], false))
        } else if br_srcs.len() == 2
            && matches!(insts[br].ty, Type::I1)
            && self.imm(br, 1) == Some(0)
            && matches!(insts[br].cond, Some(Cond::Eq | Cond::Ne))
        {
            Some((br_srcs[0], insts[br].cond == Some(Cond::Eq)))
        } else {
            None
        };
        if let Some((sel, mut inv)) = br_bit {
            let mut cur = sel;
            if let Some(xi) = def_of.get(cur.index()).copied().flatten() {
                let xinst = &insts[xi];
                let xsrcs = self.block.srcs(xi);
                if xinst.op == Opcode::XOR && xsrcs.len() == 2 {
                    if let Some(1) = self.imm(xi, 1) {
                        inv = !inv;
                        cur = xsrcs[0];
                    } else if let Some(1) = self.imm(xi, 0) {
                        inv = !inv;
                        cur = xsrcs[1];
                    }
                }
            }
            if let Some(si) = def_of.get(cur.index()).copied().flatten() {
                let sinst = &insts[si];
                let ssrcs = self.block.srcs(si);
                if sinst.op == Opcode::SETCOND
                    && ssrcs.len() == 2
                    && matches!(sinst.ty, Type::I64)
                    && !live_exit.get(sel.index()).copied().unwrap_or(false)
                    && !live_exit.get(cur.index()).copied().unwrap_or(false)
                    && let Some(c) = sinst.cond
                    && !matches!(c, Cond::LtS | Cond::LeS | Cond::GtS | Cond::GeS)
                {
                    let cc = cc_of(c);
                    let cc = if inv { invert(cc) } else { cc };
                    folded_br = Some((ssrcs[0], ssrcs[1], cc, si));
                    if sel.index() < n_temps {
                        live[sel.index()] = false;
                    }
                    if cur.index() < n_temps {
                        live[cur.index()] = false;
                    }
                    if br_srcs.len() == 2 && br_srcs[1].index() < n_temps {
                        live[br_srcs[1].index()] = false;
                    }
                    if ssrcs[0].index() < n_temps {
                        live[ssrcs[0].index()] = true;
                    }
                    if ssrcs[1].index() < n_temps {
                        live[ssrcs[1].index()] = true;
                    }
                }
            }
        }

        let mem_addr_invariant = |i: usize| -> bool {
            let srcs = self.block.srcs(i);
            let Some(&addr) = srcs.first() else {
                return false;
            };
            let Some(di) = def_of.get(addr.index()).copied().flatten() else {
                return false;
            };
            let ainst = &insts[di];
            if ainst.op != Opcode::GET_SLOT {
                return false;
            }
            let slot = (ainst.aux & 0xffff) as u16;
            let identity = exit_pairs.iter().any(|&(s, t)| {
                s == slot
                    && def_of
                        .get(t.index())
                        .copied()
                        .flatten()
                        .is_some_and(|li| {
                            insts[li].op == Opcode::GET_SLOT
                                && (insts[li].aux & 0xffff) as u16 == slot
                        })
            });
            identity || (carried_slots.binary_search(&slot).is_err() && !written_slot(slot))
        };

        let mut used_temps = vec![false; self.block.temp_count()];
        for i in 0..insts.len() {
            for t in self.block.srcs(i) {
                if t.index() < used_temps.len() {
                    used_temps[t.index()] = true;
                }
            }
        }
        let guard_ld = |i: usize| -> bool {
            insts[i].op == Opcode::LD
                && insts[i].mem.as_ref().is_some_and(|m| m.volatile)
                && insts[i].dst.is_none_or(|d| {
                    d.index() >= used_temps.len() || !used_temps[d.index()]
                })
        };
        let guard_br = |i: usize| -> bool {
            i + 1 < insts.len() && insts[i].op == Opcode::BRCOND && guard_ld(i + 1)
        };
        let mut keep = vec![false; br];
        for i in (0..br).rev() {
            let inst = &insts[i];
            if guard_ld(i) || guard_br(i) {
                continue;
            }
            if matches!(inst.op, Opcode::LD | Opcode::ST) {
                if !self.fast_mem_ok(inst) || !mem_addr_invariant(i) {
                    return false;
                }
            }
            let needed = if inst.op == Opcode::ST {
                true
            } else {
                inst.dst
                    .is_some_and(|d| d.index() < n_temps && live[d.index()])
            };
            if !needed {
                continue;
            }
            keep[i] = true;
            for &s in self.block.srcs(i) {
                if s.index() < n_temps {
                    live[s.index()] = true;
                }
            }
        }

        // The loop runs the body only, so everything the back edge carries has
        // to come from the body or be a constant.
        if exit_pairs.iter().any(|&(_, t)| {
            def_of.get(t.index()).copied().flatten().is_none()
                && self.consts.get(t.index()).copied().flatten().is_none()
        }) {
            return false;
        }
        // A probe that misses abandons the round and the full body runs it
        // again from its start. A store already made would be made twice, and
        // a load ahead of it would read what it wrote.
        let mut stored_already = false;
        for (inst, &k) in insts[..br].iter().zip(&keep) {
            if !k || !matches!(inst.op, Opcode::LD | Opcode::ST) {
                continue;
            }
            if stored_already {
                return false;
            }
            stored_already = inst.op == Opcode::ST;
        }

        let mut invariant_slots: Vec<u16> = Vec::new();
        let mut need_temps: Vec<Temp> = Vec::new();

        for (i, &k) in keep.iter().enumerate() {
            if !k {
                continue;
            }
            let inst = &insts[i];
            match inst.op {
                Opcode::GET_SLOT => {
                    if !self.in_place[i] {
                        return false;
                    }
                    let slot = (inst.aux & 0xffff) as u16;
                    if carried_slots.binary_search(&slot).is_err() {
                        if written_slot(slot) {
                            return false;
                        }
                        if !invariant_slots.contains(&slot) {
                            invariant_slots.push(slot);
                        }
                    }
                }
                Opcode::MOV => {
                    if !matches!(inst.ty, Type::I64 | Type::I32 | Type::I1) {
                        return false;
                    }
                }
                Opcode::ADD | Opcode::SUB | Opcode::AND | Opcode::OR | Opcode::XOR => {
                    if !matches!(inst.ty, Type::I64 | Type::I1) || self.block.srcs(i).len() != 2 {
                        return false;
                    }
                }
                Opcode::EXT_Z | Opcode::TRUNC => {
                    if !matches!(inst.ty, Type::I64 | Type::I32 | Type::I1) {
                        return false;
                    }
                }
                Opcode::LD | Opcode::ST => {}
                _ => return false,
            }
            if let Some(d) = inst.dst {
                if inst.op != Opcode::GET_SLOT && !need_temps.contains(&d) {
                    need_temps.push(d);
                }
            }
        }

        if folded_br.is_none() {
            let binst = &insts[br];
            match (binst.cond, self.block.srcs(br).len()) {
                (Some(c), 2)
                    if matches!(binst.ty, Type::I64)
                        && !matches!(c, Cond::LtS | Cond::LeS | Cond::GtS | Cond::GeS) => {}
                (_, 1) => {}
                _ => return false,
            }
        }

        const BANK: [Reg; 7] = [
            Reg::R8,
            Reg::R9,
            Reg::R10,
            Reg::R11,
            Reg::R13,
            Reg::R15,
            Reg::Rbp,
        ];
        if carried_slots.len() + invariant_slots.len() + need_temps.len() > BANK.len() {
            return false;
        }
        let mut cursor = 0usize;
        let mut slot_reg: Vec<(u16, Reg)> = Vec::new();
        for &slot in &carried_slots {
            slot_reg.push((slot, BANK[cursor]));
            cursor += 1;
        }
        let mut inv_reg: Vec<(u16, Reg)> = Vec::new();
        for &slot in &invariant_slots {
            inv_reg.push((slot, BANK[cursor]));
            cursor += 1;
        }
        let mut temp_reg: Vec<Option<Reg>> = vec![None; n_temps];
        for &t in &need_temps {
            temp_reg[t.index()] = Some(BANK[cursor]);
            cursor += 1;
        }
        let find_slot_reg = |slot: u16| -> Reg {
            slot_reg
                .iter()
                .chain(inv_reg.iter())
                .find(|&&(s, _)| s == slot)
                .map(|&(_, r)| r)
                .expect("slot assigned")
        };
        for (i, &k) in keep.iter().enumerate() {
            if k && insts[i].op == Opcode::GET_SLOT
                && let Some(d) = insts[i].dst
            {
                let slot = (insts[i].aux & 0xffff) as u16;
                temp_reg[d.index()] = Some(find_slot_reg(slot));
            }
        }
        let ticks = u32::try_from(link.ticks).unwrap_or(u32::MAX);
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::LINK_ROOM);
        self.asm.alu_ri(Alu::Cmp, Reg::Rax, -1);
        let asked = self.asm.jcc(Cc::Ne);
        self.ctx_to_rdi();
        self.asm.mov_ri32(Reg::Rsi, ticks);
        self.call(vt::LINK);
        self.asm.bind(asked);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let skip_all = self.asm.jcc(Cc::E);

        let consts = self.consts.clone();
        let get_reg = |asm: &mut Asm, scratch: Reg, t: Temp| -> Reg {
            if let Some(r) = temp_reg.get(t.index()).copied().flatten() {
                r
            } else if let Some(v) = consts.get(t.index()).copied().flatten() {
                asm.mov_ri(scratch, v);
                scratch
            } else {
                unreachable!("fast-loop live temp must have a home or constant");
            }
        };

        self.asm.mov_rr(Reg::Rdi, Reg::Rax);
        self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::SLOTS);
        for &(slot, r) in &slot_reg {
            self.asm.mov_rm(r, Reg::Rsi, i32::from(slot) * 8);
        }
        for &(slot, r) in &inv_reg {
            self.asm.mov_rm(r, Reg::Rsi, i32::from(slot) * 8);
        }

        let has_mem = keep
            .iter()
            .enumerate()
            .any(|(i, &k)| k && matches!(insts[i].op, Opcode::LD | Opcode::ST));

        let is_identity_slot = |slot: u16, t: Temp| -> bool {
            def_of.get(t.index()).copied().flatten().is_some_and(|li| {
                insts[li].op == Opcode::GET_SLOT && (insts[li].aux & 0xffff) as u16 == slot
            })
        };
        let mutated_pairs: Vec<(u16, Temp)> = exit_pairs
            .iter()
            .copied()
            .filter(|&(slot, temp)| !is_identity_slot(slot, temp))
            .collect();
        if !has_mem
            && mutated_pairs.len() == 1
            && let Some((a, b, Cc::Ae, _)) = folded_br
        {
            let (iv_slot, iv_next) = mutated_pairs[0];
            let iv_def = def_of.get(iv_next.index()).copied().flatten();
            let iv_info = iv_def.and_then(|di| {
                let dinst = &insts[di];
                if dinst.op != Opcode::ADD || dinst.ty != Type::I64 {
                    return None;
                }
                let dsrcs = self.block.srcs(di);
                if dsrcs.len() != 2 {
                    return None;
                }
                let is_iv_load = |t: Temp| -> bool {
                    def_of
                        .get(t.index())
                        .copied()
                        .flatten()
                        .is_some_and(|li| {
                            insts[li].op == Opcode::GET_SLOT
                                && (insts[li].aux & 0xffff) as u16 == iv_slot
                        })
                };
                if is_iv_load(dsrcs[0])
                    && let Some(step) = consts.get(dsrcs[1].index()).copied().flatten()
                    && step >= 1
                {
                    Some(step)
                } else if is_iv_load(dsrcs[1])
                    && let Some(step) = consts.get(dsrcs[0].index()).copied().flatten()
                    && step >= 1
                {
                    Some(step)
                } else {
                    None
                }
            });
            let bound_ok = a == iv_next
                && (consts.get(b.index()).copied().flatten().is_some()
                    || def_of
                        .get(b.index())
                        .copied()
                        .flatten()
                        .is_some_and(|li| {
                            if insts[li].op != Opcode::GET_SLOT {
                                return false;
                            }
                            let bslot = (insts[li].aux & 0xffff) as u16;
                            !written_slot(bslot)
                                || exit_pairs
                                    .iter()
                                    .any(|&(s, t)| s == bslot && is_identity_slot(s, t))
                        }));
            if let Some(step) = iv_info
                && bound_ok
            {
                let iv_r = find_slot_reg(iv_slot);
                let lim_r = get_reg(&mut self.asm, Reg::Rcx, b);
                self.asm.alu_rr(Alu::Cmp, iv_r, lim_r);
                let no_fast = self.asm.jcc(Cc::Ae);
                self.asm.mov_rr(Reg::Rax, lim_r);
                self.asm.alu_rr(Alu::Sub, Reg::Rax, iv_r);
                self.asm.alu_ri(Alu::Sub, Reg::Rax, 1);
                if step != 1 {
                    self.asm.alu_rr(Alu::Xor, Reg::Rdx, Reg::Rdx);
                    self.asm.mov_ri(Reg::Rcx, step);
                    self.asm.div(Reg::Rcx);
                }
                self.asm.alu_rr(Alu::Cmp, Reg::Rax, Reg::Rdi);
                self.asm.cmovcc(Cc::A, Reg::Rax, Reg::Rdi);
                self.asm.test_rr(Reg::Rax, Reg::Rax);
                let no_fast2 = self.asm.jcc(Cc::E);
                self.asm.alu_rr(Alu::Sub, Reg::Rdi, Reg::Rax);
                if step != 1 {
                    self.asm.mov_ri(Reg::Rcx, step);
                    self.asm.imul_rr(Reg::Rax, Reg::Rcx);
                }
                self.asm.alu_rr(Alu::Add, iv_r, Reg::Rax);
                self.asm.mov_mr(Reg::Rbx, off::LINK_ROOM, Reg::Rdi);
                self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::SLOTS);
                self.asm.mov_mr(Reg::Rsi, i32::from(iv_slot) * 8, iv_r);
                self.asm.bind(no_fast);
                self.asm.bind(no_fast2);
                self.asm.bind(skip_all);
                return true;
            }
        }

        let mut entry_bail: Vec<Fixup> = Vec::new();
        if let Some((_clocks, _bus, last_vpage_off, last_tag_off)) = self.fast_store {
            for (i, &k) in keep.iter().enumerate() {
                if k && insts[i].op == Opcode::ST {
                    let srcs = self.block.srcs(i);
                    let ar = get_reg(&mut self.asm, Reg::Rax, srcs[0]);
                    if ar != Reg::Rax {
                        self.asm.mov_rr(Reg::Rax, ar);
                    }
                    self.asm
                        .alu_ri(Alu::And, Reg::Rax, (!PAGE_MASK) as i64 as i32);
                    self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
                    self.asm
                        .alu_rm(Alu::Cmp, Reg::Rax, Reg::Rdx, last_vpage_off);
                    entry_bail.push(self.asm.jcc(Cc::Ne));
                    self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::ST_TAG);
                    self.asm
                        .alu_rm(Alu::Cmp, Reg::Rax, Reg::Rdx, last_tag_off);
                    entry_bail.push(self.asm.jcc(Cc::Ne));
                }
            }
        }

        let cells = self.ticks;
        let loop_head = self.asm.here();
        let mut slow_bail: Vec<(i32, Vec<Fixup>)> = Vec::new();
        let mut poison = 0i32;
        for (i, &k) in keep.iter().enumerate() {
            if !k {
                continue;
            }
            let inst = &insts[i];
            if inst.op == Opcode::GET_SLOT {
                continue;
            }
            let srcs = self.block.srcs(i);
            match inst.op {
                Opcode::LD => {
                    let mem = inst.mem.expect("a load carries its descriptor");
                    let bytes = mem.size.bytes();
                    let ar = get_reg(&mut self.asm, Reg::Rax, srcs[0]);
                    if ar != Reg::Rax {
                        self.asm.mov_rr(Reg::Rax, ar);
                    }
                    let slow = self.probe(off::TLB_BASE, off::TLB_MASK, off::TAG_BITS, bytes);
                    self.asm.load_zx(Reg::Rax, Reg::Rdx, 0, bytes);
                    if mem.sign == Sign::Signed {
                        self.sext(Reg::Rax, mem.size.bits());
                    }
                    let dst = inst.dst.expect("a load has a destination");
                    let dreg = temp_reg[dst.index()].expect("dst has reg");
                    if dreg != Reg::Rax {
                        self.asm.mov_rr(dreg, Reg::Rax);
                    }
                    let (clocks, bus_locked_off) =
                        self.fast_load.expect("loads were checked for a fast plan");
                    if let Some(cells) = cells {
                        self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
                        self.asm
                            .alu_mi(Alu::Add, Reg::Rdx, cells.used(), clocks as i32);
                        self.asm.mov_mi(Reg::Rdx, cells.cur_access(), 1);
                        self.asm.mov_mi(Reg::Rdx, bus_locked_off, 0);
                    }
                    self.bump(off::FAST_HITS);
                    if let Some((_, list)) = slow_bail.iter_mut().find(|(r, _)| *r == poison) {
                        list.extend(slow);
                    } else {
                        slow_bail.push((poison, slow));
                    }
                    poison = poison.saturating_add(clocks as i32);
                }
                Opcode::ST => {
                    let mem = inst.mem.expect("a store carries its descriptor");
                    let bytes = mem.size.bytes();
                    let ar = get_reg(&mut self.asm, Reg::Rax, srcs[0]);
                    if ar != Reg::Rax {
                        self.asm.mov_rr(Reg::Rax, ar);
                    }
                    let slow = self.probe(off::ST_BASE, off::ST_MASK, off::ST_TAG, bytes);
                    let vr = get_reg(&mut self.asm, Reg::Rcx, srcs[1]);
                    self.asm.store_trunc(Reg::Rdx, 0, vr, bytes);
                    let (clocks, bus_locked_off, _vp, _tg) =
                        self.fast_store.expect("stores were checked for a fast plan");
                    if let Some(cells) = cells {
                        self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
                        self.asm
                            .alu_mi(Alu::Add, Reg::Rdx, cells.used(), clocks as i32);
                        self.asm.mov_mi(Reg::Rdx, cells.cur_access(), 1);
                        self.asm.mov_mi(Reg::Rdx, bus_locked_off, 0);
                    }
                    self.bump(off::FAST_WRITES);
                    if let Some((_, list)) = slow_bail.iter_mut().find(|(r, _)| *r == poison) {
                        list.extend(slow);
                    } else {
                        slow_bail.push((poison, slow));
                    }
                    poison = poison.saturating_add(clocks as i32);
                }
                _ => {
                    let dst = inst.dst.expect("kept inst has dst");
                    let dreg = temp_reg[dst.index()].expect("dst has reg");
                    match inst.op {
                        Opcode::MOV => match (srcs.first().copied(), inst.imm) {
                            (Some(s), _) => {
                                let sr = get_reg(&mut self.asm, Reg::Rax, s);
                                if sr != dreg {
                                    self.asm.mov_rr(dreg, sr);
                                }
                            }
                            (None, Some(c)) => self.asm.mov_ri(dreg, c.bits() as u64),
                            _ => unreachable!(),
                        },
                        Opcode::ADD | Opcode::SUB | Opcode::AND | Opcode::OR | Opcode::XOR => {
                            let alu = match inst.op {
                                Opcode::ADD => Alu::Add,
                                Opcode::SUB => Alu::Sub,
                                Opcode::AND => Alu::And,
                                Opcode::OR => Alu::Or,
                                _ => Alu::Xor,
                            };
                            let lhs = get_reg(&mut self.asm, Reg::Rax, srcs[0]);
                            if lhs != dreg {
                                self.asm.mov_rr(dreg, lhs);
                            }
                            if let Some(v) =
                                self.imm(i, 1).and_then(|v| i32::try_from(v as i64).ok())
                            {
                                self.asm.alu_ri(alu, dreg, v);
                            } else {
                                let rhs = get_reg(&mut self.asm, Reg::Rcx, srcs[1]);
                                self.asm.alu_rr(alu, dreg, rhs);
                            }
                            if inst.ty == Type::I1
                                && matches!(inst.op, Opcode::ADD | Opcode::SUB)
                            {
                                self.asm.alu_ri(Alu::And, dreg, 1);
                            }
                        }
                        Opcode::EXT_Z | Opcode::TRUNC => {
                            let sr = get_reg(&mut self.asm, Reg::Rax, srcs[0]);
                            let to = self.block.type_of(dst).unwrap_or(inst.ty);
                            if to == Type::I32 {
                                self.asm.mov_rr32(dreg, sr);
                            } else if to == Type::I1 {
                                if sr != dreg {
                                    self.asm.mov_rr(dreg, sr);
                                }
                                self.asm.alu_ri(Alu::And, dreg, 1);
                            } else if sr != dreg {
                                self.asm.mov_rr(dreg, sr);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }

        let exit_loop = if let Some((a, b, cc, _)) = folded_br {
            let ar = get_reg(&mut self.asm, Reg::Rax, a);
            if let Some(v) = consts
                .get(b.index())
                .copied()
                .flatten()
                .and_then(|v| i32::try_from(v as i64).ok())
            {
                self.asm.alu_ri(Alu::Cmp, ar, v);
            } else {
                let br_r = get_reg(&mut self.asm, Reg::Rcx, b);
                self.asm.alu_rr(Alu::Cmp, ar, br_r);
            }
            self.asm.jcc(cc)
        } else {
            let binst = &insts[br];
            let bsrcs = self.block.srcs(br);
            let cc = match (binst.cond, bsrcs.len()) {
                (Some(c), 2) => {
                    let ar = get_reg(&mut self.asm, Reg::Rax, bsrcs[0]);
                    if let Some(v) = self.imm(br, 1).and_then(|v| i32::try_from(v as i64).ok()) {
                        self.asm.alu_ri(Alu::Cmp, ar, v);
                    } else {
                        let br_r = get_reg(&mut self.asm, Reg::Rcx, bsrcs[1]);
                        self.asm.alu_rr(Alu::Cmp, ar, br_r);
                    }
                    cc_of(c)
                }
                (_, 1) => {
                    let sel = get_reg(&mut self.asm, Reg::Rax, bsrcs[0]);
                    self.asm.test_ri32(sel, 1);
                    Cc::Ne
                }
                _ => unreachable!(),
            };
            self.asm.jcc(cc)
        };

        // The back edge's moves happen **at once** as far as the guest is
        // concerned (`a, b = b, a`), so a register is written only after
        // everything that still reads it has, and a cycle goes through `rax`.
        let mut moves: Vec<(Reg, Reg)> = Vec::new();
        let mut loads: Vec<(Reg, u64)> = Vec::new();
        for &(slot, temp) in &exit_pairs {
            let dst = find_slot_reg(slot);
            match temp_reg.get(temp.index()).copied().flatten() {
                Some(src) if src != dst => moves.push((dst, src)),
                Some(_) => {}
                None => loads.push((dst, consts[temp.index()].expect("checked above"))),
            }
        }
        while let Some(&(first, _)) = moves.first() {
            let free = moves
                .iter()
                .position(|&(dst, _)| moves.iter().all(|&(_, src)| src != dst));
            if let Some(k) = free {
                let (dst, src) = moves.swap_remove(k);
                self.asm.mov_rr(dst, src);
            } else {
                self.asm.mov_rr(Reg::Rax, first);
                for m in &mut moves {
                    if m.1 == first {
                        m.1 = Reg::Rax;
                    }
                }
            }
        }
        for (dst, value) in loads {
            self.asm.mov_ri(dst, value);
        }
        self.asm.alu_ri(Alu::Sub, Reg::Rdi, 1);
        let back = self.asm.jcc(Cc::Ne);
        self.asm.bind_to(back, loop_head);

        self.asm.bind(exit_loop);
        self.asm.mov_mr(Reg::Rbx, off::LINK_ROOM, Reg::Rdi);
        self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::SLOTS);
        for &(slot, r) in &slot_reg {
            self.asm.mov_mr(Reg::Rsi, i32::from(slot) * 8, r);
        }
        let mut to_end: Vec<Fixup> = vec![self.asm.jmp()];

        for (rollback, fixes) in &slow_bail {
            for f in fixes {
                self.asm.bind(*f);
            }
            if *rollback != 0
                && let Some(cells) = cells
            {
                self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
                self.asm
                    .alu_mi(Alu::Sub, Reg::Rdx, cells.used(), *rollback);
            }
            self.asm.mov_mr(Reg::Rbx, off::LINK_ROOM, Reg::Rdi);
            self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::SLOTS);
            for &(slot, r) in &slot_reg {
                self.asm.mov_mr(Reg::Rsi, i32::from(slot) * 8, r);
            }
            self.ctx_to_rdi();
            let packed = (u64::from(hi) << 32) | u64::from(cond.exit_head);
            self.asm.mov_ri(Reg::Rsi, packed);
            self.call(vt::HAND_OVER);
            self.no_more_rounds();
            to_end.push(self.asm.jmp());
        }
        if !entry_bail.is_empty() {
            for f in &entry_bail {
                self.asm.bind(*f);
            }
            self.asm.mov_mr(Reg::Rbx, off::LINK_ROOM, Reg::Rdi);
            self.ctx_to_rdi();
            let packed = (u64::from(hi) << 32) | u64::from(cond.exit_head);
            self.asm.mov_ri(Reg::Rsi, packed);
            self.call(vt::HAND_OVER);
            self.no_more_rounds();
            to_end.push(self.asm.jmp());
        }
        let end = self.asm.here();
        self.asm.bind(skip_all);
        for f in to_end {
            self.asm.bind_to(f, end);
        }
        true
    }
    /// Where this block may go back to its own entry without a call, what
    /// one round charges and retires, and — for a loop whose back edge is
    /// conditional — where its branch is. See the module docs' "Direct
    /// self-links" for why each condition is there.
    /// Whether `inst` is a memory access the register-resident fast loop can
    /// serve without any call: an inlinable, non-volatile load or store with
    /// the host's inline access and tick plans available.
    fn fast_mem_ok(&self, inst: &Inst) -> bool {
        let Some(mem) = inst.mem else {
            return false;
        };
        if !Self::inlinable(&mem) || self.ticks.is_none() {
            return false;
        }
        match inst.op {
            Opcode::LD => self.fast_load.is_some(),
            Opcode::ST => self.fast_store.is_some(),
            _ => false,
        }
    }

    fn fast_mem_clocks(&self, op: Opcode) -> Option<u64> {
        match op {
            Opcode::LD => self.fast_load.map(|(c, _)| c),
            Opcode::ST => self.fast_store.map(|(c, ..)| c),
            _ => None,
        }
    }

    fn self_link(&self) -> Option<Link> {
        if !self.links || !matches!(self.exit_policy, Exits::Stored { .. }) {
            return None;
        }
        let insts = self.block.insts();
        // The `goto_tb` back to the entry: the block's last instruction, or
        // the first terminator on the taken side of a conditional back edge.
        let at = insts.iter().position(|i| i.op.is_terminator())?;
        let last = &insts[at];
        if last.op != Opcode::GOTO_TB
            || last.imm.map(|k| k.bits() as u64) != Some(self.block.entry_pc)
        {
            return None;
        }
        // Nothing ahead of it reaches the host but the flush at its exit:
        // no access, no slot read by a call, no helper, no fence — and no
        // branch but at most one, which must jump over the `goto_tb`.
        let mut used_temps = vec![false; self.block.temp_count()];
        for i in 0..insts.len() {
            for t in self.block.srcs(i) {
                if t.index() < used_temps.len() {
                    used_temps[t.index()] = true;
                }
            }
        }
        let guard_ld = |i: usize| -> bool {
            insts[i].op == Opcode::LD
                && insts[i].mem.as_ref().is_some_and(|m| m.volatile)
                && insts[i].dst.is_none_or(|d| {
                    d.index() >= used_temps.len() || !used_temps[d.index()]
                })
        };
        let guard_br = |i: usize| -> bool {
            i + 1 < insts.len() && insts[i].op == Opcode::BRCOND && guard_ld(i + 1)
        };
        let mut branch = None;
        let mut access_ticks: Option<u64> = Some(0);
        for (i, (inst, &pure)) in insts[..at].iter().zip(&self.in_place).enumerate() {
            if guard_ld(i) || guard_br(i) {
                continue;
            }
            if inst.op == Opcode::LD || inst.op == Opcode::ST {
                if !self.fast_mem_ok(inst) {
                    return None;
                }
                if let Some(clocks) = self.fast_mem_clocks(inst.op) {
                    access_ticks = access_ticks.and_then(|t| t.checked_add(clocks));
                }
            } else if (calls_inside(inst.op) && !pure) || inst.op == Opcode::FENCE {
                return None;
            }
            if inst.op == Opcode::BRCOND {
                if branch.is_some() || (inst.aux as usize) <= at {
                    return None;
                }
                branch = Some(i);
            }
        }
        if branch.is_none() && at + 1 != insts.len() {
            return None;
        }
        let allowed_flush = |i: usize| {
            i < insts.len()
                && (self.fast_mem_ok(&insts[i]) || guard_ld(i) || guard_br(i))
        };
        let (lo_at, hi_at) = self.plan.at[at]?;
        let mut round_ticks = 0u32;
        for event in &self.plan.events[..hi_at as usize] {
            match *event {
                Event::Charge(t) => {
                    round_ticks = round_ticks.checked_add(u32::try_from(t).ok()?)?;
                }
                Event::Boundary { ticks, .. } => {
                    round_ticks = round_ticks.checked_add(u32::try_from(ticks).ok()?)?;
                }
                Event::Head { .. } => {}
            }
        }
        let access_ticks = u32::try_from(access_ticks?).ok()?;
        let ticks = round_ticks.checked_add(access_ticks)?;
        let Some(br) = branch else {
            if self.plan.at[..at]
                .iter()
                .enumerate()
                .any(|(i, r)| r.is_some() && !allowed_flush(i))
            {
                return None;
            }
            return Some(Link {
                at,
                ticks,
                cond: None,
            });
        };
        if self.plan.at[..at]
            .iter()
            .enumerate()
            .any(|(i, r)| r.is_some() != (i == br) && !(r.is_some() && allowed_flush(i)))
        {
            return None;
        }
        let (blo, bhi) = self.plan.at[br]?;
        Some(Link {
            at,
            ticks,
            cond: Some(CondLink {
                br,
                target: insts[br].aux as usize,
                body: (blo, bhi),
                exit_head: lo_at,
            }),
        })
    }

    /// The direct self-link, emitted ahead of the exit's flush: where the
    /// host has answered for this round ([`off::LINK_ROOM`] above what it
    /// charges) and the chain's budget allows another, owe the round's run
    /// to the next flush and its step to the next chain step, store the exit
    /// boundary as the exit would, and jump back to this block's own chain
    /// entry. Otherwise fall through into the exit as it always was — with,
    /// for a conditional back edge, the flush the branch's own was moved to
    /// ahead of the exit's.
    fn link(&mut self, link: Link) {
        let at = link.at;
        let ticks = u32::try_from(link.ticks).unwrap_or(u32::MAX);
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::LINK_ROOM);
        // Not asked yet in this entry: ask `vt::LINK(ctx, ticks)` which stores
        // the exact remaining round count in both `LINK_BUDGET` and `LINK_ROOM`.
        self.asm.alu_ri(Alu::Cmp, Reg::Rax, -1);
        let asked = self.asm.jcc(Cc::Ne);
        self.ctx_to_rdi();
        self.asm.mov_ri32(Reg::Rsi, ticks);
        self.call(vt::LINK);
        self.asm.bind(asked);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let slow = self.asm.jcc(Cc::E);
        self.asm.alu_ri(Alu::Sub, Reg::Rax, 1);
        self.asm.mov_mr(Reg::Rbx, off::LINK_ROOM, Reg::Rax);
        let only = self.entry_slots.clone();
        let stored = self.publish_exit_only(at, Some(&only));
        debug_assert!(stored, "a self-link whose exit is not stored in place");
        let back = self.asm.jmp();
        self.asm.bind_to(back, self.chain as usize);
        self.asm.bind(slow);
        // Not taken: the rounds that were are the host's before this one,
        // which the flushes that follow hand over.
        self.hand_over(link);
        if let Some(cond) = link.cond {
            self.flush(cond.body.0, cond.body.1);
        }
    }

    /// End this entry's linking. A fast loop that bailed out has the full
    /// body flush region by region, so that round must not also be owed
    /// whole by [`Compiler::link`].
    fn no_more_rounds(&mut self) {
        self.asm.mov_mi(Reg::Rbx, off::LINK_ROOM, 0);
        self.asm.mov_mi(Reg::Rbx, off::LINK_BUDGET, 0);
    }

    /// Hand the host the rounds a self-link owes it, if any: ahead of the
    /// first flush on every way out of the loop.
    fn hand_over(&mut self, link: Link) {
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::LINK_ROOM);
        self.asm.alu_rm(Alu::Cmp, Reg::Rax, Reg::Rbx, off::LINK_BUDGET);
        let none = self.asm.jcc(Cc::Ae);
        self.ctx_to_rdi();
        let second = link.cond.map_or(0, |c| c.exit_head);
        let hi = self.plan.at[link.at].map_or(0, |(_, hi)| hi);
        let packed = (u64::from(hi) << 32) | u64::from(second);
        self.asm.mov_ri(Reg::Rsi, packed);
        self.call(vt::HAND_OVER);
        self.asm.bind(none);
    }

    /// Where a conditional back edge's branch lands when it does not go
    /// round: the rounds owed handed over, the flush that was the branch's
    /// own, and on to the instruction it targets — past that one's flush,
    /// as every branch lands.
    fn fall_pad(&mut self, link: Link, fixup: Fixup) {
        let Some(cond) = link.cond else {
            return;
        };
        self.asm.bind(fixup);
        self.hand_over(link);
        self.flush(cond.body.0, cond.body.1);
        let f = self.asm.jmp();
        self.branches.push((f, cond.target));
    }

    /// Leave the block with `code` in `rax`.
    fn leave(&mut self, code: u64) {
        self.asm.mov_ri(Reg::Rax, code);
        let f = self.asm.jmp();
        self.exits.push(f);
    }

    // ---- operands ------------------------------------------------------

    fn frame(temp: Temp) -> i32 {
        (temp.index() as i32) * 8
    }

    /// The value of a constant the allocator gave no home, which every read
    /// of it has to produce for itself.
    ///
    /// `None` for everything else — including a constant a boundary names,
    /// which has a home like any other temporary and is read from it.
    fn absent(&self, temp: Temp) -> Option<u64> {
        if self.alloc.absent(temp) {
            self.consts.get(temp.index()).copied().flatten()
        } else {
            None
        }
    }

    /// Operand `k` of instruction `at`, when it is a constant.
    ///
    /// Whether or not the temporary has a home: a constant a boundary names is
    /// in a register *and* known, and reading the immediate is still one
    /// instruction fewer than reading the register.
    fn imm(&self, at: usize, k: usize) -> Option<u64> {
        let temp = self.block.srcs(at).get(k)?;
        self.consts.get(temp.index()).copied().flatten()
    }

    /// The host register `temp` lives in, if it lives in one.
    fn home(&self, temp: Temp) -> Option<Reg> {
        match self.alloc.home(temp) {
            Home::Reg(n) => Some(reg_of(n)),
            Home::Frame => None,
        }
    }

    /// Get `temp` into `reg`, which the caller may then destroy.
    ///
    /// A register-to-register move where the allocator gave it a home and a
    /// load out of the frame where it did not. The move is what the allocator
    /// bought: it is renamed away on any out-of-order host, where the load is
    /// an address computation and an L1 access even on a hit.
    fn load_temp(&mut self, reg: Reg, temp: Temp) {
        if let Some(value) = self.absent(temp) {
            // A constant with no home: this `mov` is the only place it exists.
            self.asm.mov_ri(reg, value);
            return;
        }
        match self.home(temp) {
            Some(home) => {
                if home != reg {
                    self.asm.mov_rr(reg, home);
                }
            }
            None => {
                let at = Self::frame(temp);
                self.asm.mov_rm(reg, Reg::R12, at);
            }
        }
    }

    /// A **read-only** operand: the register holding `temp`, without copying it
    /// when it already lives in one.
    ///
    /// The caller promises not to write the register this returns, which is
    /// why it is a separate method from [`Compiler::load_temp`] rather than an
    /// optimisation inside it. Every use of it below is an instruction that
    /// only reads its second operand — the `r/m` side of an `add`, the source
    /// of a `cmov`, the value a `test` looks at — and getting that wrong
    /// corrupts a temporary that is still live, which is exactly the class of
    /// bug that shows up three instructions later as a wrong guest register.
    fn operand(&mut self, scratch: Reg, temp: Temp) -> Reg {
        match self.home(temp) {
            // An absent constant has no home either, so it takes the same arm
            // a frame-homed temporary does and `load_temp` materializes it.
            Some(home) => home,
            None => {
                self.load_temp(scratch, temp);
                scratch
            }
        }
    }

    /// The register an op should compute into.
    ///
    /// The destination's own home where there is one, which turns the common
    /// three-instruction shape — fetch, operate, put back — into two, or into
    /// one where the destination inherited an operand's register. `rax`
    /// otherwise, which is the pre-allocator behaviour.
    ///
    /// `blocked` is the operands still read **after** the accumulator is first
    /// written: the right-hand side of a two-operand sequence. An operand read
    /// only *into* the accumulator is deliberately not blocked, and the reason
    /// is a property of the allocator rather than luck. A register is handed to
    /// the destination only out of the free set, and an operand's register is
    /// free at this instruction exactly when that operand's interval ended
    /// here — so `home(dst) == home(a)` *is* the statement that `a` is dead
    /// after this instruction, and writing over it is writing over a value
    /// nothing will read again.
    fn acc(&self, inst: &Inst, blocked: &[Temp]) -> Reg {
        let Some(dst) = inst.dst else { return Reg::Rax };
        let Some(home) = self.home(dst) else {
            return Reg::Rax;
        };
        if blocked.iter().any(|t| self.home(*t) == Some(home)) {
            Reg::Rax
        } else {
            home
        }
    }

    fn store_temp(&mut self, temp: Temp, reg: Reg) {
        let at = Self::frame(temp);
        self.asm.mov_mr(Reg::R12, at, reg);
    }

    /// Put `reg`'s value where `temp` lives — and, when the frame is also its
    /// home, in both places.
    ///
    /// The write-through is `ROADMAP.md` §9's precise-exception requirement in
    /// this backend. A temporary an [`InsnStart`](rsemu_ir::InsnStart) names
    /// is read by the *exception path*, out of the frame, from outside the
    /// generated code — so it reaches the frame at its definition, once, and
    /// stays right for the rest of the block because the IR is SSA. Everything
    /// else is dead the moment its last reader has run and never touches
    /// memory at all.
    fn commit(&mut self, temp: Temp, reg: Reg) {
        if let Some(home) = self.home(temp) {
            if home != reg {
                self.asm.mov_rr(home, reg);
            }
            if self.alloc.frame_backed(temp) {
                self.store_temp(temp, reg);
            }
        } else {
            self.store_temp(temp, reg);
        }
    }

    /// Canonicalise `reg` to `ty`, as `Interp::set` does.
    fn mask(&mut self, reg: Reg, ty: Type) {
        match ty {
            Type::I1 => self.asm.alu_ri(Alu::And, reg, 1),
            Type::I32 => self.asm.mov_rr32(reg, reg),
            Type::I64 => {}
            // Refused at `check_type`, so this is unreachable rather than
            // wrong; masking nothing is still the conservative answer.
            _ => {}
        }
    }

    /// Sign-extend the low `bits` of `reg` through the whole register.
    fn sext(&mut self, reg: Reg, bits: u32) {
        if bits < 64 {
            let shift = (64 - bits) as u8;
            self.asm.shift_ri(Shift::Shl, reg, shift);
            self.asm.shift_ri(Shift::Sar, reg, shift);
        }
    }

    /// Write `reg` into the instruction's destination.
    ///
    /// `ir::Interp` applies **two** masks here and this reproduces both: the
    /// arithmetic ops mask their result to the *instruction's* width, and every
    /// write then masks to the *destination temporary's*. Usually the two are
    /// the same type — `BlockBuilder::emit` allocates the destination with the
    /// instruction's type — but not always, and the exception is not exotic:
    /// [`Opcode::SETCOND`]'s type is the type it *compared* and its destination
    /// is one bit, which the verifier insists on.
    ///
    /// A destination **wider** than the instruction is refused, because there
    /// the two orders differ: the ops that do not mask to the instruction's
    /// width would keep bits this backend has already dropped. Nothing in the
    /// tree emits one, and refusing costs a block on the interpreter.
    ///
    /// `reg` is masked **in place**, so it must be a scratch register and
    /// never one [`Compiler::operand`] handed back — that one is some live
    /// temporary's home.
    fn write(&mut self, inst: &Inst, reg: Reg) -> Result<(), Refusal> {
        let (dst, dst_ty) = self.dst(inst)?;
        self.mask(reg, inst.ty);
        if dst_ty != inst.ty {
            self.mask(reg, dst_ty);
        }
        self.commit(dst, reg);
        Ok(())
    }

    /// The instruction's destination and its type, refusing what
    /// [`Compiler::write`] refuses.
    ///
    /// Split out for the lowerings that already know their result is
    /// canonical — a `setcc` is zero or one, a bitfield was just cut to its
    /// length — and so owe [`Compiler::commit`] and none of the masks. The
    /// refusals are not theirs to skip: a destination wider than the
    /// instruction is refused for every op, because that is the rule the rest
    /// of this file is written against.
    fn dst(&self, inst: &Inst) -> Result<(Temp, Type), Refusal> {
        let dst = inst
            .dst
            .ok_or(Refusal::Shape("this op must have a destination"))?;
        let dst_ty = self
            .block
            .type_of(dst)
            .ok_or(Refusal::Shape("the destination was never allocated"))?;
        check_type(dst_ty)?;
        if dst_ty.bits() > inst.ty.bits() {
            return Err(Refusal::Shape(
                "this op's destination is wider than the op's own type",
            ));
        }
        Ok((dst, dst_ty))
    }

    /// Keep the low `bits` of `reg` and clear the rest, given that everything
    /// from bit `known_zero` up is clear already.
    ///
    /// The cheapest instruction that does it: nothing when there is nothing
    /// left to clear, a 32-bit `mov` at exactly 32 (which zero-extends), an
    /// `and` with an immediate below that — the mask is at most 31 ones, so
    /// it is a positive `imm32` and sign-extension adds nothing — and the
    /// 64-bit mask through `rcx` only for the widths in between.
    fn keep_low(&mut self, reg: Reg, bits: u32, known_zero: u32) {
        if bits >= known_zero {
            return;
        }
        match bits {
            32 => self.asm.mov_rr32(reg, reg),
            0..=31 => self.asm.alu_ri(Alu::And, reg, ((1u32 << bits) - 1) as i32),
            _ => {
                self.asm.mov_ri(Reg::Rcx, (1u64 << bits) - 1);
                self.asm.alu_rr(Alu::And, reg, Reg::Rcx);
            }
        }
    }

    fn src(&self, at: usize, i: usize) -> Result<Temp, Refusal> {
        self.block
            .srcs(at)
            .get(i)
            .copied()
            .ok_or(Refusal::Shape("too few source operands"))
    }

    /// The same, refusing an operand whose type is not the instruction's.
    ///
    /// **The IR does not require the two to agree**, and the verifier does not
    /// check it — so an `i32` `rotl` over an `i64` operand is a legal block, and
    /// `ir::Interp` then computes on the operand's *own* width and masks the
    /// result at the instruction's. For the ops where the two answers differ —
    /// the rotates, the bit counts, `bswap`, and the widening multiplies —
    /// reproducing that would mean carrying the interpreter's accident into
    /// generated code, and doing anything else would be a silent divergence.
    /// So it is refused, and the interpreter runs the block.
    ///
    /// Neither frontend in the tree emits one: `cpu::riscv::lift` truncates to
    /// `i32` before every word-width operation, and `cpu::x86::lift` is `i64`
    /// and `i1` throughout. The narrower ops — `add`, `and`, `shl` and their
    /// neighbours — are unaffected either way, because masking the result is
    /// the whole difference, so they are not checked.
    fn src_typed(&self, at: usize, i: usize, ty: Type) -> Result<Temp, Refusal> {
        let temp = self.src(at, i)?;
        if self.block.type_of(temp) == Some(ty) {
            Ok(temp)
        } else {
            Err(Refusal::Shape(
                "this op's operand is not the op's own type, and the interpreter \
                 would compute at the operand's width",
            ))
        }
    }

    // ---- calls ---------------------------------------------------------

    /// `call [r14 + slot]`, with the context already in `rdi`.
    fn call(&mut self, slot: i32) {
        self.asm.call_m(Reg::R14, slot);
    }

    fn ctx_to_rdi(&mut self) {
        self.asm.mov_rr(Reg::Rdi, Reg::Rbx);
    }

    /// Add one to a `u64` context field, in one instruction and without
    /// destroying a register.
    fn bump(&mut self, field: i32) {
        self.asm.alu_mi(Alu::Add, Reg::Rbx, field, 1);
    }

    /// Replay events `lo .. hi`: the region's charges and boundaries.
    ///
    /// See the module docs for why the range is exactly what ran, and
    /// [`rt`](super::rt)'s `flush_thunk` for what it does with it.
    fn flush(&mut self, lo: u32, hi: u32) {
        if let Some(cells) = self.ticks
            && let Some(whole) = self.whole(lo)
        {
            self.flush_in_place(cells, whole, lo, hi);
            return;
        }
        self.flush_called(lo, hi);
    }

    /// The summary at `lo`, where `flush_thunk` would find one it can use:
    /// an [`Event::Head`] whose last boundary, and the one before it when
    /// the range passes two, are records the block has.
    fn whole(&self, lo: u32) -> Option<Whole> {
        let &Event::Head {
            need,
            before,
            after,
            count,
            last,
        } = self.plan.events.get(lo as usize)?
        else {
            return None;
        };
        let mark = self.block.marks().get(last as usize)?;
        if count > 1 && last == 0 {
            return None;
        }
        let prev = if count > 1 {
            Some(end_of(self.block.marks().get(last as usize - 1)?))
        } else {
            None
        };
        Some(Whole {
            need,
            before,
            after,
            count,
            last: i32::try_from(last).ok()?,
            pc: mark.pc,
            end: end_of(mark),
            prev,
        })
    }

    /// A flush made in the block's own code, for a host that published its
    /// tick cells ([`FastMem::tick_plan`](crate::FastMem::tick_plan)).
    ///
    /// This is `flush_thunk`'s whole-range path, instruction for
    /// instruction, and nothing else of it: the same three tests in the
    /// same order — a replay already under way ([`off::RESUME`]), a summary
    /// at `lo` (settled here, by [`Compiler::whole`]), the host's headroom
    /// against the summary's `need` — and then the same seven fields of the
    /// context written with the same values. The one difference is the
    /// host's half: where the thunk calls
    /// [`IrHost::stretch`](rsemu_ir::IrHost::stretch), this adds the
    /// stretch's ticks to the host's count, which is what that host
    /// promised the call is. Any test failing is the call, out of line
    /// ([`Compiler::flush_stubs`]), which then makes all three again for
    /// itself — so *whether* a range is replayed whole, and everything a
    /// range that is not does, are exactly what they were.
    ///
    /// `rax` and `rcx` only, both scratch: every flush is a call site to
    /// the allocator already, so nothing lives in either across this point.
    fn flush_in_place(&mut self, cells: TickCells, whole: Whole, lo: u32, hi: u32) {
        let mut slow: Vec<Fixup> = Vec::new();
        // A deferred load's slow path may have replayed part of this range
        // already, and only a range holding one can have been.
        if self.plan.access.iter().flatten().any(|&(l, _)| l == lo) {
            self.asm
                .alu_mi(Alu::Cmp, Reg::Rbx, off::RESUME, lo.cast_signed());
            slow.push(self.asm.jcc(Cc::A));
        }
        let total = i32::from(whole.before) + i32::from(whole.after);
        // The host pointer, always: the boundary cells below are written
        // through it even when this flush moves no tick.
        self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::HOST);
        if whole.need != 0 {
            // `room = limit.saturating_sub(used)`, and `room < need` is the
            // call. A borrow is a room of zero, which is below any `need`
            // that is not zero — and a `need` of zero asks nothing, exactly
            // as zero headroom satisfies it in the thunk.
            self.asm.mov_rm(Reg::Rcx, Reg::Rax, cells.limit());
            self.asm.alu_rm(Alu::Sub, Reg::Rcx, Reg::Rax, cells.used());
            slow.push(self.asm.jcc(Cc::B));
            self.asm.alu_ri(Alu::Cmp, Reg::Rcx, i32::from(whole.need));
            slow.push(self.asm.jcc(Cc::B));
        }
        if total != 0 {
            self.asm.alu_mi(Alu::Add, Reg::Rax, cells.used(), total);
        }
        // `retired = ticks + before`, `ticks = retired + after`.
        self.asm.mov_rm(Reg::Rcx, Reg::Rbx, off::TICKS);
        if whole.before != 0 {
            self.asm.alu_ri(Alu::Add, Reg::Rcx, i32::from(whole.before));
        }
        self.asm.mov_mr(Reg::Rbx, off::RETIRED, Reg::Rcx);
        if whole.after != 0 {
            self.asm.alu_ri(Alu::Add, Reg::Rcx, i32::from(whole.after));
        }
        if total != 0 {
            self.asm.mov_mr(Reg::Rbx, off::TICKS, Reg::Rcx);
        }
        // The boundary state a called stretch would have left in the host,
        // written to the host's own cells and in the same order: a range of
        // more than one boundary retires the one before `last` with no access
        // of its own, and a range of one retires what the host still had open.
        // `whole.prev` is `Some` exactly when there was one.
        let (has_deferred_in_last, has_deferred_in_prev) = {
            let mut last_d = false;
            let mut prev_d = false;
            let mut cur_mark: Option<u32> = None;
            let last_mark = u32::try_from(whole.last).ok();
            let prev_mark = last_mark.and_then(|m| m.checked_sub(1));
            for (i, inst) in self.block.insts().iter().enumerate() {
                if inst.op == Opcode::INSN_START {
                    cur_mark = Some(inst.aux);
                } else if let Some((l, _)) = self.plan.access[i]
                    && l == lo
                {
                    if cur_mark == last_mark {
                        last_d = true;
                    } else if whole.prev.is_some() && cur_mark == prev_mark {
                        prev_d = true;
                    }
                }
            }
            (last_d, prev_d)
        };
        match whole.prev {
            Some(prev) => {
                let (value, ok) = prev.map_or((0, 0), |end| (end, 1));
                if let Ok(v) = i32::try_from(value) {
                    self.asm.mov_mi(Reg::Rax, cells.end(), v);
                } else {
                    self.asm.mov_ri(Reg::Rcx, value);
                    self.asm.mov_mr(Reg::Rax, cells.end(), Reg::Rcx);
                }
                self.asm.mov_mi(Reg::Rax, cells.end_ok(), ok);
                self.asm
                    .mov_mi(Reg::Rax, cells.end_access(), i32::from(has_deferred_in_prev));
            }
            None => {
                self.asm.mov_rm(Reg::Rcx, Reg::Rax, cells.cur_end());
                self.asm.mov_mr(Reg::Rax, cells.end(), Reg::Rcx);
                self.asm.mov_rm(Reg::Rcx, Reg::Rax, cells.cur_end_ok());
                self.asm.mov_mr(Reg::Rax, cells.end_ok(), Reg::Rcx);
                self.asm.mov_rm(Reg::Rcx, Reg::Rax, cells.cur_access());
                self.asm.mov_mr(Reg::Rax, cells.end_access(), Reg::Rcx);
            }
        }
        let (value, ok) = whole.end.map_or((0, 0), |end| (end, 1));
        if let Ok(v) = i32::try_from(value) {
            self.asm.mov_mi(Reg::Rax, cells.cur_end(), v);
        } else {
            self.asm.mov_ri(Reg::Rcx, value);
            self.asm.mov_mr(Reg::Rax, cells.cur_end(), Reg::Rcx);
        }
        self.asm.mov_mi(Reg::Rax, cells.cur_end_ok(), ok);
        self.asm
            .mov_mi(Reg::Rax, cells.cur_access(), i32::from(has_deferred_in_last));
        self.asm
            .alu_mi(Alu::Add, Reg::Rbx, off::BOUNDARIES, i32::from(whole.count));
        self.asm.mov_mi(Reg::Rbx, off::MARK, whole.last);
        self.asm.mov_mi(Reg::Rbx, off::PUBLISHED, 0);
        if let Ok(pc) = i32::try_from(whole.pc) {
            self.asm.mov_mi(Reg::Rbx, off::BOUNDARY_PC, pc);
        } else {
            self.asm.mov_ri(Reg::Rax, whole.pc);
            self.asm.mov_mr(Reg::Rbx, off::BOUNDARY_PC, Reg::Rax);
        }
        self.asm
            .mov_mi(Reg::Rbx, off::COMMITTED, i32::from(whole.after != 0));
        self.ticked = true;
        if !slow.is_empty() {
            self.stubs.push(Stub {
                from: slow,
                lo,
                hi,
                back: self.asm.here(),
            });
        }
    }

    /// The calls the flushes made in place fall back to. Past the block's
    /// last terminator, which every path leaves through, so nothing falls
    /// into them; each returns to the instruction after its flush.
    fn flush_stubs(&mut self) {
        for stub in ::core::mem::take(&mut self.stubs) {
            for f in stub.from {
                self.asm.bind(f);
            }
            self.flush_called(stub.lo, stub.hi);
            let back = self.asm.jmp();
            self.asm.bind_to(back, stub.back);
        }
    }

    /// A flush through [`vt::FLUSH`].
    fn flush_called(&mut self, lo: u32, hi: u32) {
        self.ctx_to_rdi();
        self.asm.mov_ri32(Reg::Rsi, lo);
        self.asm.mov_ri32(Reg::Rdx, hi);
        self.call(vt::FLUSH);
        // A non-zero answer means the replay stopped at a boundary because
        // `IrHost::spent` said the tick allowance was gone, so the block
        // leaves at that boundary rather than running on to its terminator.
        // Two instructions and a never-taken branch, paid once per *region*
        // rather than once per guest instruction -- which is what makes a
        // budget a block can leave at cheap enough to have at all. The
        // alternative was the caller refusing to start any block whose worst
        // case did not fit, and on a real x86 guest that refusal was 2.02% of
        // every instruction executed.
        //
        // Emitted only where the answer can be non-zero. `flush_thunk` stops
        // at a boundary and nowhere else, and never at an exit boundary, so a
        // region holding no other kind cannot end the block however spent the
        // allowance is. That is most of a block's last region and every region
        // that is only charges, and it is nine bytes of a hot loop each time:
        // the cost of this mechanism is code size rather than branches, and
        // `benches/x86_dispatch.rs`'s `load-heavy` -- a flush at nearly every
        // guest instruction -- is where that shows.
        if self.plan.can_stop(lo, hi) {
            self.asm.test_rr(Reg::Rax, Reg::Rax);
            let f = self.asm.jcc(Cc::Ne);
            self.spent.push(f);
        }
    }

    /// The sequence a faulting access jumps to: record where and why, and
    /// leave. `rax` holds the error code on entry.
    ///
    /// No flush: this is only ever emitted inside a load or a store, which is
    /// a region boundary, so everything up to the faulting access has already
    /// been replayed — which is exactly what makes the fault's reported tick
    /// count the interpreter's.
    fn fault(&mut self, at: usize) -> Result<(), Refusal> {
        let at = i32::try_from(at).map_err(|_| Refusal::Shape("the block is too long"))?;
        self.asm.mov_mr(Reg::Rbx, off::FAULT_ERROR, Reg::Rax);
        self.asm.mov_mi(Reg::Rbx, off::FAULT_AT, at);
        self.leave(status::FAULT);
        Ok(())
    }

    // ---- the opcodes ---------------------------------------------------

    fn inst(&mut self, at: usize, inst: &Inst) -> Result<(), Refusal> {
        let op = inst.op;
        if !compiles(op) {
            return Err(Refusal::Op(op));
        }
        check_type(inst.ty)?;
        let w = inst.ty.bits();

        match op {
            // A constant with no home emits nothing here: its readers take
            // it as an immediate. `constants` only admits a `mov` that
            // `write` would have accepted, so nothing is skipped that would
            // have been refused.
            Opcode::MOV if inst.dst.is_some_and(|d| self.absent(d).is_some()) => {}
            Opcode::MOV => {
                let acc = self.acc(inst, &[]);
                match (self.block.srcs(at).first().copied(), inst.imm) {
                    (Some(s), _) => self.load_temp(acc, s),
                    (None, Some(c)) => self.asm.mov_ri(acc, c.bits() as u64),
                    (None, None) => {
                        return Err(Refusal::Shape("a mov needs a source or an immediate"));
                    }
                }
                self.write(inst, acc)?;
            }
            Opcode::GET_SLOT => {
                let slot = inst.aux & 0xffff;
                if self.in_place[at] {
                    // The host's own array, read where it is: no call, and so
                    // no flush ahead of this either (`plan`). `reads_in_place`
                    // is why this read may skip the thunk, and `rt::Engine`
                    // is why `Ctx::slots` is not null here.
                    self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::SLOTS);
                    // At most 0xffff * 8, which a displacement holds.
                    self.asm.mov_rm(Reg::Rax, Reg::Rax, (slot * 8) as i32);
                } else {
                    self.ctx_to_rdi();
                    self.asm.mov_ri32(Reg::Rsi, slot);
                    self.call(vt::GET_SLOT);
                }
                self.write(inst, Reg::Rax)?;
            }
            Opcode::EXT_S => {
                let s = self.src(at, 0)?;
                let from = self
                    .block
                    .type_of(s)
                    .ok_or(Refusal::Shape("the source was never allocated"))?;
                check_type(from)?;
                let acc = self.acc(inst, &[]);
                self.load_temp(acc, s);
                self.sext(acc, from.bits());
                self.write(inst, acc)?;
            }
            Opcode::EXT_Z | Opcode::TRUNC => {
                // Both are a mask to the destination's width, and the
                // destination is never the wider of the two types (`dst`), so
                // its width is the only one that takes anything off.
                let s = self.src(at, 0)?;
                let (dst, dst_ty) = self.dst(inst)?;
                let acc = self.acc(inst, &[]);
                if dst_ty == Type::I32 {
                    // The copy and the truncation in one instruction: a
                    // 32-bit `mov` clears the upper half of its destination.
                    let from = self.operand(Reg::Rax, s);
                    self.asm.mov_rr32(acc, from);
                } else {
                    self.load_temp(acc, s);
                    self.mask(acc, dst_ty);
                }
                self.commit(dst, acc);
            }
            Opcode::BSWAP => {
                let lane = match inst.imm {
                    Some(c) => u32::try_from(c.bits())
                        .map_err(|_| Refusal::Shape("the lane width is absurd"))?,
                    None => w,
                };
                if !matches!(lane, 8 | 16 | 32 | 64) || lane > w || !w.is_multiple_of(lane) {
                    return Err(Refusal::Shape(
                        "a bswap lane is 8, 16, 32 or 64 bits and divides the type",
                    ));
                }
                let s = self.src_typed(at, 0, inst.ty)?;
                self.load_temp(Reg::Rax, s);
                if lane == w && (w == 32 || w == 64) {
                    // The whole-type case, which is one instruction.
                    if w == 64 {
                        self.asm.bswap64(Reg::Rax);
                    } else {
                        self.asm.bswap32(Reg::Rax);
                    }
                } else {
                    // A lane narrower than the type: `BSWAP` cannot express it,
                    // so it is the swap cascade — bytes within halfwords, then
                    // halfwords within words, then words — stopped at the lane
                    // width. x86's `BSWAP r16` is documented as undefined, and
                    // ARM's `REV16` is exactly this shape, which is why the op
                    // carries a lane width at all.
                    //
                    // The masks span the whole register rather than the type's
                    // width, which is correct because a value is held
                    // canonically masked: the bits above `w` are zero going in
                    // and are masked off again coming out.
                    for (shift, mask) in [
                        (8u8, 0x00ff_00ff_00ff_00ffu64),
                        (16, 0x0000_ffff_0000_ffff),
                        (32, 0x0000_0000_ffff_ffff),
                    ] {
                        if lane <= u32::from(shift) {
                            break;
                        }
                        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
                        self.asm.mov_ri(Reg::Rdx, mask);
                        self.asm.alu_rr(Alu::And, Reg::Rcx, Reg::Rdx);
                        self.asm.shift_ri(Shift::Shl, Reg::Rcx, shift);
                        self.asm.shift_ri(Shift::Shr, Reg::Rax, shift);
                        self.asm.alu_rr(Alu::And, Reg::Rax, Reg::Rdx);
                        self.asm.alu_rr(Alu::Or, Reg::Rax, Reg::Rcx);
                    }
                }
                self.write(inst, Reg::Rax)?;
            }
            Opcode::DEPOSIT => {
                let (pos, len) = bitfield_parts(inst.aux);
                let field = field_mask(pos, len, w)
                    .ok_or(Refusal::Shape("the bitfield leaves the type"))?;
                let into = self.src(at, 0)?;
                let what = self.src(at, 1)?;
                self.load_temp(Reg::Rax, into);
                self.asm.mov_ri(Reg::Rcx, !field);
                self.asm.alu_rr(Alu::And, Reg::Rax, Reg::Rcx);
                self.load_temp(Reg::Rcx, what);
                if pos > 0 {
                    self.asm.shift_ri(Shift::Shl, Reg::Rcx, pos as u8);
                }
                self.asm.mov_ri(Reg::Rdx, field);
                self.asm.alu_rr(Alu::And, Reg::Rcx, Reg::Rdx);
                self.asm.alu_rr(Alu::Or, Reg::Rax, Reg::Rcx);
                self.write(inst, Reg::Rax)?;
            }
            Opcode::EXTRACT => {
                let (pos, len) = bitfield_parts(inst.aux);
                field_mask(pos, len, w).ok_or(Refusal::Shape("the bitfield leaves the type"))?;
                let s = self.src(at, 0)?;
                let (dst, dst_ty) = self.dst(inst)?;
                // Shift first and cut afterwards, where `ir::Interp` cuts and
                // then shifts: the same bits either way, and this way round
                // the mask starts at bit zero, so it is an immediate or no
                // instruction at all instead of a 64-bit constant in a
                // register. The cut is to the field's length or the
                // destination's width, whichever is shorter — the two masks
                // the interpreter applies, as one.
                let acc = self.acc(inst, &[]);
                self.load_temp(acc, s);
                if pos > 0 {
                    self.asm.shift_ri(Shift::Shr, acc, pos as u8);
                }
                self.keep_low(acc, len.min(dst_ty.bits()), 64 - pos);
                self.commit(dst, acc);
            }
            Opcode::ADD | Opcode::SUB | Opcode::AND | Opcode::OR | Opcode::XOR => {
                let a = self.src(at, 0)?;
                let b = self.src(at, 1)?;
                let alu = match op {
                    Opcode::ADD => Alu::Add,
                    Opcode::SUB => Alu::Sub,
                    Opcode::AND => Alu::And,
                    Opcode::OR => Alu::Or,
                    _ => Alu::Xor,
                };
                // `op r/m64, imm32` sign-extends its immediate, so it is the
                // same operation as the register form exactly when the
                // constant survives that round trip.
                if let Some(imm) = self.imm(at, 1).and_then(simm32) {
                    // `b` is not read at all, so nothing is blocked.
                    let acc = self.acc(inst, &[]);
                    self.load_temp(acc, a);
                    self.asm.alu_ri(alu, acc, imm);
                    self.write(inst, acc)?;
                } else {
                    let acc = self.acc(inst, &[b]);
                    self.load_temp(acc, a);
                    let rhs = self.operand(Reg::Rcx, b);
                    self.asm.alu_rr(alu, acc, rhs);
                    self.write(inst, acc)?;
                }
            }
            Opcode::ANDC => {
                let a = self.src(at, 0)?;
                let b = self.src(at, 1)?;
                // `b` is read after the accumulator is first written, so the
                // accumulator may not be the register `b` lives in.
                let acc = self.acc(inst, &[b]);
                self.load_temp(acc, a);
                self.load_temp(Reg::Rcx, b);
                self.asm.not(Reg::Rcx);
                self.asm.alu_rr(Alu::And, acc, Reg::Rcx);
                self.write(inst, acc)?;
            }
            Opcode::MUL => {
                let a = self.src(at, 0)?;
                let b = self.src(at, 1)?;
                let acc = self.acc(inst, &[b]);
                self.load_temp(acc, a);
                let rhs = self.operand(Reg::Rcx, b);
                self.asm.imul_rr(acc, rhs);
                self.write(inst, acc)?;
            }
            Opcode::NEG => {
                let a = self.src(at, 0)?;
                let acc = self.acc(inst, &[]);
                self.load_temp(acc, a);
                self.asm.neg(acc);
                self.write(inst, acc)?;
            }
            Opcode::NOT => {
                let a = self.src(at, 0)?;
                let acc = self.acc(inst, &[]);
                self.load_temp(acc, a);
                self.asm.not(acc);
                self.write(inst, acc)?;
            }
            Opcode::MULU2 | Opcode::MULS2 => self.widening_multiply(at, inst, w)?,
            Opcode::DIV_S | Opcode::DIV_U | Opcode::REM_S | Opcode::REM_U => {
                self.divide(at, inst, w)?;
            }
            Opcode::SHL | Opcode::SHR | Opcode::SAR => self.shift(at, inst, w)?,
            Opcode::ROTL | Opcode::ROTR => {
                if w != 32 && w != 64 {
                    return Err(Refusal::Shape("a rotate is 32 or 64 bits wide"));
                }
                let a = self.src_typed(at, 0, inst.ty)?;
                let b = self.src(at, 1)?;
                let sh = if op == Opcode::ROTL {
                    Shift::Rol
                } else {
                    Shift::Ror
                };
                self.load_temp(Reg::Rax, a);
                if let Some(amount) = self.imm(at, 1) {
                    // Reduced here, as `ir::Interp` reduces it. A whole number
                    // of turns emits nothing: the value is the op's own type
                    // (`src_typed`), so it is already canonical.
                    let n = (amount % u64::from(w)) as u8;
                    if n != 0 && w == 64 {
                        self.asm.shift_ri(sh, Reg::Rax, n);
                    } else if n != 0 {
                        self.asm.shift_ri32(sh, Reg::Rax, n);
                    }
                } else {
                    self.load_temp(Reg::Rcx, b);
                    // `cl` is masked to six bits at 64 and five at 32, which
                    // is exactly the amount modulo the width the IR asks for.
                    if w == 64 {
                        self.asm.shift_rcl(sh, Reg::Rax);
                    } else {
                        self.asm.shift_rcl32(sh, Reg::Rax);
                    }
                }
                self.write(inst, Reg::Rax)?;
            }
            Opcode::ROTLC | Opcode::ROTRC => self.rotate_through_carry(at, inst, w)?,
            Opcode::CLZ | Opcode::CTZ => self.count_zeros(at, inst, w)?,
            Opcode::POPCOUNT => {
                let a = self.src_typed(at, 0, inst.ty)?;
                self.load_temp(Reg::Rax, a);
                self.popcount();
                self.write(inst, Reg::Rax)?;
            }
            Opcode::SETCOND => {
                let cond = inst
                    .cond
                    .ok_or(Refusal::Shape("a comparison needs a condition"))?;
                let (dst, _) = self.dst(inst)?;
                let cc = self.compare(at, cond, w)?;
                // `Asm::setcc` zero-extends, so this is a canonical zero or
                // one at any width and there is nothing for a mask to remove.
                self.asm.setcc(cc, Reg::Rax);
                self.commit(dst, Reg::Rax);
            }
            Opcode::MOVCOND => self.movcond(at, inst, w)?,
            Opcode::BRCOND => self.brcond(at, inst, w)?,
            Opcode::LD => self.load(at, inst)?,
            Opcode::ST => self.store(at, inst)?,
            // A guest barrier, inline: three bytes and no call.
            //
            // **`mfence`, not nothing.** x86-TSO gives store-store and
            // load-load ordering for free, so a guest barrier that only
            // needed those two would compile to no instruction at all — and
            // that is not what the IR's fence means. `IrHost::fence`'s
            // contract is a `SeqCst` host fence, chosen there because it is
            // the only ordering that also forbids **store-then-load**, which
            // is precisely the reordering x86 *does* perform and precisely
            // what a guest executed a barrier to defeat. `MFENCE` is the one
            // instruction of the three that drains the store buffer against a
            // later load — *Intel SDM* volume 3 §9.2.3.4 is that reordering
            // spelled out (*Loads May Be Reordered with Older Stores to
            // Different Locations*), and volume 2B's `MFENCE` page is the
            // encoding. `SFENCE` and `LFENCE` are the no-ops this would be if
            // the weakening were taken.
            //
            // The store to `committed` is `Interp`'s, in `Interp`'s order: a
            // fence is an outward act other observers may already have seen,
            // so a `Retry` after it has nothing left to restart from. `plan`
            // makes this a region boundary so that the store lands *after*
            // the bookkeeping it follows has been replayed.
            //
            // What this does not do is call `IrHost::fence`. Generated code
            // performs the fence itself, the same way an inlined load
            // performs an access `IrHost::load` would otherwise have made,
            // and for the same reason: the default body is a `SeqCst` host
            // fence, which on this host *is* this instruction, and a host
            // that wanted more from it would have to say so through a seam
            // that does not exist yet. Every `IrHost` in the tree takes the
            // default.
            Opcode::FENCE => {
                self.asm.mov_mi(Reg::Rbx, off::COMMITTED, 1);
                self.asm.mfence();
            }
            // Both of these emit **nothing**. Everything they do is an
            // [`Event`] in the region's flush — see the module docs — and
            // [`plan`] is where a malformed one is refused.
            Opcode::CHARGE | Opcode::INSN_START => {}
            Opcode::GOTO_TB => {
                let pc = inst
                    .imm
                    .ok_or(Refusal::Shape("a goto_tb needs its successor's PC"))?
                    .bits() as u64;
                self.publish_exit(at);
                self.asm.mov_ri(Reg::Rax, pc);
                self.asm.mov_mr(Reg::Rbx, off::OUT_PC, Reg::Rax);
                self.leave(status::GOTO);
            }
            Opcode::EXIT_TB => {
                self.publish_exit(at);
                self.leave(status::EXIT);
            }
            Opcode::LOOKUP_AND_GOTO => {
                let s = self.src(at, 0)?;
                self.publish_exit(at);
                self.load_temp(Reg::Rax, s);
                self.asm.mov_mr(Reg::Rbx, off::OUT_PC, Reg::Rax);
                self.leave(status::LOOKUP);
            }
            Opcode::CALL_HELPER => self.helper(at, inst)?,
            other => return Err(Refusal::Op(other)),
        }
        Ok(())
    }

    /// A pure helper: its operands into the context, one call, and its
    /// results out of the context.
    ///
    /// Not a region boundary ([`observed_call`]): nothing is flushed ahead of
    /// it, nothing published, nothing committed — exactly what `ir::Interp`
    /// does for a helper whose `aux` carries
    /// [`HELPER_PURE`](rsemu_ir::HELPER_PURE). A helper that is not pure
    /// would owe all three, and is refused rather than half-lowered.
    ///
    /// The operands go through memory, one `mov` pair each, rather than
    /// through argument registers: a value whose home is `r8` or `r9` would
    /// otherwise have to be moved in an order that does not overwrite
    /// another operand first. A failing helper leaves the block with
    /// [`status::HELPER`], and the run ends in its error.
    fn helper(&mut self, at: usize, inst: &Inst) -> Result<(), Refusal> {
        if !rsemu_ir::helper_is_pure(inst.aux) {
            return Err(Refusal::Shape(
                "only a pure helper is compiled; any other is a barrier this backend does not lower",
            ));
        }
        let srcs = self.block.srcs(at);
        if srcs.len() > super::rt::HELPER_ARGS {
            return Err(Refusal::Shape(
                "a helper has more operands than the context holds",
            ));
        }
        for (k, &s) in srcs.iter().enumerate() {
            let ty = self
                .block
                .type_of(s)
                .ok_or(Refusal::Shape("the operand was never allocated"))?;
            check_type(ty)?;
            self.load_temp(Reg::Rax, s);
            self.asm
                .mov_mr(Reg::Rbx, off::HELPER_ARGS + 8 * k as i32, Reg::Rax);
        }
        self.ctx_to_rdi();
        self.asm.mov_ri32(Reg::Rsi, rsemu_ir::helper_id(inst.aux));
        self.asm.mov_ri32(Reg::Rdx, srcs.len() as u32);
        self.call(vt::HELPER);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let ok = self.asm.jcc(Cc::E);
        self.leave(status::HELPER);
        self.asm.bind(ok);
        if inst.dst.is_some() {
            self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::HELPER_OUT);
            self.write(inst, Reg::Rax)?;
        }
        if let Some(dst2) = inst.dst2 {
            // Masked to its own type, which is all `Interp::set` does to it.
            let ty = self
                .block
                .type_of(dst2)
                .ok_or(Refusal::Shape("the destination was never allocated"))?;
            check_type(ty)?;
            self.asm.mov_rm(Reg::Rax, Reg::Rbx, off::HELPER_OUT + 8);
            self.mask(Reg::Rax, ty);
            self.commit(dst2, Reg::Rax);
        }
        Ok(())
    }

    /// `cmp` the first two operands of instruction `at` and return the
    /// condition to branch on.
    ///
    /// Signed comparisons at a width below 64 need the values sign-extended
    /// first: temporaries are held zero-extended, so `-1` as an `i32` is
    /// `0xffff_ffff` and would compare *above* zero rather than below it.
    ///
    /// A constant right-hand side is compared as an immediate where it fits
    /// one — which is most of them, and all of the commonest: a flag is a
    /// comparison against zero. For a signed comparison the constant is
    /// sign-extended at the comparison's width *here*, exactly as the register
    /// form does it at run time, and it is that value which has to fit.
    fn compare(&mut self, at: usize, cond: Cond, w: u32) -> Result<Cc, Refusal> {
        let (a, b) = (self.src(at, 0)?, self.src(at, 1)?);
        let signed = matches!(cond, Cond::LtS | Cond::LeS | Cond::GtS | Cond::GeS);
        let imm = self.imm(at, 1).and_then(|c| {
            let c = if signed && w < 64 {
                let shift = 64 - w;
                (((c << shift) as i64) >> shift) as u64
            } else {
                c
            };
            simm32(c)
        });
        if signed {
            // A signed comparison rewrites its operands, so neither may be
            // the register a live temporary is sitting in.
            self.load_temp(Reg::Rax, a);
            self.sext(Reg::Rax, w);
            match imm {
                Some(imm) => self.asm.alu_ri(Alu::Cmp, Reg::Rax, imm),
                None => {
                    self.load_temp(Reg::Rcx, b);
                    self.sext(Reg::Rcx, w);
                    self.asm.alu_rr(Alu::Cmp, Reg::Rax, Reg::Rcx);
                }
            }
        } else {
            // An unsigned one only reads them, so both stay where they live.
            let lhs = self.operand(Reg::Rax, a);
            match imm {
                Some(imm) => self.asm.alu_ri(Alu::Cmp, lhs, imm),
                None => {
                    let rhs = self.operand(Reg::Rcx, b);
                    self.asm.alu_rr(Alu::Cmp, lhs, rhs);
                }
            }
        }
        Ok(cc_of(cond))
    }

    fn movcond(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let srcs = self.block.srcs(at);
        match (inst.cond, srcs.len()) {
            (Some(cond), 4) => {
                let (t, f) = (self.src(at, 2)?, self.src(at, 3)?);
                let cc = self.compare(at, cond, w)?;
                // `mov` does not touch the flags, so the two candidates can be
                // fetched between the compare and the conditional move.
                self.load_temp(Reg::Rax, t);
                let other = self.operand(Reg::Rcx, f);
                self.asm.cmovcc(invert(cc), Reg::Rax, other);
            }
            (_, 3) => {
                let sel = self.src(at, 0)?;
                let (t, f) = (self.src(at, 1)?, self.src(at, 2)?);
                let bit = self.operand(Reg::Rdx, sel);
                self.asm.test_ri32(bit, 1);
                self.load_temp(Reg::Rax, t);
                let other = self.operand(Reg::Rcx, f);
                // Zero means the selector's low bit was clear, so take `f`.
                self.asm.cmovcc(Cc::E, Reg::Rax, other);
            }
            _ => {
                return Err(Refusal::Shape(
                    "a movcond takes a selector and two values, or a condition and four",
                ));
            }
        }
        self.write(inst, Reg::Rax)
    }

    fn brcond(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let target = inst.aux as usize;
        // Forward only, and inside the block. `Liveness` is a single backward
        // walk that is exact for forward control flow and silently wrong for a
        // loop, the verifier enforces it, and a compiled backward branch would
        // additionally have no step limit to stop it (`ir::Interp`'s does).
        if target <= at || target >= self.block.insts().len() {
            return Err(Refusal::Shape(
                "a brcond branches forward, inside the block",
            ));
        }
        let cc = match (inst.cond, self.block.srcs(at).len()) {
            (Some(cond), 2) => self.compare(at, cond, w)?,
            (_, 1) => {
                let sel = self.src(at, 0)?;
                let bit = self.operand(Reg::Rax, sel);
                self.asm.test_ri32(bit, 1);
                Cc::Ne
            }
            _ => {
                return Err(Refusal::Shape(
                    "a brcond takes a selector, or a condition and two values",
                ));
            }
        };
        let f = self.asm.jcc(cc);
        if self.link.and_then(|l| l.cond).is_some_and(|c| c.br == at) {
            self.fall = Some(f);
        } else {
            self.branches.push((f, target));
        }
        Ok(())
    }

    fn shift(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let a = self.src(at, 0)?;
        let b = self.src(at, 1)?;
        let arithmetic = inst.op == Opcode::SAR;
        let sh = match inst.op {
            Opcode::SHL => Shift::Shl,
            Opcode::SHR => Shift::Shr,
            _ => Shift::Sar,
        };
        if let Some(amount) = self.imm(at, 1) {
            // A constant amount, which is what a guest's shift-by-immediate
            // lifts to and what every flag extraction is. Whether it is in
            // range is known now, so the compare and both branches below go
            // and what is left is the shift — or, out of range, the answer.
            let acc = self.acc(inst, &[]);
            self.load_temp(acc, a);
            if arithmetic {
                self.sext(acc, w);
            }
            if amount < u64::from(w) {
                if amount != 0 {
                    self.asm.shift_ri(sh, acc, amount as u8);
                }
            } else if arithmetic {
                self.asm.shift_ri(Shift::Sar, acc, 63);
            } else {
                self.asm.mov_ri(acc, 0);
            }
            return self.write(inst, acc);
        }
        self.load_temp(Reg::Rax, a);
        self.load_temp(Reg::Rcx, b);
        if arithmetic {
            // The value is held zero-extended, so an arithmetic shift has to
            // see the sign bit where the host expects it.
            self.sext(Reg::Rax, w);
        }
        // Out of range is undefined in the IR and the oracle takes the
        // mathematical answer; see the module docs for why the free
        // mask-the-count behaviour is not used.
        self.asm.alu_ri(Alu::Cmp, Reg::Rcx, w as i32);
        let out_of_range = self.asm.jcc(Cc::Ae);
        self.asm.shift_rcl(sh, Reg::Rax);
        let done = self.asm.jmp();
        self.asm.bind(out_of_range);
        if arithmetic {
            self.asm.shift_ri(Shift::Sar, Reg::Rax, 63);
        } else {
            self.asm.mov_ri(Reg::Rax, 0);
        }
        self.asm.bind(done);
        self.write(inst, Reg::Rax)
    }

    fn rotate_through_carry(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let a = self.src(at, 0)?;
        let carry_in = self.src(at, 1)?;
        let carry_out = inst
            .dst2
            .ok_or(Refusal::Shape("a carry op must produce its carry out"))?;
        let carry_ty = self
            .block
            .type_of(carry_out)
            .ok_or(Refusal::Shape("the carry out was never allocated"))?;
        self.load_temp(Reg::Rax, a);
        self.load_temp(Reg::Rcx, carry_in);
        self.asm.alu_ri(Alu::And, Reg::Rcx, 1);
        // A third scratch register, because the value, the carry in and the
        // carry out are all live at once. It used to be `r13`, which the
        // allocator now hands out.
        self.asm.mov_rr(Reg::Rsi, Reg::Rax);
        if inst.op == Opcode::ROTLC {
            self.asm.shift_ri(Shift::Shl, Reg::Rax, 1);
            self.asm.alu_rr(Alu::Or, Reg::Rax, Reg::Rcx);
            self.asm.shift_ri(Shift::Shr, Reg::Rsi, (w - 1) as u8);
        } else {
            self.asm.shift_ri(Shift::Shr, Reg::Rax, 1);
            if w > 1 {
                self.asm.shift_ri(Shift::Shl, Reg::Rcx, (w - 1) as u8);
            }
            self.asm.alu_rr(Alu::Or, Reg::Rax, Reg::Rcx);
        }
        self.asm.alu_ri(Alu::And, Reg::Rsi, 1);
        self.write(inst, Reg::Rax)?;
        self.mask(Reg::Rsi, carry_ty);
        self.commit(carry_out, Reg::Rsi);
        Ok(())
    }

    fn count_zeros(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let a = self.src_typed(at, 0, inst.ty)?;
        self.load_temp(Reg::Rax, a);
        // The width is the answer for a zero input, in both directions:
        // `CLZ` counts within the type and `CTZ` saturates at it.
        self.asm.mov_ri(Reg::Rdx, u64::from(w));
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let zero = self.asm.jcc(Cc::E);
        if inst.op == Opcode::CLZ {
            // `bsr` gives the index of the highest set bit, so the count of
            // leading zeros within `w` bits is `w - 1 - index`.
            self.asm.bsr(Reg::Rcx, Reg::Rax);
            self.asm.mov_ri(Reg::Rdx, u64::from(w - 1));
            self.asm.alu_rr(Alu::Sub, Reg::Rdx, Reg::Rcx);
        } else {
            self.asm.bsf(Reg::Rdx, Reg::Rax);
        }
        self.asm.bind(zero);
        self.asm.mov_rr(Reg::Rax, Reg::Rdx);
        self.write(inst, Reg::Rax)
    }

    /// Population count of `rax`, in `rax`.
    ///
    /// The classic SWAR sequence — pairs, nibbles, bytes, then one multiply to
    /// sum the bytes — rather than `POPCNT`, which is an extension a host may
    /// not have. The input is already masked to its type, so counting the
    /// whole 64-bit register counts exactly the type's bits.
    fn popcount(&mut self) {
        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
        self.asm.shift_ri(Shift::Shr, Reg::Rcx, 1);
        self.asm.mov_ri(Reg::Rdx, 0x5555_5555_5555_5555);
        self.asm.alu_rr(Alu::And, Reg::Rcx, Reg::Rdx);
        self.asm.alu_rr(Alu::Sub, Reg::Rax, Reg::Rcx);

        self.asm.mov_ri(Reg::Rdx, 0x3333_3333_3333_3333);
        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
        self.asm.alu_rr(Alu::And, Reg::Rcx, Reg::Rdx);
        self.asm.shift_ri(Shift::Shr, Reg::Rax, 2);
        self.asm.alu_rr(Alu::And, Reg::Rax, Reg::Rdx);
        self.asm.alu_rr(Alu::Add, Reg::Rax, Reg::Rcx);

        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
        self.asm.shift_ri(Shift::Shr, Reg::Rcx, 4);
        self.asm.alu_rr(Alu::Add, Reg::Rax, Reg::Rcx);
        self.asm.mov_ri(Reg::Rdx, 0x0f0f_0f0f_0f0f_0f0f);
        self.asm.alu_rr(Alu::And, Reg::Rax, Reg::Rdx);

        self.asm.mov_ri(Reg::Rdx, 0x0101_0101_0101_0101);
        self.asm.imul_rr(Reg::Rax, Reg::Rdx);
        self.asm.shift_ri(Shift::Shr, Reg::Rax, 56);
    }

    fn widening_multiply(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let a = self.src_typed(at, 0, inst.ty)?;
        let b = self.src_typed(at, 1, inst.ty)?;
        let high = inst
            .dst2
            .ok_or(Refusal::Shape("a widening multiply produces its high half"))?;
        let high_ty = self
            .block
            .type_of(high)
            .ok_or(Refusal::Shape("the high half was never allocated"))?;
        let signed = inst.op == Opcode::MULS2;
        self.load_temp(Reg::Rax, a);
        self.load_temp(Reg::Rcx, b);
        if w == 64 {
            // The one-operand form: `rdx:rax` is the whole product.
            if signed {
                self.asm.imul1(Reg::Rcx);
            } else {
                self.asm.mul(Reg::Rcx);
            }
            self.asm.mov_rr(Reg::Rsi, Reg::Rdx);
        } else {
            // Below 64 bits the whole product fits in one register, so the
            // high half is a shift. A signed product needs both operands
            // sign-extended first; the result's bits `w..2w` are then the same
            // whether the product is read as 64 or 128 bits wide.
            if signed {
                self.sext(Reg::Rax, w);
                self.sext(Reg::Rcx, w);
            }
            self.asm.imul_rr(Reg::Rax, Reg::Rcx);
            self.asm.mov_rr(Reg::Rsi, Reg::Rax);
            self.asm.shift_ri(Shift::Shr, Reg::Rsi, w as u8);
        }
        self.write(inst, Reg::Rax)?;
        // The interpreter masks the high half twice as well: once to the
        // instruction's width, where it takes it out of the double-width
        // product, and once to the temporary it lands in.
        self.mask(Reg::Rsi, inst.ty);
        self.mask(Reg::Rsi, high_ty);
        self.commit(high, Reg::Rsi);
        Ok(())
    }

    /// `div_s`, `div_u`, `rem_s` and `rem_u`, as `ir::Interp` computes them:
    /// at the op's width, the quotient truncated toward zero, the remainder
    /// with the dividend's sign, and the one signed overflow — the most
    /// negative value over minus one — wrapping to itself with a remainder of
    /// zero.
    ///
    /// x86's `div` and `idiv` raise `#DE` on the two cases the IR leaves to
    /// a frontend, so both are kept from them here rather than trusted to a
    /// guard. A **zero divisor** is a frontend's bug (`ir::Opcode::DIV_S`:
    /// "a frontend wraps this in a guard"), which the interpreter reports as
    /// an error; a host exception in generated code would take the process
    /// with it, so this backend answers zero instead — a block that reaches
    /// one is already wrong, and is wrong here without crashing. The
    /// **overflow** is defined, and only reachable at sixty-four bits: below
    /// that both operands are sign-extended into a 64-bit `idiv`, where
    /// `MIN / -1` of the narrower type fits and its truncation is the
    /// wrapped answer the interpreter gives.
    ///
    /// Operands are canonical (zero-extended to the op's width) like every
    /// temporary here, so an unsigned divide of any width is the 64-bit one
    /// with `rdx` cleared.
    fn divide(&mut self, at: usize, inst: &Inst, w: u32) -> Result<(), Refusal> {
        let a = self.src_typed(at, 0, inst.ty)?;
        let b = self.src_typed(at, 1, inst.ty)?;
        let signed = matches!(inst.op, Opcode::DIV_S | Opcode::REM_S);
        let remainder = matches!(inst.op, Opcode::REM_S | Opcode::REM_U);
        self.load_temp(Reg::Rax, a);
        self.load_temp(Reg::Rcx, b);
        if signed {
            self.sext(Reg::Rax, w);
            self.sext(Reg::Rcx, w);
        }
        self.asm.test_rr(Reg::Rcx, Reg::Rcx);
        let by_zero = self.asm.jcc(Cc::E);
        let by_minus_one = (signed && w == 64).then(|| {
            self.asm.alu_ri(Alu::Cmp, Reg::Rcx, -1);
            self.asm.jcc(Cc::E)
        });
        if signed {
            self.asm.cqo();
            self.asm.idiv(Reg::Rcx);
        } else {
            self.asm.alu_rr(Alu::Xor, Reg::Rdx, Reg::Rdx);
            self.asm.div(Reg::Rcx);
        }
        let mut done = alloc::vec![self.asm.jmp()];
        if let Some(fixup) = by_minus_one {
            // `a / -1` is `-a`, wrapping, and nothing is left over.
            self.asm.bind(fixup);
            self.asm.neg(Reg::Rax);
            self.asm.alu_rr(Alu::Xor, Reg::Rdx, Reg::Rdx);
            done.push(self.asm.jmp());
        }
        self.asm.bind(by_zero);
        self.asm.alu_rr(Alu::Xor, Reg::Rax, Reg::Rax);
        self.asm.alu_rr(Alu::Xor, Reg::Rdx, Reg::Rdx);
        for fixup in done {
            self.asm.bind(fixup);
        }
        self.write(inst, if remainder { Reg::Rdx } else { Reg::Rax })
    }

    // ---- memory --------------------------------------------------------

    /// The address of the next descriptor, which generated code holds as an
    /// immediate.
    fn next_descriptor(&mut self) -> Result<u64, Refusal> {
        let mem = self
            .mems
            .get(self.next_mem)
            .ok_or(Refusal::Shape("a memory op with no descriptor"))?;
        self.next_mem += 1;
        Ok(::core::ptr::from_ref(mem) as u64)
    }

    /// Whether the inlined TLB probe is a correct answer for this access.
    ///
    /// Every condition is a case where the fast path and
    /// [`Tlb::read`](crate::Tlb::read) would not agree, rather than a
    /// case where the fast path would merely be slower:
    ///
    /// * A **segmented** access is translated before it reaches the TLB (x86's
    ///   `mem_load` adds the segment base and checks the limit), and that
    ///   translation is the frontend's, not this backend's.
    /// * A **separate I/O space** is not what the TLB fronts.
    /// * A width that is not a whole power of two up to eight has no single
    ///   host access.
    ///
    /// A store's own extra conditions are not here, because none of them is a
    /// property of the [`MemOp`]: they are properties of the *entry*, and they
    /// were settled when it was filled. See [`Compiler::store`].
    ///
    /// Alignment and page containment are checked at run time, not here,
    /// because they are properties of the address rather than of the access.
    fn inlinable(mem: &MemOp) -> bool {
        mem.space == MemSpace::MEM
            && mem.seg.is_none()
            && matches!(mem.size, Width::U8 | Width::U16 | Width::U32 | Width::U64)
    }

    /// The inlined software-TLB probe, shared by a load and a store.
    ///
    /// `ROADMAP.md` §9.1's first mechanism: mask, compare, add. On entry
    /// `Rax` holds the guest address; on the fall-through `Rdx` holds the host
    /// address of that guest byte and `Rax` still holds the guest address.
    /// Every way of not being a hit — no plan, a misaligned address, the wrong
    /// page, the wrong world, a page with no host address — lands in the
    /// returned fixups, which the caller binds to its slow path.
    ///
    /// `base`, `mask` and `tag` name the [`Ctx`](super::rt::Ctx) fields of the
    /// set to probe, which is what makes one sequence serve two sets: a load
    /// reads the set admitted on read permission and a store the one admitted
    /// on write permission, and nothing else about the probe differs.
    fn probe(&mut self, base: i32, mask: i32, tag_bits: i32, bytes: u64) -> Vec<Fixup> {
        let mut slow: Vec<Fixup> = Vec::new();
        // The set, which used to sit in `r15` for the whole block and is now
        // one of the three registers the allocator has to work with.
        self.asm.mov_rm(Reg::Rsi, Reg::Rbx, base);
        self.asm.test_rr(Reg::Rsi, Reg::Rsi);
        slow.push(self.asm.jcc(Cc::E));
        if bytes > 1 {
            // Natural alignment. It is also what makes the page-crossing check
            // unnecessary: an aligned access of at most eight bytes cannot
            // span two 4 KiB pages.
            self.asm
                .test_ri32(Reg::Rax, i32::try_from(bytes - 1).unwrap_or(7));
            slow.push(self.asm.jcc(Cc::Ne));
        }
        // index = (addr >> 12) & mask, scaled by the entry stride
        self.asm.mov_rr(Reg::Rcx, Reg::Rax);
        self.asm.shift_ri(Shift::Shr, Reg::Rcx, 12);
        self.asm.alu_rm(Alu::And, Reg::Rcx, Reg::Rbx, mask);
        self.asm
            .shift_ri(Shift::Shl, Reg::Rcx, FastSet::STRIDE.trailing_zeros() as u8);
        self.asm.alu_rr(Alu::Add, Reg::Rcx, Reg::Rsi);
        // tag = (addr & !PAGE_MASK) | context | valid
        self.asm.mov_rr(Reg::Rdx, Reg::Rax);
        self.asm.alu_ri(Alu::And, Reg::Rdx, (!PAGE_MASK) as i64 as i32);
        self.asm.alu_rm(Alu::Or, Reg::Rdx, Reg::Rbx, tag_bits);
        let tag = i32::try_from(FastSet::TAG).unwrap_or(0);
        self.asm.alu_rm(Alu::Cmp, Reg::Rdx, Reg::Rcx, tag);
        slow.push(self.asm.jcc(Cc::Ne));
        // The host addend, zero when this page has no inline path.
        let host = i32::try_from(FastSet::HOST).unwrap_or(8);
        self.asm.mov_rm(Reg::Rdx, Reg::Rcx, host);
        self.asm.test_rr(Reg::Rdx, Reg::Rdx);
        slow.push(self.asm.jcc(Cc::E));
        self.asm.alu_rr(Alu::Add, Reg::Rdx, Reg::Rax);
        slow
    }

    fn load(&mut self, at: usize, inst: &Inst) -> Result<(), Refusal> {
        let mem = inst
            .mem
            .ok_or(Refusal::Shape("a memory op needs a MemOp descriptor"))?;
        let addr = self.src(at, 0)?;
        let descriptor = self.next_descriptor()?;
        let bytes = mem.size.bytes();

        if let Some((lo, k)) = self.plan.access[at] {
            return self.load_deferred(at, inst, &mem, descriptor, lo, k);
        }

        // A volatile load is a bus cycle whose occurrence the guest can
        // observe even when its value is discarded, so it commits — and it
        // commits *before* the access, because whether the fault that access
        // may take is restartable depends on it.
        if mem.volatile {
            self.asm.mov_mi(Reg::Rbx, off::COMMITTED, 1);
        }
        let mut slow: Vec<Fixup> = Vec::new();
        let mut joined: Option<Fixup> = None;
        if Self::inlinable(&mem) {
            // `ROADMAP.md` §9.1's first mechanism, inlined: mask, compare,
            // add, load. Everything that is not a hit on plain little-endian
            // RAM branches out to the host's own path, which is the one that
            // fills the entry.
            self.load_temp(Reg::Rax, addr);
            slow = self.probe(off::TLB_BASE, off::TLB_MASK, off::TAG_BITS, bytes);
            self.asm.load_zx(Reg::Rax, Reg::Rdx, 0, bytes);
            if let (Some(cells), Some((clocks, bus_locked_off))) = (self.ticks, self.fast_load)
                && let Ok(clocks) = i32::try_from(clocks)
            {
                self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
                self.asm.alu_mi(Alu::Add, Reg::Rdx, cells.used(), clocks);
                self.asm.mov_mi(Reg::Rdx, cells.cur_access(), 1);
                self.asm.mov_mi(Reg::Rdx, bus_locked_off, 0);
                self.bump(off::FAST_HITS);
            } else {
                // Park the value across the call rather than in a callee-saved
                // register, which the allocator now owns; see `PARKED`.
                self.asm.mov_mr(Reg::Rsp, PARKED, Reg::Rax);
                // The tick the host's own path would have charged for this access.
                self.ctx_to_rdi();
                self.call(vt::FAST_TICK);
                self.bump(off::FAST_HITS);
                self.asm.mov_rm(Reg::Rax, Reg::Rsp, PARKED);
            }
            joined = Some(self.asm.jmp());
        }

        for f in slow {
            self.asm.bind(f);
        }
        self.ctx_to_rdi();
        self.asm.mov_ri(Reg::Rsi, descriptor);
        self.load_temp(Reg::Rdx, addr);
        // The out-parameter: the eight bytes of frame the prologue reserved.
        self.asm.mov_rr(Reg::Rcx, Reg::Rsp);
        self.call(vt::LOAD);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let ok = self.asm.jcc(Cc::E);
        self.fault(at)?;
        self.asm.bind(ok);
        self.asm.mov_rm(Reg::Rax, Reg::Rsp, 0);

        if let Some(f) = joined {
            self.asm.bind(f);
        }
        if mem.sign == Sign::Signed {
            self.sext(Reg::Rax, mem.size.bits());
        }
        self.write(inst, Reg::Rax)
    }

    /// A load whose bookkeeping is deferred ([`Plan::access`]): a hit is the
    /// probe, the bytes and a note of which of the instruction's loads it
    /// served, with no call; anything else replays its region up to the
    /// access's own charge, makes the access through the host as every load
    /// does, and leaves the region's flush to start past that charge.
    fn load_deferred(
        &mut self,
        at: usize,
        inst: &Inst,
        mem: &MemOp,
        descriptor: u64,
        lo: u32,
        k: u32,
    ) -> Result<(), Refusal> {
        let addr = self.src(at, 0)?;
        let bytes = mem.size.bytes();
        let nth = self.load_index[at];
        self.load_temp(Reg::Rax, addr);
        let slow = self.probe(off::TLB_BASE, off::TLB_MASK, off::TAG_BITS, bytes);
        self.asm.load_zx(Reg::Rax, Reg::Rdx, 0, bytes);
        // Which of the instruction's loads generated code served, for a
        // multiple load that faults part-way ([`Ctx::fast_loaded`]): its
        // first load says so afresh.
        if nth == 0 {
            self.asm.mov_mi(Reg::Rbx, off::FAST_LOADED, 1);
        } else if nth < 31 {
            self.asm
                .alu_mi(Alu::Or, Reg::Rbx, off::FAST_LOADED, 1i32 << nth);
        }
        if let Some((_, (_, bus_locked_off))) = self.ticks.zip(self.fast_load) {
            self.asm.mov_rm(Reg::Rdx, Reg::Rbx, off::HOST);
            self.asm.mov_mi(Reg::Rdx, bus_locked_off, 0);
        }
        self.bump(off::FAST_HITS);
        let joined = self.asm.jmp();

        for f in slow {
            self.asm.bind(f);
        }
        // `vt::FLUSH_TO` may leave `committed` unset if it stopped early,
        // and the slow path leaves the host state modified.
        self.committed_set = false;
        // The address, parked across the replay: the allocator was told of
        // the load's call, not of one ahead of reading its operand.
        self.asm.mov_mr(Reg::Rsp, PARKED, Reg::Rax);
        self.ctx_to_rdi();
        self.asm.mov_ri32(Reg::Rsi, lo);
        self.asm.mov_ri32(Reg::Rdx, k);
        self.call(vt::FLUSH_TO);
        // Spent at a boundary ahead of the access: leave there, the access
        // not made.
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let f = self.asm.jcc(Cc::Ne);
        self.spent.push(f);
        if mem.volatile {
            self.asm.mov_mi(Reg::Rbx, off::COMMITTED, 1);
        }
        if nth == 0 {
            self.asm.mov_mi(Reg::Rbx, off::FAST_LOADED, 0);
        }
        self.ctx_to_rdi();
        self.asm.mov_ri(Reg::Rsi, descriptor);
        self.asm.mov_rm(Reg::Rdx, Reg::Rsp, PARKED);
        self.asm.mov_rr(Reg::Rcx, Reg::Rsp);
        self.call(vt::LOAD);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let ok = self.asm.jcc(Cc::E);
        self.fault(at)?;
        self.asm.bind(ok);
        self.asm.mov_rm(Reg::Rax, Reg::Rsp, 0);
        self.asm.bind(joined);
        if mem.sign == Sign::Signed {
            self.sext(Reg::Rax, mem.size.bits());
        }
        self.write(inst, Reg::Rax)
    }

    /// A store: the same inlined probe a load uses, over the store set, plus
    /// one call that pays what moving the bytes did not.
    ///
    /// A store is harder than a load and the differences are worth naming,
    /// because every one of them is silent when it is wrong. Three of the four
    /// are settled at *fill* time, in the host, which is why none of them
    /// appears here:
    ///
    /// * **Write permission is a different bit from read permission**, so the
    ///   store set is a different table — [`off::ST_BASE`], not
    ///   [`off::TLB_BASE`] — and an entry in it was admitted on
    ///   [`Perms::WRITE`](rsemu_core::space::Perms::WRITE) and on the guest
    ///   MMU's own write permission.
    /// * **The architecture's first-write bookkeeping** — RISC-V's PTE dirty
    ///   bit — was done by the walk that filled the entry, because a store
    ///   entry only exists because a walk *for a store* succeeded.
    /// * **A protection check that may differ within one page** (PMP) was asked
    ///   as `pmp_page_uniform` rather than `pmp_allows` before the page was
    ///   admitted at all.
    ///
    /// The fourth cannot be settled in advance, and it is
    /// [`vt::FAST_STORE`]: the [`RamStore`](rsemu_core::space::RamStore)'s own
    /// dirty bitmap, which a host pointer does not mark and which is the only
    /// record a framebuffer refresh or a live snapshot has; the guest-physical
    /// dirty log the dispatcher drains to invalidate translations of a page
    /// the guest has just rewritten (`ROADMAP.md` §9.1's third mechanism, and
    /// Linux really does write its own code, in module loading and in
    /// alternatives patching); and whatever else the core owes a store, such as
    /// RISC-V's reservation. One call, after the bytes have landed, which is
    /// unobservable — nothing runs in between and the fast path cannot fault.
    ///
    /// So `RamStore::host_ptr` stays read-only *as a Rust API*, and what
    /// changed is not that rule but that there is now a place where the two
    /// bits it exists to protect are paid. A backend that wrote through it and
    /// did not call this would be exactly the bug that documentation warns
    /// about.
    fn store(&mut self, at: usize, inst: &Inst) -> Result<(), Refusal> {
        let mem = inst
            .mem
            .ok_or(Refusal::Shape("a memory op needs a MemOp descriptor"))?;
        let addr = self.src(at, 0)?;
        let value = self.src(at, 1)?;
        let descriptor = self.next_descriptor()?;
        let bytes = mem.size.bytes();
        let mask = mem.size.mask();

        // A store commits before it is attempted, because whether the fault it
        // may take is restartable depends on whether anything has been seen.
        if !self.committed_set {
            self.asm.mov_mi(Reg::Rbx, off::COMMITTED, 1);
            self.committed_set = true;
        }

        let mut slow: Vec<Fixup> = Vec::new();
        let mut joined: Option<Fixup> = None;
        if Self::inlinable(&mem) {
            self.load_temp(Reg::Rax, addr);
            slow = self.probe(off::ST_BASE, off::ST_MASK, off::ST_TAG, bytes);
            // Keep `addr` in `rax` and load `value` into `rsi` so the common
            // cache-hit path avoids spilling/reloading `addr` via `[rsp + PARKED]`.
            self.load_temp(Reg::Rsi, value);
            self.asm.store_trunc(Reg::Rdx, 0, Reg::Rsi, bytes);
            if let (Some(cells), Some((clocks, bus_locked_off, _, _))) =
                (self.ticks, self.fast_store)
                && let Ok(clocks) = i32::try_from(clocks)
            {
                // Single-byte check on the store TLB entry's `settled` flag
                // (offset 29 in `Entry`'s padding). When set, the page is
                // already dirty-logged and non-code, so `vt::FAST_STORE` is skipped.
                self.asm.cmp_mi8(Reg::Rcx, FastSet::SETTLED as i32, 0);
                let miss_settled = self.asm.jcc(Cc::E);
                self.asm.mov_rm(Reg::Rsi, Reg::Rbx, off::HOST);
                self.asm.alu_mi(Alu::Add, Reg::Rsi, cells.used(), clocks);
                self.asm.mov_mi(Reg::Rsi, cells.cur_access(), 1);
                self.asm.mov_mi(Reg::Rsi, bus_locked_off, 0);
                self.bump(off::FAST_WRITES);
                let hit_done = self.asm.jmp();
                self.asm.bind(miss_settled);
                self.ctx_to_rdi();
                self.asm.mov_rr(Reg::Rsi, Reg::Rax);
                self.asm.mov_ri(Reg::Rdx, bytes);
                self.call(vt::FAST_STORE);
                self.bump(off::FAST_WRITES);
                self.asm.bind(hit_done);
            } else {
                self.ctx_to_rdi();
                self.asm.mov_rr(Reg::Rsi, Reg::Rax);
                self.asm.mov_ri(Reg::Rdx, bytes);
                self.call(vt::FAST_STORE);
                self.bump(off::FAST_WRITES);
            }
            joined = Some(self.asm.jmp());
        }

        for f in slow {
            self.asm.bind(f);
        }
        self.ctx_to_rdi();
        self.asm.mov_ri(Reg::Rsi, descriptor);
        self.load_temp(Reg::Rdx, addr);
        self.load_temp(Reg::Rcx, value);
        if mask != u64::MAX {
            // `rax` rather than a callee-saved register: it is not an argument
            // register, this sequence makes no call before the `and`, and
            // `r13` now belongs to the allocator.
            self.asm.mov_ri(Reg::Rax, mask);
            self.asm.alu_rr(Alu::And, Reg::Rcx, Reg::Rax);
        }
        self.call(vt::STORE);
        self.asm.test_rr(Reg::Rax, Reg::Rax);
        let ok = self.asm.jcc(Cc::E);
        self.fault(at)?;
        self.asm.bind(ok);
        if let Some(f) = joined {
            self.asm.bind(f);
        }
        Ok(())
    }
}

/// The condition code a comparison branches on.
const fn cc_of(cond: Cond) -> Cc {
    match cond {
        Cond::Eq => Cc::E,
        Cond::Ne => Cc::Ne,
        Cond::LtS => Cc::L,
        Cond::LeS => Cc::Le,
        Cond::GtS => Cc::G,
        Cond::GeS => Cc::Ge,
        Cond::LtU => Cc::B,
        Cond::LeU => Cc::Be,
        Cond::GtU => Cc::A,
        Cond::GeU => Cc::Ae,
    }
}

/// The condition that holds exactly when `cc` does not.
const fn invert(cc: Cc) -> Cc {
    match cc {
        Cc::E => Cc::Ne,
        Cc::Ne => Cc::E,
        Cc::L => Cc::Ge,
        Cc::Ge => Cc::L,
        Cc::Le => Cc::G,
        Cc::G => Cc::Le,
        Cc::B => Cc::Ae,
        Cc::Ae => Cc::B,
        Cc::Be => Cc::A,
        Cc::A => Cc::Be,
    }
}

/// The mask of a `len`-bit field at `pos`, or `None` if it leaves the type.
const fn field_mask(pos: u32, len: u32, width: u32) -> Option<u64> {
    if len == 0 || pos + len > width || width > 64 {
        return None;
    }
    let ones = if len >= 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    Some(ones << pos)
}

/// Refuse a type no host register holds.
const fn check_type(ty: Type) -> Result<(), Refusal> {
    match ty {
        Type::I1 | Type::I32 | Type::I64 => Ok(()),
        // `i128` needs a register pair and the widening multiplies produce
        // their high half separately, so nothing in the tree asks for one;
        // the float types exist to be carried into a helper call, and the
        // one frontend that calls helpers hands them bit patterns in `i32`.
        other => Err(Refusal::Type(other)),
    }
}
