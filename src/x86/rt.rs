//! The boundary between generated code and Rust: the execution context, the
//! thunk table, and the engine that enters a compiled block.
//!
//! # Why this file also opts into `unsafe`
//!
//! It is the **same** sanctioned subsystem as [`buf`](super::buf) — the JIT
//! code buffer (`ROADMAP.md` §0) — seen from the other side. A code buffer
//! that could be written and made executable but never *called* would be an
//! ornament, and a call from machine code back into a Rust `IrHost` cannot be
//! expressed without reconstituting `&mut` references from the pointers the
//! generated code was handed. Splitting the two files does not split the
//! subsystem; it separates *mapping memory* from *crossing the boundary*, so
//! each invariant is stated next to the code that upholds it.
//!
//! Nothing else in `jit/` contains `unsafe`, and nothing in `ir/` does.
//!
//! # The contract generated code is compiled against
//!
//! One argument, in `rdi`: a pointer to a [`Ctx`]. One result, in `rax`: a
//! [`status`] code. Everything else is reached through the context, which is why
//! [`Entry`](super::buf::Entry) does not have to know what a guest is.
//!
//! [`Ctx`] is `#[repr(C)]` and its field offsets are compiled in as
//! immediates. `the_context_layout_a_code_generator_bakes_in_is_the_one_rust_built`
//! asserts every one of them against `offset_of!`, so adding a field is a test
//! failure rather than a miscompile.
//!
//! # What the engine owes the interpreter
//!
//! `ir::Interp` is the oracle (CLAUDE.md, "CPU cores", one level down), so
//! this engine reproduces its *observable* behaviour exactly and not merely its
//! results:
//!
//! * [`IrHost::charge`] is called once per [`Opcode::CHARGE`], with that
//!   opcode's immediate, unbatched — the count is hashed output rather than a
//!   budget (`ir`'s module docs, decision 2).
//! * [`IrHost::insn_start`] is called at every boundary, after the boundary's
//!   own bookkeeping and before anything that follows it.
//! * Guest state is materialized **lazily**, at exactly the three points the
//!   interpreter lists: on the way out of a run, before a helper that is not
//!   pure (which this backend refuses to compile; a pure one publishes
//!   nothing), and before a [`Opcode::GET_SLOT`] that reads
//!   a slot the pending boundary shadows. The first of those is made by the
//!   block itself where the host lets it ([`Exits::Stored`]) — the same
//!   slots, the same values, the same moment, without the calls.
//! * A [`BusError::Retry`] after a commit is rejected rather than delivered.
//!
//! The first two are **deferred, not batched**, and the distinction is the
//! whole of `flush_thunk`: generated code emits nothing at a charge or a
//! boundary, and the calls happen — same count, same arguments, same order —
//! at the next point the host could observe anything. See
//! [`compile`](mod@super::compile)'s "Deferred bookkeeping" for why the range a
//! flush is handed is exactly the set of instructions that ran.
//!
//! **Unless the host asks for them batched**, which is the one way the first
//! two bullets are not literally true and it is the host's own doing. A host
//! that answers [`IrHost::headroom`] has promised that its tick counter only
//! adds and that it keeps nothing older than the last two boundaries, and for
//! that host a range no boundary of which can stop the block is delivered as
//! one [`IrHost::stretch`] rather than walked. A host that does not answer —
//! the default, and every host a differential compares event logs through —
//! gets the bullets as written.

#![allow(unsafe_code)]

use ::core::ffi::c_void;
use alloc::vec::Vec;

use crate::dispatch::{Chain, Frontend, Step, StoreLog};
use crate::jump::{Ctl, Jump, Jumps, Table};
use crate::{BlockId, CodeRef, FastMem, TickCells};
use rsemu_core::error::{BusError, Error, Result};
use rsemu_ir::{Block, Fault, InsnStart, IrHost, MemOp, Opcode, Outcome, RegSlot, Stretch};

use super::buf::{CodeBuf, DEFAULT_CAPACITY};
use super::compile::{Compiled, Exits, Refusal, Regs, Slots, compile_ticking_fast};

/// Why a compiled block stopped, as generated code reports it in `rax`.
///
/// A plain integer rather than an enum, because the producer is machine code.
pub mod status {
    /// `exit_tb`: back to the dispatcher, with the PC in a guest slot.
    pub const EXIT: u64 = 0;
    /// `goto_tb`: on to a statically known successor, in the context's `out_pc`.
    pub const GOTO: u64 = 1;
    /// `lookup_and_goto`: the successor is the computed PC in `out_pc`.
    pub const LOOKUP: u64 = 2;
    /// A guest access faulted; the fault fields carry where and why.
    pub const FAULT: u64 = 3;
    /// The host's tick allowance was spent at a boundary, and the block left
    /// there. The context's `boundary_pc` is where the guest is standing.
    pub const SPENT: u64 = 4;
    /// A pure helper's [`IrHost::call_helper`](rsemu_ir::IrHost::call_helper)
    /// failed. The run ends in that error, as `ir::Interp`'s does.
    pub const HELPER: u64 = 5;
}

/// How many operands a compiled [`Opcode::CALL_HELPER`] may take: the
/// context has a cell for each ([`Ctx::helper_args`]).
pub const HELPER_ARGS: usize = 4;

/// The bus errors, as generated code passes them back.
///
/// Zero is *no error*, so every variant is one more than its position. The
/// mapping is written twice on purpose — once each way — and
/// `every_bus_error_survives_the_round_trip` checks the pair, because a
/// silently mistranslated error is a fault delivered with the wrong cause.
const fn error_code(e: BusError) -> u64 {
    match e {
        BusError::Unassigned => 1,
        BusError::BadAccess => 2,
        BusError::Protected => 3,
        BusError::Retry => 4,
        _ => panic!("every variant of this enum is matched above"),
    }
}

const fn error_of(code: u64) -> BusError {
    match code {
        1 => BusError::Unassigned,
        3 => BusError::Protected,
        4 => BusError::Retry,
        // Anything unaccounted for is the most conservative answer rather than
        // a panic: generated code cannot produce one, and a fuzzed buffer
        // should not be able to turn a wrong integer into a wrong *kind* of
        // fault.
        _ => BusError::BadAccess,
    }
}

/// One deferred bookkeeping event: what an [`Opcode::CHARGE`] or an
/// [`Opcode::INSN_START`] does when its region is replayed.
///
/// A compiled block carries these in a dense array rather than having
/// `flush_thunk` read the IR again, and the difference is not tidiness. An
/// [`Inst`](rsemu_ir::Inst) is wide — an `Option<Const>` alone is thirty-two
/// bytes — so re-walking a 215-instruction block on every one of the hundred
/// thousand times a hot trace runs streams megabytes of cold data past the
/// cache. That was measured, as a **25% loss** against the code this replaced,
/// which is the whole reason this type exists: sixteen bytes per event, in
/// order, and only the events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// [`IrHost::charge`], with the tick count [`Opcode::CHARGE`] carried.
    ///
    /// Only a charge `plan` could not fuse into the boundary ahead of it: a
    /// `charge(0)`, a second charge for one guest instruction, or one with a
    /// flush point in between. See [`Event::Boundary::ticks`].
    Charge(u64),
    /// The charge of a load made with its bookkeeping deferred. A hit is no
    /// call, so whoever replays this also tells the host an access was made
    /// ([`FastMem::deferred_access`](crate::FastMem::deferred_access)).
    Load(u64),
    /// [`IrHost::insn_start`], by index into [`Block::marks`], and the charge
    /// that follows it.
    Boundary {
        /// The index into [`Block::marks`].
        mark: u32,
        /// Whether a terminator follows this boundary, which is what makes it
        /// an **exit** boundary: the block may not be left there, because
        /// [`InsnStart::pc`] is then a static placeholder and the real
        /// successor is in the slot the map publishes. `plan` reads it off the
        /// block, once, at compile time — the replay cannot see instruction
        /// indices and must be told.
        exit: bool,
        /// The [`Opcode::CHARGE`] fused into this boundary, or zero for none.
        ///
        /// Every frontend in this tree emits `INSN_START` immediately followed
        /// by the instruction's static tick column, so this pair is **two
        /// events per guest instruction** and the second one costs a slice
        /// step, a discriminant test and a call. Carrying the count here makes
        /// it one event: `plan` fuses only where the two are adjacent *and* no
        /// flush point separates them, so the replay does the same two writes
        /// and makes the same two calls in the same order either way.
        ///
        /// Zero means none rather than a charge of zero, and the distinction
        /// is load-bearing: [`IrHost::charge`] is called once per
        /// [`Opcode::CHARGE`] with its own immediate, so a `charge(0)` has to
        /// stay an [`Event::Charge`] or a host counting calls would see one
        /// fewer.
        ticks: u64,
    },
    /// The event that heads a flush range `plan` could **summarise**: what the
    /// whole range charges, which boundaries it passes, and how much headroom
    /// a host needs for none of them to stop the block.
    ///
    /// Not something that happened in the guest — the event-by-event replay
    /// steps over it. It is here, in the stream and ahead of the events it
    /// describes, because that is the one place the replay is already
    /// looking: a flush is handed a range, and a range that opens with this
    /// can be taken in one [`IrHost::stretch`] call instead of being walked.
    /// `flush_thunk` has the argument for why the two are the same replay.
    ///
    /// Sixteen-bit counts, so that all of it is one event and the path that
    /// reads it is one load wide. A range that charges more than sixty-five
    /// thousand ticks has no summary and is walked, which costs nothing
    /// anybody will measure: a region is a handful of guest instructions.
    Head {
        /// One more than the ticks charged ahead of the range's last
        /// boundary a run may leave at, or zero when it holds none. A host
        /// with at least this much [`IrHost::headroom`] is not
        /// [`IrHost::spent`] at any boundary in the range.
        need: u16,
        /// The ticks charged ahead of the range's last boundary.
        before: u16,
        /// The ticks charged after it.
        after: u16,
        /// How many boundaries the range passes, which is at least one.
        count: u16,
        /// The last one's index into [`Block::marks`]. The one before it is
        /// at `last - 1`: a range whose marks are not consecutive has no
        /// summary.
        last: u32,
    },
}

/// Whether a flush range holds a deferred load for the instruction its last
/// boundary *ended*, and for the one that boundary left *open*, in that order.
pub(super) fn deferred_accesses(range: &[Event]) -> (bool, bool) {
    let (mut ended, mut open) = (false, false);
    for event in range {
        match event {
            Event::Load(_) => open = true,
            Event::Boundary { .. } => (ended, open) = (open, false),
            Event::Charge(_) | Event::Head { .. } => {}
        }
    }
    (ended, open)
}

/// The sixteen bytes this type's own documentation promises, asserted.
///
/// `ticks` is free: `Event::Charge` leaves four bytes of tail padding beside
/// its `u64`, and `rustc` puts the discriminant and the boundary's `mark` and
/// `exit` there. That is a layout decision and not a guarantee, and the whole
/// argument for a dense event array is that it streams past the cache — so a
/// field added here without checking this would cost 50% more of it silently.
const _: () = assert!(::core::mem::size_of::<Event>() == 16);

/// The execution context a compiled block runs against.
///
/// Every field is a `u64`, an array of them or a pointer, so generated code
/// writes each one with a single `mov` and no sub-register aliasing. The layout is load-bearing:
/// see the module docs.
#[repr(C)]
#[derive(Debug)]
pub struct Ctx {
    /// The temporary frame: **at least** one `u64` per
    /// [`Temp`](rsemu_ir::Temp) the block declares.
    ///
    /// At least, and not exactly, because [`Engine`] keeps one buffer at the
    /// high-water mark of every block it has run rather than resizing it per
    /// execution. Generated code indexes it by temporary number and never
    /// reads its length, so a longer frame is the same frame.
    pub temps: *mut u64,
    /// The thunk table.
    pub vt: *const Vtable,
    /// The `IrHost`, type-erased. Every thunk casts it back.
    pub host: *mut c_void,
    /// The block being executed, for the thunks that need its marks.
    pub block: *const Block,
    /// The software TLB's load set, or null when the host published none.
    pub tlb_base: *const u8,
    /// `entries - 1` for that set.
    pub tlb_mask: u64,
    /// Everything a TLB tag carries besides the page number.
    pub tag_bits: u64,
    /// Where a `goto_tb` or `lookup_and_goto` is going.
    pub out_pc: u64,
    /// Ticks charged by [`Opcode::CHARGE`], as `Interp::ticks` counts them.
    pub ticks: u64,
    /// [`Ctx::ticks`] as of the current boundary.
    pub retired: u64,
    /// How many boundaries the run has passed.
    pub boundaries: u64,
    /// The current boundary's guest PC.
    pub boundary_pc: u64,
    /// The current boundary's index in [`Block::marks`], or -1.
    pub mark: i64,
    /// The index of the faulting instruction.
    pub fault_at: u64,
    /// The faulting access's error, encoded so that zero means success.
    pub fault_error: u64,
    /// Whether anything has been committed since the boundary.
    pub committed: u64,
    /// Whether the boundary's live mapping has been written out.
    pub published: u64,
    /// Loads served entirely from an inlined TLB probe.
    pub fast_hits: u64,
    /// The software TLB's store set, or null when the host published none.
    ///
    /// A separate table from [`Ctx::tlb_base`], not the same one indexed
    /// differently: an entry in the store set was admitted on write permission
    /// and one in the load set on read permission, and the two are different
    /// bits in both the topology and the guest's own page tables.
    pub st_base: *const u8,
    /// `entries - 1` for that set.
    pub st_mask: u64,
    /// Everything a store's TLB tag carries besides the page number.
    pub st_tag: u64,
    /// Stores served entirely from an inlined TLB probe.
    pub fast_writes: u64,
    /// The compiled block's deferred bookkeeping, in instruction order.
    ///
    /// Generated code never names this — it passes a *range* into it — so it
    /// sits past every offset [`off`] declares.
    pub events: *const Event,
    /// How many [`Ctx::events`] there are, so a range can be clamped.
    pub event_count: u64,
    /// The direct-link thunk, as a plain address, or zero for no linking.
    ///
    /// A [`ChainFn`] the dispatcher monomorphised over its frontend *and* its
    /// host, which is why it is here and not a slot of [`Vtable`]: that table
    /// is built from the host type alone, and a block compiled against one
    /// host is meant to run against any other value of it.
    pub chain: u64,
    /// What the chain thunk is handed besides this context.
    ///
    /// Opaque here on purpose — it is the chain's control block
    /// (`jit::jump`'s `Ctl`: the dispatcher's [`Chain`] and the jump table
    /// beside it), and only the thunks know its type. Never touched by
    /// generated code.
    pub chain_ctl: *mut c_void,
    /// The [`status`] the block reached its exit with, parked across the call
    /// to the chain thunk.
    ///
    /// Generated code has one register to leave in and the thunk destroys it,
    /// so the status goes through the context rather than through the stack:
    /// the chain pad is reached from a fault sequence as well as from a
    /// terminator, and a stack slot would have to be live down every one of
    /// those paths.
    pub out_status: u64,
    /// How many blocks the chain executed inside generated code.
    ///
    /// The thunk cannot reach [`EngineStats`] — the engine is executing while
    /// it runs — so it counts here and [`Engine::run`] folds it in afterwards.
    pub blocks_run: u64,
    /// The host's guest state slots, or null when it published none.
    ///
    /// [`FastMem::slot_plan`]'s answer, taken once when the run is entered:
    /// the array is a field of the host, and the host is borrowed — so cannot
    /// move — for exactly as long as this context exists. Generated code
    /// reads slot `n` at `slots + 8 × n` and never writes through it, and
    /// only code compiled under [`Slots::InPlace`] names it at all — which
    /// [`Engine::run`] does not enter while this is null.
    ///
    /// **Written through as well**, by code compiled under
    /// [`Exits::Stored`], and then it is not `slot_plan`'s pointer that is
    /// here but [`FastMem::slot_store_plan`]'s: the same array — a host that
    /// publishes both publishes one, and [`Engine::run`] enters nothing that
    /// stores against a host where they differ — reached through the pointer
    /// that was handed over for writing. `*const` is the field's type and not
    /// a claim about that pointer. One field for the two rather than one
    /// each, so the layout a second backend mirrors does not move.
    pub slots: *const u64,
    /// A pure helper's operands, stored here by generated code ahead of
    /// [`Vtable::helper`] — memory rather than argument registers, so that
    /// moving them in is one store each whatever register holds them.
    pub helper_args: [u64; HELPER_ARGS],
    /// Its two results, stored by the thunk and read back by generated code.
    pub helper_out: [u64; 2],
    /// Where the thunk puts the error a failing helper returned, which the
    /// run then ends in ([`status::HELPER`]). A local of the call that
    /// entered generated code, live for the whole of it.
    pub helper_error: *mut Option<Error>,
    /// The ticks a block may still charge going back to its own entry
    /// without a call — the direct self-link `compile` emits at a
    /// `goto_tb` to the block's entry (its "Direct self-links"). Zero for
    /// none: an unchained run, a host that does not answer
    /// [`FastMem::links`], a chain with an exit flag. [`LINK_UNASKED`] until
    /// the first round of a chained entry asks the host
    /// ([`Vtable::link`]).
    pub link_room: u64,
    /// How many more rounds the chain's budget allows ([`Chain::link_budget`]).
    pub link_budget: u64,
    /// Rounds taken through the link whose runs the host has not been
    /// handed. `flush_thunk` hands them over before anything else.
    pub owed: u64,
    /// Rounds taken through the link that the chain has not counted, and
    /// the guest instructions they retired. `chain_thunk` counts them
    /// before anything else.
    pub linked: u64,
    /// See [`Ctx::linked`].
    pub linked_insns: u64,
    /// Where the flush that closes the current region starts, when a
    /// deferred load's slow path has already replayed the region up to its
    /// own charge ([`Vtable::flush_to`]); zero when nothing has.
    pub resume: u64,
    /// Which loads of the guest instruction under way generated code served
    /// itself, a bit each by its place among the instruction's loads —
    /// written by a deferred load (`compile`'s "Loads that do not leave"),
    /// and handed to the host when the run ends at a fault
    /// ([`FastMem::fast_loads`]).
    pub fast_loaded: u64,
    /// Inline cache-line-aligned jump table (`FastJump[ENTRIES]`) probed
    /// directly by generated code in `chain_pad`, or null when disabled.
    pub fast_jump_table: *const u8,
    /// Current `Jumps::generation` matching `fast_jump_table`.
    pub fast_jump_gen: u64,
    /// Remaining inline jumps allowed before falling back to `jump_thunk`.
    pub fast_jump_budget: u64,
    /// Inline jumps taken since the last settle in `jump_thunk`/`chain_thunk`.
    pub fast_jump_pending: u64,
    /// Guest instructions retired by blocks left via inline jumps.
    pub fast_jump_insns: u64,
    /// Guest PC of the most recent inline jump (for `Jumps::settle`).
    pub fast_jump_last_pc: u64,
    /// Byte offset from `host` to the `u8` dirty flag (`store_may_hit_code`).
    pub fast_jump_dirty_off: i64,
    /// Byte offset from `host` to the `u64` frame field.
    pub fast_jump_frame_off: i64,
    /// Byte offset from `host` to the `u64` tick counter (`used`).
    pub fast_jump_used_off: i64,
    /// Byte offset from `host` to the `u64` tick limit (`limit`).
    pub fast_jump_limit_off: i64,
    /// Byte offset into `slots` (`pc_slot * 8`) for `status::EXIT` targets.
    pub fast_jump_pc_off: i64,
}

/// [`Ctx::link_room`] before the host has been asked.
pub const LINK_UNASKED: u64 = u64::MAX;

/// Byte offsets into [`Ctx`], as generated code bakes them in.
///
/// Five fields — [`Ctx::ticks`], [`Ctx::retired`], [`Ctx::boundaries`],
/// [`Ctx::boundary_pc`] and [`Ctx::mark`] — are written only by a flush:
/// by `flush_thunk`, in Rust, through the struct, and by the flush a block
/// makes in its own code for a host that published its tick cells
/// (`compile`'s "A flush that does not leave"), which is that thunk's
/// whole-range path and names them for that. [`Ctx::published`] is cleared
/// only by a flush too, and set by the run-time's publish or by an exit
/// that did the publishing itself ([`Exits::Stored`]).
pub mod off {
    /// [`Ctx::temps`](super::Ctx::temps).
    pub const TEMPS: i32 = 0;
    /// [`Ctx::vt`](super::Ctx::vt).
    pub const VT: i32 = 8;
    /// [`Ctx::host`](super::Ctx::host).
    pub const HOST: i32 = 16;
    /// [`Ctx::tlb_base`](super::Ctx::tlb_base).
    pub const TLB_BASE: i32 = 32;
    /// [`Ctx::tlb_mask`](super::Ctx::tlb_mask).
    pub const TLB_MASK: i32 = 40;
    /// [`Ctx::tag_bits`](super::Ctx::tag_bits).
    pub const TAG_BITS: i32 = 48;
    /// [`Ctx::out_pc`](super::Ctx::out_pc).
    pub const OUT_PC: i32 = 56;
    /// [`Ctx::ticks`](super::Ctx::ticks).
    pub const TICKS: i32 = 64;
    /// [`Ctx::retired`](super::Ctx::retired).
    pub const RETIRED: i32 = 72;
    /// [`Ctx::boundaries`](super::Ctx::boundaries).
    pub const BOUNDARIES: i32 = 80;
    /// [`Ctx::boundary_pc`](super::Ctx::boundary_pc).
    pub const BOUNDARY_PC: i32 = 88;
    /// [`Ctx::mark`](super::Ctx::mark).
    pub const MARK: i32 = 96;
    /// [`Ctx::fault_at`](super::Ctx::fault_at).
    pub const FAULT_AT: i32 = 104;
    /// [`Ctx::fault_error`](super::Ctx::fault_error).
    pub const FAULT_ERROR: i32 = 112;
    /// [`Ctx::committed`](super::Ctx::committed).
    pub const COMMITTED: i32 = 120;
    /// [`Ctx::published`](super::Ctx::published).
    pub const PUBLISHED: i32 = 128;
    /// [`Ctx::fast_hits`](super::Ctx::fast_hits).
    pub const FAST_HITS: i32 = 136;
    /// [`Ctx::st_base`](super::Ctx::st_base).
    pub const ST_BASE: i32 = 144;
    /// [`Ctx::st_mask`](super::Ctx::st_mask).
    pub const ST_MASK: i32 = 152;
    /// [`Ctx::st_tag`](super::Ctx::st_tag).
    pub const ST_TAG: i32 = 160;
    /// [`Ctx::fast_writes`](super::Ctx::fast_writes).
    pub const FAST_WRITES: i32 = 168;
    /// [`Ctx::chain`](super::Ctx::chain).
    pub const CHAIN: i32 = 192;
    /// [`Ctx::out_status`](super::Ctx::out_status).
    pub const OUT_STATUS: i32 = 208;
    /// [`Ctx::slots`](super::Ctx::slots).
    pub const SLOTS: i32 = 224;
    /// [`Ctx::helper_args`](super::Ctx::helper_args).
    pub const HELPER_ARGS: i32 = 232;
    /// [`Ctx::helper_out`](super::Ctx::helper_out).
    pub const HELPER_OUT: i32 = 264;
    /// [`Ctx::blocks_run`](super::Ctx::blocks_run).
    pub const BLOCKS_RUN: i32 = 216;
    /// [`Ctx::link_room`](super::Ctx::link_room).
    pub const LINK_ROOM: i32 = 288;
    /// [`Ctx::link_budget`](super::Ctx::link_budget).
    pub const LINK_BUDGET: i32 = 296;
    /// [`Ctx::owed`](super::Ctx::owed).
    pub const OWED: i32 = 304;
    /// [`Ctx::linked`](super::Ctx::linked).
    pub const LINKED: i32 = 312;
    /// [`Ctx::linked_insns`](super::Ctx::linked_insns).
    pub const LINKED_INSNS: i32 = 320;
    /// [`Ctx::resume`](super::Ctx::resume).
    pub const RESUME: i32 = 328;
    /// [`Ctx::fast_loaded`](super::Ctx::fast_loaded).
    pub const FAST_LOADED: i32 = 336;
    /// [`Ctx::block`](super::Ctx::block).
    pub const BLOCK: i32 = 24;
    /// [`Ctx::events`](super::Ctx::events).
    pub const EVENTS: i32 = 176;
    /// [`Ctx::event_count`](super::Ctx::event_count).
    pub const EVENT_COUNT: i32 = 184;
    /// [`Ctx::fast_jump_table`](super::Ctx::fast_jump_table).
    pub const FAST_JUMP_TABLE: i32 = 344;
    /// [`Ctx::fast_jump_gen`](super::Ctx::fast_jump_gen).
    pub const FAST_JUMP_GEN: i32 = 352;
    /// [`Ctx::fast_jump_budget`](super::Ctx::fast_jump_budget).
    pub const FAST_JUMP_BUDGET: i32 = 360;
    /// [`Ctx::fast_jump_pending`](super::Ctx::fast_jump_pending).
    pub const FAST_JUMP_PENDING: i32 = 368;
    /// [`Ctx::fast_jump_insns`](super::Ctx::fast_jump_insns).
    pub const FAST_JUMP_INSNS: i32 = 376;
    /// [`Ctx::fast_jump_last_pc`](super::Ctx::fast_jump_last_pc).
    pub const FAST_JUMP_LAST_PC: i32 = 384;
    /// [`Ctx::fast_jump_dirty_off`](super::Ctx::fast_jump_dirty_off).
    pub const FAST_JUMP_DIRTY_OFF: i32 = 392;
    /// [`Ctx::fast_jump_frame_off`](super::Ctx::fast_jump_frame_off).
    pub const FAST_JUMP_FRAME_OFF: i32 = 400;
    /// [`Ctx::fast_jump_used_off`](super::Ctx::fast_jump_used_off).
    pub const FAST_JUMP_USED_OFF: i32 = 408;
    /// [`Ctx::fast_jump_limit_off`](super::Ctx::fast_jump_limit_off).
    pub const FAST_JUMP_LIMIT_OFF: i32 = 416;
    /// [`Ctx::fast_jump_pc_off`](super::Ctx::fast_jump_pc_off).
    pub const FAST_JUMP_PC_OFF: i32 = 424;
}

/// The offsets the flush made in place writes through, asserted: the other
/// entries of [`off`] are covered by this module's tests, and these are the
/// ones a thunk used to be the only writer of.
const _: () = {
    use ::core::mem::offset_of;
    assert!(offset_of!(Ctx, host) == off::HOST as usize);
    assert!(offset_of!(Ctx, ticks) == off::TICKS as usize);
    assert!(offset_of!(Ctx, retired) == off::RETIRED as usize);
    assert!(offset_of!(Ctx, boundaries) == off::BOUNDARIES as usize);
    assert!(offset_of!(Ctx, boundary_pc) == off::BOUNDARY_PC as usize);
    assert!(offset_of!(Ctx, mark) == off::MARK as usize);
    assert!(offset_of!(Ctx, published) == off::PUBLISHED as usize);
    assert!(offset_of!(Ctx, committed) == off::COMMITTED as usize);
    assert!(offset_of!(Ctx, resume) == off::RESUME as usize);
    assert!(offset_of!(Ctx, block) == off::BLOCK as usize);
    assert!(offset_of!(Ctx, events) == off::EVENTS as usize);
    assert!(offset_of!(Ctx, event_count) == off::EVENT_COUNT as usize);
    assert!(offset_of!(Ctx, blocks_run) == off::BLOCKS_RUN as usize);
    assert!(offset_of!(Ctx, link_room) == off::LINK_ROOM as usize);
    assert!(offset_of!(Ctx, fast_jump_table) == off::FAST_JUMP_TABLE as usize);
    assert!(offset_of!(Ctx, fast_jump_gen) == off::FAST_JUMP_GEN as usize);
    assert!(offset_of!(Ctx, fast_jump_budget) == off::FAST_JUMP_BUDGET as usize);
    assert!(offset_of!(Ctx, fast_jump_pending) == off::FAST_JUMP_PENDING as usize);
    assert!(offset_of!(Ctx, fast_jump_insns) == off::FAST_JUMP_INSNS as usize);
    assert!(offset_of!(Ctx, fast_jump_last_pc) == off::FAST_JUMP_LAST_PC as usize);
    assert!(offset_of!(Ctx, fast_jump_dirty_off) == off::FAST_JUMP_DIRTY_OFF as usize);
    assert!(offset_of!(Ctx, fast_jump_frame_off) == off::FAST_JUMP_FRAME_OFF as usize);
    assert!(offset_of!(Ctx, fast_jump_used_off) == off::FAST_JUMP_USED_OFF as usize);
    assert!(offset_of!(Ctx, fast_jump_limit_off) == off::FAST_JUMP_LIMIT_OFF as usize);
    assert!(offset_of!(Ctx, fast_jump_pc_off) == off::FAST_JUMP_PC_OFF as usize);
};

/// The direct-link thunk: what a block calls at its exit instead of returning.
///
/// Handed the [`Ctx`] it is running against — [`Ctx::chain_ctl`] is how it
/// finds everything else — and answers with the host address of the
/// successor's **chain entry**, or zero for *stop here*. `ROADMAP.md` §9.1's
/// second mechanism, finished: the cache has patched exits since it existed,
/// and this is the patch reaching generated code.
///
/// # Safety
///
/// An implementation is entered from machine code, so it must be `extern
/// "sysv64"`, must not unwind, and must return either zero or the address of a
/// chain entry in a code buffer that is live and executable — see
/// `jit::dispatch`'s `chain_thunk`, which is the only implementation.
pub type ChainFn = unsafe extern "sysv64" fn(*mut c_void) -> u64;

/// What a dispatcher needs to know about an engine's code buffer to resolve a
/// link without touching the engine.
///
/// The engine is *executing* while the chain thunk runs — its `&mut self` is
/// live in [`Engine::run_chained`]'s frame — so the thunk is handed this
/// snapshot instead. Every field is stable for the whole of a run, and that is
/// a claim rather than a hope: the one thing that invalidates any of them is
/// [`Engine::compile`], and a chain never compiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linkage {
    /// The code buffer's base address.
    pub base: u64,
    /// The generation a [`CodeRef`] must carry to be worth jumping to.
    pub generation: u64,
    /// How many temporaries the shared frame holds.
    ///
    /// A block needing more may not be linked to: growing the frame would move
    /// it, and the code standing on it holds its address in a register.
    pub temps: usize,
}

/// The thunks generated code calls, one table per host type.
///
/// Indirect through a table rather than an immediate call address, because the
/// addresses are monomorphized per `H` and a block compiled for one host must
/// be runnable against another of the same type without being compiled again.
///
/// [`IrHost::charge`] and [`IrHost::insn_start`] have no slot here any more.
/// Generated code never calls either one: both are reached from
/// [`Vtable::flush`], once per region rather than once per guest instruction.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Vtable {
    /// Replay a range of the block's charges and boundaries.
    ///
    /// Returns non-zero when [`IrHost::spent`] stopped the replay at a
    /// boundary, which generated code answers by leaving the block with
    /// [`status::SPENT`].
    pub flush: unsafe extern "sysv64" fn(*mut c_void, u64, u64) -> u64,
    /// [`IrHost::read_slot`], publishing first if the slot is shadowed.
    pub get_slot: unsafe extern "sysv64" fn(*mut c_void, u64) -> u64,
    /// [`IrHost::load`]. Returns an error code; the value goes to `out`.
    pub load: unsafe extern "sysv64" fn(*mut c_void, *const MemOp, u64, *mut u64) -> u64,
    /// [`IrHost::store`]. Returns an error code.
    pub store: unsafe extern "sysv64" fn(*mut c_void, *const MemOp, u64, u64) -> u64,
    /// [`FastMem::note_fast_load`], for an access the backend served itself.
    pub fast_tick: unsafe extern "sysv64" fn(*mut c_void),
    /// [`FastMem::note_fast_store`], for a store the backend served itself.
    ///
    /// Takes the guest address and the width, because everything the host
    /// still owes — the tick, the store's dirty bitmap, the guest-physical
    /// dirty log, the broken reservation — is a function of exactly those two
    /// and the table the plan named.
    pub fast_store: unsafe extern "sysv64" fn(*mut c_void, u64, u64),
    /// [`IrHost::call_helper`] for a **pure** helper: the id and the operand
    /// count, the operands in [`Ctx::helper_args`] and the results to
    /// [`Ctx::helper_out`]. Returns zero, or non-zero when the helper failed.
    pub helper: unsafe extern "sysv64" fn(*mut c_void, u64, u64) -> u64,
    /// Compute how many direct self-link rounds may run for a round costing
    /// `ticks` (min of chain budget and host room), stored in both
    /// [`Ctx::link_budget`] (initial count) and [`Ctx::link_room`] (live
    /// countdown), and returned.
    pub link: unsafe extern "sysv64" fn(*mut c_void, u64) -> u64,
    /// Hand the host the runs [`Ctx::owed`] counts, the second argument
    /// naming the summary of a conditional back edge's exit flush, or zero
    /// where a round is the one flush summarised at event zero.
    pub hand_over: unsafe extern "sysv64" fn(*mut c_void, u64),
    /// Replay a region from its start — or from [`Ctx::resume`], where a
    /// replay of it has already been made — up to a deferred load's own
    /// charge at the third argument, and mark the region's flush to start
    /// past that charge. Answers as [`Vtable::flush`] does.
    pub flush_to: unsafe extern "sysv64" fn(*mut c_void, u64, u64) -> u64,
}

/// Byte offsets into [`Vtable`], as generated code bakes them in.
pub mod vt {
    /// [`Vtable::flush`](super::Vtable::flush).
    pub const FLUSH: i32 = 0;
    /// [`Vtable::get_slot`](super::Vtable::get_slot).
    pub const GET_SLOT: i32 = 8;
    /// [`Vtable::load`](super::Vtable::load).
    pub const LOAD: i32 = 16;
    /// [`Vtable::store`](super::Vtable::store).
    pub const STORE: i32 = 24;
    /// [`Vtable::fast_tick`](super::Vtable::fast_tick).
    pub const FAST_TICK: i32 = 32;
    /// [`Vtable::fast_store`](super::Vtable::fast_store).
    pub const FAST_STORE: i32 = 40;
    /// [`Vtable::helper`](super::Vtable::helper).
    pub const HELPER: i32 = 48;
    /// [`Vtable::link`](super::Vtable::link).
    pub const LINK: i32 = 56;
    /// [`Vtable::hand_over`](super::Vtable::hand_over).
    pub const HAND_OVER: i32 = 64;
    /// [`Vtable::flush_to`](super::Vtable::flush_to).
    pub const FLUSH_TO: i32 = 72;
}

/// Reconstitute the context a thunk was handed.
///
/// # Safety
///
/// `ctx` must be the pointer generated code was entered with, which
/// [`Engine::run`] takes from a live `&mut Ctx` it holds for the whole call.
#[inline]
unsafe fn ctx<'a>(ctx: *mut c_void) -> &'a mut Ctx {
    // SAFETY: the caller's obligation, stated above. The reference does not
    // outlive the thunk, and generated code holds no Rust reference of its
    // own, so this is the only live borrow of the context while it exists.
    unsafe { &mut *ctx.cast::<Ctx>() }
}

/// Reconstitute the host a context names.
///
/// # Safety
///
/// `c.host` must be a pointer to a live `H` — [`Engine::run`] takes it from
/// the `&mut H` it was called with and holds that borrow across the call — and
/// `H` must be the type the [`Vtable`] was built for, which it is because the
/// two are set from the same monomorphization.
#[inline]
unsafe fn host_of<'a, H>(c: &mut Ctx) -> &'a mut H {
    // SAFETY: the caller's obligation, stated above.
    unsafe { &mut *c.host.cast::<H>() }
}

/// The temporary frame a context names.
///
/// # Safety
///
/// `c.temps` must point at `len` initialized `u64`s, which [`Engine::run`]
/// establishes from a `Vec` grown to at least the block's temporary count.
/// *Initialized*, not meaningful: a slot the executed path never assigned
/// holds whatever an earlier block left there.
#[inline]
unsafe fn temps_of<'a>(c: &Ctx, len: usize) -> &'a [u64] {
    // SAFETY: the caller's obligation, stated above.
    unsafe { ::core::slice::from_raw_parts(c.temps, len) }
}

/// Materialize the pending boundary's live mapping into guest state.
///
/// `ir::interp`'s `publish`, in the shape a thunk can call: idempotent, a no-op
/// when nothing is pending, and reading the temporaries out of the frame rather
/// than out of an interpreter.
///
/// *Nothing pending* includes a boundary the block published for itself: an
/// exit compiled under [`Exits::Stored`] stores this same mapping from these
/// same frame cells and sets [`Ctx::published`], so by the time this is
/// reached there is nothing left to write and the first test says so.
fn publish<H: IrHost + ?Sized>(c: &mut Ctx, block: &Block, temps: &[u64], host: &mut H) {
    if c.published != 0 {
        return;
    }
    c.published = 1;
    let Ok(index) = usize::try_from(c.mark) else {
        return;
    };
    let Some(mark) = block.marks().get(index) else {
        return;
    };
    for &(slot, temp) in &mark.live {
        if let Some(value) = temps.get(temp.index()).copied() {
            host.write_slot(slot, u128::from(value));
        }
    }
}

/// Whether the pending boundary binds `slot` to a temporary.
fn shadowed(c: &Ctx, block: &Block, slot: RegSlot) -> bool {
    if c.published != 0 {
        return false;
    }
    usize::try_from(c.mark)
        .ok()
        .and_then(|i| block.marks().get(i))
        .is_some_and(|mark| mark.live.iter().any(|&(s, _)| s == slot))
}

/// Replay instructions `lo .. hi` of the block: its charges and its
/// boundaries, to the context and to the host.
///
/// The one thunk on the hot path, and the reason the hot path has so little
/// left on it. This is `ir::Interp`'s [`Opcode::CHARGE`] and
/// [`Opcode::INSN_START`] arms **moved**, not batched: the same calls, with
/// the same arguments, in the same order. Generated code contributes only the
/// range, which it knows statically — see
/// [`compile`](super::compile)'s "Deferred bookkeeping" for why a static range
/// is exactly the set of instructions that ran.
///
/// That is `replay`, below. What is *here* is the other way a range is
/// delivered — whole, to a host that asked for it that way and has the
/// headroom for it — and the argument that the two are one replay.
///
/// A host cannot tell the difference, because nothing it can observe happens
/// between an instruction and its replay: between two flush points generated
/// code touches only the temporary frame and this context, and every other
/// thunk — a load, a store, a slot read, an inlined access's tick — has a
/// flush emitted ahead of it.
unsafe extern "sysv64" fn flush_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    lo: u64,
    hi: u64,
) -> u64 {
    // SAFETY: `raw` is the context `Engine::run` entered generated code with,
    // `c.host` is the `&mut H` it was called with, `c.block` is the `&Block`
    // it holds for the whole call, and `c.events` points at the `Box<[Event]>`
    // the `Compiled` owns for at least as long as its code. All four are live
    // for the whole call and name four distinct objects, so the `&mut Ctx`,
    // the `&mut H`, the `&Block` and the `&[Event]` here do not alias. See
    // `ctx` and `host_of`. The range is clamped rather than trusted.
    unsafe {
        let c = ctx(raw);
        // A deferred load's slow path replayed this region as far as its
        // own charge: the rest, event by event, from past it.
        if c.resume > lo {
            let from = ::core::mem::take(&mut c.resume);
            return replay::<H>(raw, from, hi);
        }
        let block = &*c.block;
        let all = ::core::slice::from_raw_parts(c.events, c.event_count as usize);
        // The whole range in one step, where `plan` could summarise it and
        // the host has the headroom for it. This is the event loop in
        // `replay` with its `spent` question answered ahead of time, and
        // nothing else: `need` is one more than the ticks charged ahead of
        // the last boundary the loop could leave at, a charge lowers the
        // headroom by exactly its own count and nothing else in a range
        // moves it (`IrHost::headroom`), so with `room >= need` every one of
        // those questions is asked with headroom left and answers `false`.
        // The loop would therefore run to the end of the range, and what it
        // leaves behind is what is written here — the context as of the
        // last boundary, the count of boundaries passed, the ticks either
        // side of it — with the host told the same thing through
        // `IrHost::stretch`, whose contract is that equivalence.
        //
        // A range that might stop goes to the loop, so *where* a block
        // leaves and what it has charged by then never depend on this path.
        // `hi` is not read here: a summary describes the range `plan`
        // handed out with it, so the one event at `lo` is the whole
        // answer, and a corrupted `hi` could not make it a different one.
        // `ir`'s decision 2 has what this is worth.
        'whole: {
            let Some(&Event::Head {
                need,
                before,
                after,
                count,
                last,
            }) = all.get(lo as usize)
            else {
                break 'whole;
            };
            let Some(room) = host_of::<H>(c).headroom() else {
                break 'whole;
            };
            if room < u64::from(need) {
                break 'whole;
            }
            // `plan` only names marks the block has, and only summarises a
            // range whose marks are consecutive, so the lookup cannot fail
            // and the boundary ahead of the last is the record ahead of it;
            // a range it somehow could fail for is walked instead.
            //
            // One bounds test for the two records rather than a test each:
            // everything up to and including `last` is taken as one slice,
            // whose length is then `last + 1` by construction, so the last
            // record is there because the slice is and the one ahead of it is
            // there exactly when `last` is not zero.
            let Some(head) = block.marks().get(..=last as usize) else {
                break 'whole;
            };
            let [.., mark] = head else {
                break 'whole;
            };
            let earlier = if count > 1 {
                let [.., earlier, _] = head else {
                    break 'whole;
                };
                Some(earlier)
            } else {
                None
            };
            let retired = c.ticks.wrapping_add(u64::from(before));
            c.ticks = retired.wrapping_add(u64::from(after));
            c.retired = retired;
            c.boundaries = c.boundaries.wrapping_add(u64::from(count));
            c.mark = i64::from(last);
            c.published = 0;
            c.boundary_pc = mark.pc;
            // `plan` summarises no range holding a `charge(0)`, so a charge
            // followed the last boundary exactly when ticks did.
            c.committed = u64::from(after != 0);
            host_of::<H>(c).stretch(&Stretch::new(
                u64::from(before),
                earlier,
                mark,
                u64::from(after),
                u64::from(count),
            ));
            // A stretch has no accesses in it, so it has just cleared what
            // the deferred loads of this range are owed.
            let end = (hi as usize).min(all.len());
            let range = all.get(lo as usize..end).unwrap_or(&[]);
            let (ended, open) = deferred_accesses(range);
            if ended {
                host_of::<H>(c).deferred_access(true);
            }
            if open {
                host_of::<H>(c).deferred_access(false);
            }
            return 0;
        }
        replay::<H>(raw, lo, hi)
    }
}

/// [`Vtable::flush_to`]: replay a region up to a deferred load's charge at
/// `k`, from its start `lo` or from where a replay of it already reached
/// ([`Ctx::resume`]), and leave the region's flush to start past `k`. The
/// charge itself is not replayed: the host's own load, which the slow path
/// makes next, charges it.
unsafe extern "sysv64" fn flush_to_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    lo: u64,
    k: u64,
) -> u64 {
    // SAFETY: as `flush_thunk`: `raw` is the live context the run entered
    // generated code with, and `replay` asks only that.
    unsafe {
        let c = ctx(raw);
        let from = if c.resume > lo { c.resume } else { lo };
        c.resume = k + 1;
        replay::<H>(raw, from, k)
    }
}

/// Hand the host the runs of the rounds a block went round through its
/// direct self-link ([`Ctx::owed`]), one [`IrHost::stretch`] per round, in
/// order — the stretches `flush_thunk` would have made at each round's
/// exit, and the same ones, because nothing reached the host in between.
///
/// Called by the block itself on every way out of the loop, ahead of the
/// first flush there — the one at its `goto_tb` when the link is not taken,
/// or, for a conditional back edge, also the one the branch lands on when
/// it does not go round. A block compiled with a link has no other call
/// ahead of those, so nothing else could reach the host first. Every
/// round's first flush is summarised at event zero (`compile` emits a link
/// only for ranges with summaries); `second` is the exit's summary of a
/// conditional back edge, whose rounds made two flushes, and zero
/// otherwise. [`FastMem::link_room`] answered for every round's headroom
/// ahead of time.
unsafe extern "sysv64" fn hand_over_thunk<H: IrHost + FastMem>(raw: *mut c_void, second: u64) {
    // SAFETY: as `flush_thunk`: `raw` is the live context, `c.block` and
    // `c.events` the block and event table it is running.
    unsafe {
        let c = ctx(raw);
        let block = &*c.block;
        let all = ::core::slice::from_raw_parts(c.events, c.event_count as usize);
        let lo = (second & 0xffff_ffff) as usize;
        let hi = (second >> 32) as usize;
        hand_over::<H>(c, block, all, lo, hi);
    }
}

/// [`hand_over_thunk`]'s body. `second` is where the summary of a
/// conditional back edge's exit is, or zero for a loop whose one flush is
/// at `lo`: each round then made two flushes, the branch's over the body
/// and the exit's over the taken side, and is handed over as both.
fn hand_over<H: IrHost + FastMem>(
    c: &mut Ctx,
    block: &Block,
    all: &[Event],
    _lo: usize,
    hi: usize,
) {
    let owed = c.link_budget.saturating_sub(c.link_room);
    if owed == 0 {
        return;
    }
    let all = &all[..hi.min(all.len())];
    let Some(round) = round_stretch(block, all) else {
        return;
    };
    c.link_budget = c.link_room;
    let insns_per_round = round.count.saturating_sub(1);
    c.linked = c.linked.wrapping_add(owed);
    c.linked_insns = c
        .linked_insns
        .wrapping_add(owed.wrapping_mul(insns_per_round));
    c.blocks_run = c.blocks_run.wrapping_add(owed);
    // SAFETY: `c.host` is the `&mut H` the run was entered with, live for
    // the whole call and borrowed by nothing else while a thunk runs.
    let host = unsafe { host_of::<H>(c) };
    if let Some(cells) = host.tick_plan().and_then(|p| p.cells(&*host)) {
        // Call `stretch` once to establish `cur_*`, fold the middle `owed - 2`
        // rounds directly into `cells.used()`, and call `stretch` once more for
        // the final round so `end*`/`cur_*` match exact replay in O(1) time.
        let round_ticks = round.before.wrapping_add(round.after);
        host.stretch(&round);
        if owed >= 2 {
            let extra = round_ticks.wrapping_mul(owed - 2);
            if extra != 0 {
                // SAFETY: `cells.used()` is a verified `u64` field offset
                // inside `*host`, which is exclusively borrowed here.
                unsafe {
                    let used_ptr = (&raw mut *host)
                        .cast::<u8>()
                        .offset(cells.used() as isize)
                        .cast::<u64>();
                    *used_ptr = (*used_ptr).wrapping_add(extra);
                }
            }
            host.stretch(&round);
        }
    } else {
        for _ in 0..owed {
            host.stretch(&round);
        }
    }
    // As after `flush_thunk`'s whole range: the last stretch cleared this.
    if deferred_accesses(all).0 {
        host.deferred_access(true);
    }
}

/// One self-link round's whole event range collapsed into a single
/// [`Stretch`], across every flush region it contains. The block's boundary
/// records are consecutive by construction, so a round that flushes more
/// than one region is still one stretch as far as the host's boundary cells
/// are concerned.
fn round_stretch<'b>(block: &'b Block, all: &[Event]) -> Option<Stretch<'b>> {
    let mut total = 0u64;
    let mut before = 0u16;
    let mut count = 0u32;
    let mut last = 0u32;
    for event in all {
        match *event {
            Event::Head { .. } => {}
            Event::Charge(ticks) | Event::Load(ticks) => {
                total = total.checked_add(u64::from(ticks))?;
            }
            Event::Boundary { mark, ticks, .. } => {
                if count != 0 && mark != last + 1 {
                    return None;
                }
                before = u16::try_from(total).ok()?;
                count = count.checked_add(1)?;
                last = mark;
                total = total.checked_add(u64::from(ticks))?;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let after = u16::try_from(total - u64::from(before)).ok()?;
    let head = block.marks().get(..=last as usize)?;
    let [.., mark] = head else {
        return None;
    };
    let earlier = if count > 1 {
        head.get(head.len().wrapping_sub(2))
    } else {
        None
    };
    Some(Stretch::new(
        u64::from(before),
        earlier,
        mark,
        u64::from(after),
        u64::from(count),
    ))
}

/// Ask how far a block may go round through its direct self-link: the
/// chain's budget ([`Chain::link_budget`]) and the host's room
/// ([`FastMem::link_room`]), kept in [`Ctx::link_budget`] and
/// [`Ctx::link_room`]; the room is returned. Asked by a block's first round
/// after a chained entry, so an entry into a block with no link pays
/// nothing for it but the store that marks the room unasked.
unsafe extern "sysv64" fn link_thunk<F, H>(raw: *mut c_void, ticks: u64) -> u64
where
    F: Frontend<H> + ?Sized,
    H: IrHost + StoreLog + FastMem,
{
    // SAFETY: as `chain_thunk`: `raw` is the live context, `c.host` its
    // host and `c.chain_ctl` the `Ctl` naming the `&mut Chain` the same call
    // was given, three distinct objects.
    unsafe {
        let c = ctx(raw);
        let ctl = &*c.chain_ctl.cast::<Ctl>();
        let chain = &*ctl.chain.cast::<Chain<'_, F, H>>();
        // What the chain's own count leaves, less the blocks it has not
        // been told of yet: the rounds and the jumps taken since its last
        // step.
        let budget = chain
            .link_budget()
            .saturating_sub(c.linked.wrapping_add(ctl.jumps.pending()));
        let host = host_of::<H>(c);
        let room = if budget != 0 && host.links() {
            host.link_room()
        } else {
            0
        };
        let by_room = if ticks == 0 {
            if room != 0 { budget } else { 0 }
        } else {
            room.saturating_sub(1) / ticks
        };
        let rounds = budget.min(by_room);
        c.link_budget = rounds;
        c.link_room = rounds;
        rounds
    }
}

/// [`Vtable::link`] outside a chain, which has no links: never asked, since
/// [`Ctx::link_room`] is zero there rather than unasked.
unsafe extern "sysv64" fn no_link_thunk(raw: *mut c_void, _ticks: u64) -> u64 {
    // SAFETY: `raw` is the live context, as for every thunk.
    unsafe {
        let c = ctx(raw);
        c.link_budget = 0;
        c.link_room = 0;
    }
    0
}

/// The thunk that answers [`Vtable::link`] under a chain.
pub type LinkFn = unsafe extern "sysv64" fn(*mut c_void, u64) -> u64;

/// The event-by-event replay: every range a host is not handed whole.
///
/// Out of line, and deliberately. It is the half of a flush that needs a
/// frame — an event cursor and a fused count live across calls into the host
/// — and kept inline it bought `flush_thunk` that frame's pushes and pops on
/// every call, including the ones that return from the path above having
/// used none of it.
///
/// Handed the raw context rather than what `flush_thunk` had already taken
/// out of it, and for the same reason: three more values kept alive for a
/// call that is not usually made are three more registers saved on the path
/// that does not make it.
///
/// # Safety
///
/// Exactly `flush_thunk`'s: `raw` is the context generated code was entered
/// with, and nothing else holds a reference into it or into its host.
#[inline(never)]
unsafe fn replay<H: IrHost + FastMem>(raw: *mut c_void, lo: u64, hi: u64) -> u64 {
    // SAFETY: the caller's obligation, stated above, which is `flush_thunk`'s
    // own: the context, its host, its block and its event table are live and
    // name four distinct objects. Every `host_of` below reconstitutes the
    // one `&mut H` the context names, and none outlives its statement.
    unsafe {
        let c = ctx(raw);
        let block = &*c.block;
        let all = ::core::slice::from_raw_parts(c.events, c.event_count as usize);
        let hi = (hi as usize).min(all.len());
        // Clamped to `hi`, not to the table. `compile` never emits a reversed
        // range — `plan` only ever hands out `(region, here)` with
        // `region < here` — so the two clamps are the same function on every
        // input generated code can produce, and a mutation between them
        // survives every test. Recorded rather than tuned away, because they
        // are *not* the same function on a range that never happens: clamping
        // to the table would leave `lo > hi` and index a backwards slice.
        // This is the arm that answers a corrupted immediate with nothing
        // rather than with a panic in generated-code territory.
        let lo = (lo as usize).min(hi);
        let range = &all[lo..hi];
        for event in range {
            match *event {
                // A summary of what follows, which this loop is about to
                // walk instead.
                Event::Head { .. } => {}
                Event::Load(ticks) => {
                    c.ticks = c.ticks.wrapping_add(ticks);
                    c.committed = 1;
                    let host = host_of::<H>(c);
                    host.charge(ticks);
                    host.deferred_access(false);
                }
                Event::Charge(ticks) => {
                    // The context first, then the host — and the order is
                    // *unobservable*, which is worth writing down because a
                    // mutation that swaps it survives every test in the tree.
                    // `IrHost::charge` is handed a `u64` and nothing else; the
                    // context is a local of `Engine::run` whose only pointer
                    // lives in generated code's argument register and in this
                    // thunk's own parameter, so an `H` cannot reach it to read
                    // or to write. Two writes to disjoint objects with no
                    // intervening read commute. The order kept is `Interp`'s.
                    c.ticks = c.ticks.wrapping_add(ticks);
                    c.committed = 1;
                    host_of::<H>(c).charge(ticks);
                }
                Event::Boundary {
                    mark: index,
                    exit,
                    ticks,
                } => {
                    // `compile` refuses a marker pointing at no record, so the
                    // skip is unreachable rather than a boundary lost.
                    let Some(mark) = block.marks().get(index as usize) else {
                        continue;
                    };
                    let mark: &InsnStart = mark;
                    c.mark = i64::from(index);
                    c.published = 0;
                    c.boundaries = c.boundaries.wrapping_add(1);
                    c.boundary_pc = mark.pc;
                    // The charged count rather than `mark.ticks`, exactly as
                    // `Interp` does it: the static column undercounts once an
                    // access in this block has spent a data-dependent tick.
                    c.retired = c.ticks;
                    // Restart granularity is the guest instruction, so the
                    // previous one's commits stop blocking a retry here.
                    c.committed = 0;
                    host_of::<H>(c).insn_start(mark);
                    // The tick allowance, asked exactly where `Interp` asks
                    // it and under exactly the same two guards: never at the
                    // block's first boundary, and never at an exit boundary,
                    // whose `pc` is a placeholder when the successor is
                    // computed. Replaying stops here, so the
                    // charges of the events after it are never made -- which
                    // is right, because the instructions they belong to are
                    // being *unwound*. Everything between this boundary and
                    // the flush point is a region, and a region contains no
                    // call site by construction (`compile`'s "Deferred
                    // bookkeeping"), so all it did was write temporaries the
                    // block is about to abandon. The pending boundary's own
                    // live temporaries are untouched by them -- a temporary
                    // is defined once -- which is the same fact the fault
                    // path already rests on.
                    if c.boundaries > 1 && !exit && host_of::<H>(c).spent() {
                        return 1;
                    }
                    // The fused charge, **after** the return above and not
                    // before it. A boundary that stops the block unwinds the
                    // guest instruction it begins, and that instruction's own
                    // charge is part of what is unwound — charging it here
                    // would leave the block one instruction's ticks ahead of
                    // the interpreter at exactly the boundary the two engines
                    // have to agree about. Otherwise this is `Event::Charge`'s
                    // arm verbatim, and the order of the two writes is
                    // unobservable there for the reason written out there.
                    if ticks != 0 {
                        c.ticks = c.ticks.wrapping_add(ticks);
                        c.committed = 1;
                        host_of::<H>(c).charge(ticks);
                    }
                }
            }
        }
        0
    }
}

unsafe extern "sysv64" fn get_slot_thunk<H: IrHost + FastMem>(raw: *mut c_void, slot: u64) -> u64 {
    // SAFETY: as `insn_start_thunk`. `temps_of` is given the block's own
    // temporary count, which is the length `Engine::run` sized the frame to.
    unsafe {
        let c = ctx(raw);
        let block = &*c.block;
        let slot = RegSlot(slot as u16);
        if shadowed(c, block, slot) {
            // Guest state is published lazily, so a slot the current boundary
            // binds is stale in the host until it is written out. Reading it
            // without this would hand back the value from before the temporary
            // took over — `ir::interp`, "Materializing guest state".
            let temps = temps_of(c, block.temp_count());
            let host = host_of::<H>(c);
            publish(c, block, temps, host);
        }
        host_of::<H>(c).read_slot(slot) as u64
    }
}

unsafe extern "sysv64" fn load_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    mem: *const MemOp,
    addr: u64,
    out: *mut u64,
) -> u64 {
    // SAFETY: as `charge_thunk`. `mem` points into the compiled block's own
    // descriptor table, which `Compiled` owns in a `Box<[MemOp]>` that outlives
    // the run; `out` is the eight bytes of stack the prologue reserved.
    unsafe {
        let c = ctx(raw);
        let mem = &*mem;
        match host_of::<H>(c).load(mem, addr) {
            Ok(value) => {
                *out = value;
                0
            }
            Err(e) => error_code(e),
        }
    }
}

unsafe extern "sysv64" fn store_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    mem: *const MemOp,
    addr: u64,
    value: u64,
) -> u64 {
    // SAFETY: as `load_thunk`.
    unsafe {
        let c = ctx(raw);
        let mem = &*mem;
        match host_of::<H>(c).store(mem, addr, value) {
            Ok(()) => 0,
            Err(e) => error_code(e),
        }
    }
}

unsafe extern "sysv64" fn fast_tick_thunk<H: IrHost + FastMem>(raw: *mut c_void) {
    // SAFETY: as `charge_thunk`.
    unsafe {
        let c = ctx(raw);
        host_of::<H>(c).note_fast_load();
    }
}

unsafe extern "sysv64" fn fast_store_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    addr: u64,
    bytes: u64,
) {
    // SAFETY: as `charge_thunk`.
    unsafe {
        let c = ctx(raw);
        host_of::<H>(c).note_fast_store(addr, bytes);
    }
}

/// A pure helper: [`IrHost::call_helper`], and nothing else.
///
/// No publish and no commit, which is what `ir::Interp` does for a helper
/// whose `aux` carries [`HELPER_PURE`](rsemu_ir::HELPER_PURE) — and no
/// flush ahead of it either, because a pure helper is not a point at which
/// the host can observe anything (`compile`'s `plan`). Only pure helpers are
/// compiled, so this is the only helper thunk there is.
unsafe extern "sysv64" fn helper_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    id: u64,
    count: u64,
) -> u64 {
    // SAFETY: as `charge_thunk`. `helper_error` is the local `enter_at`
    // pointed it at, live for the whole run and reached by nothing else
    // while this thunk runs.
    unsafe {
        let c = ctx(raw);
        let mut args = [0u128; HELPER_ARGS];
        let count = (count as usize).min(HELPER_ARGS);
        for (arg, &v) in args.iter_mut().zip(&c.helper_args[..count]) {
            *arg = u128::from(v);
        }
        match host_of::<H>(c).call_helper(id as u32, &args[..count]) {
            Ok((first, second)) => {
                c.helper_out = [first as u64, second as u64];
                0
            }
            Err(e) => {
                if let Some(slot) = c.helper_error.as_mut() {
                    *slot = Some(e);
                }
                1
            }
        }
    }
}

/// The direct link, from the inside: close the block that just exited, and
/// open the one a [`Chain`] hands back.
///
/// The whole of what generated code does at a block boundary once linking is
/// on. Everything here is what [`Engine::run`] and `Dispatcher::run` used to
/// do around a block, in the same order — the publish that materializes the
/// exit boundary, the drain that matches guest stores against the cache, the
/// budget, the safe point, the tick allowance, the epoch, the entry work and
/// the lookup — minus the two frames, the context and the thunk table, which
/// is the point of the exercise.
///
/// The TLB parameters are re-taken, and that is not tidiness: `Frontend::enter`
/// can walk a guest page table, a walk can miss and fill, and a fill can
/// replace the table the inlined probe reads. The old block's copy was taken
/// before any of that.
// Never inlined: `jump_thunk` ends in it, and with its body pulled in the
// jump that does not need it would pay for its frame.
#[inline(never)]
unsafe extern "sysv64" fn chain_thunk<F, H>(raw: *mut c_void) -> u64
where
    F: Frontend<H> + ?Sized,
    H: IrHost + StoreLog + FastMem,
{
    // SAFETY: `raw` is the context `Engine::run_chained` entered generated
    // code with; `c.host` is the `&mut H` it was called with; `c.block` is the
    // block this context was last opened on, which `Chain::step` keeps
    // resident (it never inserts, and it re-points this field before anything
    // can invalidate what it named); and `c.chain_ctl` is the `Ctl` the same
    // call holds, naming the `&mut Chain` it was given. All of them are live
    // for the whole call and name distinct objects, so the references taken
    // here do not alias.
    unsafe {
        let c = ctx(raw);
        let block = &*c.block;
        let ctl = &mut *c.chain_ctl.cast::<Ctl>();
        let chain = &mut *ctl.chain.cast::<Chain<'_, F, H>>();
        // The blocks entered through the jump table, which are steps this
        // chain did not make either — and the last of them is the block
        // this step closes.
        // Asked of the host's type, so that for one that keeps no jump
        // table none of this is here at all.
        let jumping = host_of::<H>(c).jumps();
        if jumping && c.fast_jump_pending != 0 {
            ctl.jumps.add_pending(
                ::core::mem::take(&mut c.fast_jump_pending),
                ::core::mem::take(&mut c.fast_jump_insns),
                c.fast_jump_last_pc,
            );
        }
        if jumping && let Some((blocks, insns, id)) = ctl.jumps.settle() {
            chain.jumped(blocks, insns, id);
        }
        // The rounds a direct self-link took, which are steps this chain did
        // not make; their runs were handed over by the flush at this
        // block's exit, which every way out of it passes first.
        debug_assert!(
            c.link_room >= c.link_budget,
            "a block left with runs it never handed over"
        );
        if c.linked != 0 {
            chain.linked(
                ::core::mem::take(&mut c.linked),
                ::core::mem::take(&mut c.linked_insns),
            );
        }
        let temps = temps_of(c, block.temp_count());
        let host = host_of::<H>(c);
        // Before anything can observe guest state — the drain below reaches a
        // host, and a fault path reads the boundary's slots.
        publish(c, block, temps, host);
        // Every exit is preceded by one boundary that begins no guest
        // instruction, and exactly one exit is reached, so this is what
        // retired — at a fault too.
        let retired = c.boundaries.saturating_sub(1) as usize;
        let next = match c.out_status {
            status::GOTO | status::LOOKUP => Some(c.out_pc),
            status::EXIT => Some(host_of::<H>(c).read_slot(chain.pc_slot()) as u64),
            // A fault, or the tick allowance. There is no successor and the
            // block's own status is what the run reports.
            _ => None,
        };
        let step = chain.step(next, retired, host_of::<H>(c));
        // A step that took a block out of the cache: the table names blocks
        // by address, so it forgets all of them.
        if jumping && chain.take_stale() {
            ctl.jumps.forget();
        }
        let Step::Go { id, code, entry } = step else {
            return 0;
        };
        // The block that step chose, where the cache holds it — the pointer
        // rather than a second lookup by id, which would re-derive what the
        // step had in hand one statement ago. `Chain::entered` is live from a
        // `Step::Go` until the next step: nothing reaches the cache in
        // between, here or in the block about to run.
        c.block = chain.entered();
        let block = &*c.block;
        // What the chain may still enter without a step, and — where a
        // probe missed at this boundary — the block it went on to, for the
        // next one that asks.
        if jumping {
            ctl.jumps.budget = chain.link_budget();
            ctl.jumps.fill(|| Jump {
                target: entry,
                block: c.block as u64,
                events: code.events,
                event_count: u64::from(code.event_count),
                entry_pc: block.entry_pc,
                note: host_of::<H>(c).jump_note(),
                id: Some(id),
                ..Jump::default()
            });
        }
        c.events = code.events as *const Event;
        c.event_count = u64::from(code.event_count);
        // Everything `Engine::run` sets afresh for a block, set afresh. The
        // two counters it does *not* reset are `fast_hits` and `fast_writes`,
        // which are the engine's own statistics and are folded in once when
        // the chain ends.
        let host = host_of::<H>(c);
        let (plan, stores) = host.mem_plans();
        c.tlb_base = plan.map_or(::core::ptr::null(), |p| p.set.base);
        c.tlb_mask = plan.map_or(0, |p| p.set.mask);
        c.tag_bits = plan.map_or(0, |p| p.tag);
        c.st_base = stores.map_or(::core::ptr::null(), |p| p.set.base);
        c.st_mask = stores.map_or(0, |p| p.set.mask);
        c.st_tag = stores.map_or(0, |p| p.tag);
        c.ticks = 0;
        c.retired = 0;
        c.boundaries = 0;
        c.boundary_pc = block.entry_pc;
        c.mark = -1;
        c.committed = 0;
        c.blocks_run = c.blocks_run.wrapping_add(1);
        // A new entry, so the budget and the host are asked afresh, by the
        // block's first round, if it has a link at all.
        c.link_room = LINK_UNASKED;
        // A region a deferred load's replay ran into, which the run left at
        // a stop or a fault: nothing of it carries into this block.
        c.resume = 0;
        // Four of `Engine::run`'s fields are deliberately not reset.
        // `out_pc`, `fault_at` and `fault_error` are written by the path that
        // reads them and by no other — a terminator and the fault sequence —
        // so a leftover is never read; and `published` is already one,
        // because the publish above set it or the exit that got here had
        // stored its own boundary and said so.
        entry
    }
}

/// [`publish`] for the boundary a context has pending, out of line: an exit
/// that could not store its own boundary is the uncommon one, and the loop
/// kept inline would cost [`jump_thunk`] a frame on every call.
///
/// # Safety
///
/// As [`jump_thunk`]: `c` is the live context, naming a live block, a frame
/// of at least that block's temporaries, and the host.
#[cold]
#[inline(never)]
unsafe fn publish_pending<H: IrHost + FastMem>(c: &mut Ctx) {
    // SAFETY: the caller's obligation, stated above; the three references
    // name three objects distinct from the context and from each other.
    unsafe {
        let block = &*c.block;
        let temps = temps_of(c, block.temp_count());
        let host = host_of::<H>(c);
        publish(c, block, temps, host);
    }
}

/// The jump table, from the inside: what a block's exit reaches in place of
/// [`chain_thunk`] when the host answers [`FastMem::jumps`].
///
/// A leaf on the path that matters. Where the host gives a jump key for this
/// boundary and the chain has already stepped to the same PC under the same
/// key, the successor is opened here — the fields `chain_thunk` sets for a
/// block, from the table's copy of them — and its chain entry returned,
/// with no step made; `crate::jump` has why that is the same run. Anything
/// else is the step: `chain_thunk`, which also fills the table.
///
/// The chain is told afterwards ([`Chain::jumped`]), by the next step,
/// which every way out of generated code under a chain ends in.
unsafe extern "sysv64" fn jump_thunk<F, H>(raw: *mut c_void) -> u64
where
    F: Frontend<H> + ?Sized,
    H: IrHost + StoreLog + FastMem,
{
    // SAFETY: as `chain_thunk`, whose obligations these are: `raw` is the
    // live context, `c.host` the `&mut H` the run was entered with,
    // `c.block` the block this context was last opened on, and
    // `c.chain_ctl` the `Ctl` `Engine::run_chained` holds for the whole
    // call, naming the chain it was given. Distinct objects, so the
    // references do not alias, and none outlives the labelled block — the
    // step is made after it, from the raw pointer.
    //
    // A table entry's addresses are dereferenced by what runs next, not
    // here, and they are live for it: the entry was filled in this entry
    // into generated code, from a `Step::Go`, and every step since that
    // removed a block from the cache forgot the table (`Jumps::forget`);
    // the code buffer does not change while generated code runs.
    unsafe {
        'step: {
            let c = ctx(raw);
            let ctl = &mut *c.chain_ctl.cast::<Ctl>();
            if c.fast_jump_pending != 0 {
                ctl.jumps.add_pending(
                    ::core::mem::take(&mut c.fast_jump_pending),
                    ::core::mem::take(&mut c.fast_jump_insns),
                    c.fast_jump_last_pc,
                );
            }
            // The chain's own count: this block is one more, and a step
            // here would end the chain on it (or on its exit flag, which is
            // a budget of none).
            if ctl.jumps.pending().wrapping_add(c.linked) >= ctl.jumps.budget {
                break 'step;
            }
            if !matches!(c.out_status, status::EXIT | status::GOTO | status::LOOKUP) {
                break 'step;
            }
            // Before the host is asked anything about guest state, and
            // before the successor is found in it. Almost always done by
            // the exit itself.
            if c.published == 0 {
                publish_pending::<H>(c);
            }
            let pc = if c.out_status == status::EXIT {
                let chain = &*ctl.chain.cast::<Chain<'_, F, H>>();
                host_of::<H>(c).read_slot(chain.pc_slot()) as u64
            } else {
                c.out_pc
            };
            let Some(key) = host_of::<H>(c).jump_key(pc) else {
                break 'step;
            };
            // Every exit is preceded by one boundary that begins no guest
            // instruction, as `chain_thunk` counts what retired.
            let retired = c.boundaries.saturating_sub(1);
            let Some(e) = ctl.jumps.take(pc, key, retired) else {
                break 'step;
            };
            let (e_block, e_events, e_event_count, e_note, e_entry_pc, e_target) = (
                e.block,
                e.events,
                e.event_count,
                e.note,
                e.entry_pc,
                e.target,
            );
            // What `chain_thunk` does around a step that goes on, for the
            // block the step would have gone on to.
            c.block = e_block as *const Block;
            c.events = e_events as *const Event;
            c.event_count = e_event_count;
            let host = host_of::<H>(c);
            host.jump_taken(e_note);
            if !host.jump_keeps_plans() || c.tlb_base.is_null() || c.st_base.is_null() {
                let (plan, stores) = host.mem_plans();
                c.tlb_base = plan.map_or(::core::ptr::null(), |p| p.set.base);
                c.tlb_mask = plan.map_or(0, |p| p.set.mask);
                c.tag_bits = plan.map_or(0, |p| p.tag);
                c.st_base = stores.map_or(::core::ptr::null(), |p| p.set.base);
                c.st_mask = stores.map_or(0, |p| p.set.mask);
                c.st_tag = stores.map_or(0, |p| p.tag);
            }
            c.ticks = 0;
            c.retired = 0;
            c.boundaries = 0;
            c.boundary_pc = e_entry_pc;
            c.mark = -1;
            c.committed = 0;
            c.blocks_run = c.blocks_run.wrapping_add(1);
            c.link_room = LINK_UNASKED;
            c.resume = 0;
            // Arm inline fast-jump table when supported and budget remains.
            let pc_off = {
                let chain = &*ctl.chain.cast::<Chain<'_, F, H>>();
                i64::from(chain.pc_slot().0) * 8
            };
            let remain = ctl
                .jumps
                .budget
                .saturating_sub(ctl.jumps.pending().wrapping_add(c.linked))
                .min(4096);
            c.fast_jump_table = ::core::ptr::null();
            if remain > 0
                && !c.slots.is_null()
                && host.jump_keeps_plans()
                && !c.tlb_base.is_null()
                && !c.st_base.is_null()
                && let Some((dirty_ptr, frame_ptr)) = host.fast_jump_plan()
                && let Some(tp) = host.tick_plan()
            {
                let base = (&raw const *host).cast::<u8>() as usize;
                let off_of = |p: usize| -> Option<i64> {
                    p.checked_sub(base).and_then(|d| i64::try_from(d).ok())
                };
                if let (Some(dirty_off), Some(frame_off), Some(used_off), Some(limit_off)) = (
                    off_of(dirty_ptr as usize),
                    off_of(frame_ptr.cast::<u8>() as usize),
                    off_of(tp.used.cast::<u8>() as usize),
                    off_of(tp.limit.cast::<u8>() as usize),
                ) {
                    c.fast_jump_dirty_off = dirty_off;
                    c.fast_jump_frame_off = frame_off;
                    c.fast_jump_used_off = used_off;
                    c.fast_jump_limit_off = limit_off;
                    c.fast_jump_pc_off = pc_off;
                    c.fast_jump_gen = ctl.jumps.generation();
                    c.fast_jump_budget = remain;
                    c.fast_jump_table = ctl.jumps.fast_ptr();
                }
            }
            return e_target;
        }
        chain_thunk::<F, H>(raw)
    }
}

impl Vtable {
    /// The thunks for one host type.
    #[must_use]
    pub fn of<H: IrHost + FastMem>() -> Vtable {
        Vtable {
            flush: flush_thunk::<H>,
            get_slot: get_slot_thunk::<H>,
            load: load_thunk::<H>,
            store: store_thunk::<H>,
            fast_tick: fast_tick_thunk::<H>,
            fast_store: fast_store_thunk::<H>,
            helper: helper_thunk::<H>,
            link: no_link_thunk,
            hand_over: hand_over_thunk::<H>,
            flush_to: flush_to_thunk::<H>,
        }
    }
}

/// What an engine has been asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineStats {
    /// Blocks compiled to host code.
    pub compiled: u64,
    /// Blocks the compiler refused, which run on the interpreter instead.
    pub refused: u64,
    /// Blocks executed as host code.
    pub executed: u64,
    /// Times the code buffer filled and was thrown away.
    pub resets: u64,
    /// Guest loads served by an inlined TLB probe, with no call at all.
    pub fast_loads: u64,
    /// Guest stores served by an inlined TLB probe, with only the thunk that
    /// reports the write.
    pub fast_stores: u64,
}

/// The x86-64 backend: a code buffer, the blocks in it, and a way in.
///
/// Mirrors [`Interp`](rsemu_ir::Interp)'s surface where the two overlap —
/// [`Engine::ticks`], [`Engine::boundaries`], [`Engine::mark`] — because a
/// dispatcher reads exactly those off whichever engine ran the block, and a
/// backend that reported them differently would make a run's retired
/// instruction count depend on which engine executed it.
#[derive(Debug)]
pub struct Engine {
    buf: CodeBuf,
    arena: Vec<Compiled>,
    /// The temporary frame, shared by every block this engine runs.
    ///
    /// Grown to fit and never cleared — see [`Engine::run`]. Its length is the
    /// largest temporary count this engine has been handed, so a small block
    /// runs against a frame with a large block's leftovers past its own end
    /// *and inside it*.
    temps: Vec<u64>,
    /// Which block's code last ran, so [`Engine::temp_value`] knows which
    /// temporaries that code wrote into the frame.
    last: Option<CodeRef>,
    regs: Regs,
    /// How blocks compiled from now on read a guest state slot.
    slots: Slots,
    /// Whether any block in the buffer was compiled under
    /// [`Slots::InPlace`]. Cleared with the buffer.
    in_place: bool,
    /// How blocks compiled from now on materialize guest state at an exit.
    exits: Exits,
    /// How many of a host's slots, from zero, some block in the buffer
    /// stores in place at an exit — the largest
    /// [`Compiled::stores_slots`] among them. Cleared with the buffer.
    stored: u32,
    /// Whether blocks compiled from now on may go back to their own entry
    /// without a call (`compile::compile_linked`).
    links: bool,
    /// Whether blocks compiled from now on defer an inlined load's
    /// bookkeeping (`compile::compile_deferring`).
    defer_loads: bool,
    /// The host tick cells blocks compiled from now on advance for
    /// themselves (`compile::compile_ticking`), if any.
    tick_cells: Option<TickCells>,
    /// Optional inline fast-load plan: `(clocks, bus_locked_offset)`.
    fast_load: Option<(u64, i32)>,
    /// Fast-load plan some block in the buffer was compiled against.
    fast_loaded_plan: Option<(u64, i32)>,
    /// Optional inline fast-store plan:
    /// `(clocks, bus_locked_off, last_vpage_off, last_tag_off)`.
    fast_store: Option<(u64, i32, i32, i32)>,
    /// Fast-store plan some block in the buffer was compiled against.
    fast_stored_plan: Option<(u64, i32, i32, i32)>,
    /// The cells some block in the buffer advances for itself —
    /// [`Compiled::ticks_in_place`] — and so the ones a host must have to
    /// be run against this buffer. Cleared with the buffer.
    ticked: Option<TickCells>,
    ticks: u64,
    boundaries: u64,
    mark: Option<u32>,
    stats: EngineStats,
    /// The jump table's storage, kept between runs so that a run does not
    /// allocate one. `None` until a host that answers [`FastMem::jumps`] is
    /// run chained.
    jumps: Option<Table>,
    /// A generation no entry in [`Engine::jumps`] carries, for the next run.
    jump_generation: u64,
}

impl Engine {
    /// An engine over a [`DEFAULT_CAPACITY`]-byte buffer, or `None` where the
    /// kernel would not give one.
    #[must_use]
    pub fn new() -> Option<Engine> {
        Engine::with_capacity(DEFAULT_CAPACITY)
    }

    /// An engine over a buffer of `bytes`.
    #[must_use]
    pub fn with_capacity(bytes: u64) -> Option<Engine> {
        Some(Engine {
            buf: CodeBuf::new(bytes)?,
            arena: Vec::new(),
            temps: Vec::new(),
            last: None,
            regs: Regs::default(),
            slots: Slots::default(),
            in_place: false,
            exits: Exits::default(),
            stored: 0,
            links: false,
            defer_loads: false,
            tick_cells: None,
            fast_load: None,
            fast_loaded_plan: None,
            fast_store: None,
            fast_stored_plan: None,
            ticked: None,
            ticks: 0,
            boundaries: 0,
            mark: None,
            stats: EngineStats::default(),
            jumps: None,
            jump_generation: 1,
        })
    }

    /// Where blocks compiled from now on keep their temporaries.
    ///
    /// [`Regs::Frame`] is the backend without the register allocator, kept
    /// runnable as the control: it is what the differential in
    /// `jit::x86::tests` compares against and what the two benchmarks' columns
    /// separate. Blocks already compiled keep the policy they were compiled
    /// under.
    pub fn set_regs(&mut self, regs: Regs) {
        self.regs = regs;
    }

    /// Which policy new blocks are compiled under.
    #[inline]
    #[must_use]
    pub fn regs(&self) -> Regs {
        self.regs
    }

    /// How blocks compiled from now on read a guest state slot.
    ///
    /// [`Slots::InPlace`] is for a host that publishes a
    /// [`FastMem::slot_plan`], and [`Dispatcher`](crate::Dispatcher) sets
    /// it from the host it is about to compile for, so nothing else has to.
    /// Blocks already compiled keep what they were compiled under, and this
    /// engine will not enter one that reads in place against a host with no
    /// array: [`Engine::run`] answers `None`, exactly as for stale code, and
    /// the caller interprets the block.
    pub fn set_slots(&mut self, slots: Slots) {
        self.slots = slots;
    }

    /// How blocks compiled from now on materialize guest state at an exit.
    ///
    /// [`Exits::Stored`] is for a host that publishes a
    /// [`FastMem::slot_store_plan`], and
    /// [`Dispatcher`](crate::Dispatcher) sets it from the host it is
    /// about to compile for, exactly as it sets [`Engine::set_slots`]. Blocks
    /// already compiled keep what they were compiled under, and this engine
    /// will not enter one that stores a slot in place against a host whose
    /// array does not reach it: [`Engine::run`] answers `None`, as for stale
    /// code, and the caller interprets the block.
    pub fn set_exits(&mut self, exits: Exits) {
        self.exits = exits;
    }

    /// Whether blocks compiled from now on may go back to their own entry
    /// without a call: for a host that answers
    /// [`FastMem::links`], which
    /// [`Dispatcher`](crate::Dispatcher) asks as it asks for
    /// [`Engine::set_exits`]. A block compiled this way still asks the host
    /// at run time ([`FastMem::link_room`]), so running it against one that
    /// says no is only the exit it always was.
    pub fn set_links(&mut self, links: bool) {
        self.links = links;
    }

    /// Whether blocks compiled from now on defer an inlined load's
    /// bookkeeping to the region's flush, for a host that answers
    /// [`FastMem::defers_loads`] (`compile`'s "Loads that do not leave").
    /// Blocks already compiled keep what they were compiled under.
    pub fn set_defer_loads(&mut self, defer: bool) {
        self.defer_loads = defer;
    }

    /// Where the host blocks compiled from now on will run against counts
    /// its ticks, if it published that ([`FastMem::tick_plan`],
    /// [`TickPlan::cells`](crate::TickPlan::cells)): such a block makes a
    /// flush the host would be handed whole in its own code, with no call.
    /// [`Dispatcher`](crate::Dispatcher) sets it from the host it is about
    /// to compile for, as it sets [`Engine::set_exits`].
    ///
    /// Blocks already compiled keep what they were compiled under, and this
    /// engine will not enter the buffer against a host whose cells are not
    /// the ones some block in it names: [`Engine::run`] answers `None`, as
    /// for stale code, and the caller interprets the block. One buffer holds
    /// code for one set of cells; a block compiled under another while it
    /// does makes its flushes through the call.
    pub fn set_ticks(&mut self, cells: Option<TickCells>) {
        self.tick_cells = cells;
    }

    /// Set the inline fast-load plan `(clocks, bus_locked_offset)` for blocks
    /// compiled from now on.
    pub fn set_fast_load(&mut self, plan: Option<(u64, i32)>) {
        self.fast_load = plan;
    }

    /// Set the inline fast-store plan for blocks compiled from now on.
    pub fn set_fast_store(&mut self, plan: Option<(u64, i32, i32, i32)>) {
        self.fast_store = plan;
    }

    /// Fill the temporary frame with `value`, for a differential that needs to
    /// know what a run does *not* depend on.
    ///
    /// The frame is not cleared between blocks ([`Engine::run`] says why), so
    /// "the executed path assigns every temporary anything reads" stopped
    /// being enforced by construction and became a property with nothing
    /// asserting it. Running one block twice under two different fills and
    /// requiring identical guest-visible output *is* that assertion, and it is
    /// the only reason this exists — which is why it is not compiled into a
    /// shipping build.
    #[cfg(test)]
    pub(super) fn seed_frame(&mut self, value: u64, temps: usize) {
        self.temps.clear();
        self.temps.resize(temps, value);
    }

    /// What this engine has been asked to do.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> EngineStats {
        self.stats
    }

    /// Ticks charged during the last run.
    #[inline]
    #[must_use]
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Boundaries passed during the last run.
    #[inline]
    #[must_use]
    pub fn boundaries(&self) -> u64 {
        self.boundaries
    }

    /// The boundary the last run reached.
    #[inline]
    #[must_use]
    pub fn mark(&self) -> Option<u32> {
        self.mark
    }

    /// The value a temporary held when the last run stopped, if the run kept
    /// it.
    ///
    /// The counterpart of
    /// [`Interp::temp_value`](rsemu_ir::Interp::temp_value), and what a
    /// backend-level differential compares — but not on every temporary, and
    /// the difference is the register allocator rather than an omission. A
    /// temporary the allocator kept in a host register is **gone** once the
    /// block has returned and the epilogue has restored the caller's
    /// registers; its frame slot holds the zero the frame was cleared to, and
    /// handing that back as a value would be a lie a differential would then
    /// assert. So this returns `None` for one.
    ///
    /// What it never returns `None` for is a temporary an
    /// [`InsnStart`] names, because that is the state the exception path
    /// materializes and the backend writes those through to the frame at their
    /// definition. That is the property, and `jit::x86::tests`' `agree_under`
    /// asserts it on every block the differential generates, faulting or not.
    ///
    /// `Some` is **not** a claim that the last run assigned the temporary.
    /// The frame is not cleared between blocks, so a temporary whose
    /// definition the executed path jumped over — the inline exit sequence a
    /// `brcond` branches around — reads back as whatever an earlier block left
    /// in that slot. The IR says nothing about such a temporary's value either,
    /// which is why nothing that is not a debugging aid may read one:
    /// `agree_under` proves the frame's prior contents reach no guest-visible
    /// output by running each block twice against two different fills.
    #[inline]
    #[must_use]
    pub fn temp_value(&self, temp: rsemu_ir::Temp) -> Option<u64> {
        // Through `is_live`, because a code-buffer reset clears the arena and
        // refills it: an index from before one names a different block's
        // allocation, and answering out of that would be a wrong answer rather
        // than a missing one.
        let last = self.last?;
        if !self.is_live(last) {
            return None;
        }
        if !self.arena.get(last.index as usize)?.frame_backed(temp) {
            return None;
        }
        self.temps.get(temp.index()).copied()
    }

    /// Compile `block`, or say why not.
    ///
    /// A refusal is not an error: the interpreter is always available, and a
    /// backend that covers the common shapes and declines the rest is the
    /// design (`ROADMAP.md` §9, "Backends"). The one recoverable failure is a
    /// full buffer, which resets it and tries once more — a reset invalidates
    /// every outstanding [`CodeRef`], which is safe because a stale one is
    /// rejected on use.
    ///
    /// # Errors
    ///
    /// [`Refusal`], naming the op or the shape that stopped it.
    pub fn compile(&mut self, block: &Block) -> ::core::result::Result<CodeRef, Refusal> {
        let cells = match (self.tick_cells, self.ticked) {
            (Some(new), Some(held)) if new != held => None,
            (cells, _) => cells,
        };
        // As for the cells: one buffer, one fast plan of each kind. A block
        // compiled against another would be run with offsets it was not.
        let fast_load = match (self.fast_load, self.fast_loaded_plan) {
            (Some(new), Some(held)) if new != held => None,
            (plan, _) => plan.filter(|_| cells.is_some()),
        };
        let fast_store = match (self.fast_store, self.fast_stored_plan) {
            (Some(new), Some(held)) if new != held => None,
            (plan, _) => plan.filter(|_| cells.is_some()),
        };
        let compiled = match compile_ticking_fast(
            block,
            self.regs,
            self.slots,
            self.exits,
            self.links,
            self.defer_loads,
            cells,
            fast_load,
            fast_store,
        ) {
            Ok(c) => c,
            Err(e) => {
                self.stats.refused += 1;
                return Err(e);
            }
        };
        let offset = match self.buf.push(compiled.code()) {
            Some(at) => at,
            None => {
                self.buf.reset();
                self.arena.clear();
                self.in_place = false;
                self.stored = 0;
                self.ticked = None;
                self.fast_loaded_plan = None;
                self.fast_stored_plan = None;
                self.stats.resets += 1;
                self.buf
                    .push(compiled.code())
                    .ok_or(Refusal::CodeBufferFull)?
            }
        };
        let index = u32::try_from(self.arena.len()).map_err(|_| Refusal::CodeBufferFull)?;
        self.in_place |= compiled.reads_slots_in_place();
        self.stored = self.stored.max(compiled.stores_slots());
        if let Some(cells) = compiled.ticks_in_place() {
            self.ticked = Some(cells);
        }
        if let Some(fl) = fast_load {
            self.fast_loaded_plan = Some(fl);
        }
        if let Some(fs) = fast_store {
            self.fast_stored_plan = Some(fs);
        }
        let placed = compiled.at(offset);
        let chain = placed.chain_entry();
        self.arena.push(placed);
        // The `Box<[Event]>`'s allocation, which does not move when the arena
        // grows and is freed only by the reset that bumps the generation.
        let events = self.arena[index as usize].events();
        let (at, count) = (events.as_ptr() as u64, events.len() as u32);
        self.stats.compiled += 1;
        Ok(CodeRef {
            index,
            generation: self.buf.generation(),
            chain,
            events: at,
            event_count: count,
        })
    }

    /// What a dispatcher needs to resolve a link while this engine is running.
    ///
    /// Taken once, before entering generated code. See [`Linkage`].
    #[inline]
    #[must_use]
    pub fn linkage(&self) -> Linkage {
        Linkage {
            base: self.buf.base(),
            generation: self.buf.generation(),
            temps: self.temps.len(),
        }
    }

    /// Make the shared temporary frame at least `temps` long.
    ///
    /// Called before entering a chain, because it cannot be called during one:
    /// growing the frame can move it, and every block standing on it holds its
    /// address in a register. A block needing more than this leaves the chain
    /// instead — see [`Chain`].
    pub fn reserve_temps(&mut self, temps: usize) {
        if self.temps.len() < temps {
            self.temps.resize(temps, 0);
        }
    }

    /// Whether `code` still names live host code.
    #[inline]
    #[must_use]
    pub fn is_live(&self, code: CodeRef) -> bool {
        code.generation == self.buf.generation() && (code.index as usize) < self.arena.len()
    }

    /// Execute `block` as host code, and say why it stopped.
    ///
    /// `None` when `code` is stale — the buffer was reset under it — which the
    /// caller answers by compiling the block again.
    ///
    /// # Errors
    ///
    /// [`Error::Bus`] carrying [`BusError::Retry`] when the host asks to retry
    /// an access that can no longer be retried, exactly as
    /// [`Interp::run`](rsemu_ir::Interp::run) does.
    pub fn run<H: IrHost + FastMem>(
        &mut self,
        block: &Block,
        code: CodeRef,
        host: &mut H,
    ) -> Option<Result<Outcome>> {
        // SAFETY: `block` is a live reference held for the whole call, and no
        // chain hook is given, so nothing re-points the context at anything
        // else.
        unsafe { self.enter_at(::core::ptr::from_ref(block), code, host, None, None) }
    }

    /// Execute the block `id` names, and let it **jump straight on** to its
    /// successors.
    ///
    /// The same run [`Engine::run`] does, with one thing added: at each block's
    /// exit the generated code calls back into `chain`, and where that answers
    /// with a successor the code *jumps* to it — no epilogue, no prologue, no
    /// context rebuilt, no thunk table rebuilt. Those, and not the hash lookup
    /// [`BlockCache::follow`](crate::BlockCache::follow) already skipped,
    /// are what a block boundary costs.
    ///
    /// What comes back describes the **last** block of the chain: its
    /// [`Outcome`], its [`Engine::boundaries`], its [`Engine::mark`].
    /// Every earlier block was closed off by [`Chain::step`], which is where a
    /// caller's per-block bookkeeping has to live once the loop is inside
    /// generated code — the exit boundary's publish included, so this does not
    /// do one.
    ///
    /// `None` when `code` is stale, exactly as [`Engine::run`].
    ///
    /// # Errors
    ///
    /// As [`Engine::run`].
    ///
    /// # Panics
    ///
    /// If `id` names no resident block. The caller has just found or inserted
    /// it, so this is the same claim [`Dispatcher`](crate::Dispatcher)
    /// makes everywhere else it reaches into the cache.
    pub fn run_chained<F, H>(
        &mut self,
        id: BlockId,
        code: CodeRef,
        host: &mut H,
        chain: &mut Chain<'_, F, H>,
    ) -> Option<Result<Outcome>>
    where
        F: Frontend<H> + ?Sized,
        H: IrHost + StoreLog + FastMem,
    {
        let block = chain.block(id).expect("the entry block is resident");
        let block: *const Block = ::core::ptr::from_ref(block);
        // The chain and its jump table, which the thunks reach through the
        // context. A table only for a host that jumps: for any other the
        // exit calls the step itself, as it always did.
        let jumping = host.jumps();
        let mut ctl = Ctl {
            jumps: if jumping {
                Jumps::new(self.jumps.take(), self.jump_generation, chain.link_budget())
            } else {
                Jumps::off()
            },
            chain: ::core::ptr::from_mut(chain).cast::<c_void>(),
        };
        let thunk = if jumping {
            jump_thunk::<F, H> as ChainFn
        } else {
            chain_thunk::<F, H> as ChainFn
        };
        let hook = (thunk, ::core::ptr::from_mut(&mut ctl).cast::<c_void>());
        let links = link_thunk::<F, H> as LinkFn;
        // SAFETY: `block` names a `Block` the chain's own cache holds, and the
        // chain outlives this call. What keeps it valid for the whole run is
        // `Chain::step`'s contract: it never inserts, so the cache's slot
        // vector never reallocates, and it re-points the context at its
        // successor before anything can invalidate the block it replaced.
        // `ctl` is a local that outlives the call, and nothing but the
        // thunks reaches it while generated code runs.
        let outcome = unsafe { self.enter_at(block, code, host, Some(hook), Some(links)) };
        if jumping {
            let (table, generation) = ctl.jumps.into_parts();
            self.jumps = table;
            self.jump_generation = generation;
        }
        outcome
    }

    /// Enter `block`'s compiled code, with or without a link hook — and, with
    /// one, `links`: the thunk that answers [`Vtable::link`] for that chain.
    ///
    /// # Safety
    ///
    /// `block` must point at a live [`Block`] for the whole call. Without a
    /// hook that is the caller's own reference; with one it is also
    /// [`Chain::step`]'s obligation, which re-points the context before
    /// anything can invalidate what it named.
    unsafe fn enter_at<H: IrHost + FastMem>(
        &mut self,
        block: *const Block,
        code: CodeRef,
        host: &mut H,
        chain: Option<(ChainFn, *mut c_void)>,
        links: Option<LinkFn>,
    ) -> Option<Result<Outcome>> {
        if !self.is_live(code) {
            return None;
        }
        // The host's slot array, or null. Asked before anything else because
        // it decides whether this code may be entered at all: a block that
        // reads a slot in place does it through this pointer, unchecked, and a
        // chain can reach any block in the buffer — so if any of them was
        // compiled that way and this host published no array, none is run.
        // `Dispatcher` compiles for the host it is about to run against, so
        // this is a mismatch only a caller mixing hosts on one engine can
        // produce, and the answer to it is the interpreter rather than a
        // wild read.
        let mut slots = host.slot_plan().map_or(::core::ptr::null(), |p| p.base);
        if self.in_place && slots.is_null() {
            return None;
        }
        // And the array an exit stores into, on the same argument one level
        // stronger: a store past the end of somebody's array is not a wrong
        // read. Any block in the buffer may be reached by a chain, so if one
        // of them stores slot `n` at an exit, this host's promise has to
        // cover `n` or none of them is run. It also has to be the array the
        // reads come out of, where the host published one for reading: the
        // context carries one pointer for both, and a host with two arrays is
        // not one this code was compiled for. Not asked at all while no block
        // stores anything, so a host that makes no such promise is not asked
        // a question on its way into every run.
        if self.stored != 0 {
            match host.slot_store_plan() {
                Some(plan)
                    if plan.len >= self.stored as usize
                        && (slots.is_null() || ::core::ptr::eq(slots, plan.base)) =>
                {
                    // The pointer handed over for writing, in place of the
                    // one handed over for reading: generated code stores
                    // through this field, and it is this one that may be
                    // stored through.
                    slots = plan.base.cast_const();
                }
                _ => return None,
            }
        }
        // And code that advances the host's tick count for itself names two
        // cells by their place in the host. This host's, or the code is not
        // entered: an offset is only as good as the host it was taken from,
        // and `TickPlan::cells` has checked these lie inside this one.
        if let Some(cells) = self.ticked
            && host.tick_plan().and_then(|p| p.cells(&*host)) != Some(cells)
        {
            return None;
        }
        if let Some(fl) = self.fast_loaded_plan {
            let cur = host.fast_load_plan().and_then(|(clocks, ptr)| {
                let base = (&raw const *host).cast::<u8>() as usize;
                let off = (ptr.cast::<u8>() as usize).checked_sub(base)?;
                i32::try_from(off).ok().map(|o| (clocks, o))
            });
            if cur != Some(fl) {
                return None;
            }
        }
        if let Some(fs) = self.fast_stored_plan {
            let base = (&raw const *host).cast::<u8>() as usize;
            let off_of = |ptr: *mut u64| -> Option<i32> {
                i32::try_from((ptr.cast::<u8>() as usize).checked_sub(base)?).ok()
            };
            let cur = host
                .fast_store_plan()
                .and_then(|(clocks, bl, vp, tg)| {
                    Some((clocks, off_of(bl)?, off_of(vp)?, off_of(tg)?))
                });
            if cur != Some(fs) {
                return None;
            }
        }
        // SAFETY: the caller's obligation, stated above. Nothing has run yet,
        // so this is the reference the caller handed over. It is read out
        // here and not held: a chain re-points the context at its successors,
        // and a `&Block` left standing over that would be a reference to a
        // block the cache may since have dropped.
        let (temp_count, entry_pc) = unsafe { ((*block).temp_count(), (*block).entry_pc) };
        let compiled = &self.arena[code.index as usize];
        let offset = compiled.offset();
        // The deferred bookkeeping, taken as a raw slice: the `Box`'s
        // allocation does not move while `self` is borrowed across the call.
        let events = compiled.events();
        let (events, event_count) = (events.as_ptr(), events.len() as u64);
        self.last = Some(code);
        // A high-water mark, not a fresh frame. `clear()` + `resize(n, 0)`
        // zeroed one `u64` per temporary the block *declares* on every
        // execution, so entering a block carried a term proportional to how
        // much of it there was and none at all to how much of it ran — exactly
        // the wrong shape now that a block may leave at any guest instruction
        // boundary on the tick allowance. `docs/platforms/pc64.md` has what it
        // cost and what removing it moved.
        //
        // Nothing needs the zeroes. `compile` writes every frame-homed
        // temporary at its definition and refuses a block that reads one
        // before its definition, so every frame slot generated code reads was
        // written by this execution. What is left over from an earlier block
        // is reachable only through `Engine::temp_value`, whose contract says
        // so, and only for a temporary whose definition a `brcond` jumped
        // over.
        if self.temps.len() < temp_count {
            self.temps.resize(temp_count, 0);
        }

        // The inlined fast path's parameters, taken once per block. The
        // pointer is valid until the TLB is flushed, and a flush happens at a
        // block boundary (`Tlb::sync`) — never inside one.
        let (plan, stores) = host.mem_plans();
        let mut vt = Vtable::of::<H>();
        if let Some(link) = links {
            vt.link = link;
        }
        let mut helper_error: Option<Error> = None;
        let mut ctx = Ctx {
            temps: self.temps.as_mut_ptr(),
            vt: &raw const vt,
            host: ::core::ptr::from_mut(host).cast::<c_void>(),
            block,
            tlb_base: plan.map_or(::core::ptr::null(), |p| p.set.base),
            tlb_mask: plan.map_or(0, |p| p.set.mask),
            tag_bits: plan.map_or(0, |p| p.tag),
            out_pc: 0,
            ticks: 0,
            retired: 0,
            boundaries: 0,
            boundary_pc: entry_pc,
            mark: -1,
            fault_at: 0,
            fault_error: 0,
            committed: 0,
            published: 1,
            fast_hits: 0,
            st_base: stores.map_or(::core::ptr::null(), |p| p.set.base),
            st_mask: stores.map_or(0, |p| p.set.mask),
            st_tag: stores.map_or(0, |p| p.tag),
            fast_writes: 0,
            events,
            event_count,
            chain: chain.map_or(0, |(f, _)| f as usize as u64),
            chain_ctl: chain.map_or(::core::ptr::null_mut(), |(_, c)| c),
            out_status: 0,
            blocks_run: 0,
            slots,
            helper_args: [0; HELPER_ARGS],
            helper_out: [0; 2],
            helper_error: &raw mut helper_error,
            link_room: 0,
            link_budget: 0,
            owed: 0,
            linked: 0,
            linked_insns: 0,
            resume: 0,
            fast_loaded: 0,
            fast_jump_table: ::core::ptr::null(),
            fast_jump_gen: 0,
            fast_jump_budget: 0,
            fast_jump_pending: 0,
            fast_jump_insns: 0,
            fast_jump_last_pc: 0,
            fast_jump_dirty_off: 0,
            fast_jump_frame_off: 0,
            fast_jump_used_off: 0,
            fast_jump_limit_off: 0,
            fast_jump_pc_off: 0,
        };
        // Links only under a chain, which is what counts them.
        if links.is_some() {
            ctx.link_room = LINK_UNASKED;
        }

        // SAFETY: `offset` names the first byte of a function this buffer
        // holds, in the current generation (`is_live` above), emitted by
        // `compile` — which produces exactly one shape of function: the System
        // V `extern "sysv64" fn(*mut c_void) -> u64` `Entry` names. It reads
        // and writes the `Ctx` behind its argument, the temporary frame that
        // context points at, the `MemOp` table `compiled` owns, and guest RAM
        // through host addresses taken from live TLB entries — all of which
        // are alive for the whole call, because `self` and `host` are borrowed
        // mutably across it and `ctx` is a local.
        //
        // Guest RAM is both read and written that way. An entry carries a host
        // address only for a whole page of a `RamStore` that outlives this
        // call (the plan is taken above, and the `Arc` lives in the host's own
        // TLB), and generated code touches exactly the bytes of the access —
        // `store_trunc` emits the width the guest asked for. Those bytes are
        // `AtomicU8`, written elsewhere with relaxed stores, and the emitted
        // `mov` is the instruction a relaxed atomic byte store compiles to; no
        // Rust reference to them is ever formed, which is the obligation
        // `RamStore::host_ptr` states. What that documentation additionally
        // forbids — writing without marking the store dirty — is paid by
        // `FastMem::note_fast_store`, called on the same path before anything
        // can observe the write.
        //
        // And it reads the host's own slot array through `ctx.slots`, where
        // the host published one. That pointer is into `*host`, which this
        // function holds mutably for the whole call, so the array is alive and
        // does not move; generated code only reads it, and never while a
        // thunk holds the `&mut H` it reconstitutes — one thread, and the
        // block is not running while a thunk is.
        //
        // And where a block stores a slot at an exit, it *writes* that array
        // through the same field: whole `u64` cells, at indices below the
        // `len` of the host's `slot_store_plan` — the guard above refused to
        // get here otherwise, since `self.stored` bounds every index any
        // block in the buffer stores at — through the pointer that plan
        // carried, which the host derived for writing.
        // The cells are in `*host`, borrowed mutably by this function for the
        // whole call, so nothing else reads or writes them meanwhile, and
        // the host's promise is that such a store is all its own
        // `write_slot` would have done.
        let entry = unsafe { self.buf.entry(offset) }?;
        // SAFETY: as above. `ctx` is a live, initialized `Ctx` and the pointer
        // does not escape the call.
        let stop = unsafe { entry(::core::ptr::from_mut(&mut ctx).cast::<c_void>()) };

        if ctx.blocks_run != 0 {
            // The frame holds the *last* block of the chain's temporaries, and
            // this engine no longer knows which block that was — the thunk
            // followed the links, not this frame. `temp_value` answers `None`
            // rather than reading one block's allocation against another's
            // frame, which is the only wrong answer it could give.
            self.last = None;
        }
        self.stats.executed += 1 + ctx.blocks_run;
        self.stats.fast_loads += ctx.fast_hits;
        self.stats.fast_stores += ctx.fast_writes;
        self.ticks = ctx.ticks;
        self.boundaries = ctx.boundaries;
        self.mark = u32::try_from(ctx.mark).ok();

        // Whatever happened — an exit, a fault, a stale branch — the guest's
        // architectural state is materialized before the caller can look at
        // it, in one place, exactly as `Interp::run` does it.
        //
        // Except on the chained path, where the thunk has already done it for
        // every block including this one. That is not an optimisation: a chain
        // whose last block wrote into its own page has had that block
        // invalidated by the thunk's drain, and `ctx.block` then names a
        // `Block` the cache has dropped. The publish has to happen before the
        // drain, which is where the thunk does it, and there is nothing left
        // to do here.
        if ctx.chain == 0 {
            // SAFETY: with no hook nothing re-pointed the context, so this is
            // still the caller's own live reference.
            publish(&mut ctx, unsafe { &*block }, &self.temps, host);
        }

        Some(match stop {
            status::EXIT => Ok(Outcome::Exit),
            status::GOTO => Ok(Outcome::Goto { pc: ctx.out_pc }),
            status::LOOKUP => Ok(Outcome::Lookup { pc: ctx.out_pc }),
            // The boundary the flush stopped at, which is the one the context
            // still names: the guest instruction that has not started.
            status::SPENT => Ok(Outcome::Spent {
                pc: ctx.boundary_pc,
            }),
            status::HELPER => Err(helper_error
                .take()
                .unwrap_or(Error::Unimplemented("a helper failed and said nothing"))),
            _ => {
                // Which of the faulting instruction's loads generated code
                // served, for a host that defers them.
                if self.defer_loads {
                    host.fast_loads(ctx.fast_loaded);
                }
                let error = error_of(ctx.fault_error);
                if error == BusError::Retry && ctx.committed != 0 {
                    // The guest instruction has already changed something the
                    // world can see, so there is nothing left to restart from.
                    Err(Error::Bus(BusError::Retry))
                } else {
                    Ok(Outcome::Fault(Fault {
                        error,
                        at: ctx.fault_at as usize,
                        mark: self.mark,
                        pc: ctx.boundary_pc,
                        retired_ticks: ctx.retired,
                        charged_ticks: ctx.ticks,
                        restartable: ctx.committed == 0,
                    }))
                }
            }
        })
    }
}

/// The ops this backend compiles, for a caller that wants to know before it
/// tries.
///
/// The union of what the RISC-V, x86 and A64 frontends emit, plus the handful
/// of neighbours that cost nothing extra once their family is in. Everything
/// else is a [`Refusal`] and runs on the interpreter.
///
/// One list, not two: this is `compile::compiles` re-exported, so a caller
/// asking the runtime and the code generator the same question cannot get two
/// answers.
#[must_use]
pub fn compiles(op: Opcode) -> bool {
    super::compile::compiles(op)
}

#[cfg(test)]
mod tests;
