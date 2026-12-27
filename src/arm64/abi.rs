//! The boundary between generated code and Rust: the execution context, the
//! thunk table, and the bookkeeping a flush replays.
//!
//! # Why this file opts into `unsafe`
//!
//! It is the **same** sanctioned subsystem as `buf` — the JIT
//! code buffer (`ROADMAP.md` §0, CLAUDE.md's "`unsafe`") — seen from the side
//! that crosses back into Rust. A call from machine code into a Rust `IrHost`
//! cannot be expressed without reconstituting `&mut` references from the
//! pointers generated code was handed. This is not an eighth site: it is the
//! second backend of the second sanctioned one, and it adds no new kind of
//! obligation. Every block below states the same invariants
//! `jit::x86::rt`'s do, because they are the same invariants.
//!
//! # Why it is not `cfg`-gated to an aarch64 host
//!
//! Nothing here executes anything. A [`Ctx`] is a `#[repr(C)]` struct, a
//! [`Vtable`] is six `extern "C"` function pointers, and the thunks are
//! ordinary Rust that reads them — all of which compile, and whose *layout*
//! can be asserted, on any host. That matters more here than it would for the
//! x86 backend: the field offsets below are baked into generated code as
//! immediates, and this project's CI runs most of its jobs on x86-64, so a
//! layout assertion that only ran on the aarch64 runner would be a layout
//! assertion that mostly does not run. `buf` and
//! `rt` are the two files that genuinely need the host, and they
//! are gated; this one is not.
//!
//! # The contract generated code is compiled against
//!
//! One argument, in `x0`: a pointer to a [`Ctx`]. One result, in `x0`: a
//! [`status`] code. `x19` holds the context for the body of the block, `x20`
//! the temporary frame and `x21` this table; `x19`–`x28` and `x29`/`x30` are
//! saved and restored by the prologue and epilogue. That is the *Procedure
//! Call Standard for the Arm 64-bit Architecture* (**AAPCS64**, Arm IHI 0055),
//! §6.1.1: `x0`–`x7` pass arguments and return results, `x9`–`x15` are
//! corruptible, `x16`/`x17` are the intra-procedure-call scratch registers,
//! `x18` is the platform register and is **never touched here**, and
//! `x19`–`x28` are callee-saved.
//!
//! The ABI is named as `extern "C"`, which on an aarch64 target *is* AAPCS64.
//! The x86 backend writes `extern "sysv64"` because that spelling exists;
//! there is no `extern "aapcs64"`, and `extern "C"` is the correct and only
//! spelling for the platform ABI a compiled block must follow.

#![allow(unsafe_code)]

use ::core::ffi::c_void;

use crate::FastMem;
use rsemu_core::error::{BusError, Error};
use rsemu_ir::{Block, InsnStart, IrHost, MemOp, RegSlot, Stretch};

/// Why a compiled block stopped, as generated code reports it in `x0`.
///
/// A plain integer rather than an enum, because the producer is machine code.
/// The values are [`jit::x86::rt::status`](crate) — deliberately the same
/// numbers, because a dispatcher that grew a second mapping would be a second
/// thing to get wrong.
pub mod status {
    /// `exit_tb`: back to the dispatcher, with the PC in a guest slot.
    pub const EXIT: u64 = 0;
    /// `goto_tb`: on to a statically known successor, in the context's
    /// `out_pc`.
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

/// The bus errors, as generated code passes them back.
///
/// Zero is *no error*, so every variant is one more than its position. Written
/// twice on purpose — once each way — and
/// `every_bus_error_survives_the_round_trip` checks the pair.
const fn error_code(e: BusError) -> u64 {
    match e {
        BusError::Unassigned => 1,
        BusError::BadAccess => 2,
        BusError::Protected => 3,
        BusError::Retry => 4,
        _ => panic!("every variant of this enum is matched above"),
    }
}

/// The error a code names.
///
/// `pub` rather than `pub(super)` because `rt` — its only caller —
/// is compiled on one host and this file on every host, and a function whose
/// visibility made it dead code off aarch64 would be a warning everywhere
/// else.
pub const fn error_of(code: u64) -> BusError {
    match code {
        1 => BusError::Unassigned,
        3 => BusError::Protected,
        4 => BusError::Retry,
        // Anything unaccounted for is the most conservative answer rather than
        // a panic.
        _ => BusError::BadAccess,
    }
}

/// One deferred bookkeeping event: what an [`Opcode::CHARGE`](rsemu_ir::Opcode::CHARGE) or an
/// [`Opcode::INSN_START`](rsemu_ir::Opcode::INSN_START) does when its region is replayed.
///
/// A compiled block carries these in a dense array rather than having
/// `flush_thunk` read the IR again; `jit::x86::rt::Event` says what that was
/// worth (a 25% loss when it walked the `Inst` array instead), and the same
/// argument holds here for the same reason — an `Inst` is wide and a hot trace
/// runs a hundred thousand times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// [`IrHost::charge`], with the tick count [`Opcode::CHARGE`](rsemu_ir::Opcode::CHARGE) carried.
    ///
    /// Only a charge `plan` could not fuse into the boundary ahead of it; see
    /// [`Event::Boundary::ticks`], and `jit::x86::rt::Event` for why.
    Charge(u64),
    /// [`IrHost::insn_start`], by index into [`Block::marks`], and the charge
    /// that follows it.
    Boundary {
        /// The index into [`Block::marks`].
        mark: u32,
        /// Whether a terminator follows this boundary, which is what makes it
        /// an **exit** boundary: the block may not be left there, because
        /// [`InsnStart::pc`] is then a static placeholder and the real
        /// successor is in the slot the map publishes.
        exit: bool,
        /// The [`Opcode::CHARGE`](rsemu_ir::Opcode::CHARGE) fused into this
        /// boundary, or zero for none — `jit::x86::rt::Event` has the argument
        /// and the rule, and `plan` here is the same fusion.
        ticks: u64,
    },
    /// The event that heads a flush range `plan` could **summarise** —
    /// `jit::x86::rt::Event::Head`, field for field, and that is where the
    /// argument is.
    Head {
        /// One more than the ticks charged ahead of the range's last
        /// boundary a run may leave at, or zero when it holds none.
        need: u16,
        /// The ticks charged ahead of the range's last boundary.
        before: u16,
        /// The ticks charged after it.
        after: u16,
        /// How many boundaries the range passes, which is at least one.
        count: u16,
        /// The last one's index into [`Block::marks`]; the one before it is
        /// at `last - 1`.
        last: u32,
    },
}

/// The same sixteen bytes `jit::x86::rt::Event` asserts, for the same reason.
const _: () = assert!(::core::mem::size_of::<Event>() == 16);

/// The execution context a compiled block runs against.
///
/// Every field is a `u64` or a pointer, so generated code writes each one with
/// a single `STR` and no sub-register aliasing. The layout is load-bearing —
/// and it is deliberately **the x86 backend's layout, field for field**, so
/// that the two backends can be read against each other and so that
/// `the_two_backends_agree_about_where_every_context_field_lives` can assert
/// it where both are compiled. See this module's own docs, and the note in
/// `jit::arm64` about hoisting the pair into one shared file.
#[repr(C)]
#[derive(Debug)]
pub struct Ctx {
    /// The temporary frame: **at least** one `u64` per
    /// [`Temp`](rsemu_ir::Temp) the block declares.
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
    /// Ticks charged by [`Opcode::CHARGE`](rsemu_ir::Opcode::CHARGE), as `Interp::ticks` counts them.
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
    pub st_base: *const u8,
    /// `entries - 1` for that set.
    pub st_mask: u64,
    /// Everything a store's TLB tag carries besides the page number.
    pub st_tag: u64,
    /// Stores served entirely from an inlined TLB probe.
    pub fast_writes: u64,
    /// The compiled block's deferred bookkeeping, in instruction order.
    pub events: *const Event,
    /// How many [`Ctx::events`] there are, so a range can be clamped.
    pub event_count: u64,
    /// The direct-link thunk, as a plain address, or zero for no linking.
    ///
    /// A `ChainFn` the dispatcher monomorphised over its frontend *and* its
    /// host, which is why it is here and not a slot of [`Vtable`]: that table
    /// is built from the host type alone.
    pub chain: u64,
    /// What the chain thunk is handed besides this context — the dispatcher's
    /// own control block, opaque here.
    pub chain_ctl: *mut c_void,
    /// The [`status`] the block reached its exit with, parked across the call
    /// to the chain thunk, which destroys `x0`.
    pub out_status: u64,
    /// How many blocks the chain executed inside generated code.
    pub blocks_run: u64,
    /// The host's guest state slots, or null when it published none.
    ///
    /// [`FastMem::slot_plan`]'s answer, taken once when the run is entered;
    /// the host is borrowed, so cannot move, for as long as this context
    /// exists. Code compiled under `Slots::InPlace` reads slot `n` at
    /// `slots + 8 × n`, and the engine does not enter such code while this
    /// is null. Code compiled under `Exits::Stored` also **writes** through
    /// it, and then it is [`FastMem::slot_store_plan`]'s pointer that is
    /// here — the same array, which the engine checks before entering.
    /// `jit::x86::rt::Ctx::slots` has the argument, and it is the same one.
    pub slots: *const u64,
    /// A pure helper's operands, stored here by generated code ahead of
    /// [`Vtable::helper`].
    pub helper_args: [u64; HELPER_ARGS],
    /// Its two results, stored by the thunk and read back by generated code.
    pub helper_out: [u64; 2],
    /// Where the thunk puts the error a failing helper returned, which the
    /// run then ends in ([`status::HELPER`]). A local of the call that
    /// entered generated code, live for the whole of it.
    pub helper_error: *mut Option<Error>,
    /// The ticks a block may still charge going back to its own entry
    /// without a call — the direct self-link `compile` emits at a `goto_tb`
    /// to the block's entry (`jit::x86::compile`'s "Direct self-links" has
    /// the argument, and this backend's link is the same one). Zero for
    /// none; [`LINK_UNASKED`] until a chained entry's first round asks
    /// ([`Vtable::link`]).
    pub link_room: u64,
    /// How many more rounds the chain's budget allows.
    pub link_budget: u64,
    /// Rounds taken through the link whose runs the host has not been
    /// handed. The block hands them over ahead of its exit's flush.
    pub owed: u64,
    /// Rounds taken through the link that the chain has not counted, and
    /// the guest instructions they retired. `chain_thunk` counts them
    /// before anything else.
    pub linked: u64,
    /// See [`Ctx::linked`].
    pub linked_insns: u64,
    /// The x86 backend's deferred-load resume point (`jit::x86::rt::Ctx::resume`).
    /// This backend does not keep TLB-served loads in generated code yet, so
    /// it stays zero; the field is here so the two contexts keep one layout.
    pub resume: u64,
    /// The x86 backend's served-load mask (`jit::x86::rt::Ctx::fast_loaded`);
    /// always zero here, for the reason [`Ctx::resume`] gives.
    pub fast_loaded: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_*` fields; unused on arm64.
    pub fast_jump_table: *const u8,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_gen`.
    pub fast_jump_gen: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_budget`.
    pub fast_jump_budget: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_pending`.
    pub fast_jump_pending: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_insns`.
    pub fast_jump_insns: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_last_pc`.
    pub fast_jump_last_pc: u64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_dirty_off`.
    pub fast_jump_dirty_off: i64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_frame_off`.
    pub fast_jump_frame_off: i64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_used_off`.
    pub fast_jump_used_off: i64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_limit_off`.
    pub fast_jump_limit_off: i64,
    /// Mirror of `jit::x86::rt::Ctx::fast_jump_pc_off`.
    pub fast_jump_pc_off: i64,
}

/// [`Ctx::link_room`] before the host has been asked.
pub const LINK_UNASKED: u64 = u64::MAX;

/// How many operand cells [`Ctx::helper_args`] has: the x86 backend's
/// `jit::x86::rt::HELPER_ARGS`, which the layout test holds this to.
pub const HELPER_ARGS: usize = 4;

/// Byte offsets into [`Ctx`], as generated code bakes them in.
///
/// Every one of them is a multiple of eight and below 32 760, which is what
/// makes each reachable by one `LDR`/`STR` with the unsigned scaled 12-bit
/// immediate — A64's only offset form, and the reason this backend needs the
/// context to be small and flat rather than merely `#[repr(C)]`.
///
/// Five fields have no entry, exactly as in the x86 backend: [`Ctx::ticks`],
/// [`Ctx::retired`], [`Ctx::boundaries`], [`Ctx::boundary_pc`] and
/// [`Ctx::mark`] are written only by `flush_thunk`, in Rust, through the
/// struct. [`Ctx::published`] is cleared only by a flush, and set by the
/// run-time's publish or by an exit that stored its own boundary.
pub mod off {
    /// [`Ctx::temps`](super::Ctx::temps).
    pub const TEMPS: u64 = 0;
    /// [`Ctx::vt`](super::Ctx::vt).
    pub const VT: u64 = 8;
    /// [`Ctx::tlb_base`](super::Ctx::tlb_base).
    pub const TLB_BASE: u64 = 32;
    /// [`Ctx::tlb_mask`](super::Ctx::tlb_mask).
    pub const TLB_MASK: u64 = 40;
    /// [`Ctx::tag_bits`](super::Ctx::tag_bits).
    pub const TAG_BITS: u64 = 48;
    /// [`Ctx::out_pc`](super::Ctx::out_pc).
    pub const OUT_PC: u64 = 56;
    /// [`Ctx::fault_at`](super::Ctx::fault_at).
    pub const FAULT_AT: u64 = 104;
    /// [`Ctx::fault_error`](super::Ctx::fault_error).
    pub const FAULT_ERROR: u64 = 112;
    /// [`Ctx::committed`](super::Ctx::committed).
    pub const COMMITTED: u64 = 120;
    /// [`Ctx::fast_hits`](super::Ctx::fast_hits).
    pub const FAST_HITS: u64 = 136;
    /// [`Ctx::st_base`](super::Ctx::st_base).
    pub const ST_BASE: u64 = 144;
    /// [`Ctx::st_mask`](super::Ctx::st_mask).
    pub const ST_MASK: u64 = 152;
    /// [`Ctx::st_tag`](super::Ctx::st_tag).
    pub const ST_TAG: u64 = 160;
    /// [`Ctx::fast_writes`](super::Ctx::fast_writes).
    pub const FAST_WRITES: u64 = 168;
    /// [`Ctx::chain`](super::Ctx::chain).
    pub const CHAIN: u64 = 192;
    /// [`Ctx::out_status`](super::Ctx::out_status).
    pub const OUT_STATUS: u64 = 208;
    /// [`Ctx::published`](super::Ctx::published).
    pub const PUBLISHED: u64 = 128;
    /// [`Ctx::blocks_run`](super::Ctx::blocks_run).
    pub const BLOCKS_RUN: u64 = 216;
    /// [`Ctx::slots`](super::Ctx::slots).
    pub const SLOTS: u64 = 224;
    /// [`Ctx::helper_args`](super::Ctx::helper_args).
    pub const HELPER_ARGS: u64 = 232;
    /// [`Ctx::helper_out`](super::Ctx::helper_out).
    pub const HELPER_OUT: u64 = 264;
    /// [`Ctx::link_room`](super::Ctx::link_room).
    pub const LINK_ROOM: u64 = 288;
    /// [`Ctx::link_budget`](super::Ctx::link_budget).
    pub const LINK_BUDGET: u64 = 296;
    /// [`Ctx::owed`](super::Ctx::owed).
    pub const OWED: u64 = 304;
    /// [`Ctx::linked`](super::Ctx::linked).
    pub const LINKED: u64 = 312;
    /// [`Ctx::linked_insns`](super::Ctx::linked_insns).
    pub const LINKED_INSNS: u64 = 320;
}

/// The direct-link thunk: what a block calls at its exit instead of returning.
///
/// Handed the [`Ctx`] it is running against — [`Ctx::chain_ctl`] is how it
/// finds everything else — and answers with the host address of the
/// successor's **chain entry**, or zero for *stop here*.
///
/// # Safety
///
/// An implementation is entered from machine code, so it must be `extern "C"`,
/// must not unwind, and must return either zero or the address of a chain
/// entry in a code buffer that is live and executable — see `rt`'s
/// `chain_thunk`, which is the only implementation.
pub type ChainFn = unsafe extern "C" fn(*mut c_void) -> u64;

/// The thunks generated code calls, one table per host type.
///
/// Indirect through a table rather than an immediate call address, because the
/// addresses are monomorphized per `H` and a block compiled for one host must
/// be runnable against another of the same type without being compiled again.
/// On this architecture there is a second reason: A64 has no call-with-64-bit-
/// immediate at all, so an absolute call address would be four `MOVZ`/`MOVK`
/// and a `BLR` where a table is one `LDR` and a `BLR`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Vtable {
    /// Replay a range of the block's charges and boundaries.
    ///
    /// Returns non-zero when [`IrHost::spent`] stopped the replay at a
    /// boundary, which generated code answers by leaving the block with
    /// [`status::SPENT`].
    pub flush: unsafe extern "C" fn(*mut c_void, u64, u64) -> u64,
    /// [`IrHost::read_slot`], publishing first if the slot is shadowed.
    pub get_slot: unsafe extern "C" fn(*mut c_void, u64) -> u64,
    /// [`IrHost::load`]. Returns an error code; the value goes to `out`.
    pub load: unsafe extern "C" fn(*mut c_void, *const MemOp, u64, *mut u64) -> u64,
    /// [`IrHost::store`]. Returns an error code.
    pub store: unsafe extern "C" fn(*mut c_void, *const MemOp, u64, u64) -> u64,
    /// [`FastMem::note_fast_load`], for an access the backend served itself.
    pub fast_tick: unsafe extern "C" fn(*mut c_void),
    /// [`FastMem::note_fast_store`], for a store the backend served itself.
    pub fast_store: unsafe extern "C" fn(*mut c_void, u64, u64),
    /// [`IrHost::call_helper`] for a **pure** helper: the id and the operand
    /// count, the operands in [`Ctx::helper_args`] and the results to
    /// [`Ctx::helper_out`]. Returns zero, or non-zero when the helper failed.
    pub helper: unsafe extern "C" fn(*mut c_void, u64, u64) -> u64,
    /// [`FastMem::link_room`], stored in [`Ctx::link_room`] and returned.
    pub link: unsafe extern "C" fn(*mut c_void) -> u64,
    /// Hand the host the runs [`Ctx::owed`] counts, the second argument
    /// naming the summary of the flush they are rounds of.
    pub hand_over: unsafe extern "C" fn(*mut c_void, u64),
}

/// Byte offsets into [`Vtable`], as generated code bakes them in.
pub mod vt {
    /// [`Vtable::flush`](super::Vtable::flush).
    pub const FLUSH: u64 = 0;
    /// [`Vtable::get_slot`](super::Vtable::get_slot).
    pub const GET_SLOT: u64 = 8;
    /// [`Vtable::load`](super::Vtable::load).
    pub const LOAD: u64 = 16;
    /// [`Vtable::store`](super::Vtable::store).
    pub const STORE: u64 = 24;
    /// [`Vtable::fast_tick`](super::Vtable::fast_tick).
    pub const FAST_TICK: u64 = 32;
    /// [`Vtable::fast_store`](super::Vtable::fast_store).
    pub const FAST_STORE: u64 = 40;
    /// [`Vtable::helper`](super::Vtable::helper).
    pub const HELPER: u64 = 48;
    /// [`Vtable::link`](super::Vtable::link).
    pub const LINK: u64 = 56;
    /// [`Vtable::hand_over`](super::Vtable::hand_over).
    pub const HAND_OVER: u64 = 64;
}

/// Reconstitute the context a thunk was handed.
///
/// # Safety
///
/// `ctx` must be the pointer generated code was entered with, which
/// `Engine::run` takes from a live `&mut Ctx` it holds for the whole call.
#[inline]
pub(super) unsafe fn ctx_of<'a>(ctx: *mut c_void) -> &'a mut Ctx {
    // SAFETY: the caller's obligation, stated above. The reference does not
    // outlive the thunk, and generated code holds no Rust reference of its
    // own, so this is the only live borrow of the context while it exists.
    unsafe { &mut *ctx.cast::<Ctx>() }
}

/// Reconstitute the host a context names.
///
/// # Safety
///
/// `c.host` must be a pointer to a live `H` — `Engine::run` takes it from the
/// `&mut H` it was called with and holds that borrow across the call — and `H`
/// must be the type the [`Vtable`] was built for, which it is because the two
/// are set from the same monomorphization.
#[inline]
pub(super) unsafe fn host_of<'a, H>(c: &mut Ctx) -> &'a mut H {
    // SAFETY: the caller's obligation, stated above.
    unsafe { &mut *c.host.cast::<H>() }
}

/// The temporary frame a context names.
///
/// # Safety
///
/// `c.temps` must point at `len` initialized `u64`s, which `Engine::run`
/// establishes from a `Vec` grown to at least the block's temporary count.
/// *Initialized*, not meaningful: a slot the executed path never assigned
/// holds whatever an earlier block left there.
#[inline]
pub(super) unsafe fn temps_of<'a>(c: &Ctx, len: usize) -> &'a [u64] {
    // SAFETY: the caller's obligation, stated above.
    unsafe { ::core::slice::from_raw_parts(c.temps, len) }
}

/// Materialize the pending boundary's live mapping into guest state.
///
/// `ir::interp`'s `publish`, in the shape a thunk can call: idempotent, a
/// no-op when nothing is pending, and reading the temporaries out of the frame
/// rather than out of an interpreter.
pub fn publish<H: IrHost + ?Sized>(c: &mut Ctx, block: &Block, temps: &[u64], host: &mut H) {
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
/// `ir::Interp`'s [`Opcode::CHARGE`](rsemu_ir::Opcode::CHARGE) and [`Opcode::INSN_START`](rsemu_ir::Opcode::INSN_START) arms
/// **moved**, not batched: the same calls, with the same arguments, in the
/// same order. Generated code contributes only the range, which it knows
/// statically — see [`compile`](super::compile)'s "Deferred bookkeeping" for
/// why a static range is exactly the set of instructions that ran.
///
/// That is `replay`, below; here is the range delivered whole, to a host
/// that asked for it that way. `jit::x86::rt`'s flush has both arguments.
unsafe extern "C" fn flush_thunk<H: IrHost + FastMem>(raw: *mut c_void, lo: u64, hi: u64) -> u64 {
    // SAFETY: `raw` is the context `Engine::run` entered generated code with,
    // `c.host` is the `&mut H` it was called with, `c.block` is the `&Block`
    // it holds for the whole call, and `c.events` points at the `Box<[Event]>`
    // the `Compiled` owns for at least as long as its code. All four are live
    // for the whole call and name four distinct objects, so the `&mut Ctx`,
    // the `&mut H`, the `&Block` and the `&[Event]` here do not alias. The
    // range is clamped rather than trusted.
    unsafe {
        let c = ctx_of(raw);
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
            let marks = block.marks();
            let at = last as usize;
            let Some(mark) = marks.get(at) else {
                break 'whole;
            };
            let earlier = if count > 1 {
                let Some(earlier) = marks.get(at.wrapping_sub(1)) else {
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
            return 0;
        }
        replay::<H>(raw, lo, hi)
    }
}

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
        let c = ctx_of(raw);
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
                Event::Charge(ticks) => {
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
                    // `Interp` does it.
                    c.retired = c.ticks;
                    // Restart granularity is the guest instruction.
                    c.committed = 0;
                    host_of::<H>(c).insn_start(mark);
                    // The tick allowance, asked exactly where `Interp` asks it
                    // and under exactly the same two guards: never at the
                    // block's first boundary, and never at an exit boundary.
                    if c.boundaries > 1 && !exit && host_of::<H>(c).spent() {
                        return 1;
                    }
                    // The fused charge, **after** the return above: a boundary
                    // that stops the block unwinds the guest instruction it
                    // begins, and that instruction's own charge is part of
                    // what is unwound. `jit::x86::rt`'s flush has the long
                    // form.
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

unsafe extern "C" fn get_slot_thunk<H: IrHost + FastMem>(raw: *mut c_void, slot: u64) -> u64 {
    // SAFETY: as `flush_thunk`. `temps_of` is given the block's own temporary
    // count, which is the length `Engine::run` sized the frame to.
    unsafe {
        let c = ctx_of(raw);
        let block = &*c.block;
        let slot = RegSlot(slot as u16);
        if shadowed(c, block, slot) {
            // Guest state is published lazily, so a slot the current boundary
            // binds is stale in the host until it is written out.
            let temps = temps_of(c, block.temp_count());
            let host = host_of::<H>(c);
            publish(c, block, temps, host);
        }
        host_of::<H>(c).read_slot(slot) as u64
    }
}

unsafe extern "C" fn load_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    mem: *const MemOp,
    addr: u64,
    out: *mut u64,
) -> u64 {
    // SAFETY: as `flush_thunk`. `mem` points into the compiled block's own
    // descriptor table, which `Compiled` owns in a `Box<[MemOp]>` that
    // outlives the run; `out` is the eight bytes of stack the prologue
    // reserved.
    unsafe {
        let c = ctx_of(raw);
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

unsafe extern "C" fn store_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    mem: *const MemOp,
    addr: u64,
    value: u64,
) -> u64 {
    // SAFETY: as `load_thunk`.
    unsafe {
        let c = ctx_of(raw);
        let mem = &*mem;
        match host_of::<H>(c).store(mem, addr, value) {
            Ok(()) => 0,
            Err(e) => error_code(e),
        }
    }
}

unsafe extern "C" fn fast_tick_thunk<H: IrHost + FastMem>(raw: *mut c_void) {
    // SAFETY: as `flush_thunk`.
    unsafe {
        let c = ctx_of(raw);
        host_of::<H>(c).note_fast_load();
    }
}

unsafe extern "C" fn fast_store_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    addr: u64,
    bytes: u64,
) {
    // SAFETY: as `flush_thunk`.
    unsafe {
        let c = ctx_of(raw);
        host_of::<H>(c).note_fast_store(addr, bytes);
    }
}

/// A pure helper: [`IrHost::call_helper`], and nothing else.
///
/// No publish and no commit, which is what `ir::Interp` does for a helper
/// whose `aux` carries [`HELPER_PURE`](rsemu_ir::HELPER_PURE) — and no flush
/// ahead of it either, because a pure helper is not a point at which the host
/// can observe anything (`compile`'s `plan`). Only pure helpers are compiled,
/// so this is the only helper thunk there is. `jit::x86::rt`'s twin.
unsafe extern "C" fn helper_thunk<H: IrHost + FastMem>(
    raw: *mut c_void,
    id: u64,
    count: u64,
) -> u64 {
    // SAFETY: as `flush_thunk`. `helper_error` is the local `enter_at`
    // pointed it at, live for the whole run and reached by nothing else
    // while this thunk runs.
    unsafe {
        let c = ctx_of(raw);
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

/// Hand the host the runs of the rounds a block went round through its
/// direct self-link ([`Ctx::owed`]), one [`IrHost::stretch`] per round, in
/// order — the stretches `flush_thunk` would have made at each round's
/// exit, and the same ones, because nothing reached the host in between.
///
/// Called by the block itself, ahead of the flush at its `goto_tb` when the
/// link is not taken, and `lo` is that flush's summary: `compile` emits a
/// link only for a range with one. `jit::x86::rt`'s twin.
unsafe extern "C" fn hand_over_thunk<H: IrHost + FastMem>(raw: *mut c_void, lo: u64) {
    // SAFETY: as `flush_thunk`: `raw` is the live context, `c.block` and
    // `c.events` the block and event table it is running.
    unsafe {
        let c = ctx_of(raw);
        let block = &*c.block;
        let all = ::core::slice::from_raw_parts(c.events, c.event_count as usize);
        hand_over::<H>(c, block, all, lo);
    }
}

/// [`hand_over_thunk`]'s body.
fn hand_over<H: IrHost + FastMem>(c: &mut Ctx, block: &Block, all: &[Event], lo: u64) {
    let owed = ::core::mem::take(&mut c.owed);
    let Some(&Event::Head {
        before,
        after,
        count,
        last,
        ..
    }) = all.get(lo as usize)
    else {
        return;
    };
    let Some(head) = block.marks().get(..=last as usize) else {
        return;
    };
    let [.., mark] = head else {
        return;
    };
    let earlier = match head {
        [.., earlier, _] if count > 1 => Some(earlier),
        _ => None,
    };
    // SAFETY: `c.host` is the `&mut H` the run was entered with, live for
    // the whole call and borrowed by nothing else while a thunk runs.
    let host = unsafe { host_of::<H>(c) };
    for _ in 0..owed {
        host.stretch(&Stretch::new(
            u64::from(before),
            earlier,
            mark,
            u64::from(after),
            u64::from(count),
        ));
    }
}

/// [`Vtable::link`] outside a chain, which has no links: never asked, since
/// [`Ctx::link_room`] is zero there rather than unasked.
unsafe extern "C" fn no_link_thunk(raw: *mut c_void) -> u64 {
    // SAFETY: `raw` is the live context, as for every thunk.
    unsafe {
        ctx_of(raw).link_room = 0;
    }
    0
}

/// The thunk that answers [`Vtable::link`] under a chain — `rt`'s
/// `link_thunk`, monomorphised over the chain's frontend and host.
pub type LinkFn = unsafe extern "C" fn(*mut c_void) -> u64;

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
        }
    }
}

#[cfg(test)]
mod tests;
