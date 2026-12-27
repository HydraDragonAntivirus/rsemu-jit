//! Entering compiled code: the engine, the buffer it keeps and the run it
//! reports.
//!
//! The half of the boundary that is *this host* — [`abi`](super::abi) is the
//! half that is not. Everything here needs a real A64 machine, because
//! everything here is about calling into bytes, so this file and
//! [`buf`](super::buf) are the two the module gates on `target_arch`.
//!
//! # Why this file also opts into `unsafe`
//!
//! Same subsystem, same sanction: the JIT code buffer. Crossing into generated
//! code is one `unsafe` call, and its obligations are the ones
//! [`CodeBuf::entry`] states.
//!
//! # What the engine owes the interpreter
//!
//! `ir::Interp` is the oracle (CLAUDE.md, "CPU cores", one level down), so
//! this engine reproduces its *observable* behaviour exactly and not merely
//! its results: one [`IrHost::charge`] per [`Opcode::CHARGE`], one
//! [`IrHost::insn_start`] per boundary, guest state published at the same
//! points, and a [`BusError::Retry`] after a commit rejected rather than
//! delivered. The first two are deferred rather than batched, which is
//! [`abi`](super::abi)'s `flush_thunk`.
//!
//! [`Opcode::CHARGE`]: rsemu_ir::Opcode::CHARGE

#![allow(unsafe_code)]

use ::core::ffi::c_void;
use alloc::vec::Vec;

use crate::dispatch::{Chain, Frontend, Step, StoreLog};
use crate::jump::{Ctl, Jump, Jumps, Table};
use crate::{BlockId, CodeRef, FastMem};
use rsemu_core::error::{BusError, Error, Result};
use rsemu_ir::{Block, Fault, IrHost, Outcome};

use super::abi::{
    ChainFn, Ctx, Event, HELPER_ARGS, LINK_UNASKED, LinkFn, Vtable, error_of, publish, status,
};
use super::buf::{CodeBuf, DEFAULT_CAPACITY};
use super::compile::{Compiled, Exits, Refusal, Regs, Slots, compile_linked};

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

/// What a dispatcher needs to know about an engine's code buffer to resolve a
/// link without touching the engine.
///
/// The engine is *executing* while the chain thunk runs — its `&mut self` is
/// live in [`Engine::run_chained`]'s frame — so the thunk is handed this
/// snapshot instead. Every field is stable for the whole of a run, and that is
/// a claim rather than a hope: the one thing that invalidates any of them is
/// [`Engine::compile`], and a chain never compiles. The x86-64 backend offers
/// the same type under the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linkage {
    /// The code buffer's base address.
    pub base: u64,
    /// The generation a [`CodeRef`] must carry to be worth branching to.
    pub generation: u64,
    /// How many temporaries the shared frame holds.
    ///
    /// A block needing more may not be linked to: growing the frame would move
    /// it, and the code standing on it holds its address in a register.
    pub temps: usize,
}

/// The direct link, from the inside: close the block that just exited, and
/// open the one a [`Chain`] hands back.
///
/// The aarch64 twin of `jit::x86::rt`'s thunk, and the same code but for the
/// calling convention: everything `Engine::run` and `Dispatcher::run` used to
/// do around a block, in the same order, minus the two frames, the context and
/// the thunk table.
///
/// The TLB parameters are re-taken, and that is not tidiness: `Frontend::enter`
/// can walk a guest page table, a walk can miss and fill, and a fill can
/// replace the table the inlined probe reads.
// Never inlined: `jump_thunk` ends in it, and with its body pulled in the
// jump that does not need it would pay for its frame.
#[inline(never)]
unsafe extern "C" fn chain_thunk<F, H>(raw: *mut c_void) -> u64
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
        let c = super::abi::ctx_of(raw);
        let block = &*c.block;
        let ctl = &mut *c.chain_ctl.cast::<Ctl>();
        let chain = &mut *ctl.chain.cast::<Chain<'_, F, H>>();
        // The blocks entered through the jump table, which are steps this
        // chain did not make either — and the last of them is the block
        // this step closes.
        // Asked of the host's type, so that for one that keeps no jump
        // table none of this is here at all.
        let jumping = super::abi::host_of::<H>(c).jumps();
        if jumping && let Some((blocks, insns, id)) = ctl.jumps.settle() {
            chain.jumped(blocks, insns, id);
        }
        // The rounds a direct self-link took, which are steps this chain did
        // not make; their runs were handed over ahead of this block's exit
        // flush, which every way out of it passes first.
        debug_assert_eq!(c.owed, 0, "a block left with runs it never handed over");
        if c.linked != 0 {
            chain.linked(
                ::core::mem::take(&mut c.linked),
                ::core::mem::take(&mut c.linked_insns),
            );
        }
        let temps = super::abi::temps_of(c, block.temp_count());
        // Before anything can observe guest state — the drain below reaches a
        // host, and a fault path reads the boundary's slots.
        let host = super::abi::host_of::<H>(c);
        publish(c, block, temps, host);
        // Every exit is preceded by one boundary that begins no guest
        // instruction, and exactly one exit is reached, so this is what
        // retired — at a fault too.
        let retired = c.boundaries.saturating_sub(1) as usize;
        let next = match c.out_status {
            status::GOTO | status::LOOKUP => Some(c.out_pc),
            status::EXIT => Some(super::abi::host_of::<H>(c).read_slot(chain.pc_slot()) as u64),

            // A fault, or the tick allowance. There is no successor and the
            // block's own status is what the run reports.
            _ => None,
        };
        let step = chain.step(next, retired, super::abi::host_of::<H>(c));
        // A step that took a block out of the cache: the table names blocks
        // by address, so it forgets all of them.
        if jumping && chain.take_stale() {
            ctl.jumps.forget();
        }
        let Step::Go { id, code, entry } = step else {
            return 0;
        };
        let Some(block) = chain.block(id) else {
            // `Chain::step` only hands back a resident block, so this is
            // unreachable rather than a case — and leaving is the answer that
            // cannot be wrong.
            return 0;
        };
        c.block = ::core::ptr::from_ref(block);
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
                note: super::abi::host_of::<H>(c).jump_note(),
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
        let host = super::abi::host_of::<H>(c);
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
        let temps = super::abi::temps_of(c, block.temp_count());
        let host = super::abi::host_of::<H>(c);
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
unsafe extern "C" fn jump_thunk<F, H>(raw: *mut c_void) -> u64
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
            let c = super::abi::ctx_of(raw);
            let ctl = &mut *c.chain_ctl.cast::<Ctl>();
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
                super::abi::host_of::<H>(c).read_slot(chain.pc_slot()) as u64
            } else {
                c.out_pc
            };
            let Some(key) = super::abi::host_of::<H>(c).jump_key(pc) else {
                break 'step;
            };
            // Every exit is preceded by one boundary that begins no guest
            // instruction, as `chain_thunk` counts what retired.
            let retired = c.boundaries.saturating_sub(1);
            let Some(e) = ctl.jumps.take(pc, key, retired) else {
                break 'step;
            };
            // What `chain_thunk` does around a step that goes on, for the
            // block the step would have gone on to.
            c.block = e.block as *const Block;
            c.events = e.events as *const Event;
            c.event_count = e.event_count;
            let host = super::abi::host_of::<H>(c);
            host.jump_taken(e.note);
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
            c.boundary_pc = e.entry_pc;
            c.mark = -1;
            c.committed = 0;
            c.blocks_run = c.blocks_run.wrapping_add(1);
            c.link_room = LINK_UNASKED;
            return e.target;
        }
        chain_thunk::<F, H>(raw)
    }
}

/// Ask how far a block may go round through its direct self-link: the
/// chain's budget ([`Chain::link_budget`]) and the host's room
/// ([`FastMem::link_room`]), kept in the context; the room is returned.
/// `jit::x86::rt`'s twin, asked by a block's first round after a chained
/// entry.
unsafe extern "C" fn link_thunk<F, H>(raw: *mut c_void) -> u64
where
    F: Frontend<H> + ?Sized,
    H: IrHost + StoreLog + FastMem,
{
    // SAFETY: as `chain_thunk`: `raw` is the live context, `c.host` its host
    // and `c.chain_ctl` the `&mut Chain` the same call was given, three
    // distinct objects.
    unsafe {
        let c = super::abi::ctx_of(raw);
        let ctl = &*c.chain_ctl.cast::<Ctl>();
        let chain = &*ctl.chain.cast::<Chain<'_, F, H>>();
        // What the chain's own count leaves, less the blocks it has not
        // been told of yet: the rounds and the jumps taken since its last
        // step.
        let budget = chain
            .link_budget()
            .saturating_sub(c.linked.wrapping_add(ctl.jumps.pending()));
        let host = super::abi::host_of::<H>(c);
        let room = if budget != 0 && host.links() {
            host.link_room()
        } else {
            0
        };
        c.link_budget = budget;
        c.link_room = room;
        room
    }
}

/// The aarch64 backend: a code buffer, the blocks in it, and a way in.
///
/// Mirrors [`Interp`](rsemu_ir::Interp)'s surface where the two overlap —
/// [`Engine::ticks`], [`Engine::boundaries`], [`Engine::mark`] — because a
/// dispatcher reads exactly those off whichever engine ran the block, and a
/// backend that reported them differently would make a run's retired
/// instruction count depend on which engine executed it. It is the same
/// surface `jit::x86::rt::Engine` offers, method for method, and deliberately
/// so: the frontends that will eventually reach for it should need a `cfg` and
/// not a second code path.
#[derive(Debug)]
pub struct Engine {
    buf: CodeBuf,
    arena: Vec<Compiled>,
    /// The temporary frame, shared by every block this engine runs.
    ///
    /// Grown to fit and never cleared — see [`Engine::run`].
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
    /// stores in place at an exit. Cleared with the buffer.
    stored: u32,
    /// Whether blocks compiled from now on may go back to their own entry
    /// without a call ([`compile_linked`]).
    links: bool,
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
    /// runnable as the control the differential compares against. Blocks
    /// already compiled keep the policy they were compiled under.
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
    /// [`FastMem::slot_plan`], and the dispatcher sets it from the host it
    /// is about to compile for. Blocks already compiled keep what they were
    /// compiled under, and this engine will not enter one that reads in
    /// place against a host with no array: [`Engine::run`] answers `None`,
    /// as for stale code, and the caller interprets the block.
    pub fn set_slots(&mut self, slots: Slots) {
        self.slots = slots;
    }

    /// How blocks compiled from now on materialize guest state at an exit.
    ///
    /// [`Exits::Stored`] is for a host that publishes a
    /// [`FastMem::slot_store_plan`]; the dispatcher sets it as it sets
    /// [`Engine::set_slots`]. This engine will not enter code that stores a
    /// slot in place against a host whose array does not reach it.
    pub fn set_exits(&mut self, exits: Exits) {
        self.exits = exits;
    }

    /// Whether blocks compiled from now on may go back to their own entry
    /// without a call: for a host that answers [`FastMem::links`]. A block
    /// compiled this way still asks the host at run time
    /// ([`FastMem::link_room`]), so running it against one that says no is
    /// only the exit it always was.
    pub fn set_links(&mut self, links: bool) {
        self.links = links;
    }

    /// What the x86-64 backend's `Engine::set_defer_loads` sets. This
    /// backend makes every inlined load's bookkeeping where it always did,
    /// which is right for any host; one that would let it defer them loses
    /// only the saving.
    pub fn set_defer_loads(&mut self, defer: bool) {
        let _ = defer;
    }

    /// What the x86-64 backend's `Engine::set_ticks` sets. This backend
    /// makes every flush through the call, which is right for any host;
    /// one that published its tick cells loses only the saving.
    pub fn set_ticks(&mut self, cells: Option<crate::TickCells>) {
        let _ = cells;
    }

    /// Fill the temporary frame with `value`, for a differential that needs to
    /// know what a run does *not* depend on.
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
    /// `None` for a temporary the allocator kept only in a host register: it
    /// is gone once the epilogue has restored the caller's registers, and
    /// handing back its frame slot would be a lie a differential would then
    /// assert. What this never returns `None` for is a temporary an
    /// `InsnStart` names, because that is the state the exception path
    /// materializes and the backend writes those through to the frame.
    #[inline]
    #[must_use]
    pub fn temp_value(&self, temp: rsemu_ir::Temp) -> Option<u64> {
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
    /// full buffer, which resets it and tries once more.
    ///
    /// # Errors
    ///
    /// [`Refusal`], naming the op or the shape that stopped it.
    pub fn compile(&mut self, block: &Block) -> ::core::result::Result<CodeRef, Refusal> {
        let compiled = match compile_linked(block, self.regs, self.slots, self.exits, self.links) {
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
                self.stats.resets += 1;
                self.buf
                    .push(compiled.code())
                    .ok_or(Refusal::CodeBufferFull)?
            }
        };
        let index = u32::try_from(self.arena.len()).map_err(|_| Refusal::CodeBufferFull)?;
        self.in_place |= compiled.reads_slots_in_place();
        self.stored = self.stored.max(compiled.stores_slots());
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
    /// address in a register.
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

    /// Execute the block `id` names, and let it **branch straight on** to its
    /// successors.
    ///
    /// The aarch64 twin of `jit::x86::rt`'s method, with the same contract:
    /// what comes back describes the **last** block of the chain, and every
    /// earlier block was closed off by [`Chain::step`] — the exit boundary's
    /// publish included, so this does not do one.
    ///
    /// # Errors
    ///
    /// As [`Engine::run`].
    ///
    /// # Panics
    ///
    /// If `id` names no resident block, which the caller has just found or
    /// inserted.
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
        // The host's slot array, or null — asked first, because it decides
        // whether this code may be entered at all. `jit::x86::rt`'s
        // `enter_at` has the argument for both checks: a chain can reach any
        // block in the buffer, so if any was compiled to read a slot in place
        // and this host published no array, none is run; and if any stores a
        // slot at an exit, this host's store promise has to cover it, through
        // the same array the reads come out of.
        let mut slots = host.slot_plan().map_or(::core::ptr::null(), |p| p.base);
        if self.in_place && slots.is_null() {
            return None;
        }
        if self.stored != 0 {
            match host.slot_store_plan() {
                Some(plan)
                    if plan.len >= self.stored as usize
                        && (slots.is_null() || ::core::ptr::eq(slots, plan.base)) =>
                {
                    // The pointer handed over for writing, in place of the
                    // one handed over for reading.
                    slots = plan.base.cast_const();
                }
                _ => return None,
            }
        }
        // SAFETY: the caller's obligation, stated above. Nothing has run yet,
        // so this is the reference the caller handed over. It is read out here
        // and not held: a chain re-points the context at its successors, and a
        // `&Block` left standing over that would be a reference to a block the
        // cache may since have dropped.
        let (temp_count, entry_pc) = unsafe { ((*block).temp_count(), (*block).entry_pc) };
        let compiled = &self.arena[code.index as usize];
        let offset = compiled.offset();
        // The deferred bookkeeping, taken as a raw slice: the `Box`'s
        // allocation does not move while `self` is borrowed across the call.
        let events = compiled.events();
        let (events, event_count) = (events.as_ptr(), events.len() as u64);
        self.last = Some(code);
        // A high-water mark, not a fresh frame: `compile` writes every
        // frame-homed temporary at its definition and refuses a block that
        // reads one before its definition, so every frame slot generated code
        // reads was written by this execution.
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
        // `compile` — which produces exactly one shape of function: the
        // AAPCS64 `extern "C" fn(*mut c_void) -> u64` `Entry` names. It reads
        // and writes the `Ctx` behind its argument, the temporary frame that
        // context points at, the `MemOp` table `compiled` owns, and guest RAM
        // through host addresses taken from live TLB entries — all of which
        // are alive for the whole call, because `self` and `host` are borrowed
        // mutably across it and `ctx` is a local. `entry` has also run the
        // cache maintenance A64 requires between writing those bytes and
        // fetching them; see `buf`.
        //
        // Guest RAM is both read and written that way. An entry carries a host
        // address only for a whole page of a `RamStore` that outlives this
        // call, and generated code touches exactly the bytes of the access —
        // `store_trunc` emits the width the guest asked for. Those bytes are
        // `AtomicU8`, written elsewhere with relaxed stores, and the emitted
        // `STR` is the instruction a relaxed atomic byte store compiles to; no
        // Rust reference to them is ever formed, which is the obligation
        // `RamStore::host_ptr` states. What that documentation additionally
        // forbids — writing without marking the store dirty — is paid by
        // `FastMem::note_fast_store`, called on the same path before anything
        // can observe the write.
        //
        // And it reads the host's own slot array through `ctx.slots`, where
        // the host published one, and — where a block stores a slot at an
        // exit — writes it: whole `u64` cells at indices below the `len` of
        // the host's `slot_store_plan`, which the guard at the top checked
        // against every index any block in the buffer stores at, through the
        // pointer that plan carried for writing. The cells are in `*host`,
        // borrowed mutably by this function for the whole call, and nothing
        // else touches them while generated code runs: one thread, and the
        // block is not running while a thunk holds the `&mut H`.
        let entry = unsafe { self.buf.entry(offset) }?;
        // SAFETY: as above. `ctx` is a live, initialized `Ctx` and the pointer
        // does not escape the call.
        let stop = unsafe { entry(::core::ptr::from_mut(&mut ctx).cast::<c_void>()) };

        if ctx.blocks_run != 0 {
            // The frame holds the *last* block of the chain's temporaries, and
            // this engine no longer knows which block that was.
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
        // every block including this one — and where `ctx.block` may name a
        // `Block` the cache has since dropped.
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
