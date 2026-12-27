//! The seam a host offers a code generator, so its loads and stores need no
//! call into it.
//!
//! `ROADMAP.md` §9.1's first mechanism is the software TLB, and the sentence
//! that matters is *"the fast path is inlined into generated code: mask,
//! compare, add, load"*. [`Tlb`](crate::Tlb) is the table; this is how a
//! backend is allowed to read it.
//!
//! # Why the host publishes its own TLB rather than the backend owning one
//!
//! A guest access is not just a lookup. It is a lookup *plus* whatever the
//! core does around it: the guest MMU's own translation, the split a
//! misaligned access becomes, the tick each bus cycle costs, the segment base
//! x86 adds first. All of that is the host's, and `IrHost::load` is where it
//! lives. A backend that kept a second table would have to reproduce every one
//! of those rules to keep a hit and a miss indistinguishable — which is
//! exactly the property `ROADMAP.md` §0 requires of the JIT against the
//! interpreter.
//!
//! So the split is: the host says *here is the table my loads resolve
//! through, and here is what one aligned access costs me*, and the backend
//! inlines only the case it can prove identical — an aligned, in-page load of
//! at most eight bytes, unsegmented, in the ordinary memory space, hitting an
//! entry that already resolves to plain little-endian RAM. Everything else
//! calls [`IrHost::load`](rsemu_ir::IrHost::load) and gets the host's answer,
//! including the fill that makes the *next* access fast.
//!
//! # What a host with a *guest* MMU owes on top of that
//!
//! A bare-mode host publishes a plan and is done: an aligned load of plain RAM
//! costs one bus cycle whether it was cached or not. A **paged** host does
//! not, and the reason this seam went unimplemented on the one core that
//! matters for a year is worth stating, because the obvious reading of it is
//! wrong.
//!
//! The obvious reading is that a walk cannot be skipped per access, so a paged
//! host can never publish. But the plan is not per access — it is **per page**,
//! and the entry is written by the miss that walked. The condition is
//! therefore not *"no walk is owed"* but *"a hit here implies a hit in the
//! table that owes the walk"*, and a host makes that true by writing this
//! table in lockstep with its own translation cache: same index, same page,
//! same moment, so an eviction there is an eviction here. `cpu::riscv::mmu`'s
//! `Tlb::attach_shadow` is that, and the tick
//! [`FastMem::note_fast_load`] charges is then the whole of what an inlined
//! load still owes.
//!
//! Two more things belong to the host rather than to this table, and both are
//! silent when they are wrong: a **protection check the topology knows nothing
//! about** (RISC-V's PMP, whose answer may differ within one page — see
//! `mmu::pmp_page_uniform`), and the guest's own **fence**, which is
//! [`Epoch::translation`](crate::Epoch::translation) and rides in the tag
//! rather than costing a flush.
//!
//! # Not implementing this is the default
//!
//! Every method is defaulted, so a host that has no TLB — a `no_std` board, a
//! differential harness with a raw address space, a device test — writes
//! `impl FastMem for MyHost {}` and every access takes the call. That is the
//! honest default: a host that published a table it did not actually use for
//! its own loads would make compiled and interpreted execution disagree, which
//! is the one thing this crate does not tolerate.

use crate::tlb::FastSet;

/// The parts of a host's memory path a backend may inline, for one access
/// type.
///
/// One type for loads and for stores because it is one *encoding* — a set and
/// the tag bits a hit compares against — and two copies of an encoding are two
/// chances for them to disagree. What differs between the two is the promise
/// the host makes by publishing it, and that is written on
/// [`FastMem::load_plan`] and [`FastMem::store_plan`] rather than in the type.
#[derive(Debug, Clone, Copy)]
pub struct MemPlan {
    /// The set of the software TLB the accesses this plan covers resolve
    /// through.
    ///
    /// Valid for as long as the borrow it came from, and until the TLB is
    /// flushed. A flush comes from [`Tlb::sync`](crate::Tlb::sync), which
    /// a host calls at a block boundary — never inside one — so a plan taken
    /// at the top of a block stays good for that block.
    pub set: FastSet,
    /// Everything a hit's tag carries besides the page number: the world those
    /// accesses happen in, and the stamp of the guest MMU's generation.
    ///
    /// [`Tlb::tag_bits`](crate::Tlb::tag_bits) is what produces it, and a
    /// backend must load it per block rather than bake it in: the stamp moves
    /// every time the guest fences its translations.
    pub tag: u64,
}

/// A host's guest state slots, as a backend may read them in place.
///
/// What [`FastMem::slot_plan`] answers. A bare address rather than a slice
/// for the reason [`FastSet`] is one: the reader is generated code, which is
/// handed a number and indexes it.
#[derive(Debug, Clone, Copy)]
pub struct SlotPlan {
    /// The address of slot zero. Slot `n` is the `u64` at `base + 8 × n`.
    pub base: *const u64,
}

/// A host's guest state slots, as a backend may **write** them in place.
///
/// What [`FastMem::slot_store_plan`] answers. The counterpart of
/// [`SlotPlan`], and a separate type rather than a flag on that one because
/// it is a separate promise — about [`IrHost::write_slot`] rather than
/// `read_slot` — which a host may be able to make for fewer slots than it can
/// read in place, or for none.
///
/// [`IrHost::write_slot`]: rsemu_ir::IrHost::write_slot
#[derive(Debug, Clone, Copy)]
pub struct SlotStorePlan {
    /// The address of slot zero, **with write provenance** — taken with
    /// `as_mut_ptr`, not `as_ptr`. Slot `n` is the `u64` at `base + 8 × n`.
    pub base: *mut u64,
    /// How many slots, from zero, the promise covers.
    ///
    /// A backend writes no slot at or past this — a boundary naming one is
    /// published by the call, whole — so a host with one slot that is not a
    /// plain cell puts it last and stops short of it.
    pub len: usize,
}

/// A host's tick counter, as a backend may advance it in place.
///
/// What [`FastMem::tick_plan`] answers: the cells a flush of deferred
/// bookkeeping reads and writes.
///
/// # Why the boundary cells are here and not in a stop
///
/// A flush of a whole range is one `stretch` the host would have been handed,
/// and for a host that cares about where the guest's last instruction ended
/// (`x86`, whose open bus and fault-length report are read off it) skipping
/// the call is only safe if the same update *is* made somewhere. Reporting it
/// at the next stop instead is not the same update: an access the host heard
/// of after the flush and an access it heard of before one are
/// indistinguishable by then, and the two differ in exactly the bit
/// [`IrHost::stretch`](rsemu_ir::IrHost::stretch) resets (`cur_access`).
///
/// Making them cells of the host means generated code writes them in program
/// order with the host's own updates, so the ordering question does not arise.
#[derive(Debug, Clone, Copy)]
pub struct TickPlan {
    /// The ticks charged so far, **with write provenance**.
    pub used: *mut u64,
    /// The count [`TickPlan::used`] may not reach: the host's
    /// [`IrHost::headroom`](rsemu_ir::IrHost::headroom) is this less that,
    /// or zero where that is the greater.
    pub limit: *const u64,
    /// The last byte of the encoding of the last instruction that **retired**,
    /// or unspecified where `end_ok` is zero.
    pub end: *mut u64,
    /// One where [`TickPlan::end`] names a byte, zero where there is none.
    pub end_ok: *mut u64,
    /// Whether that instruction made a data access.
    pub end_access: *mut u64,
    /// The last byte of the encoding of the instruction whose boundary is
    /// open, or unspecified where `cur_end_ok` is zero.
    pub cur_end: *mut u64,
    /// One where [`TickPlan::cur_end`] names a byte, zero where there is none.
    pub cur_end_ok: *mut u64,
    /// Whether the open boundary's instruction has made a data access.
    pub cur_access: *mut u64,
}

/// Where a [`TickPlan`]'s cells are, relative to the host that published
/// them — what generated code is compiled against, since the host itself is
/// a different address each run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickCells {
    used: i32,
    limit: i32,
    end: i32,
    end_ok: i32,
    end_access: i32,
    cur_end: i32,
    cur_end_ok: i32,
    cur_access: i32,
}

impl TickCells {
    /// The byte offset of [`TickPlan::used`] from the host.
    #[inline]
    #[must_use]
    pub fn used(&self) -> i32 {
        self.used
    }

    /// The byte offset of [`TickPlan::limit`] from the host.
    #[inline]
    #[must_use]
    pub fn limit(&self) -> i32 {
        self.limit
    }

    /// The byte offset of [`TickPlan::end`] from the host.
    #[inline]
    #[must_use]
    pub fn end(&self) -> i32 {
        self.end
    }

    /// The byte offset of [`TickPlan::end_ok`] from the host.
    #[inline]
    #[must_use]
    pub fn end_ok(&self) -> i32 {
        self.end_ok
    }

    /// The byte offset of [`TickPlan::end_access`] from the host.
    #[inline]
    #[must_use]
    pub fn end_access(&self) -> i32 {
        self.end_access
    }

    /// The byte offset of [`TickPlan::cur_end`] from the host.
    #[inline]
    #[must_use]
    pub fn cur_end(&self) -> i32 {
        self.cur_end
    }

    /// The byte offset of [`TickPlan::cur_end_ok`] from the host.
    #[inline]
    #[must_use]
    pub fn cur_end_ok(&self) -> i32 {
        self.cur_end_ok
    }

    /// The byte offset of [`TickPlan::cur_access`] from the host.
    #[inline]
    #[must_use]
    pub fn cur_access(&self) -> i32 {
        self.cur_access
    }
}

impl TickPlan {
    /// This plan's cells as offsets from `host`, the host that published
    /// it — or `None` where one is not eight bytes inside it, which a
    /// `u64` field of the host always is.
    #[must_use]
    pub fn cells<H: ?Sized>(&self, host: &H) -> Option<TickCells> {
        let base = ::core::ptr::from_ref(host).cast::<u8>() as usize;
        // Inside the host, all eight bytes of it: generated code writes
        // through the offset, so it is checked rather than believed.
        let last = ::core::mem::size_of_val(host).checked_sub(8)?;
        let offset = |cell: usize| {
            let at = cell.checked_sub(base).filter(|&at| at <= last)?;
            i32::try_from(at).ok()
        };
        Some(TickCells {
            used: offset(self.used as usize)?,
            limit: offset(self.limit as usize)?,
            end: offset(self.end as usize)?,
            end_ok: offset(self.end_ok as usize)?,
            end_access: offset(self.end_access as usize)?,
            cur_end: offset(self.cur_end as usize)?,
            cur_end_ok: offset(self.cur_end_ok as usize)?,
            cur_access: offset(self.cur_access as usize)?,
        })
    }
}

/// A host whose accesses a backend may serve without calling it.
///
/// Every method is defaulted to *no*, which is always correct — and the
/// defaults are how the one dangerous combination arises, so it is named here
/// rather than left to be discovered: a host that returns `Some` from
/// [`FastMem::store_plan`] and does **not** override
/// [`FastMem::note_fast_store`] gets a no-op, and loses the tick, the store's
/// dirty bitmap and the self-modifying-code check on every inlined store. The
/// two are one decision. A host implements both or neither.
pub trait FastMem {
    /// The table this host's loads resolve through, if a backend may use it.
    ///
    /// Returning `Some` is a promise: that a load this host performs at an
    /// aligned address, in the ordinary memory space, with no segment, resolves
    /// through exactly this set under exactly this context, and that a hit on
    /// an entry carrying a host address produces the bytes at that address.
    /// Breaking it makes compiled and interpreted execution disagree about
    /// guest memory, which no test in this crate will forgive.
    fn load_plan(&mut self) -> Option<MemPlan> {
        None
    }

    /// The table this host's **stores** resolve through, if a backend may
    /// write guest memory through it.
    ///
    /// A far stronger promise than [`FastMem::load_plan`], and every clause is
    /// something an inlined store would otherwise skip in silence:
    ///
    /// * the entry was admitted on
    ///   [`Perms::WRITE`](rsemu_core::space::Perms::WRITE), and on the guest
    ///   MMU's own **write** permission — a different bit from the read one, in
    ///   a different set;
    /// * whatever the architecture owes a *first* write to a page has already
    ///   been paid. On RISC-V that is the PTE's dirty bit, and the reason a
    ///   store plan can promise it is that a store entry only exists because a
    ///   walk **for a store** filled it, and that walk set `D`;
    /// * writing through the entry's host address is allowed *provided* the
    ///   caller then reports the write, so publishing this obliges a host to
    ///   implement [`FastMem::note_fast_store`] as well.
    ///   `RamStore::host_ptr` is documented read-only precisely because a
    ///   write through it skips the store's own dirty bitmap and the block
    ///   cache's self-modifying-code check, and `note_fast_store` is where a
    ///   host pays both.
    ///
    /// Returning `None` — the default — means every store takes the call.
    fn store_plan(&mut self) -> Option<MemPlan> {
        None
    }

    /// [`FastMem::load_plan`] and [`FastMem::store_plan`], asked together.
    ///
    /// A backend takes both at every block boundary, back to back, and a
    /// host that answers each separately derives the same context and
    /// resynchronises the same table twice to do it. Returning anything but
    /// exactly what the two calls would have returned, in that order, is a
    /// broken host: this is one question asked more cheaply, not a third
    /// plan.
    ///
    /// The default asks one and then the other, so a host with nothing to
    /// share between them implements nothing.
    #[inline]
    fn mem_plans(&mut self) -> (Option<MemPlan>, Option<MemPlan>) {
        (self.load_plan(), self.store_plan())
    }

    /// Where this host keeps its guest state slots, if a backend may read one
    /// without calling [`IrHost::read_slot`](rsemu_ir::IrHost::read_slot).
    ///
    /// Returning `Some` is a promise about that method: for every slot a
    /// block run against this host names, it returns exactly the `u64` at
    /// [`SlotPlan::base`]` + 8 × slot`, zero-extended, it has no effect, and
    /// its answer does not depend on which boundaries and charges have been
    /// announced so far. All three are what a register file in an array is;
    /// a host that computes a slot, or keeps one anywhere else, returns
    /// `None` — the default — and every read takes the call.
    ///
    /// A backend inlines a read only where it can also prove the call would
    /// not have **published**: `IrHost::read_slot` is preceded by a publish
    /// when the pending boundary binds the slot, and that is decided per
    /// read, at compile time, from the block. A read it cannot decide takes
    /// the call whatever this returns.
    ///
    /// The array must stay where it is for as long as the host is borrowed by
    /// the run that asked — which a field of the host does.
    fn slot_plan(&mut self) -> Option<SlotPlan> {
        None
    }

    /// Where a backend may **write** a guest state slot without calling
    /// [`IrHost::write_slot`](rsemu_ir::IrHost::write_slot).
    ///
    /// What it is for is a block's exit. Leaving a block materializes the
    /// exit boundary's live mapping — every guest register the block wrote —
    /// and through the call that is one `write_slot` per register, made from
    /// a loop over the boundary's record that costs eleven host instructions
    /// a register: on an AArch64 Linux boot, 107 of the 423 a block-to-block
    /// transition spent. A backend handed this array stores each value where
    /// it belongs from the block's own code, which is two.
    ///
    /// Returning `Some` is a promise about that method: for every slot below
    /// [`SlotStorePlan::len`], `write_slot(slot, value)` stores `value`,
    /// truncated to sixty-four bits, in the `u64` at
    /// [`SlotStorePlan::base`]` + 8 × slot` — and does **nothing else**. No
    /// flag raised, no second copy kept, no slot refused, no count taken: a
    /// host for which a write is anything more than the cell changing cannot
    /// tell a backend that skipped the call from one that made it, and that
    /// indistinguishability is the whole of what is being promised. A host
    /// that keeps a slot anywhere else, narrows one, or guards one answers
    /// `None` — the default — or stops [`SlotStorePlan::len`] short of it.
    ///
    /// It is the same array [`FastMem::slot_plan`] names, where the host
    /// publishes both — the same base address — because a value stored here
    /// is what an in-place read of that slot then loads. A backend declines
    /// to run code that stores against a host whose two plans name two
    /// arrays, rather than guess which one is the truth.
    ///
    /// The array must stay where it is for as long as the host is borrowed by
    /// the run that asked — which a field of the host does.
    fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
        None
    }

    /// One aligned store was served inline at guest address `addr`, `bytes`
    /// wide; do everything the host's own store path does apart from moving
    /// the bytes.
    ///
    /// Three obligations, and a host that skips any of them is broken in a way
    /// no unit test finds:
    ///
    /// * **the tick**, exactly as [`FastMem::note_fast_load`] charges one;
    /// * **the store's dirty bitmap**, which
    ///   [`RamStore::write_at`](rsemu_core::space::RamStore::write_at) would
    ///   have marked and a host pointer does not — the only record a
    ///   framebuffer refresh or a live snapshot has (`ROADMAP.md` §4.1);
    /// * **the guest-physical dirty log**
    ///   ([`StoreLog`](crate::StoreLog)), which the dispatcher drains at
    ///   the next block boundary to invalidate translations of the page just
    ///   written. A guest that writes its own code — Linux does, in module
    ///   loading and in alternatives patching — depends on it.
    ///
    /// Anything else the host's store path does that the guest can observe
    /// belongs here too. On RISC-V that is the reservation: a store into the
    /// reserved range breaks it, and an `sc` that succeeded because an inlined
    /// store forgot to would be a lost update in guest software.
    ///
    /// Called *after* the bytes have landed, which is unobservable: nothing
    /// runs in between, and the fast path cannot fault.
    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        let _ = (addr, bytes);
    }

    /// One aligned load was served inline; charge for it.
    ///
    /// Called once per inlined access, in place of everything
    /// [`IrHost::load`](rsemu_ir::IrHost::load) would have done, so this must
    /// account for exactly what that path accounts for and no more: on the
    /// RISC-V harness one tick, because one bus access is one cycle; on the
    /// x86 one the bus-clock count. Getting it wrong is a cycle-counter
    /// divergence, which `ROADMAP.md` §0 makes a state-hash divergence, which
    /// the differential harnesses fail on.
    fn note_fast_load(&mut self) {}

    /// Whether this host's inlined load hit may update tick and access cells
    /// directly without calling [`FastMem::note_fast_load`].
    ///
    /// Returns `(clocks, bus_locked_ptr)` when safe (no scheduler position to
    /// publish and no interrupt that a plain RAM load can raise). Default `None`.
    fn fast_load_plan(&mut self) -> Option<(u64, *mut u64)> {
        None
    }

    /// Optional 1-entry store-page cache for inline fast-store bookkeeping.
    ///
    /// Returns `(clocks, bus_locked_ptr, last_vpage_ptr, last_tag_ptr)` when a
    /// repeated store to the cached virtual page (matching `st_tag`) needs no
    /// dirty-bitmap mark, SMC check, reservation break, or position publish.
    /// Default `None`.
    fn fast_store_plan(&mut self) -> Option<(u64, *mut u64, *mut u64, *mut u64)> {
        None
    }

    /// Whether a block that goes back to its own entry may do it without a
    /// call — `jit::x86`'s direct self-link — and so whether a backend asks
    /// [`FastMem::link_room`] at all.
    ///
    /// `true` is two promises, one about the frontend this host runs under
    /// and one about the host:
    ///
    /// * a block that leaves through [`Opcode::GOTO_TB`] to its own entry PC
    ///   is entered again under the key it was lifted under, and the
    ///   frontend's `enter` has nothing to do there that
    ///   [`FastMem::link_room`] has not already answered for;
    /// * a run of boundaries handed to [`IrHost::stretch`] is the same run
    ///   whenever it is handed over, as long as nothing reaches the host in
    ///   between — so a backend may let a block go round several times and
    ///   hand over every run it owes, in order, at its next call into the
    ///   host.
    ///
    /// [`Opcode::GOTO_TB`]: rsemu_ir::Opcode::GOTO_TB
    /// [`IrHost::stretch`]: rsemu_ir::IrHost::stretch
    fn links(&self) -> bool {
        false
    }

    /// Whether a load generated code serves from the TLB may leave its
    /// bookkeeping to the next flush of the region it is in, rather than
    /// make a flush ahead of it and a [`FastMem::note_fast_load`] after it.
    ///
    /// Saying yes is three promises about a hit, which this host then never
    /// hears of but as a one-tick [`IrHost::charge`] in its place among the
    /// region's charges: that the tick is all [`FastMem::note_fast_load`]
    /// would have done (no position it publishes catches anything up, which
    /// the host keeps true by emptying the table near its deadlines with a
    /// margin of a whole block, and nothing it asks moves on a plain-memory
    /// access); that its statistics need no count of hits; and that a
    /// multiple load faulting part-way is fixed up from
    /// [`FastMem::fast_loads`] rather than from per-load notes. Default no:
    /// the host hears of every hit.
    ///
    /// [`IrHost::charge`]: rsemu_ir::IrHost::charge
    fn defers_loads(&self) -> bool {
        false
    }

    /// For a host that [`defers_loads`](FastMem::defers_loads): a region's
    /// flush passed a deferred load, so a guest instruction made an access.
    /// `ended` says it is the instruction the last boundary closed, rather
    /// than the one still open. Default: ignored.
    fn deferred_access(&mut self, ended: bool) {
        let _ = ended;
    }

    /// For a host that [`defers_loads`](FastMem::defers_loads), at a run
    /// that ends at a fault: which loads of the faulting guest instruction
    /// generated code served, a bit each by the load's place among the
    /// instruction's loads in the block (zero for the first). Default:
    /// ignored.
    fn fast_loads(&mut self, mask: u64) {
        let _ = mask;
    }

    /// How many ticks a block may charge going back to its own entry,
    /// round after round, without a call into this host: each round's
    /// [`IrHost::headroom`] question answered ahead of time, so that the run
    /// it owes would have been taken whole, the allowance is not spent at
    /// the boundary it goes back through, and nothing this host still has
    /// to say at a block's entry is pending. Zero for none.
    ///
    /// Asked once per block entered through a chain, at the first round's
    /// end, and only of a host that answers [`FastMem::links`].
    ///
    /// [`IrHost::headroom`]: rsemu_ir::IrHost::headroom
    fn link_room(&mut self) -> u64 {
        0
    }

    /// Whether a chain may enter a block it has **already entered** without
    /// the step a boundary owes — the jump table — and so whether a backend
    /// asks [`FastMem::jump_key`] at all. Asked once, when generated code is
    /// entered; `false`, the default, is every boundary stepped as before.
    ///
    /// What it is for is an exit whose target is a run-time value: a return,
    /// a call through a register, a switch. A patched exit serves two
    /// successors and such an exit has many, so every one of them was a
    /// step — the drain, the tick allowance, the epoch,
    /// [`Frontend::enter`](crate::Frontend::enter), the key and a hash
    /// lookup — to be told to go where the chain went last time.
    fn jumps(&self) -> bool {
        false
    }

    /// At a block boundary inside a chain, with the guest's state published
    /// and `pc` where it is going: the **jump key** under which this
    /// boundary may be crossed without a step, or `None` for the step.
    ///
    /// `Some(key)` is a promise about the step that is then *not* made
    /// wherever the chain has already stepped to `pc` under the same key
    /// since it was entered. Everything in it is the host's to know, which
    /// is why the host is asked at every boundary rather than once:
    ///
    /// * **nothing is pending.** [`StoreLog::drain_dirty`](crate::StoreLog)
    ///   would hand over no page of translated code,
    ///   [`IrHost::spent`](rsemu_ir::IrHost::spent) is `false`, and
    ///   [`Frontend::epoch`](crate::Frontend::epoch) is what it was at that
    ///   step. An interrupt line, a tick allowance and a stop request are
    ///   all `spent`'s, so a host that samples them here leaves a chain at
    ///   exactly the boundaries it left it at before;
    /// * **the entry work is done.**
    ///   [`Frontend::enter`](crate::Frontend::enter) would answer
    ///   [`Entry::Ready`](crate::Entry::Ready) having charged nothing,
    ///   and whatever else it leaves behind for the block is what
    ///   [`FastMem::jump_taken`] restores from the note taken at that step;
    /// * **the key names the block.**
    ///   [`Frontend::key`](crate::Frontend::key) would be what it was at
    ///   that step. So every piece of guest state the frontend keys a block
    ///   on beside its PC — an instruction-set bit, a privilege level, a
    ///   translation regime — is in the jump key or is a reason to answer
    ///   `None`, and so is whatever separates one validation of the guest's
    ///   code from the next: a host that checks a block's source bytes when
    ///   it enters one changes its key whenever that check has to be made
    ///   again.
    ///
    /// The backend answers for the rest: a table lives for one entry into
    /// generated code, is forgotten whole when a step invalidates a block
    /// or sees the epoch move, and is not consulted by a chain that has an
    /// exit flag or no block budget left.
    ///
    /// The memory plans are taken again at a jump
    /// ([`FastMem::mem_plans`]), exactly as at a step.
    fn jump_key(&mut self, pc: u64) -> Option<u64> {
        let _ = pc;
        None
    }

    /// What [`FastMem::jump_taken`] is to be handed when the block the
    /// chain has just stepped to is next entered by a jump. Asked after
    /// [`Frontend::enter`](crate::Frontend::enter) answered for that block,
    /// and only when the boundary was one [`FastMem::jump_key`] answered.
    fn jump_note(&mut self) -> u64 {
        0
    }

    /// A jump is being taken to a block whose step left `note`
    /// ([`FastMem::jump_note`]): do what
    /// [`Frontend::enter`](crate::Frontend::enter) would have left behind
    /// in this host for it.
    fn jump_taken(&mut self, note: u64) {
        let _ = note;
    }

    /// Whether a [`FastMem::jump_key`] hit guarantees that [`FastMem::mem_plans`]
    /// are unchanged from the current context (so `jump_thunk` may skip
    /// calling `mem_plans()` when both plan bases are already populated).
    fn jump_keeps_plans(&self) -> bool {
        false
    }

    /// Optional inline jump-safety guard for direct block-to-block jumps in
    /// generated code: returns `(dirty_flag_ptr, frame_ptr)` when a
    /// [`FastMem::jump_key`] hit depends only on `used < limit` (from
    /// [`FastMem::tick_plan`]), `*dirty_flag_ptr == 0`, and periodic
    /// re-validation by `jump_thunk`. `jump_taken(note)` is replaced by
    /// writing `note` to `*frame_ptr`.
    fn fast_jump_plan(&mut self) -> Option<(*const u8, *mut u64)> {
        None
    }

    /// Where this host counts its ticks, if a backend may hand it a
    /// stretch of bookkeeping by adding to the count itself.
    ///
    /// What it is for is the flush. Generated code defers a region's
    /// charges and boundaries to one call, and for a host that answers
    /// [`IrHost::headroom`](rsemu_ir::IrHost::headroom) that call is, almost
    /// always, a compare of the headroom with what the region needs and one
    /// [`IrHost::stretch`](rsemu_ir::IrHost::stretch) — fifty-odd host
    /// instructions around an addition, at every access and every exit. A
    /// backend handed these cells makes the compare and the addition in the
    /// block's own code, and calls only where the headroom falls short.
    ///
    /// Returning `Some` is a promise about those two methods, for every
    /// call a run could make:
    ///
    /// * `headroom()` is `Some` of [`TickPlan::limit`]'s cell less
    ///   [`TickPlan::used`]'s, saturating at zero;
    /// * `stretch(s)` adds `s.before + s.after` to [`TickPlan::used`]'s
    ///   cell, wrapping, and does **nothing else** — no boundary recorded,
    ///   no call counted, nothing a later answer depends on. A host for
    ///   which a stretch is more than the count moving cannot tell a
    ///   backend that skipped the call from one that made it, and that
    ///   indistinguishability is what is being promised. A host that keeps
    ///   state a stretch *would* have moved — x86's open bus and fault length
    ///   are read off the last two boundaries — publishes those cells in the
    ///   same plan, and the flush that skips the call writes them itself, in
    ///   the order the stretch would have.
    ///
    /// A host that stops a block for something its tick count does not
    /// show — a stop it raised itself inside a store, say — lowers the
    /// limit cell when it does, as its `headroom` already had to.
    ///
    /// Both cells are `u64`s that stay where they are, relative to the
    /// host, for as long as code compiled against them may run: fields of
    /// the host, in practice. A backend declines to run such code against a
    /// host whose cells are anywhere else.
    fn tick_plan(&mut self) -> Option<TickPlan> {
        None
    }
}
