//! The backend's own differential: generated code against `ir::Interp`.
//!
//! CLAUDE.md makes a guest's interpreter the oracle for its frontend; one level
//! down, [`Interp`](rsemu_ir::Interp) is the oracle for every host backend,
//! and it says so in its own module docs. The two guest-level harnesses in
//! `cpu::riscv::differential` and `cpu::x86::differential` cover the compiled
//! path as those guests actually exercise it — which is the test that matters
//! — but they can only reach the ops their frontends emit, and only in the
//! shapes those frontends build.
//!
//! So this is the differential *at the IR*: random blocks over the whole
//! compiled opcode set, run twice against two identical hosts, compared on
//! every temporary, every guest slot, the tick count, guest memory, the
//! boundary count and the outcome. It is what covers the corners a frontend
//! reaches rarely and a fault reaches never — an out-of-range shift, a
//! `bsr` on zero, a signed compare of two `i32`s that are negative, a
//! `movcond` whose selector is a comparison, a load that faults halfway
//! through a block with eight registers live in temporaries.
//!
//! Both hosts here carry a real [`Tlb`], so the inlined fast path is exercised
//! by construction and its answer is compared against the same TLB reached
//! through [`IrHost::load`].

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::{Context, FastMem, MemPlan, SlotPlan, SlotStorePlan, TickPlan, Tlb};
use rsemu_core::error::BusError;
use rsemu_core::space::{AddressSpace, MemAttrs, MemResult, RamStore, Region, UnassignedPolicy};
use rsemu_core::value::Width;
use rsemu_ir::{
    AccessKind, Block, BlockBuilder, Cond, Const, InsnStart, Interp, IrHost, MemOp, Opcode,
    Outcome, RegSlot, Sign, Stretch, Temp, Type, bitfield_aux, verify,
};

use super::compile::{Exits, Regs, Slots};
use super::rt::Engine;

/// Where the test machine's RAM lives.
const BASE: u64 = 0x2000_0000;
/// Four pages, so an address can miss the mapping and fault.
const RAM: u64 = 4 * 4096;
/// The world a *load* happens in.
const WORLD: Context = Context {
    level: 3,
    translating: false,
};
/// The world a *store* happens in — deliberately not [`WORLD`].
///
/// A host publishes a tag with each plan, and nothing says the two plans have
/// to carry the same one. On the RISC-V host they do, because
/// `Exec::effective_priv` distinguishes a fetch from everything else and
/// nothing finer — which makes a backend that read the load plan's tag bits
/// for a store *indistinguishable* from a correct one there. Here they differ,
/// so it is distinguishable, and the store set's entries are filled and probed
/// under this one throughout.
const STORE_WORLD: Context = Context {
    level: 2,
    translating: false,
};
/// How many guest state slots the generator uses.
const SLOTS: u16 = 8;

// ---------------------------------------------------------------------------
// The host both engines run against
// ---------------------------------------------------------------------------

/// What a host was asked to do, in order.
///
/// Compared between the two engines, because agreeing on the final state while
/// making a different sequence of calls is exactly the class of bug a
/// state-only comparison misses: a charge folded into its neighbour, a
/// boundary announced twice, a slot published that should have stayed in a
/// temporary.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Charge(u64),
    Boundary(u64),
    Publish(u16, u128),
}

struct Scratch {
    slots: BTreeMap<u16, u128>,
    ram: Arc<RamStore>,
    tlb: Tlb,
    /// Whether the backend may inline the fast path. Off is the control: the
    /// same block must produce the same everything with every load a call.
    inline: bool,
    ticks: u64,
    log: Vec<Event>,
    /// `(address, width)` of every store the backend served itself.
    ///
    /// Recorded rather than counted, because the width is an argument
    /// generated code chooses and nothing else checks it: a store that
    /// reported eight bytes for one would mark the wrong granules dirty and
    /// log the wrong page, and both are invisible in a state comparison.
    inlined_stores: Vec<(u64, u64)>,
    /// The tick allowance, or `None` for a host that never stops a block.
    ///
    /// The seam `ir::interp`'s "Leaving a block part-way through" describes,
    /// under differential test: with one set the two engines must leave at the
    /// *same* boundary and not merely produce the same answer at the end.
    allowance: Option<u64>,
    /// Whether this host answers [`IrHost::headroom`], and so lets a backend
    /// hand it a whole stretch of bookkeeping at once.
    ///
    /// Off is the host every engine is compared through event by event. On is
    /// the same host making the three promises that method lists, and
    /// `agree_under` runs every block against both: the two must agree about
    /// everything a host that makes those promises can still tell apart,
    /// which is [`Scratch::standing`].
    batched: bool,
    /// The last two boundaries announced, oldest first.
    seen: [Option<u64>; 2],
    /// [`Scratch::ticks`] when the last boundary was announced.
    at_last: u64,
    /// How many times [`IrHost::stretch`] was called.
    stretches: u64,
    /// The slots again, as the array a host that publishes a
    /// [`FastMem::slot_plan`] keeps them in: `mirror[n]` is what
    /// [`IrHost::read_slot`] answers for slot `n`, for every `n` below
    /// [`MIRROR`]. Kept in step by `write_slot` whether or not it is
    /// published, so publishing it is one flag.
    mirror: Vec<u64>,
    /// Whether [`Scratch::mirror`] is offered to the backend.
    planned: bool,
    /// How many times [`IrHost::read_slot`] was called.
    reads: u64,
    /// Whether [`Scratch::mirror`] is offered to the backend **for writing**
    /// ([`FastMem::slot_store_plan`]), all of it.
    ///
    /// The promise that method asks for is that a `write_slot` is the cell
    /// changing and nothing else, and this host does more — it keeps
    /// [`Scratch::slots`] and logs the call. That is deliberate: the two
    /// things it does besides are exactly what a backend that stores for
    /// itself leaves undone, so a run with this set shows *which* writes
    /// stopped being calls, and the mirror — which both kinds of write reach
    /// — is what such a run is compared on.
    stored: bool,
    /// Whether this host publishes its tick count
    /// ([`FastMem::tick_plan`]), and so is one for which a stretch is the
    /// count moving and nothing else: with this set it records no boundary
    /// and counts no call, which is the promise.
    ticking: bool,
    /// The count [`Scratch::ticks`] may not reach: the allowance, or all
    /// the room there is. The cell [`FastMem::tick_plan`] publishes.
    limit: u64,
    /// The boundary cells [`FastMem::tick_plan`] publishes. This host keeps
    /// no boundary state a flush in place would have to move, so nothing here
    /// is read; they are fields of it because generated code writes through
    /// offsets from the host and every published cell must be one.
    end: u64,
    end_ok: u64,
    end_access: u64,
    cur_end: u64,
    cur_end_ok: u64,
    cur_access: u64,
    /// Whether this host answers [`FastMem::defers_loads`].
    deferring: bool,
    /// What [`FastMem::fast_loads`] was last told.
    fast_loaded: Option<u64>,
}

/// How many slots [`Scratch::mirror`] covers: more than any block in this file
/// names, the wide one in
/// `a_slot_number_wider_than_a_byte_reaches_the_host_intact` included, since
/// a read generated code makes in place is not bounds-checked by anybody.
const MIRROR: u16 = 0x2000;

/// What a slot nothing has written reads as: something specific to its
/// **number** rather than the same zero for all of them. Generated code
/// carries a slot number to the thunk as an immediate, and a zero for every
/// number out of range is exactly the answer that cannot tell a truncated one
/// from an intact one — see
/// `a_slot_number_wider_than_a_byte_reaches_the_host_intact`.
fn unseeded(slot: u16) -> u128 {
    u128::from(slot) * 0x1000_0001 + 3
}

impl Scratch {
    fn new(inline: bool) -> Scratch {
        let ram = Arc::new(RamStore::new(RAM));
        for i in 0..RAM {
            ram.write_u8(i, (i.wrapping_mul(31) ^ (i >> 5)) as u8)
                .expect("in range");
        }
        let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), BASE)
            .expect("one region maps");
        let space = Arc::new(space);
        let mut slots = BTreeMap::new();
        for s in 0..SLOTS {
            slots.insert(s, u128::from(u64::from(s) * 0x1111 + 7));
        }
        Scratch {
            slots,
            ram,
            // **Two** entries, over four guest pages, so pages collide: the
            // tag compare is then the only thing standing between a probe and
            // another page's bytes, and a backend that dropped it is caught
            // rather than merely lucky. A large table would give every page an
            // index of its own and hide the whole question.
            tlb: Tlb::with_entries(space, 2),
            inline,
            ticks: 0,
            log: Vec::new(),
            inlined_stores: Vec::new(),
            allowance: None,
            batched: false,
            seen: [None, None],
            at_last: 0,
            stretches: 0,
            mirror: (0..MIRROR)
                .map(|s| {
                    if s < SLOTS {
                        u64::from(s) * 0x1111 + 7
                    } else {
                        unseeded(s) as u64
                    }
                })
                .collect(),
            planned: false,
            reads: 0,
            stored: false,
            ticking: false,
            limit: u64::MAX,
            end: 0,
            end_ok: 0,
            end_access: 0,
            cur_end: 0,
            cur_end_ok: 0,
            cur_access: 0,
            deferring: false,
            fast_loaded: None,
        }
    }

    /// Everything about the boundaries and charges a host may still depend on
    /// once it has promised what [`IrHost::headroom`] asks: the total, the
    /// last two boundaries, and the total as of the last one.
    ///
    /// This is the real engines' boundary state, all four at once —
    /// `cpu::arm::a64` and `cpu::riscv` keep the last boundary's PCs,
    /// `cpu::x86` the last two instructions' ends, `cpu::m68k` the tick count
    /// at the last one — so two runs that agree here are two runs none of
    /// them could tell apart.
    fn standing(&self) -> (u64, [Option<u64>; 2], u64) {
        (self.ticks, self.seen, self.at_last)
    }

    /// The slots this host was asked to publish, in order — the part of the
    /// log batching leaves exactly as it was.
    fn published(&self) -> Vec<Event> {
        self.log
            .iter()
            .filter(|e| matches!(e, Event::Publish(..)))
            .cloned()
            .collect()
    }

    /// The same host, leaving a block at the first boundary past `ticks`.
    fn within(inline: bool, ticks: u64) -> Scratch {
        Scratch {
            allowance: Some(ticks),
            limit: ticks,
            ..Scratch::new(inline)
        }
    }

    /// The bytes of guest RAM, for the memory comparison.
    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; RAM as usize];
        self.ram.read_at(0, &mut out).expect("the whole store");
        out
    }
}

/// The pure helper the generated blocks call: a mix of its operands.
const MIXER: u32 = 7;
/// A pure helper that always fails.
const FAILING: u32 = 9;

impl IrHost for Scratch {
    /// Pure: logs nothing, because a pure helper is not something a host may
    /// observe (`rsemu_ir::HELPER_PURE`), and the two engines call it at
    /// different points relative to the bookkeeping.
    fn call_helper(&mut self, id: u32, args: &[u128]) -> rsemu_core::error::Result<(u128, u128)> {
        match id {
            MIXER => {
                let mut a = 0x6a09_e667_f3bc_c908u64;
                let mut sum = 0u64;
                for (k, &v) in args.iter().enumerate() {
                    let v = v as u64;
                    a = (a ^ v)
                        .rotate_left(13 + k as u32)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    sum = sum.wrapping_add(v);
                }
                Ok((
                    u128::from(a) | (1 << 64),
                    u128::from(sum ^ (args.len() as u64)),
                ))
            }
            _ => Err(rsemu_core::error::Error::Unimplemented("no such helper")),
        }
    }

    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        self.reads += 1;
        self.slots
            .get(&slot.0)
            .copied()
            .unwrap_or_else(|| unseeded(slot.0))
    }

    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots.insert(slot.0, value);
        if let Some(cell) = self.mirror.get_mut(usize::from(slot.0)) {
            *cell = value as u64;
        }
        self.log.push(Event::Publish(slot.0, value));
    }

    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        // One bus access, one tick — the same rule `note_fast_load` keeps.
        self.ticks += 1;
        self.tlb.read(
            AccessKind::Load,
            addr,
            addr,
            mem.size,
            WORLD,
            MemAttrs::DEFAULT,
        )
    }

    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        // `IrHost::store` documents that the value arrives already truncated
        // to the access width. Every host in the tree truncates again on its
        // way to the bus, so a backend that skipped it would look correct
        // everywhere — which is exactly why the contract is checked where it
        // is stated rather than assumed.
        assert_eq!(
            value,
            value & mem.size.mask(),
            "a store reached the host untruncated"
        );
        self.ticks += 1;
        self.tlb
            .write(addr, addr, mem.size, value, STORE_WORLD, MemAttrs::DEFAULT)
    }

    fn charge(&mut self, ticks: u64) {
        self.ticks += ticks;
        self.log.push(Event::Charge(ticks));
    }

    fn insn_start(&mut self, mark: &InsnStart) {
        self.log.push(Event::Boundary(mark.pc));
        self.seen = [self.seen[1], Some(mark.pc)];
        self.at_last = self.ticks;
    }

    fn spent(&self) -> bool {
        self.allowance.is_some_and(|a| self.ticks >= a)
    }

    fn headroom(&self) -> Option<u64> {
        // `spent` exactly when this is zero, and lowered by a charge by
        // exactly the charge — the first of the three promises. A host with
        // no allowance is never spent, so it has all the room there is.
        if self.ticking {
            return Some(self.limit.saturating_sub(self.ticks));
        }
        self.batched.then(|| match self.allowance {
            Some(a) => a.saturating_sub(self.ticks),
            None => u64::MAX,
        })
    }

    fn stretch(&mut self, stretch: &Stretch<'_>) {
        // The default, spelled out so the call can be counted: a test that a
        // batched run agrees with an unbatched one says nothing unless
        // something was batched.
        if self.ticking {
            // All a stretch is, for a host that published its tick cells.
            self.ticks = self.ticks.wrapping_add(stretch.before + stretch.after);
            return;
        }
        self.stretches += 1;
        if stretch.before != 0 {
            self.charge(stretch.before);
        }
        if let Some(prev) = stretch.prev {
            self.insn_start(prev);
        }
        self.insn_start(stretch.last);
        if stretch.after != 0 {
            self.charge(stretch.after);
        }
    }
}

impl FastMem for Scratch {
    fn load_plan(&mut self) -> Option<MemPlan> {
        self.inline.then(|| self.tlb.plan(AccessKind::Load, WORLD))
    }

    fn note_fast_load(&mut self) {
        // Exactly what `load` charges for one access, and nothing else.
        self.ticks += 1;
    }

    fn store_plan(&mut self) -> Option<MemPlan> {
        self.inline
            .then(|| self.tlb.plan(AccessKind::Store, STORE_WORLD))
    }

    fn slot_plan(&mut self) -> Option<SlotPlan> {
        self.planned.then_some(SlotPlan {
            base: self.mirror.as_ptr(),
        })
    }

    fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
        self.stored.then_some(SlotStorePlan {
            base: self.mirror.as_mut_ptr(),
            len: self.mirror.len(),
        })
    }

    fn defers_loads(&self) -> bool {
        self.deferring
    }

    fn fast_loads(&mut self, mask: u64) {
        self.fast_loaded = Some(mask);
    }

    fn tick_plan(&mut self) -> Option<TickPlan> {
        self.ticking.then_some(TickPlan {
            used: &raw mut self.ticks,
            limit: &raw const self.limit,
            end: &raw mut self.end,
            end_ok: &raw mut self.end_ok,
            end_access: &raw mut self.end_access,
            cur_end: &raw mut self.cur_end,
            cur_end_ok: &raw mut self.cur_end_ok,
            cur_access: &raw mut self.cur_access,
        })
    }

    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        // Exactly what `store` charges, plus the two bits writing through a
        // host pointer skipped. The address is asserted because the whole
        // point of the side array it comes out of is that a compiled store can
        // say *which guest-physical page* it wrote.
        self.ticks += 1;
        assert_eq!(
            self.tlb.note_fast_store(addr, bytes),
            Some(addr),
            "an inlined store must report where it landed"
        );
        self.inlined_stores.push((addr, bytes));
    }
}

// ---------------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------------

/// Run `block` on both engines under both register policies, and assert they
/// agreed about everything.
///
/// Returns whether the compiled run happened at all, so a caller can tell a
/// clean agreement from a block the backend refused.
///
/// Both policies, because the register allocator is the thing most able to
/// make a backend wrong in a way only some blocks show:
/// [`Regs::Frame`] is the backend as it stood before it — every temporary in
/// the frame, every operand a load — and it is what says whether a divergence
/// is the allocation or the lowering.
fn agree(block: &Block, inline: bool) -> bool {
    let frame = agree_under(block, inline, Regs::Frame, None);
    let scan = agree_under(block, inline, Regs::Scan, None);
    assert_eq!(
        frame, scan,
        "one policy compiled and the other did not\n{block}"
    );
    scan
}

/// Both policies again, with a tick allowance the block may not fit.
///
/// Returns whether anything compiled, as [`agree`] does.
fn agree_within(block: &Block, inline: bool, allowance: u64) -> bool {
    let frame = agree_under(block, inline, Regs::Frame, Some(allowance));
    let scan = agree_under(block, inline, Regs::Scan, Some(allowance));
    assert_eq!(
        frame, scan,
        "one policy compiled and the other did not\n{block}"
    );
    scan
}

/// One policy's run against the interpreter.
fn agree_under(block: &Block, inline: bool, regs: Regs, allowance: Option<u64>) -> bool {
    verify(block).expect("the generator produces well-formed blocks");

    let scratch = |inline| match allowance {
        Some(ticks) => Scratch::within(inline, ticks),
        None => Scratch::new(inline),
    };
    let mut oracle_host = scratch(inline);
    let mut interp = Interp::new();
    let oracle = interp.run(block, &mut oracle_host);

    let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
    engine.set_regs(regs);
    let code = match engine.compile(block) {
        Ok(c) => c,
        Err(_) => return false,
    };
    // Zero the frame first. `Engine::run` no longer clears it between blocks,
    // and starting from zeroes is the frame it used to build fresh on every
    // entry — so everything asserted below is exactly as strong as it was, and
    // what the change actually costs is checked separately at the end.
    engine.seed_frame(0, block.temp_count());
    let mut host = scratch(inline);
    let subject = engine
        .run(block, code, &mut host)
        .expect("the code was compiled in this generation");

    match (&oracle, &subject) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome differs\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error differs\n{block}"
        ),
        _ => panic!("one engine failed and the other did not: {oracle:?} vs {subject:?}\n{block}"),
    }

    // Every temporary the run *kept*. A register-allocated one is gone once
    // the epilogue has restored the caller's registers, and `temp_value` says
    // so rather than handing back the frame's zero — see its documentation.
    // Under `Regs::Frame` nothing is register-allocated, so this is still the
    // whole comparison it used to be on every block the corpus generates.
    //
    // **Not on a run that left part-way through**, and the exception is the
    // mechanism rather than a weakening of the test. A block that leaves at a
    // boundary abandons whatever its region had computed past that boundary:
    // generated code ran those instructions and the interpreter never reached
    // them, so their temporaries hold different values *by construction* and
    // comparing them would assert that the backend does not do the one thing
    // it is allowed to do. What must agree is what the guest can see, which is
    // the stopping boundary's own live mapping — asserted below, along with
    // the slots it publishes into.
    let mut compared = 0;
    if allowance.is_none() {
        for t in 0..block.temp_count() {
            let temp = Temp(t as u32);
            let want = interp.temp_value(temp).expect("allocated");
            if let Some(got) = engine.temp_value(temp) {
                assert_eq!(want, u128::from(got), "temporary {temp} differs\n{block}");
                compared += 1;
            }
        }
        if regs == Regs::Frame {
            assert_eq!(
                compared,
                block.temp_count(),
                "the control policy must keep every temporary\n{block}"
            );
        }
    } else {
        let stopped = interp
            .mark()
            .and_then(|m| block.marks().get(m as usize))
            .map(|m| m.live.as_slice())
            .unwrap_or_default();
        for &(slot, temp) in stopped {
            let want = interp.temp_value(temp).expect("allocated");
            let got = engine
                .temp_value(temp)
                .expect("a boundary's live temporary is frame-backed");
            assert_eq!(
                want,
                u128::from(got),
                "temporary {temp}, live for slot {} at the boundary the run left \
                 at, differs\n{block}",
                slot.0
            );
            compared += 1;
        }
    }
    let _ = compared;
    // `ROADMAP.md` §9's precise-exception contract, asserted on every block
    // rather than only on the ones that fault: the exception path materializes
    // architectural state out of the frame, so every temporary a boundary
    // names has to be readable from it whatever the allocator did.
    for mark in block.marks() {
        for &(slot, temp) in &mark.live {
            assert!(
                engine.temp_value(temp).is_some(),
                "{temp} is named live for slot {} at {:#x} and the frame does not hold it\n{block}",
                slot.0,
                mark.pc
            );
        }
    }
    assert_eq!(
        oracle_host.slots, host.slots,
        "guest state differs\n{block}"
    );
    assert_eq!(oracle_host.ticks, host.ticks, "ticks differ\n{block}");
    assert_eq!(
        oracle_host.log, host.log,
        "the two engines asked the host to do different things\n{block}"
    );
    assert_eq!(
        oracle_host.bytes(),
        host.bytes(),
        "guest memory differs\n{block}"
    );
    assert_eq!(
        interp.ticks(),
        engine.ticks(),
        "the charged column differs\n{block}"
    );
    assert_eq!(
        interp.boundaries(),
        engine.boundaries(),
        "the retired instruction count differs\n{block}"
    );
    assert_eq!(
        interp.mark(),
        engine.mark(),
        "the boundary differs\n{block}"
    );

    // ---- and none of it depended on the frame being zero ------------------
    //
    // The engine keeps one temporary frame at the high-water mark of every
    // block it has run and does not clear it, so a temporary whose definition
    // the executed path branched over — the inline exit sequence the generator
    // above puts behind a `brcond` — holds an earlier block's leftovers rather
    // than a zero. The IR permits that (`ir::verify` requires an assignment
    // *earlier in the block*, which a taken branch may skip) and nothing
    // reachable may read one; this is what says so, because a backend that did
    // read one would still have agreed with the interpreter above, where both
    // of them saw zeroes.
    let kept: Vec<Option<u64>> = (0..block.temp_count())
        .map(|t| engine.temp_value(Temp(t as u32)))
        .collect();
    engine.seed_frame(POISON, block.temp_count());
    let mut other = scratch(inline);
    let again = engine
        .run(block, code, &mut other)
        .expect("the code was compiled in this generation");
    match (&subject, &again) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome moved with the frame\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error moved with the frame\n{block}"
        ),
        _ => panic!("the frame's contents decided whether the block failed\n{block}"),
    }
    assert_eq!(
        host.slots, other.slots,
        "guest state moved with the frame\n{block}"
    );
    assert_eq!(
        host.ticks, other.ticks,
        "ticks moved with the frame\n{block}"
    );
    assert_eq!(
        host.log, other.log,
        "the host was asked to do different things\n{block}"
    );
    assert_eq!(
        host.bytes(),
        other.bytes(),
        "guest memory moved with the frame\n{block}"
    );
    assert_eq!(
        host.inlined_stores, other.inlined_stores,
        "the inlined stores moved with the frame\n{block}"
    );

    // ---- and none of it depended on being told one event at a time --------
    //
    // The same code again, against a host that answers `IrHost::headroom`, so
    // every flush range `plan` summarised is handed over in one
    // `IrHost::stretch` call wherever the allowance leaves room for it. That
    // is the path every engine in `cpu/` runs on, and this is what says it is
    // the same replay: the same outcome at the same boundary with the same
    // ticks charged, the same slots published in the same order, and the same
    // `Scratch::standing` — which is all a host that made that method's three
    // promises has left to tell the two apart by.
    let (ticks, boundaries, mark) = (engine.ticks(), engine.boundaries(), engine.mark());
    let mut batched = Scratch {
        batched: true,
        ..scratch(inline)
    };
    let stretched = engine
        .run(block, code, &mut batched)
        .expect("the code was compiled in this generation");
    match (&again, &stretched) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome moved with batching\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error moved with batching\n{block}"
        ),
        _ => panic!("batching decided whether the block failed\n{block}"),
    }
    assert_eq!(
        other.slots, batched.slots,
        "guest state moved with batching\n{block}"
    );
    assert_eq!(
        other.standing(),
        batched.standing(),
        "the ticks, or the boundary the host is standing at, moved with batching\n{block}"
    );
    assert_eq!(
        other.published(),
        batched.published(),
        "different slots were published, or in a different order\n{block}"
    );
    assert_eq!(
        other.bytes(),
        batched.bytes(),
        "guest memory moved with batching\n{block}"
    );
    assert_eq!(
        other.inlined_stores, batched.inlined_stores,
        "the inlined stores moved with batching\n{block}"
    );
    assert_eq!(
        (ticks, boundaries, mark),
        (engine.ticks(), engine.boundaries(), engine.mark()),
        "the charged column, the retired count or the boundary moved with batching\n{block}"
    );

    // ---- nor on a slot read being a call ---------------------------------
    //
    // The block compiled a second time, for a host that publishes its slots
    // as an array (`FastMem::slot_plan`), which is how `Dispatcher` compiles
    // for every engine in `cpu/`. That is different *code* — a read that
    // cannot publish becomes two loads, stops being a place the bookkeeping
    // is replayed at, and stops being a call the allocator has to keep
    // values clear of — so it is a different set of flush ranges and a
    // different allocation, and everything the guest and the host can see
    // has to come out the same anyway.
    //
    // A block in this file names no slot the mirror does not cover, and that
    // is asserted because nothing bounds-checks a read generated code makes
    // for itself.
    for inst in block.insts() {
        assert!(
            inst.op != Opcode::GET_SLOT || inst.aux & 0xffff < u32::from(MIRROR),
            "slot {} is past the mirror\n{block}",
            inst.aux
        );
    }
    let mut placed = Engine::with_capacity(1 << 18).expect("a code buffer");
    placed.set_regs(regs);
    placed.set_slots(Slots::InPlace);
    let in_place = placed
        .compile(block)
        .expect("a block that compiled with its slot reads called compiles with them in place");
    placed.seed_frame(POISON, block.temp_count());
    let mut arrayed = Scratch {
        batched: true,
        planned: true,
        ..scratch(inline)
    };
    let read = placed
        .run(block, in_place, &mut arrayed)
        .expect("the code was compiled in this generation");
    match (&stretched, &read) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome moved with reading in place\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error moved with reading in place\n{block}"
        ),
        _ => panic!("reading in place decided whether the block failed\n{block}"),
    }
    assert_eq!(
        batched.slots, arrayed.slots,
        "guest state moved with reading in place\n{block}"
    );
    assert_eq!(
        batched.standing(),
        arrayed.standing(),
        "the ticks, or the boundary the host is standing at, moved with reading in place\n{block}"
    );
    assert_eq!(
        batched.published(),
        arrayed.published(),
        "different slots were published, or in a different order\n{block}"
    );
    assert_eq!(
        batched.bytes(),
        arrayed.bytes(),
        "guest memory moved with reading in place\n{block}"
    );
    assert_eq!(
        batched.inlined_stores, arrayed.inlined_stores,
        "the inlined stores moved with reading in place\n{block}"
    );
    assert_eq!(
        (ticks, boundaries, mark),
        (placed.ticks(), placed.boundaries(), placed.mark()),
        "the charged column, the retired count or the boundary moved with reading in place\n{block}"
    );
    // And the same code against a host that kept no array is not entered.
    assert!(
        !arrayed.mirror.is_empty()
            && (!placed_reads(block)
                || placed.run(block, in_place, &mut scratch(inline)).is_none()),
        "code that reads a slot in place ran against a host with nowhere to read it\n{block}"
    );

    // ---- nor on who stored an exit's slots ---------------------------------
    //
    // A third compile, for a host that also lets a block write its slots
    // (`FastMem::slot_store_plan`): an exit whose boundary is known where it
    // is emitted stores that boundary's live mapping into the host's array
    // itself, and the run-time's publish finds nothing left to do. That is
    // different code again at every such exit, and what the guest can see
    // has to come out the same: the same outcome at the same boundary with
    // the same ticks, the same memory, and the same slots — read off the
    // array, which is where both kinds of write land. The run-time still
    // publishes every way out that is not such an exit, so this is checked
    // on the blocks that fault and the runs that leave early too.
    let mut direct = Engine::with_capacity(1 << 18).expect("a code buffer");
    direct.set_regs(regs);
    direct.set_slots(Slots::InPlace);
    direct.set_exits(Exits::Stored {
        slots: u32::from(MIRROR),
    });
    let storing = direct
        .compile(block)
        .expect("a block that compiled publishing through the call compiles storing for itself");
    direct.seed_frame(POISON, block.temp_count());
    let mut written = Scratch {
        batched: true,
        planned: true,
        stored: true,
        ..scratch(inline)
    };
    let stored = direct
        .run(block, storing, &mut written)
        .expect("the code was compiled in this generation");
    match (&read, &stored) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome moved with storing at the exit\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error moved with storing at the exit\n{block}"
        ),
        _ => panic!("storing at the exit decided whether the block failed\n{block}"),
    }
    assert_eq!(
        arrayed.mirror, written.mirror,
        "guest state moved with storing at the exit\n{block}"
    );
    assert_eq!(
        arrayed.standing(),
        written.standing(),
        "the ticks, or the boundary the host is standing at, moved with storing at the exit\n{block}"
    );
    assert_eq!(
        arrayed.bytes(),
        written.bytes(),
        "guest memory moved with storing at the exit\n{block}"
    );
    assert_eq!(
        arrayed.inlined_stores, written.inlined_stores,
        "the inlined stores moved with storing at the exit\n{block}"
    );
    assert_eq!(
        (ticks, boundaries, mark),
        (direct.ticks(), direct.boundaries(), direct.mark()),
        "the charged column, the retired count or the boundary moved with storing at the exit\n{block}"
    );
    // Every write the block did not make for itself is still a call, in the
    // order it always was: what the run-time published is what it published
    // before with some of it missing, never something else.
    let (mut before, after) = (arrayed.published().into_iter(), written.published());
    assert!(
        after.iter().all(|e| before.any(|b| b == *e)),
        "storing at the exit published something the call never did, or out of order\n{block}"
    );
    // And code that stores a slot is not entered against a host that gave it
    // nowhere to store one.
    let stores = super::compile::compile_under(
        block,
        regs,
        Slots::InPlace,
        Exits::Stored {
            slots: u32::from(MIRROR),
        },
    )
    .expect("compiles")
    .stores_slots();
    assert!(
        stores == 0
            || direct
                .run(
                    block,
                    storing,
                    &mut Scratch {
                        planned: true,
                        ..scratch(inline)
                    }
                )
                .is_none(),
        "code that stores a slot in place ran against a host with nowhere to store it\n{block}"
    );

    // ---- nor on who made the flush ----------------------------------------
    //
    // A fourth compile, for a host that publishes its tick cells
    // (`FastMem::tick_plan`): see `flushes_agree`. Once as the block was
    // compiled above and once with its loads deferred, which is where a
    // flush may find its range already part replayed.
    let flushed = flushes_agree(block, regs, &scratch, inline, false);
    flushes_agree(block, regs, &scratch, inline, true);
    // And against the interpreter, on what both engines charge.
    assert_eq!(
        oracle_host.ticks, flushed.ticks,
        "a flush in place charged what the interpreter did not\n{block}"
    );
    assert_eq!(
        oracle_host.slots, flushed.slots,
        "guest state differs from the interpreter's with the flush in place\n{block}"
    );

    for (t, was) in kept.iter().enumerate() {
        let temp = Temp(t as u32);
        match (was, engine.temp_value(temp)) {
            // Either the run assigned it, and it is the same value, or it did
            // not and the slot still holds the fill. There is no third answer
            // that is not a read of an unassigned temporary.
            (Some(a), Some(b)) => assert!(
                b == *a || b == POISON,
                "temporary {temp} came back {b:#x}, which is neither the value the \
                 zeroed frame produced ({a:#x}) nor the fill\n{block}"
            ),
            (None, None) => {}
            _ => panic!(
                "{temp} changed whether the frame holds it between two runs of the \
                 same code\n{block}"
            ),
        }
    }
    true
}

/// `block` compiled twice for a host that publishes its tick cells
/// ([`FastMem::tick_plan`]) — once making every flush through the call and
/// once making it in its own code — and run against two such hosts, which
/// must then be the same host: the outcome and its boundary, the ticks, the
/// slots and the order they were published in, every call the host did
/// hear of, memory, and what the engine reports of the run.
///
/// Every flush range with a summary is replayed by the block's own code
/// where the host has the headroom, and by the call where it has not, so
/// the log agreeing is the two making that choice alike at every flush. The
/// boundaries of a range taken whole such a host gave up being told of,
/// which is what its promise is.
///
/// With `defer`, both compiles defer their inlined loads' bookkeeping
/// ([`FastMem::defers_loads`]): a load that misses then replays part of its
/// region ahead of the flush, and the flush must start where that stopped.
///
/// Returns the host the flush in place ran against.
fn flushes_agree(
    block: &Block,
    regs: Regs,
    scratch: &dyn Fn(bool) -> Scratch,
    inline: bool,
    defer: bool,
) -> Scratch {
    let ticking = || Scratch {
        planned: true,
        ticking: true,
        deferring: defer,
        ..scratch(inline)
    };
    let engine = |cells| {
        let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
        engine.set_regs(regs);
        engine.set_slots(Slots::InPlace);
        engine.set_defer_loads(defer);
        engine.set_ticks(cells);
        let code = engine.compile(block).expect("the block compiled before");
        engine.seed_frame(POISON, block.temp_count());
        (engine, code)
    };
    let mut called = ticking();
    let (mut by_call, code) = engine(None);
    let want = by_call
        .run(block, code, &mut called)
        .expect("the code was compiled in this generation");

    let mut flushed = ticking();
    let cells = flushed
        .tick_plan()
        .and_then(|p| p.cells(&flushed))
        .expect("the cells are fields of the host");
    let (mut in_code, code) = engine(Some(cells));
    let got = in_code
        .run(block, code, &mut flushed)
        .expect("the code was compiled in this generation");
    match (&want, &got) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the outcome moved with flushing in place\n{block}"),
        (Err(a), Err(b)) => assert_eq!(
            alloc::format!("{a}"),
            alloc::format!("{b}"),
            "the error moved with flushing in place\n{block}"
        ),
        _ => panic!("flushing in place decided whether the block failed\n{block}"),
    }
    assert_eq!(
        called.slots, flushed.slots,
        "guest state moved with flushing in place\n{block}"
    );
    assert_eq!(
        called.ticks, flushed.ticks,
        "the ticks moved with flushing in place\n{block}"
    );
    assert_eq!(
        called.log, flushed.log,
        "the host was asked to do different things with the flush in place\n{block}"
    );
    assert_eq!(
        called.bytes(),
        flushed.bytes(),
        "guest memory moved with flushing in place\n{block}"
    );
    assert_eq!(
        called.inlined_stores, flushed.inlined_stores,
        "the inlined stores moved with flushing in place\n{block}"
    );
    assert_eq!(
        called.fast_loaded, flushed.fast_loaded,
        "the loads a fault found served moved with flushing in place\n{block}"
    );
    assert_eq!(
        (by_call.ticks(), by_call.boundaries(), by_call.mark()),
        (in_code.ticks(), in_code.boundaries(), in_code.mark()),
        "the charged column, the retired count or the boundary moved with flushing in place\n{block}"
    );
    // Code that advances a host's count is not entered against a host that
    // published no cells.
    let ticks_in_place = super::compile::compile_ticking(
        block,
        regs,
        Slots::InPlace,
        Exits::Published,
        false,
        defer,
        Some(cells),
    )
    .expect("compiles")
    .ticks_in_place();
    assert!(
        ticks_in_place.is_none()
            || in_code
                .run(
                    block,
                    code,
                    &mut Scratch {
                        planned: true,
                        deferring: defer,
                        ..scratch(inline)
                    }
                )
                .is_none(),
        "code that counts a host's ticks ran against a host with no cells\n{block}"
    );
    flushed
}

/// Whether compiling `block` under [`Slots::InPlace`] reads any slot in place.
fn placed_reads(block: &Block) -> bool {
    super::compile::compile_for(block, Regs::Scan, Slots::InPlace)
        .expect("compiles")
        .reads_slots_in_place()
}

/// What a differential run fills the temporary frame with the second time.
///
/// Any value no arithmetic in the corpus is likely to produce, so a temporary
/// that comes back holding it was not assigned rather than coincidentally
/// equal.
const POISON: u64 = 0xa5a5_5a5a_dead_beef;

// ---------------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------------

/// A tiny deterministic source of randomness.
///
/// xorshift64*, so a seed reproduces a case exactly — a differential harness
/// whose failures cannot be replayed is a harness nobody can fix a bug with.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

const CONDS: [Cond; 10] = [
    Cond::Eq,
    Cond::Ne,
    Cond::LtS,
    Cond::LeS,
    Cond::GtS,
    Cond::GeS,
    Cond::LtU,
    Cond::LeU,
    Cond::GtU,
    Cond::GeU,
];

const WIDTHS: [Width; 4] = [Width::U8, Width::U16, Width::U32, Width::U64];

/// A random block over the compiled opcode set.
///
/// Shaped like something a frontend would emit — boundaries, charges, a live
/// map that grows, one side exit, a terminator — because a backend bug that
/// only appears in an arrangement no frontend produces is not worth finding
/// before the ones that appear in arrangements they do.
fn random_block(seed: u64, insns: usize) -> Block {
    let mut r = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut b = BlockBuilder::new(BASE, 0);
    let mut pool: Vec<(Temp, Type)> = Vec::new();
    let mut live: Vec<(RegSlot, Temp)> = Vec::new();
    let mut ticks = 0u64;
    let mut pc = BASE;

    // Something to start from, so the first op has operands of every type it
    // may ask for.
    for ty in [Type::I32, Type::I64, Type::I32, Type::I64, Type::I64] {
        let t = b.imm(ty, Const::Int(u128::from(r.next())));
        pool.push((t, ty));
    }

    let mut side_exit_at = if insns > 4 {
        Some(2 + r.below(insns as u64 - 3) as usize)
    } else {
        None
    };

    for step in 0..insns {
        b.insn_start(InsnStart {
            pc,
            next_pc: pc + 4,
            ticks,
            live: live.clone(),
        });
        // Sometimes nothing: an instruction that charges no ticks is ordinary,
        // and it is the only way the commit flag's *clearing* becomes visible —
        // a charge commits, so a boundary followed by one is committed however
        // the boundary left the flag.
        if r.below(4) != 0 {
            let charge = 1 + r.below(3);
            b.charge(charge);
            ticks += charge;
        }
        pc += 4;

        if side_exit_at == Some(step) {
            side_exit_at = None;
            // A superblock's side exit: a `brcond` that jumps *over* an inline
            // exit sequence, which is the shape `cpu::riscv::lift` emits.
            // A condition that is constant *at run time* but opaque to the
            // builder: `x < x` never holds and `x == x` always does. Which one
            // decides whether this block leaves through its side exit or runs
            // on to its own terminator — and taking the exit every time was a
            // real defect in this generator, because it made the whole tail of
            // every block, its three terminators included, unreachable.
            let sel = of_type(&mut r, &pool, Type::I64);
            let cond = if r.below(2) == 0 { Cond::LtU } else { Cond::Eq };
            let taken = b.setcond(cond, Type::I64, sel, sel);
            let over = b.emit_raw(
                Opcode::BRCOND,
                Type::I64,
                None,
                None,
                &[taken],
                None,
                None,
                0,
            );
            let t = b.imm(Type::I64, Const::Int(u128::from(pc)));
            let mut exit_live = live.clone();
            exit_live.push((RegSlot(SLOTS), t));
            b.insn_start(InsnStart {
                pc,
                next_pc: pc,
                ticks,
                live: exit_live,
            });
            b.exit_tb();
            b.patch_aux(over, b.next_index() as u32);
        }

        let made = emit_one(&mut b, &mut r, &pool);
        for entry in made {
            pool.push(entry);
        }
        // Rebind a slot to something recent, so the live map is not static and
        // publication has to pick the right boundary.
        if !pool.is_empty() && r.below(3) != 0 {
            let slot = RegSlot(r.below(u64::from(SLOTS)) as u16);
            let (t, _) = pool[pool.len() - 1];
            match live.iter_mut().find(|(s, _)| *s == slot) {
                Some(entry) => entry.1 = t,
                None => live.push((slot, t)),
            }
        }
    }

    let t = b.imm(Type::I64, Const::Int(u128::from(pc)));
    live.push((RegSlot(SLOTS), t));
    b.insn_start(InsnStart {
        pc,
        next_pc: pc,
        ticks,
        live,
    });
    // All three terminators, because they are three different `Outcome`s and a
    // backend that collapsed two of them would still leave the guest's state
    // right — the dispatcher would simply go to the wrong place next.
    match r.below(3) {
        0 => {
            b.emit_raw(
                Opcode::GOTO_TB,
                Type::I64,
                None,
                None,
                &[],
                Some(Const::Int(u128::from(pc))),
                None,
                0,
            );
        }
        1 => {
            b.emit_raw(
                Opcode::LOOKUP_AND_GOTO,
                Type::I64,
                None,
                None,
                &[t],
                None,
                None,
                0,
            );
        }
        _ => b.exit_tb(),
    }
    b.finish()
}

/// A temporary of exactly `ty`, or one of any type when there is none.
///
/// Type-correct on purpose. The IR permits an instruction's type to differ
/// from its operands' and `ir::Interp` then computes at the *operand's* width
/// — see `Compiler::src_typed` — so a generator that mixed them would spend
/// its time on blocks no frontend emits and that the backend refuses.
fn of_type(r: &mut Rng, pool: &[(Temp, Type)], ty: Type) -> Temp {
    let matching: Vec<Temp> = pool
        .iter()
        .filter(|(_, t)| *t == ty)
        .map(|(temp, _)| *temp)
        .collect();
    if matching.is_empty() {
        pool[r.below(pool.len() as u64) as usize].0
    } else {
        matching[r.below(matching.len() as u64) as usize]
    }
}

/// Emit one random operation, returning the temporaries it defined.
#[allow(clippy::too_many_lines)]
fn emit_one(b: &mut BlockBuilder, r: &mut Rng, pool: &[(Temp, Type)]) -> Vec<(Temp, Type)> {
    let ty = r.pick(&[Type::I32, Type::I64, Type::I64]);
    let w = ty.bits();
    let any = |r: &mut Rng| of_type(r, pool, ty);

    match r.below(23) {
        0 => {
            let op = r.pick(&[
                Opcode::ADD,
                Opcode::SUB,
                Opcode::MUL,
                Opcode::AND,
                Opcode::OR,
                Opcode::XOR,
                Opcode::ANDC,
            ]);
            let (x, y) = (any(r), any(r));
            vec![(b.binary(op, ty, x, y), ty)]
        }
        1 => {
            let op = r.pick(&[Opcode::NOT, Opcode::NEG]);
            let x = any(r);
            vec![(b.unary(op, ty, x), ty)]
        }
        2 => {
            let op = r.pick(&[Opcode::SHL, Opcode::SHR, Opcode::SAR]);
            let (x, y) = (any(r), any(r));
            vec![(b.binary(op, ty, x, y), ty)]
        }
        3 => {
            // A shift by a *chosen* amount, so the in-range path is not reached
            // only by luck — a random 64-bit operand is out of range almost
            // always — and so the boundary is reached at all. Exactly `w` is
            // the case the IR calls undefined and the two engines still have to
            // agree about: x86 masks the count and would quietly shift by zero,
            // where the interpreter takes the mathematical answer, which is why
            // this backend emits the compare (see `compile`'s module docs).
            let op = r.pick(&[Opcode::SHL, Opcode::SHR, Opcode::SAR]);
            let x = any(r);
            let n = match r.below(6) {
                0 => u64::from(w) - 1,
                1 => u64::from(w),
                2 => u64::from(w) + 1,
                3 => 0,
                _ => r.below(u64::from(w)),
            };
            let amount = b.imm(Type::I64, Const::Int(u128::from(n)));
            vec![(b.binary(op, ty, x, amount), ty)]
        }
        4 => {
            let op = r.pick(&[Opcode::ROTL, Opcode::ROTR]);
            let (x, y) = (any(r), any(r));
            vec![(b.binary(op, ty, x, y), ty)]
        }
        5 => {
            let op = r.pick(&[Opcode::CLZ, Opcode::CTZ, Opcode::POPCOUNT]);
            // Zero often, because the zero input is the case `bsr` leaves
            // undefined and the one a lowering gets wrong.
            let x = if r.below(3) == 0 {
                b.imm(ty, Const::Int(0))
            } else {
                any(r)
            };
            vec![(b.unary(op, ty, x), ty)]
        }
        6 => {
            let cond = r.pick(&CONDS);
            let (x, y) = (any(r), any(r));
            vec![(b.setcond(cond, ty, x, y), Type::I1)]
        }
        7 => {
            // `movcond` on a one-bit selector.
            let sel = b.setcond(r.pick(&CONDS), ty, any(r), any(r));
            let dst = b.temp(ty);
            let (t, f) = (any(r), any(r));
            b.emit_raw(
                Opcode::MOVCOND,
                ty,
                Some(dst),
                None,
                &[sel, t, f],
                None,
                None,
                0,
            );
            vec![(sel, Type::I1), (dst, ty)]
        }
        8 => {
            // `movcond` in its compare-and-select shape.
            let dst = b.temp(ty);
            let (x, y, t, f) = (any(r), any(r), any(r), any(r));
            b.emit_raw(
                Opcode::MOVCOND,
                ty,
                Some(dst),
                None,
                &[x, y, t, f],
                None,
                Some(r.pick(&CONDS)),
                0,
            );
            vec![(dst, ty)]
        }
        9 => {
            let op = r.pick(&[Opcode::EXT_S, Opcode::EXT_Z, Opcode::TRUNC]);
            let x = any(r);
            vec![(b.unary(op, ty, x), ty)]
        }
        10 => {
            // Whole-type and narrow-lane both: ARM's `REV16` and x86's 16-bit
            // swap are lanes inside the type, and they lower differently.
            let x = any(r);
            let lane = match r.below(3) {
                0 => 16u64,
                1 => 32,
                _ => u64::from(w),
            };
            if lane > u64::from(w) {
                return vec![(b.unary(Opcode::BSWAP, ty, x), ty)];
            }
            let dst = b.temp(ty);
            b.emit_raw(
                Opcode::BSWAP,
                ty,
                Some(dst),
                None,
                &[x],
                Some(Const::Int(u128::from(lane))),
                None,
                0,
            );
            vec![(dst, ty)]
        }
        11 => {
            let len = 1 + r.below(u64::from(w)) as u32;
            let pos = r.below(u64::from(w - len) + 1) as u32;
            let dst = b.temp(ty);
            let x = any(r);
            b.emit_raw(
                Opcode::EXTRACT,
                ty,
                Some(dst),
                None,
                &[x],
                None,
                None,
                bitfield_aux(pos, len),
            );
            vec![(dst, ty)]
        }
        12 => {
            let len = 1 + r.below(u64::from(w)) as u32;
            let pos = r.below(u64::from(w - len) + 1) as u32;
            let dst = b.temp(ty);
            let (into, what) = (any(r), any(r));
            b.emit_raw(
                Opcode::DEPOSIT,
                ty,
                Some(dst),
                None,
                &[into, what],
                None,
                None,
                bitfield_aux(pos, len),
            );
            vec![(dst, ty)]
        }
        13 => {
            let op = r.pick(&[Opcode::MULU2, Opcode::MULS2]);
            let low = b.temp(ty);
            let high = b.temp(ty);
            let (x, y) = (any(r), any(r));
            b.emit_raw(op, ty, Some(low), Some(high), &[x, y], None, None, 0);
            vec![(low, ty), (high, ty)]
        }
        14 => {
            let op = r.pick(&[Opcode::ROTLC, Opcode::ROTRC]);
            let value = b.temp(ty);
            let carry_out = b.temp(Type::I1);
            let x = any(r);
            // The carry in is one bit by construction, which the verifier
            // insists on and which is what makes the (N+1)-bit rotate one.
            let c = b.imm(Type::I1, Const::Int(u128::from(r.below(2))));
            b.emit_raw(op, ty, Some(value), Some(carry_out), &[x, c], None, None, 0);
            vec![(c, Type::I1), (value, ty), (carry_out, Type::I1)]
        }
        15 => {
            let slot = r.below(u64::from(SLOTS)) as u16;
            vec![(b.get_slot(Type::I64, RegSlot(slot)), Type::I64)]
        }
        16 | 17 => {
            // A load. Mostly inside RAM, and sometimes not, because the fault
            // path is the half of `ROADMAP.md` §9 that is hard.
            let size = r.pick(&WIDTHS);
            let addr = address(b, r, size);
            let mut mem = MemOp::load(size);
            mem.sign = if r.below(2) == 0 {
                Sign::Unsigned
            } else {
                Sign::Signed
            };
            mem.volatile = r.below(2) == 0;
            vec![(b.load(Type::I64, addr, mem), Type::I64)]
        }
        18 => {
            let size = r.pick(&WIDTHS);
            let addr = address(b, r, size);
            let value = any(r);
            let mut mem = MemOp::store(size);
            mem.volatile = r.below(2) == 0;
            b.store(Type::I64, addr, value, mem);
            Vec::new()
        }
        19 => {
            // A destination *narrower* than the operation. Not exotic: it is
            // the shape `setcond` has by construction, and it is the one that
            // needs both of the interpreter's masks rather than one.
            let dst = b.temp(Type::I32);
            let (x, y) = (of_type(r, pool, Type::I64), of_type(r, pool, Type::I64));
            b.emit_raw(
                r.pick(&[Opcode::ADD, Opcode::OR, Opcode::MUL]),
                Type::I64,
                Some(dst),
                None,
                &[x, y],
                None,
                None,
                0,
            );
            vec![(dst, Type::I32)]
        }
        20 => {
            // A barrier, in among the loads, the stores and the faults. It
            // defines nothing, so what it exercises is the *shape* it makes:
            // a region boundary with no call on it, an extra flush the
            // allocator has to have been told about, and `Ctx::committed`
            // written between two replays.
            b.emit_raw(Opcode::FENCE, Type::I64, None, None, &[], None, None, 0);
            Vec::new()
        }
        21 => {
            // A pure helper: zero to four operands of either width, one or
            // two results of any width the backend holds. A call that is no
            // region boundary, so values live across it need a saved
            // register although no flush is anywhere near.
            let n = r.below(5) as usize;
            let args: Vec<Temp> = (0..n)
                .map(|_| {
                    let ty = r.pick(&[Type::I32, Type::I64]);
                    of_type(r, pool, ty)
                })
                .collect();
            let first = r.pick(&[Type::I32, Type::I64]);
            let second = r.pick(&[None, Some(Type::I1), Some(Type::I32), Some(Type::I64)]);
            let (a, b2) = b.call_pure(first, second, MIXER, &args);
            let mut out = vec![(a, first)];
            if let (Some(t), Some(ty)) = (b2, second)
                && ty != Type::I1
            {
                out.push((t, ty));
            }
            out
        }
        _ => {
            // Half of them from the values an immediate operand turns on:
            // sixty-four random bits are never a shift amount in range and
            // almost never fit a sign-extended `imm32`, so without these the
            // constant forms of the lowerings would be reached by the fixed
            // corpus below and by nothing random at all.
            let ty = r.pick(&[Type::I32, Type::I64]);
            let value = if r.below(2) == 0 {
                r.pick(&EDGES)
            } else {
                r.next()
            };
            vec![(b.imm(ty, Const::Int(u128::from(value))), ty)]
        }
    }
}

/// An address temporary: usually a naturally aligned one inside RAM, sometimes
/// misaligned, and sometimes off the end.
fn address(b: &mut BlockBuilder, r: &mut Rng, size: Width) -> Temp {
    let value = match r.below(8) {
        0 => BASE + RAM + r.below(0x1000),
        1 => (BASE + r.below(RAM - 8)) | 1,
        _ => BASE + (r.below(RAM - 8) & !(size.bytes() - 1)),
    };
    b.imm(Type::I64, Const::Int(u128::from(value)))
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_call_map_the_allocator_is_given_matches_what_the_lowerings_emit() {
    // The one input `linear_scan` cannot check for itself. If `calls_out` says
    // an op makes no call and its lowering does, a value in a volatile
    // register is destroyed by the callee and the block computes with
    // whatever the host left there — which no test that does not happen to
    // land that temporary in `r8` will show.
    //
    // So this counts the `call [r14 + disp32]` sequences in the emitted bytes
    // and compares them against what the map claims, on a block whose
    // immediates are chosen so that none of them can spell that sequence by
    // accident.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let x = b.get_slot(Type::I64, RegSlot(1));
    let one = b.imm(Type::I64, Const::Int(1));
    let sum = b.binary(Opcode::ADD, Type::I64, x, one);
    let shifted = b.binary(Opcode::SHL, Type::I64, sum, one);
    let _ = b.unary(Opcode::POPCOUNT, Type::I64, shifted);
    let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + 64)));
    // One load and one store, each of which the backend inlines — so each
    // carries two calls, the fast path's own and the slow path's.
    let value = b.load(Type::I64, addr, MemOp::load(Width::U64));
    // A barrier between them: no call of its own, but a region boundary, so
    // it moves a flush and the count below has to follow.
    b.emit_raw(Opcode::FENCE, Type::I64, None, None, &[], None, None, 0);
    b.store(Type::I64, addr, value, MemOp::store(Width::U64));
    // A pure helper: one call, and no flush ahead of it.
    let _ = b.call_pure(Type::I64, Some(Type::I32), MIXER, &[value, sum]);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(0), sum)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");

    // `41 ff 96 disp32` is `call [r14 + disp32]`, and it is the only call this
    // backend emits.
    fn calls(code: &[u8]) -> usize {
        code.windows(3).filter(|w| *w == [0x41, 0xff, 0x96]).count()
    }
    let mut want = 0usize;
    for inst in block.insts() {
        want += match inst.op {
            Opcode::GET_SLOT | Opcode::CALL_HELPER => 1,
            // An access carries the slow path's call whatever happens, and the
            // inlined probe adds its own — `note_fast_load` for a load,
            // `note_fast_store` for a store — on top of it.
            Opcode::LD | Opcode::ST => 2,
            // A charge and a boundary emit nothing at all: their work is the
            // region's flush, counted below. A fence emits three bytes and no
            // call at all.
            _ => 0,
        };
    }
    want += a_flush_before(&block).iter().filter(|f| **f).count();
    for regs in [Regs::Frame, Regs::Scan] {
        let compiled = super::compile::compile_with(&block, regs).expect("compiles");
        assert_eq!(
            calls(compiled.code()),
            want,
            "the emitted calls and the map disagree under {regs:?}"
        );
    }
}

/// Whether the backend's lowering of `op` calls into the host *after* reading
/// its operands and before writing its results.
///
/// Written out here rather than read off `compile::calls_inside`, and the
/// duplication is the point: `the_call_map_the_allocator_is_given_matches_what_
/// the_lowerings_emit` checks this against the *emitted bytes*, and the test
/// below checks the allocator was given it. A single shared constant would
/// make both of them agree with a wrong answer.
fn a_call_site(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::LD | Opcode::ST | Opcode::GET_SLOT | Opcode::CALL_HELPER
    )
}

/// Where the backend replays a region's deferred bookkeeping, worked out again
/// rather than read off `compile::plan_flushes`.
///
/// Deliberately the *other* formulation: `plan_flushes` carries the region
/// start forward in one pass, and this searches backwards for it per
/// instruction. The two agreeing is evidence; one of them reading the other
/// would not be.
fn a_flush_before(block: &Block) -> Vec<bool> {
    let insts = block.insts();
    let n = insts.len();
    let mut is_target = vec![false; n];
    for inst in insts {
        if inst.op == Opcode::BRCOND && (inst.aux as usize) < n {
            is_target[inst.aux as usize] = true;
        }
    }
    // `Opcode::FENCE` starts a region without being a call site — the one
    // place the two arrays `CallSites` carries come apart for a reason other
    // than a call. See `compile::plan`.
    // A pure helper is the other way round: a call site that is not a
    // region boundary, because the host can observe nothing through it.
    let boundary = |i: usize| {
        is_target[i]
            || (a_call_site(insts[i].op) && insts[i].op != Opcode::CALL_HELPER)
            || insts[i].op == Opcode::FENCE
            || insts[i].op == Opcode::BRCOND
            || insts[i].op.is_terminator()
    };
    (0..n)
        .map(|i| {
            if !boundary(i) {
                return false;
            }
            // The region runs from the previous boundary — inclusive, because
            // a boundary starts the next region at itself — up to here.
            let from = (0..i).rev().find(|j| boundary(*j)).unwrap_or(0);
            (from..i).any(|j| matches!(insts[j].op, Opcode::CHARGE | Opcode::INSN_START))
        })
        .collect()
}

/// Assert the allocator's central invariant over one block.
fn no_volatile_register_spans_a_call(block: &Block) {
    let live = rsemu_ir::Liveness::compute(block);
    let compiled = super::compile::compile_with(block, Regs::Scan).expect("compiles");
    let calls: Vec<bool> = block.insts().iter().map(|i| a_call_site(i.op)).collect();
    let flushes = a_flush_before(block);
    for (temp, lo, hi) in live.intervals() {
        let rsemu_ir::Home::Reg(r) = compiled.home(temp) else {
            continue;
        };
        // Strictly between for a call *inside* an instruction: an operand is
        // read before it and a result is written after it. **Up to and
        // including** for a flush, which runs in the gap ahead of an
        // instruction and therefore before it has read anything — the one
        // asymmetry `ir::CallSites` exists for.
        let inside = ((lo as usize + 1)..(hi as usize)).any(|i| calls[i]);
        let gap = ((lo as usize + 1)..=(hi as usize)).any(|i| flushes.get(i) == Some(&true));
        if inside || gap {
            assert!(
                super::compile::SAVED.contains(&r),
                "{temp} is live across a call in r{r}, which is not callee-saved\n{block}"
            );
        }
        assert!(
            super::compile::SAVED.contains(&r) || super::compile::VOLATILE.contains(&r),
            "{temp} took r{r}, which is not a register the backend hands out"
        );
    }
}

#[test]
fn a_value_read_at_the_instruction_a_flush_runs_ahead_of_needs_a_saved_register() {
    // The shape that separates `CallSites`' two arrays, and the one that would
    // be silently miscompiled if the flush were recorded as a call *inside*
    // the instruction it precedes. `addr` is defined at one instruction and
    // read by the next, and the region's flush runs in the gap between them —
    // before the load has read its address into an argument register. As an
    // `inside` call it would not cross an interval that ends there, so a
    // volatile register would look safe and `flush_thunk` would destroy it.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(2);
    let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + 64)));
    let value = b.load(Type::I64, addr, MemOp::load(Width::U64));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 2,
        live: vec![(RegSlot(0), value)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");

    // Non-vacuity: the load really is the flush point, and `addr` really does
    // end its life there.
    let flushes = a_flush_before(&block);
    assert!(flushes[3], "the load is where the region is replayed");
    let live = rsemu_ir::Liveness::compute(&block);
    let life = live.life(addr).expect("addr is live");
    assert_eq!((life.def, life.last_use), (Some(2), Some(3)));

    no_volatile_register_spans_a_call(&block);
    let compiled = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
    if let rsemu_ir::Home::Reg(r) = compiled.home(addr) {
        assert!(
            super::compile::SAVED.contains(&r),
            "the address took volatile r{r} across the flush"
        );
    }
    assert!(agree(&block, true));
}

/// The plan's events for `block`, under both register policies.
///
/// Both, because the fusion happens in `plan` and `plan` runs once per policy
/// — a policy that somehow reached a different event array would be a
/// different guest, not a differently allocated one.
fn events_of(block: &Block) -> Vec<super::rt::Event> {
    let frame = super::compile::compile_with(block, Regs::Frame).expect("compiles");
    let scan = super::compile::compile_with(block, Regs::Scan).expect("compiles");
    assert_eq!(
        frame.events(),
        scan.events(),
        "the two policies planned different bookkeeping\n{block}"
    );
    // The guest's own events. A range's summary is a description of them
    // rather than one of them, and `summaries_of` is where it is read.
    frame
        .events()
        .iter()
        .copied()
        .filter(|e| !matches!(e, super::rt::Event::Head { .. }))
        .collect()
}

/// How many flush ranges `plan` summarised for `block` under `slots`.
fn events_under(block: &Block, slots: Slots) -> usize {
    super::compile::compile_for(block, Regs::Scan, slots)
        .expect("compiles")
        .events()
        .iter()
        .filter(|e| matches!(e, super::rt::Event::Head { .. }))
        .count()
}

/// The summary `plan` put ahead of each flush range of `block`, in order.
fn summaries_of(block: &Block) -> Vec<super::rt::Event> {
    use super::rt::Event;
    let compiled = super::compile::compile_with(block, Regs::Scan).expect("compiles");
    compiled
        .events()
        .iter()
        .copied()
        .filter(|e| matches!(e, Event::Head { .. }))
        .collect()
}

/// A block of `n` guest instructions, each `insn_start` then `charge(ticks)`.
fn charged(n: u64, ticks: u64) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    let mut at = 0;
    for i in 0..n {
        b.insn_start(InsnStart {
            pc: BASE + i * 4,
            next_pc: BASE + i * 4 + 4,
            ticks: at,
            live: Vec::new(),
        });
        b.charge(ticks);
        at += ticks;
    }
    b.insn_start(InsnStart {
        pc: BASE + n * 4,
        next_pc: BASE + n * 4,
        ticks: at,
        live: Vec::new(),
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn a_charge_is_fused_into_the_boundary_it_follows() {
    use super::rt::Event;

    // Two events per guest instruction is what every frontend in this tree
    // emits, and it is the thing this fuses: the replay walks one event with
    // the count in it instead of two with a discriminant test between them.
    let block = charged(3, 2);
    assert_eq!(
        events_of(&block),
        [
            Event::Boundary {
                mark: 0,
                exit: false,
                ticks: 2
            },
            Event::Boundary {
                mark: 1,
                exit: false,
                ticks: 2
            },
            Event::Boundary {
                mark: 2,
                exit: false,
                ticks: 2
            },
            // The exit boundary: a terminator follows it, so no charge can.
            Event::Boundary {
                mark: 3,
                exit: true,
                ticks: 0
            },
        ],
        "{block}"
    );
    assert!(agree(&block, true), "{block}");
}

#[test]
fn a_flush_range_is_headed_by_what_replaying_all_of_it_charges() {
    use super::rt::Event;

    // Three guest instructions at two ticks each and the exit boundary, in
    // one range. The last boundary a run may leave at is the third, which has
    // four ticks ahead of it, so a host with five to spare is spent at none
    // of them; the last boundary of all is the exit one, with six ahead of it
    // and nothing after.
    let block = charged(3, 2);
    assert_eq!(
        summaries_of(&block),
        [Event::Head {
            need: 5,
            before: 6,
            after: 0,
            count: 4,
            last: 3,
        }],
        "{block}"
    );

    // A `charge(0)` moves no tick and still marks the instruction as having
    // committed, which a summary cannot say, so its range has none and is
    // replayed event by event.
    let block = charged(2, 0);
    assert_eq!(summaries_of(&block), [] as [Event; 0], "{block}");
}

#[test]
fn a_host_with_headroom_is_handed_a_range_whole_and_one_without_is_not() {
    let block = charged(3, 2);
    let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let run = |engine: &mut Engine, allowance: Option<u64>| {
        let mut host = Scratch {
            batched: true,
            allowance,
            ..Scratch::new(true)
        };
        let outcome = engine
            .run(&block, code, &mut host)
            .expect("live")
            .expect("runs");
        (outcome, host)
    };

    // No allowance at all: one call for the whole block, in place of four
    // boundaries and three charges.
    let (outcome, host) = run(&mut engine, None);
    assert_eq!(outcome, Outcome::Exit);
    assert_eq!(host.stretches, 1);
    assert_eq!(
        host.log,
        [
            Event::Charge(6),
            Event::Boundary(BASE + 8),
            Event::Boundary(BASE + 12),
        ],
        "the ticks ahead of the last boundary, then the last two boundaries"
    );
    assert_eq!(host.standing(), (6, [Some(BASE + 8), Some(BASE + 12)], 6));

    // Exactly enough: the third boundary is asked with one tick left.
    let (outcome, host) = run(&mut engine, Some(5));
    assert_eq!(outcome, Outcome::Exit);
    assert_eq!(host.stretches, 1);

    // One short of it: the third boundary is where the block leaves, so the
    // range is walked, and the walk stops where the interpreter stops.
    let (outcome, host) = run(&mut engine, Some(4));
    assert_eq!(outcome, Outcome::Spent { pc: BASE + 8 });
    assert_eq!(host.stretches, 0);
    assert_eq!(host.standing(), (4, [Some(BASE + 4), Some(BASE + 8)], 4));
    let mut oracle = Scratch::within(true, 4);
    assert_eq!(
        Interp::new().run(&block, &mut oracle).expect("runs"),
        outcome
    );
    assert_eq!(oracle.standing(), host.standing());
}

#[test]
fn a_slot_is_read_in_place_unless_the_read_could_publish() {
    // Three reads. The first is ahead of every boundary that binds anything,
    // and the third is of a slot no boundary binds, so neither can be a read
    // that publishes and both are made in place. The second is of a slot the
    // boundary just ahead of it bound to a temporary: the host's copy is
    // stale until that mapping is written out, which is the thunk's job, so
    // that one takes the call — and has to come back with the temporary's
    // value rather than the slot's old one.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let first = b.get_slot(Type::I64, RegSlot(2));
    let one = b.imm(Type::I64, Const::Int(1));
    let bumped = b.binary(Opcode::ADD, Type::I64, first, one);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(5), bumped)],
    });
    b.charge(1);
    let stale = b.get_slot(Type::I64, RegSlot(5));
    let third = b.get_slot(Type::I64, RegSlot(3));
    let sum = b.binary(Opcode::ADD, Type::I64, stale, third);
    b.insn_start(InsnStart {
        pc: BASE + 8,
        next_pc: BASE + 8,
        ticks: 2,
        live: vec![(RegSlot(5), bumped), (RegSlot(6), sum)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");
    assert!(agree(&block, true), "{block}");

    let run = |slots: Slots| {
        let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
        engine.set_slots(slots);
        let code = engine.compile(&block).expect("compiles");
        let mut host = Scratch {
            planned: slots == Slots::InPlace,
            ..Scratch::new(true)
        };
        let outcome = engine
            .run(&block, code, &mut host)
            .expect("live")
            .expect("runs");
        assert_eq!(outcome, Outcome::Exit);
        host
    };
    let called = run(Slots::Called);
    let in_place = run(Slots::InPlace);
    assert_eq!(called.reads, 3, "every read is a call");
    assert_eq!(in_place.reads, 1, "only the read that could publish");
    // And it is fewer replays as well as fewer calls: called, the first read
    // is a place the bookkeeping pending ahead of it has to be delivered at;
    // in place it is not, and that boundary rides with the next one.
    assert!(
        events_under(&block, Slots::InPlace) < events_under(&block, Slots::Called),
        "{block}"
    );
    assert_eq!(called.slots, in_place.slots);
    // Slot 2 is seeded with 2 * 0x1111 + 7 and slot 3 with 3 * 0x1111 + 7.
    let bumped = 2 * 0x1111 + 7 + 1;
    assert_eq!(in_place.slots[&5], bumped);
    assert_eq!(in_place.slots[&6], bumped + 3 * 0x1111 + 7);
}

/// Compile `block` for a host that lets an exit store `slots` of its slots,
/// run it against one that does, and hand back the host and how many slots
/// the code stores for itself.
fn run_storing(block: &Block, slots: u32) -> (Scratch, u32) {
    let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
    engine.set_slots(Slots::InPlace);
    engine.set_exits(Exits::Stored { slots });
    let code = engine.compile(block).expect("compiles");
    let stores =
        super::compile::compile_under(block, Regs::Scan, Slots::InPlace, Exits::Stored { slots })
            .expect("compiles")
            .stores_slots();
    let mut host = Scratch {
        planned: true,
        stored: true,
        ..Scratch::new(true)
    };
    engine
        .run(block, code, &mut host)
        .expect("live")
        .expect("runs");
    (host, stores)
}

/// The same block against the interpreter, for the slots it should end with.
fn interpreted(block: &Block) -> Scratch {
    let mut host = Scratch::new(true);
    Interp::new().run(block, &mut host).expect("runs");
    host
}

#[test]
fn an_exit_stores_its_own_boundary_and_the_run_time_publishes_nothing() {
    // Two guest instructions, two registers written, one exit. Published
    // through the call that exit is two `write_slot`s; stored by the block it
    // is none, and the array holds the same two values.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let first = b.get_slot(Type::I64, RegSlot(2));
    let one = b.imm(Type::I64, Const::Int(1));
    let bumped = b.binary(Opcode::ADD, Type::I64, first, one);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(5), bumped)],
    });
    b.charge(1);
    let twice = b.binary(Opcode::ADD, Type::I64, bumped, bumped);
    b.insn_start(InsnStart {
        pc: BASE + 8,
        next_pc: BASE + 8,
        ticks: 2,
        live: vec![(RegSlot(5), bumped), (RegSlot(6), twice)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");
    assert!(agree(&block, true), "{block}");

    let oracle = interpreted(&block);
    assert_eq!(oracle.published().len(), 2, "the call publishes both");

    let (host, stores) = run_storing(&block, u32::from(MIRROR));
    assert_eq!(stores, 7, "slots 5 and 6, so seven from zero");
    assert_eq!(host.published(), [], "nothing was left for the run-time");
    assert_eq!(host.mirror, oracle.mirror);
    let bumped = 2 * 0x1111 + 7 + 1;
    assert_eq!(host.mirror[5], bumped);
    assert_eq!(host.mirror[6], 2 * bumped);
    // The boundaries and the ticks are the flush's, and that did not move.
    assert_eq!(host.standing(), oracle.standing());
}

#[test]
fn an_exit_naming_a_slot_the_host_did_not_cover_publishes_through_the_call() {
    // The same shape with the host's promise stopping at slot 6: the exit
    // names slot 6, so none of it is stored by the block — a boundary is
    // published whole or not at all, because the run-time's publish is one
    // flag and has no way to be told *which* of a mapping is still owed.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let five = b.imm(Type::I64, Const::Int(55));
    let six = b.imm(Type::I64, Const::Int(66));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 4,
        ticks: 1,
        live: vec![(RegSlot(5), five), (RegSlot(6), six)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");

    let oracle = interpreted(&block);
    let (short, stores) = run_storing(&block, 6);
    assert_eq!(stores, 0, "slot 6 is past a promise of six slots");
    assert_eq!(short.published(), oracle.published());
    assert_eq!(short.mirror, oracle.mirror);

    // One slot more and the whole boundary is the block's.
    let (enough, stores) = run_storing(&block, 7);
    assert_eq!(stores, 7);
    assert_eq!(enough.published(), []);
    assert_eq!(enough.mirror, oracle.mirror);
}

#[test]
fn an_exit_a_branch_lands_on_publishes_through_the_call() {
    // The condition that is not about the host. A `brcond` lands *after* the
    // flush at its target, so a run that arrives at this terminator by the
    // branch never replayed the boundary in the terminator's own range — its
    // pending boundary is the first one, which binds slot 5 to `early`. An
    // exit that stored the range's boundary regardless would write `late`
    // there, a value the taken path never computed a meaning for.
    for take in [false, true] {
        let mut b = BlockBuilder::new(BASE, 0);
        let early = b.imm(Type::I64, Const::Int(0x1111));
        let late = b.imm(Type::I64, Const::Int(0x2222));
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: vec![(RegSlot(5), early)],
        });
        b.charge(1);
        // `x < x` never holds; `x == x` always does.
        let cond = if take { Cond::Eq } else { Cond::LtU };
        let sel = b.setcond(cond, Type::I64, early, early);
        let over = b.emit_raw(Opcode::BRCOND, Type::I64, None, None, &[sel], None, None, 0);
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 4,
            ticks: 1,
            live: vec![(RegSlot(5), late)],
        });
        // The branch lands on the terminator itself.
        b.patch_aux(over, b.next_index() as u32);
        b.exit_tb();
        let block = b.finish();
        verify(&block).expect("well formed");

        // Non-vacuity: the branch really does target the terminator, and the
        // terminator really does have a boundary in its own range.
        let insts = block.insts();
        let brcond = insts
            .iter()
            .position(|i| i.op == Opcode::BRCOND)
            .expect("a branch");
        assert_eq!(insts[insts[brcond].aux as usize].op, Opcode::EXIT_TB);

        assert!(agree(&block, true), "{block}");
        let oracle = interpreted(&block);
        assert_eq!(
            oracle.mirror[5],
            if take { 0x1111 } else { 0x2222 },
            "the two paths leave different values, or this shows nothing"
        );
        let (host, stores) = run_storing(&block, u32::from(MIRROR));
        assert_eq!(stores, 0, "a terminator a branch lands on stores nothing");
        assert_eq!(host.mirror, oracle.mirror, "take = {take}\n{block}");
        assert_eq!(host.published(), oracle.published());
    }
}

#[test]
fn code_that_stores_a_slot_is_not_run_against_a_host_that_cannot_take_it() {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let value = b.imm(Type::I64, Const::Int(9));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 4,
        ticks: 1,
        live: vec![(RegSlot(7), value)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");

    let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
    engine.set_exits(Exits::Stored { slots: 8 });
    let code = engine.compile(&block).expect("compiles");

    // No promise at all, and a promise that stops short of slot 7: neither is
    // a host this code may write into, and both are answered the way stale
    // code is — the caller interprets the block.
    assert!(
        engine.run(&block, code, &mut Scratch::new(true)).is_none(),
        "no store plan"
    );
    struct Short(Scratch);
    impl IrHost for Short {
        fn read_slot(&mut self, slot: RegSlot) -> u128 {
            self.0.read_slot(slot)
        }
        fn write_slot(&mut self, slot: RegSlot, value: u128) {
            self.0.write_slot(slot, value);
        }
        fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
            self.0.load(mem, addr)
        }
        fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
            self.0.store(mem, addr, value)
        }
        fn charge(&mut self, ticks: u64) {
            self.0.charge(ticks);
        }
        fn insn_start(&mut self, mark: &InsnStart) {
            self.0.insn_start(mark);
        }
    }
    impl FastMem for Short {
        fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
            Some(SlotStorePlan {
                base: self.0.mirror.as_mut_ptr(),
                len: 7,
            })
        }
    }
    let mut short = Short(Scratch::new(true));
    assert!(engine.run(&block, code, &mut short).is_none(), "too short");
    assert_eq!(short.0.mirror[7], 7 * 0x1111 + 7, "and nothing was written");

    // A host that published its slots for reading out of one array and for
    // writing into another is not one either: the block has one pointer.
    struct Split(Scratch, Vec<u64>);
    impl IrHost for Split {
        fn read_slot(&mut self, slot: RegSlot) -> u128 {
            self.0.read_slot(slot)
        }
        fn write_slot(&mut self, slot: RegSlot, value: u128) {
            self.0.write_slot(slot, value);
        }
        fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
            self.0.load(mem, addr)
        }
        fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
            self.0.store(mem, addr, value)
        }
        fn charge(&mut self, ticks: u64) {
            self.0.charge(ticks);
        }
        fn insn_start(&mut self, mark: &InsnStart) {
            self.0.insn_start(mark);
        }
    }
    impl FastMem for Split {
        fn slot_plan(&mut self) -> Option<SlotPlan> {
            Some(SlotPlan {
                base: self.0.mirror.as_ptr(),
            })
        }
        fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
            Some(SlotStorePlan {
                base: self.1.as_mut_ptr(),
                len: self.1.len(),
            })
        }
    }
    let mut split = Split(Scratch::new(true), vec![0; usize::from(MIRROR)]);
    assert!(engine.run(&block, code, &mut split).is_none(), "two arrays");
    assert_eq!(split.1[7], 0, "and nothing was written");

    // And one that covers it is.
    let mut host = Scratch {
        stored: true,
        ..Scratch::new(true)
    };
    assert_eq!(
        engine
            .run(&block, code, &mut host)
            .expect("entered")
            .expect("runs"),
        Outcome::Exit
    );
    assert_eq!(host.mirror[7], 9);
    assert_eq!(host.published(), []);
}

#[test]
fn a_charge_of_zero_is_never_fused_because_the_call_still_happens() {
    use super::rt::Event;

    // `IrHost::charge` is called once per `Opcode::CHARGE` with that opcode's
    // own immediate — the count is hashed output and not a budget (`ir`'s
    // module docs, decision 2) — so a host counting calls must see the same
    // number of them. Zero in the boundary's slot means *no fused charge*, so
    // a `charge(0)` cannot be encoded there and stays an event of its own.
    // Fusing it would be invisible in every tick comparison in this file and
    // visible to a host that counts.
    let block = charged(2, 0);
    assert_eq!(
        events_of(&block),
        [
            Event::Boundary {
                mark: 0,
                exit: false,
                ticks: 0
            },
            Event::Charge(0),
            Event::Boundary {
                mark: 1,
                exit: false,
                ticks: 0
            },
            Event::Charge(0),
            Event::Boundary {
                mark: 2,
                exit: true,
                ticks: 0
            },
        ],
        "{block}"
    );
    // And the calls themselves, against the oracle. `Scratch::charge` logs
    // every one, so this is the assertion the event array above cannot make.
    assert!(agree(&block, true), "{block}");
    assert!(agree_within(&block, true, 0), "{block}");
}

#[test]
fn a_second_charge_for_one_guest_instruction_stays_a_second_call() {
    use super::rt::Event;

    // A frontend is free to emit two charges for one guest instruction, and
    // `IrHost::charge` is then called twice, in order, with each immediate.
    // Only the first has a slot to be fused into; the second must not
    // overwrite it and must not be added to it.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(3);
    b.charge(5);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 4,
        ticks: 8,
        live: Vec::new(),
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");
    assert_eq!(
        events_of(&block),
        [
            Event::Boundary {
                mark: 0,
                exit: false,
                ticks: 3
            },
            Event::Charge(5),
            Event::Boundary {
                mark: 1,
                exit: true,
                ticks: 0
            },
        ],
        "{block}"
    );
    assert!(agree(&block, true), "{block}");

    let mut host = Scratch::new(true);
    let mut interp = Interp::new();
    interp.run(&block, &mut host).expect("runs");
    assert_eq!(interp.ticks(), 8);
}

#[test]
fn a_charge_a_branch_can_arrive_at_is_not_fused_into_a_boundary_before_it() {
    use super::rt::Event;

    // The condition that is not about the two events being adjacent. A
    // `brcond` targeting the charge makes it the top of a region, so the
    // fall-through replays the boundary at the branch and the charge is
    // replayed by the flush at the *target* — by both paths. Fusing across
    // that flush point would charge the taken path for a boundary it never
    // reached and replay the boundary twice on the fall-through.
    for take in [false, true] {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        // `x < x` never holds; `x == x` always does.
        let x = b.imm(Type::I64, Const::Int(3));
        let cond = if take { Cond::Eq } else { Cond::LtU };
        let sel = b.setcond(cond, Type::I64, x, x);
        let over = b.emit_raw(Opcode::BRCOND, Type::I64, None, None, &[sel], None, None, 0);
        b.charge(7);
        // The branch lands on the charge itself, which is the shape the
        // `events.len() > region` condition exists for.
        b.patch_aux(over, b.next_index() as u32);
        b.charge(4);
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 4,
            ticks: 11,
            live: vec![(RegSlot(0), x)],
        });
        b.exit_tb();
        let block = b.finish();
        verify(&block).expect("well formed");

        // Non-vacuity: the branch really does target the charge.
        let insts = block.insts();
        let brcond = insts
            .iter()
            .position(|i| i.op == Opcode::BRCOND)
            .expect("a branch");
        assert_eq!(insts[insts[brcond].aux as usize].op, Opcode::CHARGE);

        assert_eq!(
            events_of(&block),
            [
                Event::Boundary {
                    mark: 0,
                    exit: false,
                    ticks: 0
                },
                Event::Charge(7),
                Event::Charge(4),
                Event::Boundary {
                    mark: 1,
                    exit: true,
                    ticks: 0
                },
            ],
            "{block}"
        );
        assert!(agree(&block, true), "{block}");

        let mut host = Scratch::new(true);
        let mut interp = Interp::new();
        interp.run(&block, &mut host).expect("runs");
        assert_eq!(interp.ticks(), if take { 4 } else { 11 });
    }
}

#[test]
fn a_boundary_that_stops_the_block_does_not_charge_its_own_fused_ticks() {
    // Where the fused charge has to be applied *after* the `spent` return and
    // not before it. The allowance runs out at the second boundary, which the
    // block leaves at — and the guest instruction that boundary opens has not
    // run, so its charge is part of what is unwound. Applying the fused count
    // first would leave the compiled engine `ticks` ahead of the interpreter
    // at the one boundary the two have to agree about, and `ROADMAP.md` §0's
    // identical state hash across engines would stop holding for every core
    // that admits a block it is not sure fits.
    //
    // Every allowance from nothing to more than the block spends, so the stop
    // lands on each boundary in turn and then on none of them.
    let block = charged(4, 3);
    for allowance in 0..16 {
        assert!(agree_within(&block, true, allowance), "{block}");
    }
    // Non-vacuity: an allowance in the middle really does stop the run.
    let mut host = Scratch::within(true, 5);
    assert!(matches!(
        Interp::new().run(&block, &mut host),
        Ok(rsemu_ir::Outcome::Spent { .. })
    ));
    // and the ticks charged at that stop are the instructions that *ran*: two
    // boundaries' worth at three each, and nothing for the third.
    assert_eq!(host.ticks, 6);
}

#[test]
fn a_charge_a_branch_jumps_over_is_never_charged() {
    // The reason a `brcond` is a region boundary. The skipped range holds a
    // charge and a boundary, and the flush at the branch target replays the
    // range the *fall-through* executed — so a taken branch must arrive after
    // that flush, with nothing of its own pending. Getting this wrong charges
    // ticks for a guest instruction that did not run, which `ROADMAP.md` §0
    // makes a state-hash divergence.
    for take in [false, true] {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        b.charge(5);
        // `x < x` never holds; `x == x` always does.
        let x = b.imm(Type::I64, Const::Int(3));
        let cond = if take { Cond::Eq } else { Cond::LtU };
        let sel = b.setcond(cond, Type::I64, x, x);
        let over = b.emit_raw(Opcode::BRCOND, Type::I64, None, None, &[sel], None, None, 0);
        // The skipped range: a whole guest instruction's worth of bookkeeping.
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 8,
            ticks: 5,
            live: Vec::new(),
        });
        b.charge(9);
        b.patch_aux(over, b.next_index() as u32);
        b.insn_start(InsnStart {
            pc: BASE + 8,
            next_pc: BASE + 12,
            ticks: if take { 5 } else { 14 },
            live: vec![(RegSlot(0), x)],
        });
        b.charge(1);
        b.exit_tb();
        let block = b.finish();
        verify(&block).expect("well formed");
        assert!(agree(&block, true), "{block}");

        // and the number itself, so the assertion is not only "both engines
        // agree" but "they agree on the right answer".
        let mut host = Scratch::new(true);
        let mut interp = Interp::new();
        interp.run(&block, &mut host).expect("runs");
        assert_eq!(interp.ticks(), if take { 6 } else { 15 });
    }
}

#[test]
fn a_malformed_charge_or_boundary_is_refused_rather_than_replayed_wrong() {
    // The two shapes the deferred bookkeeping cannot represent. `plan` refuses
    // them rather than defaulting, because `ir::Interp` reports each as an
    // **error** — so a compiled block that charged zero, or that skipped a
    // boundary it could not resolve, would be a different answer rather than a
    // slower one. Nothing else in this file builds either shape: the builder's
    // `charge` and `insn_start` cannot, and the generator uses them.
    let mut b = BlockBuilder::new(BASE, 0);
    b.emit_raw(Opcode::CHARGE, Type::I64, None, None, &[], None, None, 0);
    b.exit_tb();
    let no_count = b.finish();

    let mut b = BlockBuilder::new(BASE, 0);
    b.emit_raw(
        Opcode::INSN_START,
        Type::I64,
        None,
        None,
        &[],
        None,
        None,
        7,
    );
    b.exit_tb();
    let no_record = b.finish();

    for (what, block) in [
        ("a charge with no count", &no_count),
        ("a boundary marker with no record", &no_record),
    ] {
        for regs in [Regs::Frame, Regs::Scan] {
            assert!(
                matches!(
                    super::compile::compile_with(block, regs),
                    Err(super::compile::Refusal::Shape(_))
                ),
                "{what} compiled under {regs:?}"
            );
        }
        // and the interpreter, which is where a refused block goes, really
        // does call it an error rather than running it.
        let mut host = Scratch::new(true);
        Interp::new().run(block, &mut host).expect_err(what);
    }
}

#[test]
fn a_slot_number_wider_than_a_byte_reaches_the_host_intact() {
    // The generator's slot space is eight wide, so nothing else in this file
    // can tell a slot number masked to sixteen bits from one masked to eight —
    // and generated code carries that number to the thunk as an immediate it
    // has to narrow *somewhere*.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let wide = b.get_slot(Type::I64, RegSlot(0x1234));
    let narrow = b.get_slot(Type::I64, RegSlot(0x34));
    let sum = b.binary(Opcode::SUB, Type::I64, wide, narrow);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(0), sum), (RegSlot(1), wide)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");
    // Non-vacuity: the two slots really do answer differently, so a backend
    // that truncated `0x1234` to `0x34` would read the wrong one.
    let mut host = Scratch::new(true);
    assert_ne!(
        host.read_slot(RegSlot(0x1234)),
        host.read_slot(RegSlot(0x34))
    );
    assert!(agree(&block, true));
}

#[test]
fn a_fault_reports_the_ticks_that_were_charged_not_the_column_the_frontend_wrote() {
    // `ir`'s "Known gaps" records that nothing checks `InsnStart::ticks`
    // against the charges before it, and `Interp` answers a fault with what it
    // **charged**. Every block this file's generator builds has an honest
    // column, so the two are indistinguishable there; this one lies, and both
    // engines have to be wrong in the same way.
    let mut b = BlockBuilder::new(BASE, 0);
    let x = b.imm(Type::I64, Const::Int(0x1234_5678));
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        // The lie: nothing has been charged yet.
        ticks: 0x9999,
        live: vec![(RegSlot(0), x)],
    });
    b.charge(2);
    let a = b.imm(Type::I64, Const::Int(u128::from(BASE + RAM + 0x800)));
    let _ = b.load(Type::I64, a, MemOp::load(Width::U64));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 0x9999,
        live: vec![(RegSlot(0), x)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");
    assert!(agree(&block, true));

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(true);
    let out = engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("no error");
    let Outcome::Fault(fault) = out else {
        panic!("that address is off the end of RAM: {out:?}");
    };
    // Zero, because the boundary came before the charge — not `0x9999`.
    assert_eq!(fault.retired_ticks, 0);
    assert_eq!(fault.charged_ticks, 2);
}

#[test]
fn a_guest_instructions_bookkeeping_costs_no_code_at_all() {
    // The non-vacuity assertion for the whole deferral: a boundary and a
    // charge used to be nineteen instructions and two calls, and are now
    // nothing. So a region's code size must not depend on how many guest
    // instructions are in it — which is a property no differential can show,
    // because a backend that emitted all nineteen again would still be right.
    fn bytes(insns: u64) -> usize {
        let mut b = BlockBuilder::new(BASE, 0);
        for i in 0..insns {
            b.insn_start(InsnStart {
                pc: BASE + i * 4,
                next_pc: BASE + (i + 1) * 4,
                ticks: i,
                live: Vec::new(),
            });
            b.charge(1);
        }
        b.exit_tb();
        let block = b.finish();
        super::compile::compile_with(&block, Regs::Scan)
            .expect("compiles")
            .code()
            .len()
    }
    let one = bytes(1);
    assert_eq!(one, bytes(8));
    assert_eq!(one, bytes(64));
}

#[test]
fn no_value_that_outlives_a_call_is_left_where_a_call_can_destroy_it() {
    // The allocator's central invariant, checked structurally, because it is
    // exactly the one a differential cannot be relied on to show: whether a
    // value in `r10` survives `IrHost::charge` depends on what the compiler
    // did to `charge`, not on what this backend did. A run that happens to
    // pass is not evidence.
    for seed in 0..200u64 {
        no_volatile_register_spans_a_call(&random_block(seed ^ 0x5eed, 20));
    }
}

#[test]
fn a_block_with_more_live_values_than_registers_still_agrees() {
    // Seven host registers against blocks that keep dozens of values alive:
    // this is where the spill path, the steal heuristic and both banks
    // running dry are actually exercised. The shorter corpus above almost
    // never runs out.
    let mut spilled = 0usize;
    let mut total = 0usize;
    for seed in 0..120u64 {
        let block = random_block(seed ^ 0x0fu64, 40);
        assert!(agree(&block, true));
        let compiled = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
        for t in 0..block.temp_count() {
            total += 1;
            if compiled.home(Temp(t as u32)) == rsemu_ir::Home::Frame {
                spilled += 1;
            }
        }
    }
    assert!(
        spilled * 4 > total,
        "only {spilled} of {total} temporaries spilled; the pressure is not real"
    );
}

#[test]
fn a_value_read_before_it_is_assigned_is_refused_rather_than_answered() {
    // `verify` rejects this block, `compile` is public and `Dispatcher` does
    // not verify — so the backend has to answer, and it used to answer *the
    // frame's zero*, which is what the interpreter answers too. It cannot any
    // more: `rt::Engine::run` keeps one temporary frame across blocks and does
    // not clear it, so the slot holds whatever the last block to use that
    // temporary number left in it, and the two engines would end a quantum
    // with different guest state. `Compiler::new` therefore refuses the shape,
    // which puts the block on the interpreter and makes them agree again.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let later = b.temp(Type::I64);
    let seen = b.binary(Opcode::ADD, Type::I64, later, later);
    // Assign it afterwards, so it is a temporary with a definition that comes
    // too late rather than one with none at all.
    let seven = b.imm(Type::I64, Const::Int(7));
    b.emit_raw(
        Opcode::MOV,
        Type::I64,
        Some(later),
        None,
        &[seven],
        None,
        None,
        0,
    );
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(0), seen), (RegSlot(1), later)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect_err("the verifier is the first answer to this shape");

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    assert!(
        matches!(engine.compile(&block), Err(super::Refusal::Shape(_))),
        "{block}"
    );
}

#[test]
fn a_temporary_the_block_never_allocated_is_refused_rather_than_indexed() {
    // The other half of the same check, and the one with teeth: a frame slot
    // is reached with `temp.index() * 8` off `r12`, and the frame is only as
    // long as the block's own temporary count — so an operand naming a
    // temporary the block never allocated is a read past the end of the
    // engine's buffer. `verify` rejects it; `Dispatcher` does not verify.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let real = b.imm(Type::I64, Const::Int(1));
    let past_the_end = Temp(9999);
    let sum = b.binary(Opcode::ADD, Type::I64, real, past_the_end);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(0), sum)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect_err("the verifier is the first answer to this shape");

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    assert!(
        matches!(engine.compile(&block), Err(super::Refusal::Shape(_))),
        "{block}"
    );
}

#[test]
fn a_frame_slot_an_earlier_block_wrote_reaches_no_later_one() {
    // The property the refusal above protects, from the other end. Run a block
    // that leaves a distinctive value in every frame slot it touches, then run
    // a second block over the *same* engine, and require it to produce exactly
    // what a fresh engine produces. Without this, "the frame is not cleared
    // between blocks" is a claim with nothing behind it; with it, a backend
    // that read an unassigned slot would be a `jit` run and a `jit-host` run
    // ending a quantum with different guest state, which is what
    // `tests/x86_engines.rs` asserts cannot happen.
    let filler = {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        b.charge(1);
        let seed = b.imm(Type::I64, Const::Int(u128::from(POISON)));
        let mut last = seed;
        for _ in 0..64 {
            last = b.binary(Opcode::XOR, Type::I64, last, seed);
            last = b.unary(Opcode::NOT, Type::I64, last);
        }
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 8,
            ticks: 1,
            live: vec![(RegSlot(0), last)],
        });
        b.exit_tb();
        b.finish()
    };

    let mut checked = 0;
    for seed in 0..40u64 {
        let subject = random_block(seed, 12);

        let mut dirty = Engine::with_capacity(1 << 18).expect("a code buffer");
        dirty.set_regs(Regs::Frame);
        let Ok(code) = dirty.compile(&filler) else {
            panic!("the filler must compile");
        };
        let mut waste = Scratch::new(true);
        let _ = dirty.run(&filler, code, &mut waste).expect("live");
        let Ok(code) = dirty.compile(&subject) else {
            continue;
        };
        let mut after = Scratch::new(true);
        let dirty_outcome = dirty.run(&subject, code, &mut after).expect("live");

        let mut fresh = Engine::with_capacity(1 << 18).expect("a code buffer");
        fresh.set_regs(Regs::Frame);
        let code = fresh
            .compile(&subject)
            .expect("the same block compiles twice");
        let mut clean = Scratch::new(true);
        let fresh_outcome = fresh.run(&subject, code, &mut clean).expect("live");

        match (&dirty_outcome, &fresh_outcome) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "seed {seed}\n{subject}"),
            (Err(a), Err(b)) => assert_eq!(
                alloc::format!("{a}"),
                alloc::format!("{b}"),
                "seed {seed}\n{subject}"
            ),
            _ => panic!("the frame's leftovers decided whether it failed\n{subject}"),
        }
        assert_eq!(after.slots, clean.slots, "seed {seed}\n{subject}");
        assert_eq!(after.ticks, clean.ticks, "seed {seed}\n{subject}");
        assert_eq!(after.log, clean.log, "seed {seed}\n{subject}");
        assert_eq!(after.bytes(), clean.bytes(), "seed {seed}\n{subject}");
        assert_eq!(dirty.ticks(), fresh.ticks(), "seed {seed}");
        assert_eq!(dirty.boundaries(), fresh.boundaries(), "seed {seed}");
        assert_eq!(dirty.mark(), fresh.mark(), "seed {seed}");
        checked += 1;
    }
    assert!(checked > 20, "only {checked} blocks of the corpus compiled");
}

#[test]
fn the_allocator_actually_places_values_in_registers() {
    // Non-vacuity, and it is the assertion the rest of this file rests on: the
    // differential compares the temporaries `temp_value` hands back, so a
    // corpus where the allocator quietly gave up would still pass every other
    // test in here while measuring nothing.
    let mut in_regs = 0usize;
    let mut total = 0usize;
    let mut written_through = 0usize;
    for seed in 0..200u64 {
        let block = random_block(seed, 12);
        let compiled = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
        in_regs += compiled.in_registers();
        total += block.temp_count();
        written_through += (0..block.temp_count())
            .filter(|t| compiled.frame_backed(Temp(*t as u32)))
            .count();
    }
    assert!(
        in_regs * 3 > total,
        "only {in_regs} of {total} temporaries got a register"
    );
    // and some of them still reach the frame, because a boundary names them:
    // if none did, the precise-state assertion above would be vacuous too.
    assert!(written_through > 0 && written_through < total);

    // The control really is the control.
    for seed in 0..20u64 {
        let block = random_block(seed, 12);
        let compiled = super::compile::compile_with(&block, Regs::Frame).expect("compiles");
        assert_eq!(compiled.in_registers(), 0);
    }
}

/// `call [r14 + disp32]`, the only call this backend emits.
const CALL_VT: [u8; 3] = [0x41, 0xff, 0x96];

/// `mfence`, as *Intel SDM* volume 2B encodes it.
const MFENCE: [u8; 3] = [0x0f, 0xae, 0xf0];

/// How many `mfence`s `code` contains.
///
/// A window scan, which is what every other byte-level assertion in this file
/// does. The three bytes cannot appear inside another instruction the blocks
/// below produce: the only immediates in them are the addresses and constants
/// written here, and none of them spells `0f ae f0`.
fn fences(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == MFENCE).count()
}

/// A block whose only unusual member is `fence`, with a store before it and a
/// load after it — the store-buffer shape, which is the one a barrier exists
/// to constrain.
fn a_block_with_a_barrier(fence: bool) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let mine = b.imm(Type::I64, Const::Int(u128::from(BASE + 0x40)));
    let theirs = b.imm(Type::I64, Const::Int(u128::from(BASE + 0x1040)));
    let one = b.imm(Type::I64, Const::Int(1));
    b.store(Type::I64, mine, one, MemOp::store(Width::U32));
    if fence {
        b.emit_raw(Opcode::FENCE, Type::I64, None, None, &[], None, None, 0);
    }
    let seen = b.load(Type::I64, theirs, MemOp::load(Width::U32));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: vec![(RegSlot(0), seen)],
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn a_guest_barrier_is_compiled_rather_than_refused() {
    // The regression this test exists for is a *refusal*: `Opcode::FENCE` was
    // outside the compiled subset, so a block containing one went back to the
    // interpreter whole — and `cpu::arm::a64::lift` refused to emit one at all
    // rather than produce a block that could never be compiled.
    let with = a_block_with_a_barrier(true);
    verify(&with).expect("a block with a fence is well formed");
    assert!(
        super::compile::compiles(Opcode::FENCE),
        "the backend still refuses a fence"
    );
    // Both inline policies: a fence has nothing to do with the TLB, and a
    // lowering that only worked when every access took the call would be a
    // lowering that had not met the register allocator.
    for inline in [false, true] {
        assert!(
            agree(&with, inline),
            "a block with a fence did not compile (inline: {inline})"
        );
    }

    // And it is an `mfence` — exactly one, where the fence is.
    for regs in [Regs::Frame, Regs::Scan] {
        let code = super::compile::compile_with(&with, regs).expect("compiles");
        assert_eq!(
            fences(code.code()),
            1,
            "one guest fence is one mfence under {regs:?}"
        );
        // The control. Without it, a backend that emitted a barrier for every
        // *store* would pass the line above and be indistinguishable from one
        // that lowered the fence.
        let without =
            super::compile::compile_with(&a_block_with_a_barrier(false), regs).expect("compiles");
        assert_eq!(
            fences(without.code()),
            0,
            "nothing but a guest fence emits an mfence under {regs:?}"
        );
    }
}

#[test]
fn a_barrier_is_ordered_against_the_bookkeeping_it_follows() {
    // What a fence being a *region* boundary buys, asserted on the bytes.
    //
    // `Ctx::committed` is written by the fence's own lowering and rewritten by
    // the replay of every `insn_start` a flush carries. `Interp` runs the
    // boundary first and the fence second, so a backend that emitted the fence
    // ahead of the flush would leave the flag clear where the interpreter
    // leaves it set — and a `Retry` fault later in the same guest instruction
    // would then be reported restartable when the oracle says it is not.
    //
    // The block is the shape that shows it: a boundary, *no* charge (a charge
    // would set the flag too and hide the question), a fence, then an access
    // that faults.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + RAM + 8)));
    b.emit_raw(Opcode::FENCE, Type::I64, None, None, &[], None, None, 0);
    let bad = b.load(Type::I64, addr, MemOp::load(Width::U32));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 0,
        live: vec![(RegSlot(0), bad)],
    });
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("well formed");

    // The load is off the end of RAM, so both engines fault — and the fault
    // carries `restartable`, which is `committed` seen from the outside.
    // `agree` compares the outcome whole, this one included.
    for inline in [false, true] {
        assert!(agree(&block, inline), "the faulting block did not compile");
    }

    // And the ordering that makes it so: the flush call comes first, the
    // `mfence` after it. The call is the only one the backend emits.
    let code = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
    let bytes = code.code();
    let first_call = bytes
        .windows(3)
        .position(|w| w == CALL_VT)
        .expect("the boundary is replayed by a flush");
    let fence_at = bytes
        .windows(3)
        .position(|w| w == MFENCE)
        .expect("the barrier is an mfence");
    assert!(
        first_call < fence_at,
        "the fence was emitted ahead of the flush that replays the boundary before it"
    );
}

#[test]
fn a_helper_that_is_not_pure_is_refused_and_a_failing_one_ends_the_run_in_its_error() {
    let block = |aux: u32| {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        let x = b.imm(Type::I64, Const::Int(5));
        let dst = b.temp(Type::I64);
        b.emit_raw(
            Opcode::CALL_HELPER,
            Type::I64,
            Some(dst),
            None,
            &[x],
            None,
            None,
            aux,
        );
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 4,
            ticks: 0,
            live: vec![(RegSlot(0), dst)],
        });
        b.exit_tb();
        b.finish()
    };
    assert!(matches!(
        super::compile::compile(&block(MIXER)),
        Err(super::Refusal::Shape(_))
    ));
    // A failing helper ends the run in its error on both engines. Only the
    // error is compared: the bookkeeping a run that failed had made is not
    // a state anybody resumes from, and the backend defers it past the call.
    let failing = block(FAILING | rsemu_ir::HELPER_PURE);
    let want = Interp::new()
        .run(&failing, &mut Scratch::new(false))
        .expect_err("the interpreter fails");
    let mut engine = Engine::with_capacity(1 << 18).expect("a code buffer");
    let code = engine.compile(&failing).expect("a pure helper compiles");
    let got = engine
        .run(&failing, code, &mut Scratch::new(false))
        .expect("the code was compiled in this generation")
        .expect_err("the compiled block fails");
    assert_eq!(alloc::format!("{want}"), alloc::format!("{got}"));
    let mixing = block(MIXER | rsemu_ir::HELPER_PURE);
    assert!(agree(&mixing, true));
}

#[test]
fn a_thousand_random_blocks_agree_with_the_interpreter() {
    let mut compiled = 0;
    let mut fenced = 0;
    let mut storing = 0;
    for seed in 0..1000u64 {
        let block = random_block(seed, 6 + (seed % 11) as usize);
        if block.insts().iter().any(|i| i.op == Opcode::FENCE) {
            fenced += 1;
        }
        if agree(&block, true) {
            compiled += 1;
        }
        let stores = super::compile::compile_under(
            &block,
            Regs::Scan,
            Slots::InPlace,
            Exits::Stored {
                slots: u32::from(MIRROR),
            },
        )
        .is_ok_and(|c| c.stores_slots() != 0);
        if stores {
            storing += 1;
        }
    }
    assert_eq!(
        compiled, 1000,
        "every generated block is within the backend"
    );
    // `agree_under` compares a run whose exits store their own slots against
    // one whose exits publish through the call, and that says nothing about
    // a corpus in which no exit qualifies.
    assert!(
        storing > 500,
        "only {storing} of 1000 blocks had an exit that stores its own slots"
    );
    // The generator's coverage of the ops it is *supposed* to reach, asserted
    // for the one whose whole contribution is a shape rather than a value: a
    // fence defines no temporary, so nothing downstream would notice if the
    // arm that emits it stopped being picked.
    assert!(fenced > 100, "only {fenced} of 1000 blocks held a barrier");
}

#[test]
fn a_thousand_random_blocks_leave_at_the_same_boundary_under_an_allowance() {
    // The corpus again, with a tick allowance the blocks mostly do not fit.
    // A block that leaves part-way through leaves at a guest instruction
    // boundary, and the two engines have to pick the **same** one — same
    // ticks, same guest state, same call sequence to the host, same retired
    // count — or `ROADMAP.md` §0's identical state hash across engines stops
    // holding for every core that admits a block it is not sure fits.
    //
    // The allowances are small on purpose: these blocks charge a handful of
    // ticks each, so one to twelve straddles every case there is — spent
    // before the first boundary, spent in the middle of a region, spent at a
    // region's flush, and never spent at all.
    let mut compiled = 0;
    let mut left_early = 0;
    for seed in 0..1000u64 {
        let block = random_block(seed, 6 + (seed % 11) as usize);
        let allowance = seed % 13;
        if agree_within(&block, true, allowance) {
            compiled += 1;
        }
        // Non-vacuity: the run really does stop part-way rather than always
        // reaching a terminator first.
        let mut host = Scratch::within(true, allowance);
        if matches!(
            Interp::new().run(&block, &mut host),
            Ok(rsemu_ir::Outcome::Spent { .. })
        ) {
            left_early += 1;
        }
    }
    assert_eq!(
        compiled, 1000,
        "every generated block is within the backend"
    );
    assert!(
        left_early > 500,
        "only {left_early} of 1000 blocks left part-way through, so this \
         measures the ordinary path rather than the new one"
    );
}

#[test]
fn the_inlined_fast_path_answers_what_the_call_answers() {
    // The control for the TLB inlining: the same blocks with the fast path
    // switched off must reach the same everything. A backend whose inlined
    // probe disagreed with the host's own `load` would otherwise show up only
    // where the two happened to be compared.
    for seed in 0..300u64 {
        let block = random_block(seed ^ 0xdead, 8);
        assert!(agree(&block, false));
        assert!(agree(&block, true));
    }
}

#[test]
fn a_block_that_faults_reports_the_interpreters_exact_state() {
    // A fault in the middle of a long block, with a dozen temporaries live and
    // guest state never written back: `ROADMAP.md` §9's hard half. `agree`
    // compares `Fault` field for field, including the mark, the boundary PC,
    // the retired and charged tick columns and `restartable`.
    let mut faulted = 0;
    for seed in 0..400u64 {
        let block = random_block(seed ^ 0xf417, 12);
        agree(&block, true);
        let mut host = Scratch::new(true);
        let mut interp = Interp::new();
        if matches!(interp.run(&block, &mut host), Ok(Outcome::Fault(_))) {
            faulted += 1;
        }
    }
    assert!(
        faulted > 20,
        "only {faulted} of 400 generated blocks faulted; the fault path is barely covered"
    );
}

/// A block that loads from `addr` after charging, with `x` live at the
/// boundary — the minimum shape a precise-state test needs.
fn faulting_block(addr: u64) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    let x = b.imm(Type::I64, Const::Int(0x1234_5678));
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: vec![(RegSlot(0), x)],
    });
    b.charge(2);
    let a = b.imm(Type::I64, Const::Int(u128::from(addr)));
    let mut mem = MemOp::load(Width::U64);
    mem.volatile = false;
    let _ = b.load(Type::I64, a, mem);
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 2,
        live: vec![(RegSlot(0), x)],
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn a_fault_carries_the_boundary_it_started_at_and_the_ticks_that_retired() {
    let block = faulting_block(BASE + RAM + 0x800);
    agree(&block, true);

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(true);
    let out = engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("no error");
    let Outcome::Fault(fault) = out else {
        panic!("that address is off the end of RAM: {out:?}");
    };
    assert_eq!(fault.pc, BASE, "the faulting instruction's own boundary");
    // Retired is the count *as of the boundary*, which is before this guest
    // instruction's own charge; charged is what had actually been spent when
    // the access failed. `ROADMAP.md` §9 makes restart-versus-resume a
    // per-architecture policy, so both numbers are reported and neither is
    // reconciled here — and the two engines have to agree about both.
    assert_eq!(fault.retired_ticks, 0);
    assert_eq!(fault.charged_ticks, 2);
    // Not restartable, and that is `Interp`'s answer too: a `charge` commits,
    // because a tick the guest has been billed for cannot be un-billed by
    // re-running the instruction that spent it.
    assert!(!fault.restartable);
    // and the register that was live in a temporary reached guest state.
    assert_eq!(host.slots.get(&0).copied(), Some(0x1234_5678));
}

#[test]
fn a_retry_after_a_commit_is_rejected_rather_than_delivered() {
    // `Interp` refuses a `Retry` once the guest instruction has changed
    // something the world can see, because a retry would re-run the committed
    // half. The compiled path has to refuse it in the same place.
    struct Retrying {
        committed: bool,
    }
    impl IrHost for Retrying {
        fn read_slot(&mut self, _slot: RegSlot) -> u128 {
            0
        }
        fn write_slot(&mut self, _slot: RegSlot, _value: u128) {}
        fn load(&mut self, _mem: &MemOp, _addr: u64) -> MemResult<u64> {
            Err(BusError::Retry)
        }
        fn store(&mut self, _mem: &MemOp, _addr: u64, _value: u64) -> MemResult {
            self.committed = true;
            Ok(())
        }
        fn charge(&mut self, _ticks: u64) {}
        fn insn_start(&mut self, _mark: &InsnStart) {}
    }
    impl FastMem for Retrying {}

    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    // No charge: a charge commits, and this case is about the *store*
    // committing. With one here the mutation "a store does not commit"
    // survives, which is how this line came to be written down.
    let a = b.imm(Type::I64, Const::Int(u128::from(BASE)));
    let v = b.imm(Type::I64, Const::Int(0));
    b.store(Type::I64, a, v, MemOp::store(Width::U8));
    let _ = b.load(Type::I64, a, MemOp::load(Width::U8));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 0,
        live: Vec::new(),
    });
    b.exit_tb();
    let block = b.finish();

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Retrying { committed: false };
    let got = engine.run(&block, code, &mut host).expect("live");
    assert!(host.committed);
    assert!(
        matches!(got, Err(rsemu_core::error::Error::Bus(BusError::Retry))),
        "{got:?}"
    );

    // and the oracle says the same thing about the same block.
    let mut interp = Interp::new();
    let mut oracle = Retrying { committed: false };
    let want = interp.run(&block, &mut oracle);
    assert!(matches!(
        want,
        Err(rsemu_core::error::Error::Bus(BusError::Retry))
    ));
}

#[test]
fn an_op_the_backend_does_not_lower_is_refused_and_not_miscompiled() {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    let x = b.imm(Type::I64, Const::Int(3));
    let y = b.imm(Type::I64, Const::Int(4));
    let _ = b.binary(Opcode::MULHSU, Type::I64, x, y);
    b.exit_tb();
    let block = b.finish();
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    assert_eq!(
        engine.compile(&block),
        Err(super::Refusal::Op(Opcode::MULHSU))
    );
    assert_eq!(engine.stats().refused, 1);
}

#[test]
fn a_destination_wider_than_its_operation_is_refused() {
    // The IR permits it and the verifier does not check it, and the two masks
    // `Interp` applies then stop composing into one. Refused rather than
    // guessed; the interpreter runs the block, and every other backend-level
    // claim is unaffected.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    let x = b.imm(Type::I64, Const::Int(0xffff_ffff_ffff_ffff));
    let wide = b.temp(Type::I64);
    b.emit_raw(
        Opcode::ADD,
        Type::I32,
        Some(wide),
        None,
        &[x, x],
        None,
        None,
        0,
    );
    b.exit_tb();
    let block = b.finish();
    verify(&block).expect("the verifier permits it, which is the point");
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    assert!(matches!(
        engine.compile(&block),
        Err(super::Refusal::Shape(_))
    ));
}

#[test]
fn a_backward_branch_is_refused_because_nothing_would_stop_it() {
    // `Interp` has a step limit; generated code does not, so a block the
    // verifier would reject must be refused here rather than run.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    let sel = b.imm(Type::I1, Const::Int(1));
    b.emit_raw(Opcode::BRCOND, Type::I64, None, None, &[sel], None, None, 0);
    b.exit_tb();
    let block = b.finish();
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    assert!(matches!(
        engine.compile(&block),
        Err(super::Refusal::Shape(_))
    ));
}

#[test]
fn a_full_code_buffer_recompiles_rather_than_failing() {
    // The buffer's whole invalidation story, end to end: fill it, watch the
    // reset, and check that a handle from before it is refused rather than
    // followed into whatever took its place.
    let block = random_block(7, 8);
    let mut engine = Engine::with_capacity(4096).expect("a code buffer");
    let first = engine.compile(&block).expect("compiles");
    let mut last = first;
    for _ in 0..64 {
        last = engine.compile(&block).expect("compiles");
    }
    assert!(engine.stats().resets > 0, "the buffer never filled");
    assert!(
        !engine.is_live(first),
        "a handle from before a reset is dead"
    );
    assert!(engine.is_live(last));
    let mut host = Scratch::new(true);
    assert!(engine.run(&block, first, &mut host).is_none());
    assert!(engine.run(&block, last, &mut host).is_some());
}

#[test]
fn an_inlined_store_reports_the_width_it_actually_wrote() {
    // The width is an argument generated code chooses, and everything that
    // consumes it is a *set* operation on a bitmap or a page list — so getting
    // it wrong marks a neighbour dirty and logs a page the store never
    // touched, and neither shows up in a comparison of guest memory or of
    // registers. It is checked where it is produced.
    for size in WIDTHS {
        let bytes = size.bytes();
        let at = BASE + 64;
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        let addr = b.imm(Type::I64, Const::Int(u128::from(at)));
        let value = b.imm(Type::I64, Const::Int(0x0102_0304_0506_0708));
        // Twice: the first fills the entry through the host, the second is
        // inlined.
        b.store(Type::I64, addr, value, MemOp::store(size));
        b.store(Type::I64, addr, value, MemOp::store(size));
        b.exit_tb();
        let block = b.finish();
        verify(&block).expect("well formed");

        let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
        let code = engine.compile(&block).expect("compiles");
        let mut host = Scratch::new(true);
        engine
            .run(&block, code, &mut host)
            .expect("live")
            .expect("ok");
        assert_eq!(
            host.inlined_stores,
            vec![(at, bytes)],
            "a {bytes}-byte store reported something else"
        );
    }
}

#[test]
fn the_inlined_probe_really_serves_the_stores() {
    // The mirror of `the_inlined_probe_really_serves_the_loads`, and it has one
    // assertion that test does not need: the *bytes*. A store is the only
    // inlined access that writes, so "the fast path was taken" and "the fast
    // path wrote the right thing in the right place" are separate claims, and
    // a probe that computed the wrong host address would satisfy the first.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + 64)));
    let value = b.imm(Type::I64, Const::Int(0x0102_0304_0506_0708));
    for _ in 0..16 {
        b.store(Type::I64, addr, value, MemOp::store(Width::U64));
    }
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: Vec::new(),
    });
    b.exit_tb();
    let block = b.finish();

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(true);
    engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("ok");
    // The first store misses and fills through the host; the rest are inlined.
    assert_eq!(engine.stats().fast_stores, 15, "{:?}", host.tlb.stats());
    assert_eq!(host.ticks, 17, "one charge and sixteen accesses");
    let inlined = host.bytes();

    // With the plan withheld, not one of them is — and the memory that comes
    // out is the same memory, byte for byte, which is the whole claim.
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(false);
    engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("ok");
    assert_eq!(engine.stats().fast_stores, 0);
    assert_eq!(host.ticks, 17, "and the ticks are the same either way");
    assert_eq!(
        inlined,
        host.bytes(),
        "the inlined store and the call did not agree about guest memory"
    );
}

#[test]
fn the_inlined_probe_really_serves_the_loads() {
    // A benchmark, and a table, and a claim about a TLB — with nothing
    // asserting the fast path was ever taken. This is that assertion.
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + 64)));
    for _ in 0..16 {
        let _ = b.load(Type::I64, addr, MemOp::load(Width::U64));
    }
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: Vec::new(),
    });
    b.exit_tb();
    let block = b.finish();

    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(true);
    engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("ok");
    // The first load misses and fills through the host; the rest are inlined.
    assert_eq!(engine.stats().fast_loads, 15, "{:?}", host.tlb.stats());
    assert_eq!(host.ticks, 17, "one charge and sixteen accesses");

    // With the plan withheld, not one of them is.
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    let code = engine.compile(&block).expect("compiles");
    let mut host = Scratch::new(false);
    engine
        .run(&block, code, &mut host)
        .expect("live")
        .expect("ok");
    assert_eq!(engine.stats().fast_loads, 0);
    assert_eq!(host.ticks, 17, "and the ticks are the same either way");
}

// ---------------------------------------------------------------------------
// Constant operands
// ---------------------------------------------------------------------------

/// The constants an immediate operand can get wrong.
///
/// Both sides of every edge the lowering decides on: what a sign-extended
/// 32-bit immediate can and cannot say, at 32 and at 64 bits; and every shift
/// and rotate amount that is the last one in range, the first one out, or a
/// whole number of turns.
const EDGES: [u64; 20] = [
    0,
    1,
    2,
    31,
    32,
    33,
    63,
    64,
    65,
    0x7f,
    0x80,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0xffff_ffff_7fff_ffff,
    0xffff_ffff_8000_0000,
    0x8000_0000_0000_0000,
    u64::MAX - 1,
    u64::MAX,
];

/// One block applying every op that takes an immediate to `lhs` and the
/// constant `c`, at `ty`, and publishing each result.
///
/// `named` is the difference between the two homes a constant can have. A
/// constant no boundary names lives nowhere, and each reader produces it; one
/// a boundary names sits in a register and in the frame like any other
/// temporary, and the readers that can still take it as an immediate.
fn immediates(ty: Type, lhs: u64, c: u64, named: bool) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    // A slot read, so the left-hand side is opaque to the compiler, and then
    // narrowed, so it is canonical at `ty` whatever the slot held.
    let wide = b.get_slot(Type::I64, RegSlot(0));
    let mixed = b.imm(Type::I64, Const::Int(u128::from(lhs)));
    let wide = b.binary(Opcode::XOR, Type::I64, wide, mixed);
    let x = b.unary(Opcode::TRUNC, ty, wide);
    let k = b.imm(ty, Const::Int(u128::from(c)));

    let mut out: Vec<Temp> = Vec::new();
    for op in [
        Opcode::ADD,
        Opcode::SUB,
        Opcode::AND,
        Opcode::OR,
        Opcode::XOR,
        Opcode::SHL,
        Opcode::SHR,
        Opcode::SAR,
        Opcode::ROTL,
        Opcode::ROTR,
    ] {
        out.push(b.binary(op, ty, x, k));
        // And the other way round, where the constant is the value and not
        // the operand an immediate form exists for.
        out.push(b.binary(op, ty, k, x));
    }
    for cond in CONDS {
        out.push(b.setcond(cond, ty, x, k));
        out.push(b.setcond(cond, ty, k, x));
        let dst = b.temp(ty);
        b.emit_raw(
            Opcode::MOVCOND,
            ty,
            Some(dst),
            None,
            &[x, k, k, x],
            None,
            Some(cond),
            0,
        );
        out.push(dst);
    }
    // A branch on a comparison with the constant, over a definition, so the
    // third shape `compare` serves is taken both ways across the corpus.
    let over = b.emit_raw(
        Opcode::BRCOND,
        ty,
        None,
        None,
        &[x, k],
        None,
        Some(Cond::LtU),
        0,
    );
    b.charge(2);
    b.patch_aux(over, b.next_index() as u32);

    let mut live: Vec<(RegSlot, Temp)> = out
        .iter()
        .enumerate()
        .map(|(i, t)| (RegSlot(1 + i as u16), *t))
        .collect();
    if named {
        live.push((RegSlot(0), k));
    }
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live,
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn every_immediate_operand_agrees_with_the_interpreter_at_its_edges() {
    // The random corpus draws its constants from sixty-four random bits, so
    // it almost never lands on the values the immediate forms turn on. These
    // are those values, each against each, with the constant in both homes.
    let mut blocks = 0;
    for ty in [Type::I32, Type::I64] {
        for &c in &EDGES {
            for &lhs in &[
                0u64,
                1,
                0x8000_0000,
                0xffff_ffff_ffff_fff0,
                0x1234_5678_9abc_def0,
            ] {
                for named in [false, true] {
                    assert!(agree(&immediates(ty, lhs, c, named), true));
                    blocks += 1;
                }
            }
        }
    }
    assert_eq!(blocks, 2 * 20 * 5 * 2);
}

#[test]
fn a_constant_no_boundary_names_has_no_home_and_one_that_is_named_does() {
    let block = immediates(Type::I64, 7, 3, false);
    let compiled = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
    let k = Temp(4);
    assert_eq!(
        block.insts()[6].dst,
        Some(k),
        "the constant is not where this test thinks it is\n{block}"
    );
    assert_eq!(compiled.home(k), rsemu_ir::Home::Frame);
    assert!(
        !compiled.frame_backed(k),
        "a constant every reader produces for itself was stored anyway"
    );

    // Named at a boundary it is architectural state, and the exception path
    // reads the frame: it has to be there.
    let block = immediates(Type::I64, 7, 3, true);
    let compiled = super::compile::compile_with(&block, Regs::Scan).expect("compiles");
    assert!(compiled.frame_backed(k));

    // And the control keeps everything, as it always has.
    let block = immediates(Type::I64, 7, 3, false);
    let compiled = super::compile::compile_with(&block, Regs::Frame).expect("compiles");
    assert!(compiled.frame_backed(k));
}

#[test]
fn a_constant_costs_no_code_where_it_is_defined() {
    // The same block with and without forty constants nothing reads. A
    // constant with no home emits nothing at its definition, so the two are
    // the same bytes — which is the statement that what a constant costs is
    // paid by its readers and by nobody else.
    fn bytes(extra: usize) -> usize {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        b.charge(1);
        let x = b.get_slot(Type::I64, RegSlot(0));
        for i in 0..extra {
            let _ = b.imm(Type::I64, Const::Int(0x1000 + i as u128));
        }
        let one = b.imm(Type::I64, Const::Int(1));
        let y = b.binary(Opcode::ADD, Type::I64, x, one);
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 8,
            ticks: 1,
            live: vec![(RegSlot(0), y)],
        });
        b.exit_tb();
        super::compile::compile_with(&b.finish(), Regs::Scan)
            .expect("compiles")
            .code()
            .len()
    }
    assert_eq!(bytes(0), bytes(40));
}

#[test]
fn a_shift_by_a_constant_is_a_shift_and_not_a_compare_and_two_branches() {
    // What a guest's shift-by-immediate lifts to. The variable form has to
    // ask at run time whether the amount is in range; a constant one already
    // knows, so it emits no `jcc` (`0f 8x`) and no `jmp` (`e9`) at all beyond
    // the ones every block has.
    fn code(amount: Option<u64>) -> Vec<u8> {
        let mut b = BlockBuilder::new(BASE, 0);
        b.insn_start(InsnStart {
            pc: BASE,
            next_pc: BASE + 4,
            ticks: 0,
            live: Vec::new(),
        });
        let x = b.get_slot(Type::I64, RegSlot(0));
        let n = match amount {
            Some(n) => b.imm(Type::I64, Const::Int(u128::from(n))),
            None => b.get_slot(Type::I64, RegSlot(1)),
        };
        let y = b.binary(Opcode::SHL, Type::I64, x, n);
        b.insn_start(InsnStart {
            pc: BASE + 4,
            next_pc: BASE + 8,
            ticks: 0,
            live: vec![(RegSlot(0), y)],
        });
        b.exit_tb();
        super::compile::compile_with(&b.finish(), Regs::Scan)
            .expect("compiles")
            .code()
            .to_vec()
    }
    let variable = code(None);
    let constant = code(Some(5));
    // `shl r64, imm8` is `REX.W c1 /4 ib` (*Intel SDM* volume 2B, SAL/SAR/
    // SHL/SHR), and `shl r64, cl` is `REX.W d3 /4`.
    let by_imm = |c: &[u8]| {
        c.windows(2)
            .filter(|w| w[0] == 0xc1 && w[1] & 0x38 == 0x20)
            .count()
    };
    let by_cl = |c: &[u8]| {
        c.windows(2)
            .filter(|w| w[0] == 0xd3 && w[1] & 0x38 == 0x20)
            .count()
    };
    assert!(by_cl(&variable) >= 1, "the control has no variable shift");
    assert_eq!(
        by_cl(&constant),
        0,
        "a constant amount still went through `cl`"
    );
    assert!(
        by_imm(&constant) >= 1,
        "a constant amount is not an immediate"
    );
    assert!(
        constant.len() < variable.len(),
        "{} bytes against {}",
        constant.len(),
        variable.len()
    );
}

// ---------------------------------------------------------------------------
// Bitfields and truncations
// ---------------------------------------------------------------------------

/// One block of `extract`s over `fields`, at `ty`, each into every destination
/// type that is not wider than the op.
///
/// `wide_source` reads the field out of an `i64` temporary whose upper half is
/// set even when the op is `i32`. `verify` allows that — a bitfield is not one
/// of the ops whose operand has to carry the instruction's type — and it is
/// the case where "shift, then cut" and "cut, then shift" would differ if the
/// cut were to the wrong width.
fn bitfields(ty: Type, fields: &[(u32, u32)], wide_source: bool) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let slot = b.get_slot(Type::I64, RegSlot(0));
    let salt = b.imm(Type::I64, Const::Int(0xa5c3_96e1_7d2b_f04f));
    let wide = b.binary(Opcode::XOR, Type::I64, slot, salt);
    let x = if wide_source {
        wide
    } else {
        b.unary(Opcode::TRUNC, ty, wide)
    };
    let narrower: &[Type] = if ty == Type::I64 {
        &[Type::I64, Type::I32, Type::I1]
    } else {
        &[Type::I32, Type::I1]
    };
    let mut live: Vec<(RegSlot, Temp)> = Vec::new();
    for &(pos, len) in fields {
        for &dst_ty in narrower {
            let dst = b.temp(dst_ty);
            b.emit_raw(
                Opcode::EXTRACT,
                ty,
                Some(dst),
                None,
                &[x],
                None,
                None,
                bitfield_aux(pos, len),
            );
            live.push((RegSlot(1 + live.len() as u16), dst));
        }
    }
    // The other ops that cut to a destination's width without a mask of
    // their own: a truncation, a zero extension, and a comparison's one bit.
    for &dst_ty in narrower {
        for op in [Opcode::TRUNC, Opcode::EXT_Z, Opcode::EXT_S] {
            let dst = b.temp(dst_ty);
            b.emit_raw(op, ty, Some(dst), None, &[x], None, None, 0);
            live.push((RegSlot(1 + live.len() as u16), dst));
        }
    }
    let bit = b.setcond(Cond::LtS, ty, x, salt);
    live.push((RegSlot(1 + live.len() as u16), bit));
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live,
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn every_bitfield_position_and_length_agrees_with_the_interpreter() {
    // Exhaustive rather than sampled: 528 fields at 32 bits and 2 080 at 64,
    // each into every destination width, from a source of the op's type and
    // from a wider one. The lowering picks between four instructions on the
    // field's length and where it ends, and a random corpus reaches the
    // boundaries of that choice — a field of exactly 32 bits, one that ends
    // at bit 63 — about as often as it reaches any other single field.
    let mut blocks = 0;
    for ty in [Type::I32, Type::I64] {
        let w = ty.bits();
        let mut fields: Vec<(u32, u32)> = Vec::new();
        for len in 1..=w {
            for pos in 0..=(w - len) {
                fields.push((pos, len));
            }
        }
        assert_eq!(fields.len() as u32, w * (w + 1) / 2);
        for chunk in fields.chunks(24) {
            for wide_source in [false, true] {
                assert!(agree(&bitfields(ty, chunk, wide_source), true));
                blocks += 1;
            }
        }
    }
    assert_eq!(blocks, 2 * (22 + 87));
}

/// One block dividing `lhs` by `rhs` at `ty` with each of the four divide
/// ops, both operands opaque to the compiler, and publishing every result.
fn divides(ty: Type, lhs: u64, rhs: u64) -> Block {
    let mut b = BlockBuilder::new(BASE, 0);
    b.insn_start(InsnStart {
        pc: BASE,
        next_pc: BASE + 4,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    // A slot read XORed back to the value wanted, so neither operand is a
    // constant the compiler could see, then narrowed to `ty`.
    let mut operand = |slot: u16, value: u64| {
        let wide = b.get_slot(Type::I64, RegSlot(slot));
        let key = b.imm(Type::I64, Const::Int(unseeded(slot) ^ u128::from(value)));
        let wide = b.binary(Opcode::XOR, Type::I64, wide, key);
        b.unary(Opcode::TRUNC, ty, wide)
    };
    let x = operand(0, lhs);
    let y = operand(1, rhs);
    let out: Vec<Temp> = [Opcode::DIV_S, Opcode::DIV_U, Opcode::REM_S, Opcode::REM_U]
        .into_iter()
        .map(|op| b.binary(op, ty, x, y))
        .collect();
    b.insn_start(InsnStart {
        pc: BASE + 4,
        next_pc: BASE + 8,
        ticks: 1,
        live: out
            .iter()
            .enumerate()
            .map(|(i, t)| (RegSlot(2 + i as u16), *t))
            .collect(),
    });
    b.exit_tb();
    b.finish()
}

#[test]
fn every_divide_agrees_with_the_interpreter_at_its_edges() {
    // Each edge by each nonzero one, at both widths: the signed overflow
    // (`MIN / -1`, which `idiv` would trap on at sixty-four bits), remainders
    // of both signs, and divisors that only look nonzero before narrowing.
    let mut blocks = 0;
    for ty in [Type::I32, Type::I64] {
        let mask = if ty == Type::I32 {
            0xffff_ffff
        } else {
            u64::MAX
        };
        for &lhs in &EDGES {
            for &rhs in &EDGES {
                if rhs & mask == 0 {
                    // The IR leaves a zero divisor to the frontend's guard,
                    // and the interpreter reports reaching one as an error.
                    continue;
                }
                assert!(
                    agree(&divides(ty, lhs, rhs), true),
                    "a divide did not compile: {lhs:#x} / {rhs:#x} at {ty:?}"
                );
                blocks += 1;
            }
        }
    }
    assert!(blocks > 600, "{blocks} blocks");
}

#[test]
fn a_flush_in_place_is_made_without_the_call_and_falls_back_to_it() {
    // Non-vacuity for the fourth compile in `agree_under`: with the host's
    // tick cells, a block of nothing but bookkeeping makes no call at all
    // on its way to the exit while the allowance has room — the host is
    // told nothing, and its count has moved anyway — and with the allowance
    // short the same code leaves at the boundary the interpreter leaves at.
    let block = charged(6, 3);
    let mut host = Scratch {
        ticking: true,
        ..Scratch::new(false)
    };
    let cells = host
        .tick_plan()
        .and_then(|p| p.cells(&host))
        .expect("the cells are fields of the host");
    let mut engine = Engine::with_capacity(1 << 16).expect("a code buffer");
    engine.set_ticks(Some(cells));
    let code = engine.compile(&block).expect("compiles");
    assert_eq!(
        super::compile::compile_ticking(
            &block,
            Regs::default(),
            Slots::Called,
            Exits::Published,
            false,
            false,
            Some(cells)
        )
        .expect("compiles")
        .ticks_in_place(),
        Some(cells)
    );

    let mut oracle = Scratch::new(false);
    let want = Interp::new().run(&block, &mut oracle);
    let got = engine.run(&block, code, &mut host).expect("live code");
    assert_eq!(alloc::format!("{want:?}"), alloc::format!("{got:?}"));
    assert_eq!(host.ticks, oracle.ticks);
    assert!(host.ticks != 0, "the block charges something");
    assert!(
        !host
            .log
            .iter()
            .any(|e| matches!(e, Event::Charge(_) | Event::Boundary(_))),
        "the host was told of bookkeeping a flush in place had done: {:?}",
        host.log
    );

    // Short of room part-way through: the call, and the interpreter's
    // boundary.
    for allowance in 0..=oracle.ticks {
        let mut short = Scratch {
            ticking: true,
            ..Scratch::within(false, allowance)
        };
        let mut oracle = Scratch::within(false, allowance);
        let mut interp = Interp::new();
        let want = interp.run(&block, &mut oracle);
        let got = engine.run(&block, code, &mut short).expect("live code");
        assert_eq!(
            alloc::format!("{want:?}"),
            alloc::format!("{got:?}"),
            "under an allowance of {allowance}"
        );
        assert_eq!(
            short.ticks, oracle.ticks,
            "under an allowance of {allowance}"
        );
        assert_eq!(interp.boundaries(), engine.boundaries());
        assert_eq!(interp.mark(), engine.mark());
    }

    // A host whose cells are somewhere else is not run against this code.
    assert!(engine.run(&block, code, &mut Scratch::new(false)).is_none());
}
