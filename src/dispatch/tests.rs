use super::*;
use alloc::vec;
use rsemu_core::error::BusError;
use rsemu_core::space::MemResult;
use rsemu_ir::{BlockBuilder, Const, InsnStart, MemOp, Type};

const PC: RegSlot = RegSlot(0);

/// A block that leaves `next` in the PC slot and exits.
fn straight(pc: u64, next: u64) -> Block {
    let mut b = BlockBuilder::new(pc, 0);
    b.insn_start(InsnStart {
        pc,
        next_pc: next,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let t = b.imm(Type::I64, Const::Int(u128::from(next)));
    b.insn_start(InsnStart {
        pc: next,
        next_pc: next,
        ticks: 1,
        live: vec![(PC, t)],
    });
    b.exit_tb();
    b.finish()
}

/// A block whose successor is **computed**: the exit boundary carries a
/// placeholder PC and the real one in the slot its map publishes.
///
/// The shape `cpu::x86::lift` closes a `RET` with — `InsnStart::pc` is
/// static, so a block that does not know its successor at lift time puts
/// the program-order address there and the truth in [`RegSlot`] — and the
/// reason a run may not leave at an exit boundary.
fn computed(pc: u64, next: u64, placeholder: u64) -> Block {
    let mut b = BlockBuilder::new(pc, 0);
    b.insn_start(InsnStart {
        pc,
        next_pc: next,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let t = b.imm(Type::I64, Const::Int(u128::from(next)));
    b.insn_start(InsnStart {
        pc: placeholder,
        next_pc: placeholder,
        ticks: 1,
        live: vec![(PC, t)],
    });
    b.exit_tb();
    b.finish()
}

/// A frontend serving [`computed`] blocks, all lying about their exit PC.
struct Computed {
    step: u64,
    limit: u64,
}

impl<H: ?Sized> Frontend<H> for Computed {
    fn epoch(&mut self) -> Epoch {
        Epoch::default()
    }
    fn key(&mut self) -> u64 {
        0
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let next = if pc + self.step >= self.limit {
            0x1000
        } else {
            pc + self.step
        };
        Ok(Translation {
            block: computed(pc, next, 0xdead_0000 | pc),
            page: pc & !PAGE_MASK,
            insns: 1,
        })
    }
}

/// A frontend over a fixed loop of blocks.
///
/// Named for the loop rather than for the chaining, because [`Chain`] is
/// the thing that links them and two of those in one file is one too many.
struct Ring {
    /// `pc -> next pc`, for as many blocks as the test wants.
    step: u64,
    limit: u64,
    epoch: Epoch,
    key: u64,
    translated: Vec<u64>,
}

impl<H: ?Sized> Frontend<H> for Ring {
    fn epoch(&mut self) -> Epoch {
        self.epoch
    }
    fn key(&mut self) -> u64 {
        self.key
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        self.translated.push(pc);
        let next = if pc + self.step >= self.limit {
            0x1000
        } else {
            pc + self.step
        };
        Ok(Translation {
            block: straight(pc, next),
            page: pc & !PAGE_MASK,
            insns: 1,
        })
    }
}

#[derive(Default)]
struct Host {
    slots: [u64; 4],
    ticks: u64,
    dirty: DirtyPages,
    /// The tick allowance, or `None` for a host that never stops a block —
    /// which is every host that existed before [`IrHost::spent`] did.
    allowance: Option<u64>,
}

impl Host {
    /// A host that must leave at the first boundary past `ticks`.
    fn within(ticks: u64) -> Host {
        Host {
            allowance: Some(ticks),
            ..Host::default()
        }
    }
}

impl IrHost for Host {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        u128::from(self.slots[slot.0 as usize])
    }
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }
    fn load(&mut self, _mem: &MemOp, _addr: u64) -> MemResult<u64> {
        Err(BusError::Unassigned)
    }
    fn store(&mut self, mem: &MemOp, addr: u64, _value: u64) -> MemResult {
        self.dirty.note(addr, mem.size.bytes());
        Ok(())
    }
    fn charge(&mut self, ticks: u64) {
        self.ticks += ticks;
    }
    fn insn_start(&mut self, _mark: &InsnStart) {}
    fn spent(&self) -> bool {
        self.allowance.is_some_and(|a| self.ticks >= a)
    }
}

impl StoreLog for Host {
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        self.dirty.drain_dirty(sink);
    }
}

// No software TLB here, so no fast path to publish: this host's loads all
// take the call, which is the default and always correct.
impl FastMem for Host {}

fn chain(step: u64, limit: u64) -> Ring {
    Ring {
        step,
        limit,
        epoch: Epoch::default(),
        key: 0,
        translated: Vec::new(),
    }
}

#[test]
fn a_loop_is_translated_once_and_then_chained() {
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 400).expect("runs");
    assert_eq!(run.blocks, 400);
    assert_eq!(run.insns, 400);
    assert_eq!(run.stop, Stop::Budget);
    // Four distinct blocks in the loop, translated once each.
    assert_eq!(f.translated.len(), 4);
    assert_eq!(d.stats().translated, 4);
    // and after the first time round, every edge is a patched exit.
    assert!(
        d.stats().chained >= 390,
        "chained {} of {}",
        d.stats().chained,
        run.blocks
    );
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

#[test]
fn every_tick_is_charged_whether_the_block_was_cached_or_not() {
    // A cache hit and a cache miss must be indistinguishable to the guest,
    // including in cycle accounting (`ROADMAP.md` §0). Each block charges
    // one, so the total is the block count however the blocks were found.
    let mut d = Dispatcher::new();
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 97).expect("runs");
    assert_eq!(h.ticks, run.blocks as u64);
    assert!(d.stats().chained > 0, "and chaining really happened");
}

/// The same guard, with the blocks executed as host code.
///
/// `ROADMAP.md` §0 requires a bit-identical state hash *across the
/// interpreter and the JIT for the same guest*, and the cycle counter is in
/// that hash. So the two engines must charge the same ticks at the same
/// points, whichever ran the block — and the run is done twice, once each
/// way, on the same programs, so the numbers are compared rather than
/// merely asserted.
/// A frontend over two blocks that jump to each other, each holding an op
/// no host backend lowers.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
struct Refused;

#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
impl<H: ?Sized> Frontend<H> for Refused {
    fn epoch(&mut self) -> Epoch {
        Epoch::default()
    }
    fn key(&mut self) -> u64 {
        0
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let next = pc ^ 0x10;
        let mut b = BlockBuilder::new(pc, 0);
        b.insn_start(InsnStart {
            pc,
            next_pc: next,
            ticks: 0,
            live: Vec::new(),
        });
        b.charge(1);
        let n = b.imm(Type::I64, Const::Int(84));
        let d = b.imm(Type::I64, Const::Int(2));
        let _ = b.binary(Opcode::MULHSU, Type::I64, n, d);
        let t = b.imm(Type::I64, Const::Int(u128::from(next)));
        b.insn_start(InsnStart {
            pc: next,
            next_pc: next,
            ticks: 1,
            live: vec![(PC, t)],
        });
        b.exit_tb();
        Ok(Translation {
            block: b.finish(),
            page: pc & !PAGE_MASK,
            insns: 1,
        })
    }
}

/// A block the backend will not take is offered to it **once**.
///
/// A refusal that names an op is a property of the block, and a compile
/// attempt costs what a compile costs — lowering, liveness and the
/// register allocator all run before the instruction that cannot be
/// lowered is reached. Paying that on every execution of a block a
/// frontend leans on is the difference between "this op is interpreted"
/// and "this op is interpreted after a failed compile".
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_refused_block_is_not_offered_to_the_backend_again() {
    assert!(
        !crate::host::compiles(Opcode::MULHSU),
        "this test needs an op the backend refuses"
    );
    let mut d =
        Dispatcher::new().eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut host = Host::default();
    let run = d.run(&mut Refused, &mut host, 0x1000, 40).expect("runs");
    assert_eq!((run.blocks, run.insns), (40, 40));
    assert_eq!(run.stop, Stop::Budget);
    assert_eq!(host.ticks, 40, "interpreted, and charged as such");
    assert_eq!(d.stats().compiled, 0);
    assert_eq!(d.stats().translated, 2);
    let stats = d.backend().expect("attached above").stats();
    assert_eq!(
        stats.refused, 2,
        "two blocks, forty executions, and one compile attempt each"
    );

    // And a different backend is asked afresh.
    let mut d = d.eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    d.run(&mut Refused, &mut host, 0x1000, 40).expect("runs");
    assert_eq!(d.backend().expect("attached above").stats().refused, 2);
}

#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_compiled_block_charges_exactly_what_an_interpreted_one_charges() {
    let mut interpreted = Dispatcher::new();
    let mut hi = Host::default();
    let a = interpreted
        .run(&mut chain(4, 0x1010), &mut hi, 0x1000, 97)
        .expect("runs");

    let mut compiled =
        Dispatcher::new().eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut hc = Host::default();
    let b = compiled
        .run(&mut chain(4, 0x1010), &mut hc, 0x1000, 97)
        .expect("runs");

    assert!(compiled.stats().compiled > 0, "nothing was compiled");
    assert_eq!(hi.ticks, hc.ticks, "the cycle counters must agree");
    assert_eq!(
        a.insns, b.insns,
        "and so must the retired instruction count"
    );
    assert_eq!(a.pc, b.pc);
    assert_eq!(a.stop, b.stop);
    assert_eq!(hi.slots, hc.slots, "and the guest's own state");
}

/// A block covering `insns` guest instructions, with a side exit taken
/// when `leave_at` is reached.
///
/// The superblock shape in miniature: several boundaries, two terminators,
/// and a forward branch over the first exit sequence.
fn trace(pc: u64, insns: u64, leave_at: Option<u64>, after: u64) -> Block {
    let mut b = BlockBuilder::new(pc, 0);
    // The branch jumps *over* the exit sequence, so a zero here is the
    // side exit being taken — the inversion `cpu::riscv::lift` emits.
    let skip = b.imm(Type::I1, Const::Int(0));
    let mut ticks = 0u64;
    for i in 0..insns {
        b.insn_start(InsnStart {
            pc: pc + i * 4,
            next_pc: pc + (i + 1) * 4,
            ticks,
            live: Vec::new(),
        });
        b.charge(1);
        ticks += 1;
        if leave_at == Some(i) {
            // The side exit, inline and branched over — exactly the shape
            // `cpu::riscv::lift` emits.
            let over = b.emit_raw(
                Opcode::BRCOND,
                Type::I64,
                None,
                None,
                &[skip],
                None,
                None,
                0,
            );
            let t = b.imm(Type::I64, Const::Int(u128::from(after)));
            b.insn_start(InsnStart {
                pc: after,
                next_pc: after,
                ticks,
                live: vec![(PC, t)],
            });
            b.exit_tb();
            b.patch_aux(over, b.next_index() as u32);
        }
    }
    let t = b.imm(Type::I64, Const::Int(u128::from(after)));
    b.insn_start(InsnStart {
        pc: after,
        next_pc: after,
        ticks,
        live: vec![(PC, t)],
    });
    b.exit_tb();
    b.finish()
}

/// A frontend serving one trace, over and over.
struct Traces {
    insns: u64,
    leave_at: Option<u64>,
    epoch: Epoch,
}

impl<H: ?Sized> Frontend<H> for Traces {
    fn epoch(&mut self) -> Epoch {
        self.epoch
    }
    fn key(&mut self) -> u64 {
        0
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        Ok(Translation {
            block: trace(pc, self.insns, self.leave_at, pc),
            page: pc & !PAGE_MASK,
            // Deliberately the *static* count, which is what a superblock
            // covers and not what a run through it retires.
            insns: self.insns as usize,
        })
    }
}

#[test]
fn a_side_exit_retires_fewer_instructions_than_the_trace_covers() {
    // The static count would say sixteen a block; the run leaves through
    // the side exit after five. A dispatcher that reported the static
    // number would tell an oracle to step three times too far.
    let mut d = Dispatcher::new();
    let mut f = Traces {
        insns: 16,
        leave_at: Some(4),
        epoch: Epoch::default(),
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.blocks, 10);
    assert_eq!(
        run.insns, 50,
        "five guest instructions a block, not sixteen"
    );
    // and the ticks agree with the instructions, not with the coverage.
    assert_eq!(h.ticks, 50);
}

#[test]
fn a_trace_that_runs_to_its_end_retires_everything_it_covers() {
    let mut d = Dispatcher::new();
    let mut f = Traces {
        insns: 16,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.insns, 160);
    assert_eq!(h.ticks, 160);
}

// ---- the tick allowance ------------------------------------------

#[test]
fn a_block_leaves_at_the_first_instruction_boundary_past_its_allowance() {
    // The whole mechanism in one assertion: a sixteen-instruction trace,
    // an allowance of five, and the run stops *inside* it having retired
    // exactly five — where the block used to be refused outright because
    // its worst case did not fit.
    let mut d = Dispatcher::new();
    let mut f = Traces {
        insns: 16,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::within(5);
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.stop, Stop::Spent);
    assert_eq!(run.blocks, 1, "one block was entered");
    assert_eq!(run.insns, 5, "and five of its sixteen instructions retired");
    assert_eq!(h.ticks, 5, "charging exactly what retired, and no more");
    assert_eq!(
        run.pc,
        0x1000 + 5 * 4,
        "the guest stands at the instruction that did not start"
    );
}

#[test]
fn an_allowance_that_is_already_spent_still_retires_one_instruction() {
    // The floor, and it is not a rounding error. A caller's own
    // interpreter always retires one guest instruction per call — that is
    // what `while used < allowance { advance() }` means — so a run that
    // retired none would leave the guest exactly where it found it and the
    // two engines would part company about how far the quantum got. So the
    // first block of a run always starts, and the first boundary of a
    // block never stops it.
    let mut d = Dispatcher::new();
    let mut f = Traces {
        insns: 16,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::within(0);
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.stop, Stop::Spent);
    assert_eq!(run.blocks, 1);
    assert_eq!(run.insns, 1);
    assert_eq!(h.ticks, 1);
    assert_eq!(run.pc, 0x1004);
}

#[test]
fn a_spent_allowance_ends_the_chain_at_a_block_boundary_too() {
    // The other half of the check: one-instruction blocks, so the
    // allowance runs out between them rather than inside one. The chain
    // stops, and the block budget of forty never comes into it.
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = chain(4, 0x1010);
    let mut h = Host::within(3);
    let run = d.run(&mut f, &mut h, 0x1000, 40).expect("runs");
    assert_eq!(run.stop, Stop::Spent);
    assert_eq!(run.insns, 3);
    assert_eq!(h.ticks, 3);
    assert_eq!(run.pc, 0x100c);
}

#[test]
fn a_run_never_leaves_at_an_exit_boundary_because_its_pc_may_be_a_placeholder() {
    // The bug this pins cost a Linux guest a jump into the middle of
    // nowhere. `InsnStart::pc` is a **static** column, and a block whose
    // successor is computed — every `RET`, every indirect jump — cannot
    // know it at lift time, so it writes the program-order address there
    // and publishes the real one through the slot. A run that leaves at
    // such a boundary and believes `mark.pc` resumes the guest one
    // instruction past the end of the block.
    //
    // The answer is not to special-case it but to never stop there: the
    // terminator is the very next IR instruction, it charges nothing, and
    // the block ends of its own accord with the PC its map published. So
    // the allowance is spent exactly at the exit boundary here, and the
    // guest still comes out at the successor.
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = Computed {
        step: 4,
        limit: 0x1010,
    };
    let mut h = Host::within(1);
    let run = d.run(&mut f, &mut h, 0x1000, 40).expect("runs");
    assert_eq!(run.stop, Stop::Spent);
    assert_eq!(run.insns, 1);
    assert_eq!(
        run.pc, 0x1004,
        "the run resumed at the exit boundary's placeholder"
    );
    assert_eq!(h.slots[PC.0 as usize], 0x1004);
}

/// The same, compiled.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_compiled_run_never_leaves_at_an_exit_boundary_either() {
    // The backend is told which boundaries are exit boundaries at compile
    // time, because its replay is handed a range of events and never sees
    // an instruction index. A backend that was told wrong would resume the
    // guest at the placeholder while the interpreter resumed it correctly,
    // which is a divergence no state comparison of a *finished* block can
    // reach.
    for allowance in [0u64, 1, 2, 5] {
        let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(64));
        let mut hi = Host::within(allowance);
        let a = interpreted
            .run(
                &mut Computed {
                    step: 4,
                    limit: 0x1010,
                },
                &mut hi,
                0x1000,
                40,
            )
            .expect("runs");

        let mut compiled = Dispatcher::with_cache(BlockCache::with_capacity(64))
            .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
        let mut hc = Host::within(allowance);
        let b = compiled
            .run(
                &mut Computed {
                    step: 4,
                    limit: 0x1010,
                },
                &mut hc,
                0x1000,
                40,
            )
            .expect("runs");

        assert!(compiled.stats().compiled > 0, "nothing was compiled");
        assert_eq!(a.pc, b.pc, "at an allowance of {allowance}");
        assert_eq!(a.stop, b.stop, "at an allowance of {allowance}");
        assert_eq!(a.insns, b.insns, "at an allowance of {allowance}");
        assert_eq!(hi.slots, hc.slots, "at an allowance of {allowance}");
        assert_eq!(
            a.pc & 0xdead_0000,
            0,
            "the run resumed at a placeholder: {:#x}",
            a.pc
        );
    }
}

#[test]
fn a_host_that_says_nothing_is_bounded_by_blocks_exactly_as_before() {
    // The default, asserted rather than assumed: every host in the tree
    // that predates `IrHost::spent` must run identically.
    let mut d = Dispatcher::new();
    let mut f = Traces {
        insns: 16,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.stop, Stop::Budget);
    assert_eq!(run.insns, 160);
}

/// The allowance, with the blocks executed as host code.
///
/// `ROADMAP.md` §0's claim applied to the newest way a block can end: the
/// two engines must leave at the **same** boundary, with the same ticks
/// charged and the same guest state, or a core that admits a block it is
/// not sure fits produces a different state hash depending on which engine
/// ran it. Compared rather than asserted — both runs, same programs.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_compiled_block_leaves_at_exactly_the_boundary_the_interpreter_leaves_at() {
    for allowance in [0u64, 1, 5, 15, 16, 31, 100] {
        let traces = || Traces {
            insns: 16,
            leave_at: None,
            epoch: Epoch::default(),
        };
        let mut interpreted = Dispatcher::new();
        let mut hi = Host::within(allowance);
        let a = interpreted
            .run(&mut traces(), &mut hi, 0x1000, 10)
            .expect("runs");

        let mut compiled =
            Dispatcher::new().eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
        let mut hc = Host::within(allowance);
        let b = compiled
            .run(&mut traces(), &mut hc, 0x1000, 10)
            .expect("runs");

        assert!(
            compiled.stats().compiled > 0,
            "nothing was compiled at {allowance}"
        );
        assert_eq!(a.stop, b.stop, "at an allowance of {allowance}");
        assert_eq!(a.pc, b.pc, "at an allowance of {allowance}");
        assert_eq!(a.insns, b.insns, "at an allowance of {allowance}");
        assert_eq!(a.blocks, b.blocks, "at an allowance of {allowance}");
        assert_eq!(hi.ticks, hc.ticks, "at an allowance of {allowance}");
        assert_eq!(hi.slots, hc.slots, "at an allowance of {allowance}");
    }
}

/// The same, over a chain of one-instruction blocks.
///
/// A different shape on purpose: here the allowance runs out between
/// blocks as often as inside one, so the dispatcher's own boundary check
/// and the backend's have to agree with the interpreter's *together*.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_compiled_chain_leaves_where_an_interpreted_chain_leaves() {
    for allowance in [0u64, 1, 2, 3, 7, 40] {
        let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(64));
        let mut hi = Host::within(allowance);
        let a = interpreted
            .run(&mut chain(4, 0x1010), &mut hi, 0x1000, 40)
            .expect("runs");

        let mut compiled = Dispatcher::with_cache(BlockCache::with_capacity(64))
            .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
        let mut hc = Host::within(allowance);
        let b = compiled
            .run(&mut chain(4, 0x1010), &mut hc, 0x1000, 40)
            .expect("runs");

        assert!(compiled.stats().compiled > 0, "nothing was compiled");
        assert_eq!(a.stop, b.stop, "at an allowance of {allowance}");
        assert_eq!(a.pc, b.pc, "at an allowance of {allowance}");
        assert_eq!(a.insns, b.insns, "at an allowance of {allowance}");
        assert_eq!(hi.ticks, hc.ticks, "at an allowance of {allowance}");
        assert_eq!(hi.slots, hc.slots, "at an allowance of {allowance}");
    }
}

#[test]
fn a_raised_exit_flag_stops_within_one_block_however_long_the_block_is() {
    // A trace has fewer boundaries than the basic blocks it replaces, so
    // the safe-point protocol's promise weakens from "one basic block" to
    // "one translation" — bounded by a frontend's instruction limit
    // (`ROADMAP.md` §4.7, and `cpu::riscv::lift::MAX_INSNS`). Bounded is
    // the claim, so this asserts the bound rather than the old wording.
    let flag = ExitFlag::default();
    let mut d = Dispatcher::new().with_exit_flag(flag.clone());
    let mut f = Traces {
        insns: 64,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::default();
    d.run(&mut f, &mut h, 0x1000, 1).expect("runs");
    flag.raise();
    let run = d.run(&mut f, &mut h, 0x1000, 100).expect("runs");
    assert_eq!(run.stop, Stop::Exit);
    assert_eq!(run.blocks, 0, "no block starts once the flag is up");
}

/// The safe-point bound, with the blocks executed as host code.
///
/// A compiled block has exactly the same boundaries as the interpreted one
/// — the code generator changes how a block runs, never where it ends — so
/// `ROADMAP.md` §4.7's protocol is unchanged and the delay before a raised
/// flag is honoured is still bounded by a frontend's own instruction limit.
/// That is asserted rather than argued, because "the backend did not change
/// it" is the kind of claim that stops being true quietly.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_raised_exit_flag_stops_a_compiled_run_within_one_block_too() {
    let flag = ExitFlag::default();
    let mut d = Dispatcher::new()
        .with_exit_flag(flag.clone())
        .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut f = Traces {
        insns: 64,
        leave_at: None,
        epoch: Epoch::default(),
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 4).expect("runs");
    assert_eq!(run.insns, 4 * 64, "every merged instruction retired");
    assert!(d.stats().compiled > 0, "the blocks really were compiled");
    flag.raise();
    let run = d.run(&mut f, &mut h, 0x1000, 100).expect("runs");
    assert_eq!(run.stop, Stop::Exit);
    assert_eq!(run.blocks, 0, "no block starts once the flag is up");
}

/// A block that stores `next` into memory at `store_at`, leaves `next` in
/// the PC slot, and exits.
///
/// The store is what a self-modifying guest does: it goes through
/// [`IrHost::store`], the test host records the page, and the dispatcher
/// drains it at the boundary.
// Only the backend-gated chaining tests construct these, so they carry the
// same gate: a build with no host code generator compiles them unused, and
// `-D warnings` makes that an error. Found by the feature sweep on
// `--features jit` alone, which is the only configuration that has a
// dispatcher and no backend.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
fn writer(pc: u64, next: u64, store_at: u64) -> Block {
    let mut b = BlockBuilder::new(pc, 0);
    b.insn_start(InsnStart {
        pc,
        next_pc: next,
        ticks: 0,
        live: Vec::new(),
    });
    b.charge(1);
    let addr = b.imm(Type::I64, Const::Int(u128::from(store_at)));
    let value = b.imm(Type::I64, Const::Int(0));
    b.store(
        Type::I64,
        addr,
        value,
        MemOp::store(rsemu_core::value::Width::U8),
    );
    let t = b.imm(Type::I64, Const::Int(u128::from(next)));
    b.insn_start(InsnStart {
        pc: next,
        next_pc: next,
        ticks: 1,
        live: vec![(PC, t)],
    });
    b.exit_tb();
    b.finish()
}

/// A two-block loop whose first block writes into the **second** block's
/// page every time it runs, and whose second block writes somewhere
/// nothing was ever lifted from.
///
/// A self-modifying guest, in the shape that matters to a link: the
/// successor is invalidated by the predecessor, between the predecessor's
/// last instruction and the jump that would have entered it.
// Only the backend-gated chaining tests construct these, so they carry the
// same gate: a build with no host code generator compiles them unused, and
// `-D warnings` makes that an error. Found by the feature sweep on
// `--features jit` alone, which is the only configuration that has a
// dispatcher and no backend.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
struct Writer {
    translated: usize,
}

// Only the backend-gated chaining tests construct these, so they carry the
// same gate: a build with no host code generator compiles them unused, and
// `-D warnings` makes that an error. Found by the feature sweep on
// `--features jit` alone, which is the only configuration that has a
// dispatcher and no backend.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
impl<H: ?Sized> Frontend<H> for Writer {
    fn epoch(&mut self) -> Epoch {
        Epoch::default()
    }
    fn key(&mut self) -> u64 {
        0
    }
    fn pc_slot(&self) -> RegSlot {
        PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        self.translated += 1;
        let (next, at) = if pc == 0x1000 {
            (0x2000, 0x2000)
        } else {
            (0x1000, 0x9000)
        };
        Ok(Translation {
            block: writer(pc, next, at),
            page: pc & !PAGE_MASK,
            insns: 1,
        })
    }
}

/// The measurement this whole mechanism exists for, asserted rather than
/// assumed: a compiled chain is *entered by a jump*, and every block past
/// the first is reached without returning to this loop at all.
///
/// [`DispatchStats::chained`] does not say this — it was above zero long
/// before a link reached generated code — which is exactly why
/// [`DispatchStats::linked`] is a separate counter.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_compiled_chain_past_its_first_block_never_returns_to_this_loop() {
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64))
        .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    // Once round to lift and compile the four blocks.
    d.run(&mut f, &mut h, 0x1000, 8).expect("runs");
    let before = d.stats().linked;
    let run = d.run(&mut f, &mut h, 0x1000, 64).expect("runs");
    assert_eq!(run.blocks, 64);
    assert_eq!(run.insns, 64);
    assert_eq!(run.stop, Stop::Budget);
    assert_eq!(
        d.stats().linked - before,
        63,
        "every block but the first was entered by a jump"
    );
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

/// The safe point, inside a chain that never unwinds.
///
/// A link is a jump from one block's code into another's, so the loop that
/// used to test the flag between them is not running. [`Chain::step`] tests
/// it instead, and this is what says so: the flag goes up while a chain is
/// mid-flight and the run stops at the very next boundary, with the guest
/// standing where the unlinked dispatcher would have left it.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_raised_exit_flag_stops_a_linked_chain_at_the_next_boundary() {
    let flag = ExitFlag::default();
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64))
        .with_exit_flag(flag.clone())
        .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut f = Gate {
        chain: chain(4, 0x1010),
        seen: Vec::new(),
        limit: usize::MAX,
    };
    let mut h = Host::default();
    d.run(&mut f, &mut h, 0x1000, 8).expect("runs");
    assert!(d.stats().linked > 0, "nothing was linked");

    // The flag goes up *during* the chain: `Gate::enter` is called from
    // inside generated code at every boundary, so raising it at the third
    // one is raising it with a compiled block in flight.
    struct Raiser {
        inner: Gate,
        flag: ExitFlag,
        at: usize,
        seen: usize,
    }
    impl<H: ?Sized> Frontend<H> for Raiser {
        fn epoch(&mut self) -> Epoch {
            Frontend::<H>::epoch(&mut self.inner)
        }
        fn enter(&mut self, pc: u64, host: &mut H) -> Result<Entry> {
            self.seen += 1;
            if self.seen == self.at {
                self.flag.raise();
            }
            Frontend::<H>::enter(&mut self.inner, pc, host)
        }
        fn key(&mut self) -> u64 {
            Frontend::<H>::key(&mut self.inner)
        }
        fn pc_slot(&self) -> RegSlot {
            Frontend::<H>::pc_slot(&self.inner)
        }
        fn translate(&mut self, pc: u64) -> Result<Translation> {
            Frontend::<H>::translate(&mut self.inner, pc)
        }
    }

    let mut r = Raiser {
        inner: f,
        flag,
        at: 3,
        seen: 0,
    };
    let run = d.run(&mut r, &mut h, 0x1000, 64).expect("runs");
    assert_eq!(run.stop, Stop::Exit);
    // Three boundaries were entered, so three blocks ran and the fourth
    // did not: the flag was honoured within one block of being raised.
    assert_eq!(run.blocks, 3);
    assert_eq!(run.insns, 3);
    assert_eq!(run.pc, 0x100c);
}

/// Self-modifying code, one level down: a block that writes into its
/// successor's page must not be *jumped into* it either.
///
/// The drain happens at the boundary inside generated code, before the
/// successor is chosen, which is the same order [`Dispatcher::run`] uses
/// and the reason a link cannot outrun an invalidation.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_block_that_writes_into_its_successors_page_is_not_linked_to_it() {
    let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut fi = Writer { translated: 0 };
    let mut hi = Host::default();
    let a = interpreted.run(&mut fi, &mut hi, 0x1000, 12).expect("runs");

    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64))
        .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut f = Writer { translated: 0 };
    let mut h = Host::default();
    let b = d.run(&mut f, &mut h, 0x1000, 12).expect("runs");

    assert_eq!(a, b, "a linked chain saw what the interpreter saw");
    assert_eq!(hi.slots, h.slots);
    // The predecessor never links to a successor its own store killed, so
    // the successor is lifted afresh on every pass — six of them, plus the
    // predecessor's one. Five invalidations rather than six: the first
    // pass writes into a page nothing had been lifted from yet.
    assert_eq!(d.stats().smc, 5, "the successor was invalidated each pass");
    assert_eq!(d.stats().translated, fi.translated as u64);
    assert_eq!(f.translated, 7);
    // The other edge is linkable and was linked, so this is not a run in
    // which linking simply never happened.
    assert!(d.stats().linked > 0, "nothing was linked");
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

/// The other self-modifying shape: a block that writes into its **own**
/// page, so the block a chain is standing on is the one the drain removes.
///
/// [`Chain::step`] asks whether its predecessor survived only when the
/// drain invalidated something, and this is the run in which it always
/// did: the first block of the loop is gone at every boundary it reaches,
/// its id is dead, and nothing may be patched from it or followed out of
/// it. The chain has to agree with the interpreter block for block anyway
/// — and leave the cache with no link pointing at a reused slot, which is
/// what a predecessor wrongly kept would eventually produce.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_block_that_writes_into_its_own_page_is_never_a_links_predecessor() {
    struct Own {
        translated: usize,
    }
    impl<H: ?Sized> Frontend<H> for Own {
        fn epoch(&mut self) -> Epoch {
            Epoch::default()
        }
        fn key(&mut self) -> u64 {
            0
        }
        fn pc_slot(&self) -> RegSlot {
            PC
        }
        fn translate(&mut self, pc: u64) -> Result<Translation> {
            self.translated += 1;
            // The block at 0x1000 stores into 0x1000's page — its own —
            // and the one at 0x2000 stores where nothing was lifted from.
            let (next, at) = if pc == 0x1000 {
                (0x2000, 0x1008)
            } else {
                (0x1000, 0x9000)
            };
            Ok(Translation {
                block: writer(pc, next, at),
                page: pc & !PAGE_MASK,
                insns: 1,
            })
        }
    }

    let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut fi = Own { translated: 0 };
    let mut hi = Host::default();
    let a = interpreted.run(&mut fi, &mut hi, 0x1000, 12).expect("runs");

    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64))
        .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
    let mut f = Own { translated: 0 };
    let mut h = Host::default();
    let b = d.run(&mut f, &mut h, 0x1000, 12).expect("runs");

    assert_eq!(a, b, "a linked chain saw what the interpreter saw");
    assert_eq!(hi.slots, h.slots);
    assert_eq!(hi.ticks, h.ticks);
    // Six passes, and the self-writing block is lifted afresh on each: it
    // invalidates itself every time it runs.
    assert_eq!(d.stats().smc, 6, "the writer was invalidated each pass");
    assert_eq!(d.stats().smc, interpreted.stats().smc);
    assert_eq!(f.translated, fi.translated);
    assert_eq!(f.translated, 7);
    // Nothing was ever patched *from* the block that kills itself: the
    // only edge that survives a pass is the one out of the other block,
    // and that one is re-made each time its target is lifted again.
    assert_eq!(d.cache_stats().links, interpreted.cache_stats().links);
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

/// A host that lets a block store its own slots at an exit
/// ([`FastMem::slot_store_plan`]), under a chain.
///
/// The dispatcher compiles for the host it is about to run against, so
/// against this one every exit of every block stores the PC slot itself
/// and the chain thunk's publish finds the boundary already published.
/// What a chain then reads the successor's PC out of is that slot — so a
/// link that followed a stale one would go to the wrong block, and the
/// run would not agree with the interpreter about where it stopped.
#[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
#[test]
fn a_chain_whose_exits_store_their_own_slots_goes_where_the_interpreter_goes() {
    /// [`Host`], with its slots offered for writing, counting the writes
    /// that still arrive as calls.
    #[derive(Default)]
    struct Direct {
        inner: Host,
        calls: u64,
    }
    impl IrHost for Direct {
        fn read_slot(&mut self, slot: RegSlot) -> u128 {
            self.inner.read_slot(slot)
        }
        fn write_slot(&mut self, slot: RegSlot, value: u128) {
            self.calls += 1;
            self.inner.write_slot(slot, value);
        }
        fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
            self.inner.load(mem, addr)
        }
        fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
            self.inner.store(mem, addr, value)
        }
        fn charge(&mut self, ticks: u64) {
            self.inner.charge(ticks);
        }
        fn insn_start(&mut self, mark: &InsnStart) {
            self.inner.insn_start(mark);
        }
        fn spent(&self) -> bool {
            self.inner.spent()
        }
    }
    impl StoreLog for Direct {
        fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
            self.inner.drain_dirty(sink);
        }
    }
    impl FastMem for Direct {
        fn slot_plan(&mut self) -> Option<crate::SlotPlan> {
            Some(crate::SlotPlan {
                base: self.inner.slots.as_ptr(),
            })
        }
        fn slot_store_plan(&mut self) -> Option<crate::SlotStorePlan> {
            Some(crate::SlotStorePlan {
                base: self.inner.slots.as_mut_ptr(),
                len: self.inner.slots.len(),
            })
        }
    }

    for allowance in [None, Some(5), Some(17)] {
        let fresh = || Host {
            allowance,
            ..Host::default()
        };
        let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(64));
        let mut fi = chain(4, 0x1010);
        let mut hi = fresh();
        let a = interpreted.run(&mut fi, &mut hi, 0x1000, 64).expect("runs");

        let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64))
            .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"));
        let mut f = chain(4, 0x1010);
        let mut h = Direct {
            inner: fresh(),
            calls: 0,
        };
        let b = d.run(&mut f, &mut h, 0x1000, 64).expect("runs");

        assert_eq!(a, b, "allowance {allowance:?}");
        assert_eq!(hi.slots, h.inner.slots, "allowance {allowance:?}");
        assert_eq!(hi.ticks, h.inner.ticks, "allowance {allowance:?}");
        assert!(d.stats().compiled > 0, "nothing was compiled");
        assert!(d.stats().linked > 0, "nothing was linked");
        // Every one of these blocks leaves through a terminator whose
        // boundary binds the PC, and every one of those stored it itself.
        assert_eq!(h.calls, 0, "an exit still published through the call");
        assert_eq!(d.cache_stats().stale_links, 0);
        d.cache().check().expect("consistent");
    }
}

/// A code buffer small enough to fill and be thrown away under a running
/// guest, which is the one thing a link may never follow into.
///
/// A [`CodeRef`] from before a reset names whatever took its index, and a
/// link resolved from one would be a jump into another block's code — or
/// into the middle of an instruction. [`Chain`] refuses a reference whose
/// generation is not the one the engine is serving, and this is what says
/// so: the run still agrees with the interpreter, block for block and tick
/// for tick, with the buffer resetting throughout.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
#[test]
fn a_code_buffer_reset_under_a_running_chain_is_never_jumped_into() {
    // `Writer` invalidates its own successor on every pass, so the
    // engine compiles for ever and a one-page buffer fills again and
    // again — which is the churn this needs and a static loop cannot
    // produce.
    let mut interpreted = Dispatcher::with_cache(BlockCache::with_capacity(256));
    let mut hi = Host::default();
    let a = interpreted
        .run(&mut Writer { translated: 0 }, &mut hi, 0x1000, 400)
        .expect("runs");

    let engine = crate::host::Engine::with_capacity(4096).expect("a W^X code buffer");
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(256)).eager().with_backend(engine);
    let mut h = Host::default();
    let b = d
        .run(&mut Writer { translated: 0 }, &mut h, 0x1000, 400)
        .expect("runs");

    assert!(
        d.backend().expect("a backend").stats().resets > 0,
        "the buffer never filled, so this proves nothing"
    );
    assert!(d.stats().linked > 0, "nothing was linked");
    assert_eq!(a, b, "a chain across a reset saw what the interpreter saw");
    assert_eq!(hi.slots, h.slots);
    assert_eq!(hi.ticks, h.ticks);
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

#[test]
fn a_raised_exit_flag_stops_at_a_block_boundary() {
    let flag = ExitFlag::default();
    let mut d = Dispatcher::new().with_exit_flag(flag.clone());
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    assert_eq!(
        d.run(&mut f, &mut h, 0x1000, 10).expect("runs").stop,
        Stop::Budget
    );
    flag.raise();
    let run = d.run(&mut f, &mut h, 0x1000, 10).expect("runs");
    assert_eq!(run.stop, Stop::Exit);
    assert_eq!(run.blocks, 0, "no block starts once the flag is up");
}

#[test]
fn an_epoch_change_between_runs_resynchronises_the_cache() {
    let mut d = Dispatcher::new();
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    d.run(&mut f, &mut h, 0x1000, 20).expect("runs");
    assert_eq!(d.stats().translated, 4);
    f.epoch.topology += 1;
    d.run(&mut f, &mut h, 0x1000, 20).expect("runs");
    assert_eq!(d.stats().resyncs, 1);
    assert_eq!(d.stats().translated, 8, "every block was lifted again");
}

/// A [`Ring`] that records every PC it was entered at and refuses to
/// enter the `limit`th.
struct Gate {
    chain: Ring,
    seen: Vec<u64>,
    limit: usize,
}

impl<H: ?Sized> Frontend<H> for Gate {
    fn epoch(&mut self) -> Epoch {
        Frontend::<H>::epoch(&mut self.chain)
    }
    fn enter(&mut self, pc: u64, _host: &mut H) -> Result<Entry> {
        self.seen.push(pc);
        Ok(if self.seen.len() > self.limit {
            Entry::Leave
        } else {
            Entry::Ready
        })
    }
    fn key(&mut self) -> u64 {
        Frontend::<H>::key(&mut self.chain)
    }
    fn pc_slot(&self) -> RegSlot {
        Frontend::<H>::pc_slot(&self.chain)
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        Frontend::<H>::translate(&mut self.chain, pc)
    }
}

#[test]
fn a_boundary_hook_is_called_once_per_block_chained_or_not() {
    // The property `cpu::riscv::engine` depends on for its cycle counter:
    // a chained successor is entered exactly as an unchained one is, so a
    // guest that charges for its entry fetch charges the same whichever
    // way the block was reached.
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = Gate {
        chain: chain(4, 0x1010),
        seen: Vec::new(),
        limit: usize::MAX,
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 40).expect("runs");
    assert_eq!(run.blocks, 40);
    assert_eq!(f.seen.len(), 40, "one entry per block, chained included");
    assert!(d.stats().chained > 0, "and chaining really happened");
    // The PCs are the ones the blocks ran at, in order, round the loop.
    assert_eq!(&f.seen[..5], &[0x1000, 0x1004, 0x1008, 0x100c, 0x1000]);
}

/// A frontend that computes its key in `enter`, as the RISC-V engine does,
/// and records what `key` was asked for and whether `enter` had run.
struct Ordered {
    chain: Ring,
    entered: Option<u64>,
    asked: Vec<(Option<u64>, u64)>,
}

impl<H: ?Sized> Frontend<H> for Ordered {
    fn epoch(&mut self) -> Epoch {
        self.chain.epoch
    }
    fn enter(&mut self, pc: u64, _host: &mut H) -> Result<Entry> {
        self.entered = Some(pc);
        Ok(Entry::Ready)
    }
    fn key(&mut self) -> u64 {
        let key = self.entered.unwrap_or(u64::MAX);
        self.asked.push((self.entered, key));
        key
    }
    fn pc_slot(&self) -> RegSlot {
        Frontend::<H>::pc_slot(&self.chain)
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        Frontend::<H>::translate(&mut self.chain, pc)
    }
}

#[test]
fn a_boundary_hook_runs_before_the_key_it_computes_is_read() {
    // The order is documented and load-bearing: `cpu::riscv::engine`
    // resolves its entry fetch to a physical page in `enter` and *is* that
    // page in `key`. Asked the other way round, every block would be
    // cached under its predecessor's world — which on a guest whose blocks
    // share a page is invisible until one of them does not.
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = Ordered {
        chain: chain(4, 0x1010),
        entered: None,
        asked: Vec::new(),
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 12).expect("runs");
    assert_eq!(run.blocks, 12);
    assert_eq!(f.asked.len(), 12, "one key per block");
    assert!(
        f.asked.iter().all(|&(entered, key)| entered == Some(key)),
        "`key` was asked before `enter` set it: {:?}",
        f.asked
    );
}

#[test]
fn a_frontend_that_declines_a_boundary_stops_the_run_there() {
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = Gate {
        chain: chain(4, 0x1010),
        seen: Vec::new(),
        limit: 3,
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 40).expect("runs");
    assert_eq!(run.stop, Stop::Declined);
    assert_eq!(run.blocks, 3, "the declined block did not run");
    assert_eq!(run.insns, 3);
    assert_eq!(run.pc, 0x100c, "and the guest is left standing at it");
    assert_eq!(h.ticks, 3, "the declined block charged nothing");
}

/// A [`Ring`] whose topology generation moves partway through a run.
struct Shifting {
    chain: Ring,
    seen: usize,
    at: usize,
}

impl<H: ?Sized> Frontend<H> for Shifting {
    fn epoch(&mut self) -> Epoch {
        self.seen += 1;
        if self.seen > self.at {
            self.chain.epoch.topology = 1;
        }
        self.chain.epoch
    }
    fn key(&mut self) -> u64 {
        Frontend::<H>::key(&mut self.chain)
    }
    fn pc_slot(&self) -> RegSlot {
        Frontend::<H>::pc_slot(&self.chain)
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        Frontend::<H>::translate(&mut self.chain, pc)
    }
}

#[test]
fn a_retopology_partway_through_a_run_is_seen_before_the_next_block() {
    // The window chaining opens and this closes: a guest store can remap
    // an address space, a store ends its block, and the *next* block of
    // the chain would otherwise come out of a cache lifted through the
    // topology that store replaced. The epoch is therefore read at every
    // boundary rather than once per run.
    let mut d = Dispatcher::with_cache(BlockCache::with_capacity(64));
    let mut f = Shifting {
        chain: chain(4, 0x1010),
        seen: 0,
        at: 5,
    };
    let mut h = Host::default();
    let run = d.run(&mut f, &mut h, 0x1000, 20).expect("runs");
    assert_eq!(run.blocks, 20, "the run still finishes");
    assert_eq!(d.stats().resyncs, 1, "and resynchronised inside it");
    assert_eq!(
        d.stats().translated,
        8,
        "four blocks before the flush and four after"
    );
    // The predecessor is dropped with the cache, so no link is followed
    // into a slot the flush retired.
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

#[test]
fn a_key_change_is_a_different_translation_at_the_same_pc() {
    let mut d = Dispatcher::new();
    let mut f = chain(4, 0x1010);
    let mut h = Host::default();
    d.run(&mut f, &mut h, 0x1000, 20).expect("runs");
    f.key = 1;
    d.run(&mut f, &mut h, 0x1000, 20).expect("runs");
    assert_eq!(d.stats().translated, 8);
    assert_eq!(d.cache_stats().stale_links, 0);
    d.cache().check().expect("consistent");
}

/// The jump table: a chain entering blocks it has already stepped to,
/// without the step.
///
/// Every test here runs one guest twice against the same host type — once
/// answering [`FastMem::jumps`] and once not — and requires the two runs to
/// be the same run: where it stopped and why, what retired, every boundary
/// the host was told of in order, every tick. That is the claim. The second
/// thing each asserts is that the table was really used, since a run in
/// which nothing jumped agrees with itself for free.
#[cfg(any(
    all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
mod jumping {
    use super::*;

    /// The slot [`Modal`] keys its blocks on.
    const MODE: RegSlot = RegSlot(1);
    /// The slot [`Aimed`]'s first block takes the address it stores to from.
    const AIM: RegSlot = RegSlot(2);

    /// A host that jumps where the contract lets it, and says what it saw.
    #[derive(Default)]
    struct Jumper {
        inner: Host,
        jumping: bool,
        /// Every boundary announced, in order.
        trace: Vec<u64>,
        /// Flip [`MODE`] every this many charges, or never.
        flip: Option<u64>,
        /// Values for [`AIM`], each at the charge it is set at.
        aims: Vec<(u64, u64)>,
        charges: u64,
        taken: u64,
        /// Jumps whose note was not the one left for that block.
        wrong: u64,
    }

    impl IrHost for Jumper {
        fn read_slot(&mut self, slot: RegSlot) -> u128 {
            self.inner.read_slot(slot)
        }
        fn write_slot(&mut self, slot: RegSlot, value: u128) {
            self.inner.write_slot(slot, value);
        }
        fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
            self.inner.load(mem, addr)
        }
        fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
            self.inner.store(mem, addr, value)
        }
        fn charge(&mut self, ticks: u64) {
            self.inner.charge(ticks);
            self.charges += 1;
            if self.flip.is_some_and(|n| self.charges.is_multiple_of(n)) {
                self.inner.slots[MODE.0 as usize] ^= 1;
            }
            for &(at, value) in &self.aims {
                if at == self.charges {
                    self.inner.slots[AIM.0 as usize] = value;
                }
            }
        }
        fn insn_start(&mut self, mark: &InsnStart) {
            self.trace.push(mark.pc);
        }
        fn spent(&self) -> bool {
            self.inner.spent()
        }
    }

    impl StoreLog for Jumper {
        fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
            self.inner.drain_dirty(sink);
        }
    }

    impl FastMem for Jumper {
        fn jumps(&self) -> bool {
            self.jumping
        }
        fn jump_key(&mut self, _pc: u64) -> Option<u64> {
            // Everything a step would have stopped for or acted on, and
            // everything the frontend keys a block on.
            if self.inner.spent() || !self.inner.dirty.is_empty() {
                return None;
            }
            Some(self.inner.slots[MODE.0 as usize])
        }
        fn jump_note(&mut self) -> u64 {
            self.inner.slots[PC.0 as usize]
        }
        fn jump_taken(&mut self, note: u64) {
            self.taken += 1;
            if note != self.inner.slots[PC.0 as usize] {
                self.wrong += 1;
            }
        }
    }

    /// A ring whose blocks depend on a slot of the host: under mode zero a
    /// block goes on by `step`, under mode one by twice that.
    struct Modal {
        step: u64,
        limit: u64,
        key: u64,
        entered: usize,
    }

    impl Frontend<Jumper> for Modal {
        fn epoch(&mut self) -> Epoch {
            Epoch::default()
        }
        fn enter(&mut self, _pc: u64, host: &mut Jumper) -> Result<Entry> {
            self.entered += 1;
            self.key = host.inner.slots[MODE.0 as usize];
            Ok(Entry::Ready)
        }
        fn key(&mut self) -> u64 {
            self.key
        }
        fn pc_slot(&self) -> RegSlot {
            PC
        }
        fn translate(&mut self, pc: u64) -> Result<Translation> {
            let by = self.step << self.key;
            let next = if pc + by >= self.limit {
                0x1000
            } else {
                pc + by
            };
            Ok(Translation {
                block: computed(pc, next, 0xdead_0000 | pc),
                page: pc & !PAGE_MASK,
                insns: 1,
            })
        }
    }

    fn compiled() -> Dispatcher {
        Dispatcher::with_cache(BlockCache::with_capacity(64))
            .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer"))
    }

    /// Run `budgets` in turn from 0x1000, each from where the last stopped,
    /// with and without the table, and hand back both.
    fn both<F: Frontend<Jumper>>(
        mut front: impl FnMut() -> F,
        host: impl Fn() -> Jumper,
        exit: Option<&ExitFlag>,
        budgets: &[usize],
    ) -> [(Vec<Run>, Jumper, Dispatcher); 2] {
        [false, true].map(|jumping| {
            let mut d = compiled();
            if let Some(flag) = exit {
                d = d.with_exit_flag(flag.clone());
            }
            let mut f = front();
            let mut h = host();
            h.jumping = jumping;
            let mut pc = 0x1000;
            let mut runs = Vec::new();
            for &budget in budgets {
                let run = d.run(&mut f, &mut h, pc, budget).expect("runs");
                pc = run.pc;
                runs.push(run);
            }
            (runs, h, d)
        })
    }

    fn same(a: &(Vec<Run>, Jumper, Dispatcher), b: &(Vec<Run>, Jumper, Dispatcher)) {
        assert_eq!(a.0, b.0, "the runs");
        assert_eq!(a.1.inner.slots, b.1.inner.slots, "the guest's state");
        assert_eq!(a.1.inner.ticks, b.1.inner.ticks, "the ticks");
        assert_eq!(a.1.trace, b.1.trace, "every boundary, in order");
        assert_eq!(a.2.stats().blocks, b.2.stats().blocks);
        assert_eq!(a.2.stats().translated, b.2.stats().translated);
        assert_eq!(a.2.stats().compiled, b.2.stats().compiled);
        assert_eq!(a.2.stats().smc, b.2.stats().smc);
        assert_eq!(a.1.wrong, 0);
        assert_eq!(b.1.wrong, 0);
        assert_eq!(a.2.jumped(), 0, "a host that does not jump never does");
        assert_eq!(a.1.taken, 0);
        assert_eq!(b.1.taken, b.2.jumped(), "the host hears of every jump");
        b.2.cache().check().expect("consistent");
    }

    fn ring() -> Computed {
        Computed {
            step: 4,
            limit: 0x1020,
        }
    }

    #[test]
    fn a_computed_exit_reaches_a_block_the_chain_has_entered_without_a_step() {
        let [plain, jumped] = both(ring, Jumper::default, None, &[16, 64]);
        same(&plain, &jumped);
        assert_eq!(jumped.0[1].blocks, 64);
        assert_eq!(jumped.0[1].stop, Stop::Budget);
        // The second run: one block entered by the dispatcher, each of the
        // eight in the ring stepped to once, and every boundary after that
        // crossed by the table.
        assert_eq!(jumped.2.jumped(), 64 - 1 - 8);
    }

    #[test]
    fn the_block_budget_ends_a_chain_of_jumps_where_it_ends_a_chain_of_steps() {
        for budget in [2, 9, 10, 11, 23] {
            let [plain, jumped] = both(ring, Jumper::default, None, &[16, budget, budget]);
            same(&plain, &jumped);
            assert_eq!(jumped.0[2].blocks, budget);
            assert_eq!(jumped.0[2].stop, Stop::Budget);
        }
        let [_, jumped] = both(ring, Jumper::default, None, &[16, 23]);
        assert!(jumped.2.jumped() > 0, "nothing jumped");
    }

    #[test]
    fn a_spent_allowance_is_found_at_the_boundary_a_step_would_have_found_it_at() {
        let host = || Jumper {
            inner: Host::within(41),
            ..Jumper::default()
        };
        let [plain, jumped] = both(ring, host, None, &[16, 64]);
        same(&plain, &jumped);
        assert_eq!(jumped.0[1].stop, Stop::Spent);
        assert!(jumped.2.jumped() > 0, "nothing jumped");
    }

    #[test]
    fn a_chain_with_an_exit_flag_never_jumps() {
        let flag = ExitFlag::default();
        let [plain, jumped] = both(ring, Jumper::default, Some(&flag), &[16, 64]);
        same(&plain, &jumped);
        assert_eq!(jumped.2.jumped(), 0);
    }

    #[test]
    fn the_same_pc_under_another_key_is_another_block() {
        // The mode flips every five charges, so every PC of the ring is
        // reached under both, and a table keyed on the PC alone would go
        // on by the wrong stride.
        let front = || Modal {
            step: 4,
            limit: 0x1040,
            key: 0,
            entered: 0,
        };
        let host = || Jumper {
            flip: Some(5),
            ..Jumper::default()
        };
        let [plain, jumped] = both(front, host, None, &[64, 200]);
        same(&plain, &jumped);
        assert!(jumped.2.jumped() > 0, "nothing jumped");
    }

    #[test]
    fn a_store_into_translated_code_empties_the_table() {
        // `Writer`'s first block writes into its second's page each time
        // round, so the second is lifted again on every pass, with or
        // without a table: a jump taken on the strength of an entry from
        // before the store would run the block the store killed.
        let [plain, jumped] = both(
            || Writer { translated: 0 },
            Jumper::default,
            None,
            &[12, 12],
        );
        same(&plain, &jumped);
        assert!(jumped.2.stats().smc > 0);
    }

    /// A ring of four blocks a page apart, the first of which stores to
    /// wherever [`AIM`] points.
    struct Aimed;

    impl Frontend<Jumper> for Aimed {
        fn epoch(&mut self) -> Epoch {
            Epoch::default()
        }
        fn key(&mut self) -> u64 {
            0
        }
        fn pc_slot(&self) -> RegSlot {
            PC
        }
        fn translate(&mut self, pc: u64) -> Result<Translation> {
            let next = if pc == 0x4000 { 0x1000 } else { pc + 0x1000 };
            if pc != 0x1000 {
                return Ok(Translation {
                    block: computed(pc, next, 0xdead_0000 | pc),
                    page: pc & !PAGE_MASK,
                    insns: 1,
                });
            }
            let mut b = BlockBuilder::new(pc, 0);
            b.insn_start(InsnStart {
                pc,
                next_pc: next,
                ticks: 0,
                live: Vec::new(),
            });
            b.charge(1);
            let addr = b.get_slot(Type::I64, AIM);
            let value = b.imm(Type::I64, Const::Int(0));
            b.store(
                Type::I64,
                addr,
                value,
                MemOp::store(rsemu_core::value::Width::U8),
            );
            let t = b.imm(Type::I64, Const::Int(u128::from(next)));
            b.insn_start(InsnStart {
                pc: next,
                next_pc: next,
                ticks: 1,
                live: vec![(PC, t)],
            });
            b.exit_tb();
            Ok(Translation {
                block: b.finish(),
                page: pc & !PAGE_MASK,
                insns: 1,
            })
        }
    }

    #[test]
    fn a_block_a_store_removed_is_not_jumped_to_on_an_older_entry() {
        // The table is warm for all four blocks when the first one stores
        // into the third's page, once. The step at that boundary drains the
        // store and goes on to the second block, which is untouched; and at
        // the second block's exit nothing is pending, so the host gives a
        // key and the table is asked for the third. It must have forgotten
        // it: the block is gone, and is lifted again.
        let host = || {
            let mut h = Jumper {
                aims: vec![(41, 0x3008), (45, 0x9000)],
                ..Jumper::default()
            };
            h.inner.slots[AIM.0 as usize] = 0x9000;
            h
        };
        let [plain, jumped] = both(|| Aimed, host, None, &[16, 100]);
        same(&plain, &jumped);
        assert_eq!(jumped.2.stats().smc, 1, "the store hit translated code");
        assert_eq!(jumped.2.stats().translated, 5, "and it was lifted again");
        assert!(jumped.2.jumped() > 0, "nothing jumped");
    }

    #[test]
    fn a_fault_after_a_jump_is_reported_against_the_block_jumped_to() {
        // A ring one of whose blocks loads from nowhere: the run ends in
        // that block's fault, with the blocks ahead of it counted, whether
        // it was stepped to or jumped to.
        struct Faulty(Computed, u64);
        impl Frontend<Jumper> for Faulty {
            fn epoch(&mut self) -> Epoch {
                Epoch::default()
            }
            fn enter(&mut self, _pc: u64, host: &mut Jumper) -> Result<Entry> {
                self.1 = host.inner.slots[MODE.0 as usize];
                Ok(Entry::Ready)
            }
            fn key(&mut self) -> u64 {
                self.1
            }
            fn pc_slot(&self) -> RegSlot {
                PC
            }
            fn translate(&mut self, pc: u64) -> Result<Translation> {
                if pc != 0x101c || self.1 == 0 {
                    return Frontend::<Jumper>::translate(&mut self.0, pc);
                }
                // Under mode one the ring's last block is another block:
                // one whose second instruction loads from nowhere.
                let mut b = BlockBuilder::new(pc, 1);
                b.insn_start(InsnStart {
                    pc,
                    next_pc: pc + 2,
                    ticks: 0,
                    live: Vec::new(),
                });
                b.charge(1);
                b.insn_start(InsnStart {
                    pc: pc + 2,
                    next_pc: 0x1000,
                    ticks: 1,
                    live: Vec::new(),
                });
                b.charge(1);
                let addr = b.imm(Type::I64, Const::Int(0x7000));
                let _ = b.load(Type::I64, addr, MemOp::load(rsemu_core::value::Width::U8));
                let t = b.imm(Type::I64, Const::Int(0x1000));
                b.insn_start(InsnStart {
                    pc: 0xdead_0000,
                    next_pc: 0xdead_0000,
                    ticks: 2,
                    live: vec![(PC, t)],
                });
                b.exit_tb();
                Ok(Translation {
                    block: b.finish(),
                    page: pc & !PAGE_MASK,
                    insns: 2,
                })
            }
        }
        // The mode slot goes to one after thirty charges and stays: the
        // key moves with it, so this is also a table that goes cold and
        // warms again.
        let host = || Jumper {
            flip: Some(30),
            ..Jumper::default()
        };
        let [plain, jumped] = both(|| Faulty(ring(), 0), host, None, &[16, 64]);
        same(&plain, &jumped);
        assert!(
            matches!(jumped.0[1].stop, Stop::Fault(_)),
            "{:?}",
            jumped.0[1]
        );
        assert!(jumped.2.jumped() > 0, "nothing jumped");
    }
}

// ---- the register-resident self-link loop --------------------------------

#[cfg(all(feature = "jit-x86", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod fast_loop {
    use super::*;
    use rsemu_ir::{Cond, IrHost, Opcode};

    struct Looping {
        slots: [u64; 8],
        ticks: u64,
        dirty: DirtyPages,
    }

    impl IrHost for Looping {
        fn read_slot(&mut self, slot: RegSlot) -> u128 {
            u128::from(self.slots[slot.0 as usize])
        }
        fn write_slot(&mut self, slot: RegSlot, value: u128) {
            self.slots[slot.0 as usize] = value as u64;
        }
        fn load(&mut self, _: &MemOp, _: u64) -> MemResult<u64> {
            Err(BusError::Unassigned)
        }
        fn store(&mut self, _: &MemOp, _: u64, _: u64) -> MemResult {
            Ok(())
        }
        fn charge(&mut self, ticks: u64) {
            self.ticks += ticks;
        }
        fn insn_start(&mut self, _: &InsnStart) {}
    }

    impl StoreLog for Looping {
        fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
            self.dirty.drain_dirty(sink);
        }
    }

    impl FastMem for Looping {
        fn slot_plan(&mut self) -> Option<crate::SlotPlan> {
            Some(crate::SlotPlan {
                base: self.slots.as_ptr(),
            })
        }
        fn slot_store_plan(&mut self) -> Option<crate::SlotStorePlan> {
            Some(crate::SlotStorePlan {
                base: self.slots.as_mut_ptr(),
                len: self.slots.len(),
            })
        }
        fn links(&self) -> bool {
            true
        }
        fn link_room(&mut self) -> u64 {
            1 << 40
        }
    }

    fn swap_loop(taken: bool) -> Block {
        let mark = |pc, next_pc, ticks, live| InsnStart {
            pc,
            next_pc,
            ticks,
            live,
        };
        let mut b = BlockBuilder::new(0x1000, 0);
        b.insn_start(mark(0x1000, 0x1004, 0, Vec::new()));
        b.charge(1);
        let a = b.get_slot(Type::I64, RegSlot(1));
        let c = b.get_slot(Type::I64, RegSlot(2));
        let n = b.get_slot(Type::I64, RegSlot(3));
        let one = b.imm(Type::I64, Const::Int(1));
        let zero = b.imm(Type::I64, Const::Int(0));
        let next = b.binary(Opcode::SUB, Type::I64, n, one);
        let done = b.setcond(Cond::Eq, Type::I64, next, zero);
        let br = b.emit_raw(
            Opcode::BRCOND,
            Type::I64,
            None,
            None,
            &[done],
            None,
            None,
            0,
        );
        let count = if taken {
            b.binary(Opcode::AND, Type::I64, next, next)
        } else {
            next
        };
        let live = vec![(RegSlot(1), c), (RegSlot(2), a), (RegSlot(3), count)];
        b.insn_start(mark(0x1000, 0x1000, 1, live));
        b.emit_raw(
            Opcode::GOTO_TB,
            Type::I64,
            None,
            None,
            &[],
            Some(Const::Int(0x1000)),
            None,
            0,
        );
        b.patch_aux(br, b.next_index() as u32);
        let live = vec![(RegSlot(1), c), (RegSlot(2), a), (RegSlot(3), next)];
        b.insn_start(mark(0x2000, 0x2000, 1, live));
        b.exit_tb();
        b.finish()
    }

    struct One(bool);

    impl<H: ?Sized> Frontend<H> for One {
        fn epoch(&mut self) -> Epoch {
            Epoch::default()
        }
        fn key(&mut self) -> u64 {
            0
        }
        fn pc_slot(&self) -> RegSlot {
            PC
        }
        fn translate(&mut self, pc: u64) -> Result<Translation> {
            Ok(Translation {
                block: swap_loop(self.0),
                page: pc & !PAGE_MASK,
                insns: 1,
            })
        }
    }

    fn check(taken: bool) {
        let run = |mut d: Dispatcher| {
            let mut h = Looping {
                slots: [0, 11, 22, 5, 0, 0, 0, 0],
                ticks: 0,
                dirty: DirtyPages::default(),
            };
            d.run(&mut One(taken), &mut h, 0x1000, 5).expect("runs");
            (h.slots, h.ticks)
        };
        let interpreted = run(Dispatcher::with_cache(BlockCache::with_capacity(8)));
        let compiled = run(Dispatcher::with_cache(BlockCache::with_capacity(8))
            .eager()
            .with_backend(crate::host::Engine::new().expect("a W^X code buffer")));
        assert_eq!(compiled, interpreted);
    }

    #[test]
    fn a_fast_loop_moves_its_carried_registers_in_parallel() {
        check(false);
    }

    #[test]
    fn a_value_computed_on_the_back_edge_does_not_panic_the_compiler() {
        check(true);
    }
}
