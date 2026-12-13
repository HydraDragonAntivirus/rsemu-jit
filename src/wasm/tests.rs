//! The backend's own differential: a generated module against `ir::Interp`.
//!
//! CLAUDE.md makes a guest's interpreter the oracle for its frontend; one
//! level down, [`Interp`] is the oracle for every host backend. This is that
//! differential **at the IR**, and unlike [`jit::arm64`](crate::arm64)'s
//! it runs everywhere: blocks over the compiled opcode set, executed twice
//! against two identical hosts, compared on every observable temporary, every
//! guest slot, the tick count, guest memory, the boundary count and the
//! outcome.
//!
//! "Every observable temporary" is narrower here than on a native backend and
//! the difference is real: a temporary no [`InsnStart`] names lives in a wasm
//! local, which stops existing when the function returns, so the comparison is
//! over the write-through set. That is not a gap in the checking — it is the
//! set the *guest* can observe, because publishing is what makes a temporary
//! reach architectural state — but it is worth knowing which set is compared,
//! and it is why nearly every block below publishes what it computed.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::CodeRef;
use rsemu_core::error::BusError;
use rsemu_core::space::MemResult;
use rsemu_core::value::Width;
use rsemu_ir::{
    Block, BlockBuilder, Cond, Const, InsnStart, Interp, IrHost, MemOp, Opcode, Outcome, RegSlot,
    Sign, Temp, Type, bitfield_aux, verify,
};

use super::abi::{frame_bytes, temp_offset};
use super::compile::{Refusal, compile, compiles};
use super::exec;
use super::rt::Engine;

/// How many guest state slots the generator uses.
const SLOTS: u16 = 8;
/// Where the test machine's RAM starts.
const BASE: u64 = 0x1000;
/// How much of it there is.
const RAM: u64 = 512;

// ---------------------------------------------------------------------------
// The host both engines run against
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Host {
    slots: BTreeMap<u16, u128>,
    ram: BTreeMap<u64, u8>,
    ticks: u64,
    boundaries: Vec<u64>,
    /// The tick count past which [`IrHost::spent`] answers `true`.
    allowance: u64,
    loads: u64,
    stores: u64,
}

impl Host {
    fn new() -> Host {
        let mut h = Host {
            slots: BTreeMap::new(),
            ram: BTreeMap::new(),
            ticks: 0,
            boundaries: Vec::new(),
            allowance: u64::MAX,
            loads: 0,
            stores: 0,
        };
        for i in 0..RAM {
            h.ram
                .insert(BASE + i, (i as u8).wrapping_mul(31).wrapping_add(7));
        }
        for s in 0..SLOTS {
            h.slots
                .insert(s, (u128::from(s) * 0x0123_4567_89ab_cdef) ^ 0x5a5a_5a5a);
        }
        h
    }
}

impl IrHost for Host {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        self.slots.get(&slot.0).copied().unwrap_or(0)
    }

    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots.insert(slot.0, value);
    }

    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        self.loads += 1;
        // A per-access tick, so the dynamic column `InsnStart::ticks` does not
        // carry is non-zero and the two engines have to agree on it too.
        self.ticks += 1;
        let bytes = mem.size.bytes();
        if addr < BASE || addr + bytes > BASE + RAM {
            return Err(BusError::Unassigned);
        }
        let mut out = 0u64;
        for i in 0..bytes {
            out |= u64::from(self.ram.get(&(addr + i)).copied().unwrap_or(0)) << (8 * i);
        }
        Ok(out)
    }

    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        self.stores += 1;
        self.ticks += 1;
        let bytes = mem.size.bytes();
        if addr < BASE || addr + bytes > BASE + RAM {
            return Err(BusError::Unassigned);
        }
        for i in 0..bytes {
            self.ram.insert(addr + i, (value >> (8 * i)) as u8);
        }
        Ok(())
    }

    fn charge(&mut self, ticks: u64) {
        self.ticks += ticks;
    }

    fn insn_start(&mut self, mark: &InsnStart) {
        self.boundaries.push(mark.pc);
    }

    fn spent(&self) -> bool {
        self.ticks >= self.allowance
    }
}

/// Everything a run of one block can be compared on.
#[derive(Debug, PartialEq, Eq)]
struct Columns {
    outcome: Option<Outcome>,
    error: Option<String>,
    slots: BTreeMap<u16, u128>,
    ram: BTreeMap<u64, u8>,
    ticks: u64,
    boundaries: Vec<u64>,
    loads: u64,
    stores: u64,
}

fn columns(out: &rsemu_core::error::Result<Outcome>, host: Host) -> Columns {
    Columns {
        outcome: out.as_ref().ok().cloned(),
        error: out.as_ref().err().map(ToString::to_string),
        slots: host.slots,
        ram: host.ram,
        ticks: host.ticks,
        boundaries: host.boundaries,
        loads: host.loads,
        stores: host.stores,
    }
}

fn interpreted(block: &Block, mut host: Host) -> (Columns, Interp) {
    let mut interp = Interp::new();
    let out = interp.run(block, &mut host);
    (columns(&out, host), interp)
}

fn compiled(block: &Block, mut host: Host) -> (Columns, Engine, CodeRef) {
    let mut engine = Engine::with_capacity(4);
    let code = engine
        .compile(block)
        .unwrap_or_else(|e| panic!("the backend refused a block it says it compiles: {e}"));
    let out = engine
        .run(block, code, &mut host)
        .expect("a module just compiled is live");
    (columns(&out, host), engine, code)
}

/// Run `block` both ways and assert every column agrees.
fn agree(block: &Block) {
    verify(block).unwrap_or_else(|e| panic!("the test built a block verify rejects: {e}"));
    let host = Host::new();
    let (want, interp) = interpreted(block, host.clone());
    let (got, engine, code) = compiled(block, host);
    assert_eq!(want.outcome, got.outcome, "outcome");
    assert_eq!(want.error, got.error, "error");
    assert_eq!(want.ticks, got.ticks, "ticks");
    assert_eq!(want.boundaries, got.boundaries, "boundaries");
    assert_eq!(want.slots, got.slots, "guest slots");
    assert_eq!(want.ram, got.ram, "guest memory");
    assert_eq!(want.loads, got.loads, "loads");
    assert_eq!(want.stores, got.stores, "stores");
    assert_eq!(
        interp.ticks(),
        engine.ticks(),
        "the engines' own tick column"
    );
    assert_eq!(interp.boundaries(), engine.boundaries(), "boundary count");
    assert_eq!(interp.mark(), engine.mark(), "the boundary reached");
    for i in 0..block.temp_count() as u32 {
        let t = Temp(i);
        if let Some(got) = engine.temp_value(code, t) {
            let want = interp
                .temp_value(t)
                .expect("the interpreter holds every temporary");
            assert_eq!(
                u128::from(got),
                want,
                "t{i} differs: interpreted {want:#x}, compiled {got:#x}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Building blocks, over the raw builder
// ---------------------------------------------------------------------------

fn at(pc: u64, ticks: u64, live: &[(u16, Temp)]) -> InsnStart {
    InsnStart {
        pc,
        next_pc: pc + 4,
        ticks,
        live: live.iter().map(|&(s, t)| (RegSlot(s), t)).collect(),
    }
}

/// A builder standing at one open boundary.
fn started() -> BlockBuilder {
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    b
}

/// Close a block with an exit boundary publishing `live`, and an `exit_tb`.
fn wrap(mut b: BlockBuilder, live: &[(u16, Temp)]) -> Block {
    b.insn_start(at(0x104, 0, live));
    b.exit_tb();
    b.finish()
}

fn bswap(b: &mut BlockBuilder, ty: Type, a: Temp, lane: Option<u32>) -> Temp {
    let dst = b.temp(ty);
    b.emit_raw(
        Opcode::BSWAP,
        ty,
        Some(dst),
        None,
        &[a],
        lane.map(|l| Const::Int(u128::from(l))),
        None,
        0,
    );
    dst
}

fn bitfield(b: &mut BlockBuilder, op: Opcode, ty: Type, srcs: &[Temp], pos: u32, len: u32) -> Temp {
    let dst = b.temp(ty);
    b.emit_raw(
        op,
        ty,
        Some(dst),
        None,
        srcs,
        None,
        None,
        bitfield_aux(pos, len),
    );
    dst
}

fn movcond_sel(b: &mut BlockBuilder, ty: Type, sel: Temp, t: Temp, f: Temp) -> Temp {
    let dst = b.temp(ty);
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
    dst
}

/// A forward `brcond` on a one-bit selector, yielding its instruction index so
/// the target can be patched once it exists.
fn brcond_sel(b: &mut BlockBuilder, sel: Temp) -> usize {
    b.emit_raw(Opcode::BRCOND, Type::I1, None, None, &[sel], None, None, 0)
}

fn goto_tb(b: &mut BlockBuilder, pc: u64) {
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

fn lookup_and_goto(b: &mut BlockBuilder, pc: Temp) {
    b.emit_raw(
        Opcode::LOOKUP_AND_GOTO,
        Type::I64,
        None,
        None,
        &[pc],
        None,
        None,
        0,
    );
}

// ---------------------------------------------------------------------------
// Encoding, without executing
// ---------------------------------------------------------------------------

#[test]
fn every_emitted_module_decodes_and_declares_what_it_imports() {
    let mut b = started();
    let a = b.imm(Type::I64, Const::Int(0x1234_5678_9abc_def0));
    let c = b.binary(Opcode::ADD, Type::I64, a, a);
    let out = wrap(b, &[(0, c)]);
    let m = compile(&out).expect("a two-op block compiles");
    let p = exec::parse(m.module()).expect("the encoder and the decoder agree");
    // One local per temporary, plus two scratch `i64` and one scratch `i32`.
    assert_eq!(p.local_count(), out.temp_count() + 3);
    // The header is the specification's, byte for byte (§5.5.16).
    assert_eq!(&m.module()[..8], &super::emit::HEADER);
    // The frame layout the ABI documents is the one the compiler sizes.
    assert_eq!(temp_offset(0), 8);
    assert_eq!(m.frame_bytes(), frame_bytes(out.temp_count()));
}

#[test]
fn a_refusal_names_what_stopped_it() {
    // An op no lowering exists for.
    let mut b = started();
    let a = b.imm(Type::I64, Const::Int(1));
    let _ = b.binary(Opcode::DIV_S, Type::I64, a, a);
    let out = wrap(b, &[]);
    assert_eq!(compile(&out).err(), Some(Refusal::Op(Opcode::DIV_S)));

    // A type no wasm local holds.
    let mut b = started();
    let a = b.imm(Type::I128, Const::Int(1));
    let _ = b.binary(Opcode::ADD, Type::I128, a, a);
    let out = wrap(b, &[]);
    assert_eq!(compile(&out).err(), Some(Refusal::Type(Type::I128)));

    // And the message says which, because a refusal with no reason is how a
    // backend's coverage silently rots.
    assert!(
        alloc::format!("{}", Refusal::Op(Opcode::PHI)).contains("phi"),
        "a refusal must name the op"
    );
}

#[test]
fn the_compiled_set_is_what_the_module_docs_say_it_is() {
    for op in [
        Opcode::DIV_S,
        Opcode::DIV_U,
        Opcode::REM_S,
        Opcode::REM_U,
        Opcode::ADDC,
        Opcode::SUBB,
        Opcode::MULU2,
        Opcode::MULS2,
        Opcode::MULHSU,
        Opcode::ROTLC,
        Opcode::ROTRC,
        Opcode::FENCE,
        Opcode::CMPXCHG,
        Opcode::XCHG,
        Opcode::FETCH_ADD,
        Opcode::LD_EXCL,
        Opcode::ST_EXCL,
        Opcode::CALL_HELPER,
        Opcode::PHI,
    ] {
        assert!(
            !compiles(op),
            "{op} is refused in the docs and lowered here"
        );
    }
    for op in [
        Opcode::ADD,
        Opcode::LD,
        Opcode::ST,
        Opcode::INSN_START,
        Opcode::LOOKUP_AND_GOTO,
    ] {
        assert!(compiles(op), "{op} is in the list and must lower");
    }
}

#[test]
fn a_backward_branch_is_refused_rather_than_mis_nested() {
    // wasm's structured control flow cannot express one, and a backend that
    // silently emitted a forward `br` for it would be a miscompile rather than
    // a missing feature.
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    let one = b.imm(Type::I1, Const::Int(1));
    let branch = brcond_sel(&mut b, one);
    b.patch_aux(branch, 0);
    b.exit_tb();
    let out = b.finish();
    assert!(matches!(compile(&out), Err(Refusal::Shape(_))));
}

#[test]
fn a_frame_write_through_happens_only_for_a_temporary_a_boundary_names() {
    let mut b = started();
    let hidden = b.imm(Type::I64, Const::Int(1));
    let named = b.binary(Opcode::ADD, Type::I64, hidden, hidden);
    let out = wrap(b, &[(3, named)]);
    let m = compile(&out).expect("compiles");
    assert!(
        m.written_through(named),
        "a published temporary is readable"
    );
    assert!(
        !m.written_through(hidden),
        "a temporary nothing publishes stays in a wasm local"
    );
}

// ---------------------------------------------------------------------------
// Executed: agreement with the oracle
// ---------------------------------------------------------------------------

#[test]
fn arithmetic_and_logic_agree_with_the_oracle_at_every_width() {
    for ty in [Type::I32, Type::I64] {
        for (a, c) in [
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0, 1),
            (u64::MAX, 1),
            (0x8000_0000, 0x8000_0000),
        ] {
            let mut b = started();
            let x = b.imm(ty, Const::Int(u128::from(a)));
            let y = b.imm(ty, Const::Int(u128::from(c)));
            let results = [
                b.binary(Opcode::ADD, ty, x, y),
                b.binary(Opcode::SUB, ty, x, y),
                b.binary(Opcode::MUL, ty, x, y),
                b.unary(Opcode::NEG, ty, x),
                b.binary(Opcode::AND, ty, x, y),
                b.binary(Opcode::OR, ty, x, y),
                b.binary(Opcode::XOR, ty, x, y),
                b.unary(Opcode::NOT, ty, x),
                b.binary(Opcode::ANDC, ty, x, y),
                b.unary(Opcode::CLZ, ty, x),
                b.unary(Opcode::CTZ, ty, x),
                b.unary(Opcode::POPCOUNT, ty, x),
            ];
            // Eight slots and twelve results, so they share; the last write to
            // a slot wins, identically in both engines.
            let live: Vec<(u16, Temp)> = results
                .iter()
                .enumerate()
                .map(|(i, &t)| (i as u16 % SLOTS, t))
                .collect();
            agree(&wrap(b, &live));
        }
    }
}

#[test]
fn a_bit_count_is_within_the_type_and_not_the_host_word() {
    // The zero input is the case a `ctz` lowered as a bare `i64.ctz` gets
    // wrong: wasm answers 64 and the IR answers the type's width.
    for ty in [Type::I1, Type::I32, Type::I64] {
        for v in [0u128, 1, 0x8000_0000] {
            if v >= 1u128 << ty.bits() {
                continue;
            }
            let mut b = started();
            let x = b.imm(ty, Const::Int(v));
            let live = [
                (0u16, b.unary(Opcode::CLZ, ty, x)),
                (1, b.unary(Opcode::CTZ, ty, x)),
                (2, b.unary(Opcode::POPCOUNT, ty, x)),
            ];
            agree(&wrap(b, &live));
        }
    }
}

#[test]
fn a_shift_out_of_range_takes_the_interpreters_answer_and_not_wasms() {
    // wasm reduces a shift count modulo 64 (core specification §4.4.1);
    // `Interp` takes the mathematical answer. Both are legal readings of the
    // IR's "undefined", and they are different numbers — so a block that ran
    // compiled once and interpreted once would diverge if this were left to
    // the host. 64 and 70 are the two that catch it.
    for ty in [Type::I32, Type::I64] {
        for amount in [0u64, 1, 7, 31, 32, 63, 64, 70, 200] {
            let mut b = started();
            let x = b.imm(
                ty,
                Const::Int(0xdead_beef_1234_5678 & ((1u128 << ty.bits()) - 1)),
            );
            let n = b.imm(ty, Const::Int(u128::from(amount)));
            let live = [
                (0u16, b.binary(Opcode::SHL, ty, x, n)),
                (1, b.binary(Opcode::SHR, ty, x, n)),
                (2, b.binary(Opcode::SAR, ty, x, n)),
                (3, b.binary(Opcode::ROTL, ty, x, n)),
                (4, b.binary(Opcode::ROTR, ty, x, n)),
            ];
            agree(&wrap(b, &live));
        }
    }
}

#[test]
fn a_negative_arithmetic_shift_replicates_its_sign_within_the_type() {
    for ty in [Type::I32, Type::I64] {
        let top = 1u128 << (ty.bits() - 1);
        for amount in [1u64, 4, 64, 100] {
            let mut b = started();
            let x = b.imm(ty, Const::Int(top | 0x1234));
            let n = b.imm(ty, Const::Int(u128::from(amount)));
            let live = [(0u16, b.binary(Opcode::SAR, ty, x, n))];
            agree(&wrap(b, &live));
        }
    }
}

#[test]
fn extension_truncation_bitfields_and_byte_swaps_agree() {
    let mut b = started();
    let wide = b.imm(Type::I64, Const::Int(0x89ab_cdef_0123_4567));
    let narrow = b.unary(Opcode::TRUNC, Type::I32, wide);
    let a = bswap(&mut b, Type::I64, wide, None);
    let c = bswap(&mut b, Type::I64, wide, Some(16));
    let d = bswap(&mut b, Type::I32, narrow, Some(32));
    let e = bitfield(&mut b, Opcode::EXTRACT, Type::I64, &[wide], 12, 20);
    let f = bitfield(&mut b, Opcode::DEPOSIT, Type::I64, &[wide, narrow], 8, 16);
    let live = [
        (0u16, narrow),
        (1, b.unary(Opcode::EXT_S, Type::I64, narrow)),
        (2, b.unary(Opcode::EXT_Z, Type::I64, narrow)),
        (3, a),
        (4, c),
        (5, d),
        (6, e),
        (7, f),
    ];
    agree(&wrap(b, &live));
}

#[test]
fn every_condition_agrees_in_setcond_and_in_movcond() {
    for ty in [Type::I32, Type::I64] {
        for (a, c) in [
            (1u64, 2u64),
            (2, 1),
            (1, 1),
            (u64::MAX, 1),
            (1, u64::MAX),
            (0x8000_0000, 0x7fff_ffff),
        ] {
            let mut b = started();
            let mask = (1u128 << ty.bits()) - 1;
            let x = b.imm(ty, Const::Int(u128::from(a) & mask));
            let y = b.imm(ty, Const::Int(u128::from(c) & mask));
            let mut live = Vec::new();
            for (i, cond) in [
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
            ]
            .into_iter()
            .enumerate()
            {
                let set = b.setcond(cond, ty, x, y);
                let pick = movcond_sel(&mut b, ty, set, x, y);
                live.push((i as u16 % SLOTS, set));
                live.push(((i as u16 + 1) % SLOTS, pick));
            }
            agree(&wrap(b, &live));
        }
    }
}

#[test]
fn a_forward_branch_skips_exactly_what_it_jumps_over() {
    // The nesting `Nest` builds, with the branch taken and not taken — the
    // shape a superblock's side exit has.
    for taken in [0u128, 1] {
        let mut b = BlockBuilder::new(0x100, 0);
        b.insn_start(at(0x100, 0, &[]));
        let sel = b.imm(Type::I1, Const::Int(taken));
        let one = b.imm(Type::I64, Const::Int(1));
        let acc = b.imm(Type::I64, Const::Int(0));
        let branch = brcond_sel(&mut b, sel);
        let skipped = b.binary(Opcode::ADD, Type::I64, acc, one);
        let after = b.binary(Opcode::ADD, Type::I64, skipped, one);
        let target = b.next_index();
        b.patch_aux(branch, target as u32);
        b.insn_start(at(0x104, 0, &[(RegSlot(0).0, after), (RegSlot(1).0, acc)]));
        b.exit_tb();
        agree(&b.finish());
    }
}

#[test]
fn two_branch_targets_nest_rather_than_overlap() {
    // Two distinct forward targets means two `block`s, and the inner one must
    // be the nearer target or a `br` lands in the wrong place. Four selector
    // combinations, so every path through the nesting is executed.
    for first in [0u128, 1] {
        for second in [0u128, 1] {
            let mut b = BlockBuilder::new(0x100, 0);
            b.insn_start(at(0x100, 0, &[]));
            let s1 = b.imm(Type::I1, Const::Int(first));
            let s2 = b.imm(Type::I1, Const::Int(second));
            let one = b.imm(Type::I64, Const::Int(1));
            let mut acc = b.imm(Type::I64, Const::Int(0));
            let far = brcond_sel(&mut b, s2);
            let near = brcond_sel(&mut b, s1);
            acc = b.binary(Opcode::ADD, Type::I64, acc, one);
            let near_target = b.next_index();
            acc = b.binary(Opcode::ADD, Type::I64, acc, one);
            let far_target = b.next_index();
            acc = b.binary(Opcode::ADD, Type::I64, acc, one);
            b.patch_aux(near, near_target as u32);
            b.patch_aux(far, far_target as u32);
            b.insn_start(at(0x104, 0, &[(0, acc)]));
            b.exit_tb();
            agree(&b.finish());
        }
    }
}

#[test]
fn loads_and_stores_reach_the_host_with_their_descriptor_intact() {
    for (width, sign) in [
        (Width::U8, Sign::Unsigned),
        (Width::U8, Sign::Signed),
        (Width::U16, Sign::Signed),
        (Width::U32, Sign::Unsigned),
        (Width::U32, Sign::Signed),
        (Width::U64, Sign::Unsigned),
    ] {
        let mut b = started();
        let addr = b.imm(Type::I64, Const::Int(u128::from(BASE + 16)));
        let mut ld = MemOp::load(width);
        ld.sign = sign;
        let v = b.load(Type::I64, addr, ld);
        let dest = b.imm(Type::I64, Const::Int(u128::from(BASE + 64)));
        b.store(Type::I64, dest, v, MemOp::store(width));
        agree(&wrap(b, &[(0, v), (1, addr)]));
    }
}

#[test]
fn a_faulting_access_stops_the_block_where_the_interpreter_stops_it() {
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    let good = b.imm(Type::I64, Const::Int(u128::from(BASE)));
    let first = b.load(Type::I64, good, MemOp::load(Width::U32));
    b.charge(3);
    b.insn_start(at(0x104, 3, &[(0, first)]));
    // Outside the mapping, so the host answers with a bus error.
    let bad = b.imm(Type::I64, Const::Int(0xdead_0000));
    let _ = b.load(Type::I64, bad, MemOp::load(Width::U32));
    b.insn_start(at(0x108, 3, &[(1, first)]));
    b.exit_tb();
    let out = b.finish();
    agree(&out);
    // And it really does fault, at the boundary it faulted at.
    let (want, _) = interpreted(&out, Host::new());
    match want.outcome {
        Some(Outcome::Fault(f)) => {
            assert_eq!(f.error, BusError::Unassigned);
            assert_eq!(f.pc, 0x104);
            // The three `charge` ticks. The tick the first load spent is the
            // *host's* and is not in `Interp::ticks`, which is what
            // `Fault::retired_ticks` counts — so the two engines agreeing on
            // this number is agreement about the same column.
            assert_eq!(f.retired_ticks, 3);
        }
        other => panic!("the test block must actually fault: {other:?}"),
    }
}

#[test]
fn a_spent_allowance_leaves_the_block_at_a_boundary_and_not_at_an_exit() {
    // Two boundaries plus the exit boundary, and an allowance that runs out at
    // the second. `Interp` never asks at the block's first boundary nor at an
    // exit boundary, and the compiled form decides the second of those
    // statically — so this is the test that the static decision matches.
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    b.charge(10);
    let one = b.imm(Type::I64, Const::Int(1));
    b.insn_start(at(0x104, 10, &[(0, one)]));
    b.charge(10);
    let two = b.binary(Opcode::ADD, Type::I64, one, one);
    b.insn_start(at(0x108, 20, &[(0, two)]));
    b.exit_tb();
    let block = b.finish();

    let mut spent_once = false;
    for allowance in [u64::MAX, 25, 15, 5] {
        let mut host = Host::new();
        host.allowance = allowance;
        let (want, interp) = interpreted(&block, host.clone());
        let (got, engine, _) = compiled(&block, host);
        assert_eq!(want.outcome, got.outcome, "allowance {allowance}");
        assert_eq!(want.slots, got.slots, "allowance {allowance}");
        assert_eq!(want.ticks, got.ticks, "allowance {allowance}");
        assert_eq!(interp.boundaries(), engine.boundaries());
        spent_once |= matches!(want.outcome, Some(Outcome::Spent { .. }));
    }
    assert!(
        spent_once,
        "no allowance in this test ever ran out, so it checked nothing"
    );
}

#[test]
fn a_slot_read_of_a_shadowed_slot_sees_the_temporary_and_not_the_host() {
    // Guest state is published lazily, so a `get_slot` of a slot the pending
    // boundary binds has to publish first. The compiled path reaches that
    // through the same import, over the frame's write-through copy — which is
    // the one thing a backend holding temporaries in registers has to arrange
    // and this one gets from the write-through set.
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    let fresh = b.imm(Type::I64, Const::Int(0xabc_def));
    b.insn_start(at(0x104, 0, &[(2, fresh)]));
    let read = b.get_slot(Type::I64, RegSlot(2));
    b.insn_start(at(0x108, 0, &[(2, fresh), (5, read)]));
    b.exit_tb();
    agree(&b.finish());
}

#[test]
fn the_three_terminators_say_where_they_go() {
    let mut b = started();
    goto_tb(&mut b, 0x2000);
    let block = b.finish();
    let (want, _) = interpreted(&block, Host::new());
    let (got, ..) = compiled(&block, Host::new());
    assert_eq!(want.outcome, Some(Outcome::Goto { pc: 0x2000 }));
    assert_eq!(want.outcome, got.outcome);

    let mut b = started();
    let pc = b.imm(Type::I64, Const::Int(0x3000));
    lookup_and_goto(&mut b, pc);
    let block = b.finish();
    let (want, _) = interpreted(&block, Host::new());
    let (got, ..) = compiled(&block, Host::new());
    assert_eq!(want.outcome, Some(Outcome::Lookup { pc: 0x3000 }));
    assert_eq!(want.outcome, got.outcome);

    let block = wrap(started(), &[]);
    let (want, _) = interpreted(&block, Host::new());
    let (got, ..) = compiled(&block, Host::new());
    assert_eq!(want.outcome, Some(Outcome::Exit));
    assert_eq!(want.outcome, got.outcome);
}

// ---------------------------------------------------------------------------
// The module table
// ---------------------------------------------------------------------------

#[test]
fn an_evicted_module_stops_being_live_and_nothing_else_does() {
    // `ROADMAP.md` §11.4: a bounded table with LRU eviction. The property that
    // matters is not which module goes — it is that a `CodeRef` into the slot
    // that was reused stops answering `is_live`, so the dispatcher recompiles
    // instead of entering a module that is no longer there.
    let mut engine = Engine::with_capacity(2);
    let a = wrap(started(), &[]);
    let mut bb = started();
    let one = bb.imm(Type::I64, Const::Int(1));
    let b = wrap(bb, &[(0, one)]);
    let mut cb = started();
    let two = cb.imm(Type::I64, Const::Int(2));
    let c = wrap(cb, &[(0, two)]);

    let ra = engine.compile(&a).expect("compiles");
    let rb = engine.compile(&b).expect("compiles");
    assert!(engine.is_live(ra) && engine.is_live(rb));
    // Touch `a`, so `b` is the least recently used.
    let mut host = Host::new();
    let _ = engine.run(&a, ra, &mut host).expect("live");
    let rc = engine.compile(&c).expect("compiles");
    assert!(engine.is_live(ra), "the recently used module stayed");
    assert!(!engine.is_live(rb), "the cold module was evicted");
    assert!(engine.is_live(rc));
    assert_eq!(engine.stats().evicted, 1);
    // And the stale handle is refused rather than run.
    assert!(engine.run(&b, rb, &mut host).is_none());
}

#[test]
fn a_module_that_is_run_twice_gives_the_same_answer_twice() {
    // The frame is reused across runs, so a run that read a stale temporary
    // out of it would pass once and fail here.
    let mut b = started();
    let x = b.imm(Type::I64, Const::Int(9));
    let y = b.binary(Opcode::ADD, Type::I64, x, x);
    let block = wrap(b, &[(4, y)]);
    let mut engine = Engine::with_capacity(2);
    let code = engine.compile(&block).expect("compiles");
    let mut first = Host::new();
    let mut second = Host::new();
    let a = engine.run(&block, code, &mut first).expect("live");
    let b = engine.run(&block, code, &mut second).expect("live");
    assert_eq!(a.ok(), b.ok());
    assert_eq!(first.slots, second.slots);
    assert_eq!(engine.stats().executed, 2);
    assert_eq!(engine.stats().compiled, 1);
    assert!(engine.stats().bytes > 0);
}

#[test]
fn a_block_that_falls_off_its_end_is_an_error_and_not_a_trap() {
    // `verify` rejects this shape; the fuzz targets can still build it, and a
    // wasm backend that let it become a trap would lose the message.
    let mut b = BlockBuilder::new(0x100, 0);
    b.insn_start(at(0x100, 0, &[]));
    let block = b.finish();
    let mut engine = Engine::with_capacity(1);
    let code = engine
        .compile(&block)
        .expect("a terminator-less block still lowers");
    let mut host = Host::new();
    let out = engine.run(&block, code, &mut host).expect("live");
    assert!(out.is_err(), "it must be an error: {out:?}");
    // And the interpreter says the same thing about it.
    let (want, _) = interpreted(&block, Host::new());
    assert!(want.error.is_some());
}

// ---------------------------------------------------------------------------
// The embedder seam
// ---------------------------------------------------------------------------
//
// [`embed::Embedder`] is how a host engine — V8, in the browser — gets to
// instantiate a generated module and be entered instead of [`exec`]. The host
// call itself is `wasm32-unknown-unknown`-only and lives in [`rsemu::wasm`](https://docs.rs/rsemu/latest/rsemu/wasm/index.html),
// so what is checked here is the half that is not: that [`Engine`] routes to
// the embedder when there is one, falls back when there is not, tells it about
// every eviction and every drop, and produces a bit-identical run either way.
//
// The double below is not a mock. It keeps a table of decoded modules and runs
// the one a handle names, which is structurally what a browser does with a
// table of `WebAssembly.Instance` — only the engine behind it differs. So a
// test that passes against it is a test of the routing, and `rsemu/web/check.mjs`
// is what puts a real engine behind the same seam.

use ::core::sync::atomic::{AtomicU64, Ordering};

use super::embed::{self, Embedder, REFUSED};

#[derive(Debug)]
struct Double {
    /// Decoded modules, by handle minus one. `None` once released.
    modules: rsemu_core::sync::Global<Vec<Option<exec::Program>>>,
    compiles: AtomicU64,
    enters: AtomicU64,
    releases: AtomicU64,
    /// Answer every `compile` with [`REFUSED`], as an engine out of memory
    /// would.
    refuse: bool,
    /// Answer every `enter` with `None`, as a host that lost its table would.
    forget: bool,
}

impl Double {
    const fn new(refuse: bool, forget: bool) -> Double {
        Double {
            modules: rsemu_core::sync::Global::new(Vec::new()),
            compiles: AtomicU64::new(0),
            enters: AtomicU64::new(0),
            releases: AtomicU64::new(0),
            refuse,
            forget,
        }
    }
}

impl Embedder for Double {
    fn compile(&self, module: &[u8]) -> u32 {
        self.compiles.fetch_add(1, Ordering::Relaxed);
        if self.refuse {
            return REFUSED;
        }
        let program = exec::parse(module).expect("the backend emits what it can decode");
        let mut table = self.modules.lock();
        table.push(Some(program));
        table.len() as u32
    }

    fn enter(&self, handle: u32, mem: &mut [u8], env: &mut dyn exec::Env) -> Option<i64> {
        self.enters.fetch_add(1, Ordering::Relaxed);
        if self.forget {
            return None;
        }
        // Cloned out and the lock dropped before the run: `Env::call` reaches
        // a guest device, and holding a lock across an outward call is the one
        // shape `core::sync`'s ranking exists to stop.
        let program = self.modules.lock().get(handle as usize - 1)?.clone()?;
        // The frame is at index 0 of `mem`, so `$frame` is 0 for this
        // embedder. A browser's is the slice's address in linear memory, which
        // is what `embed`'s "the frame is the embedder's to locate" is about.
        Some(exec::run(&program, &[0, 0], mem, env).expect("a module this engine emitted runs"))
    }

    fn release(&self, handle: u32) {
        self.releases.fetch_add(1, Ordering::Relaxed);
        let mut table = self.modules.lock();
        if let Some(slot) = table.get_mut(handle as usize - 1) {
            *slot = None;
        }
    }
}

/// A double that behaves, for the routing test.
static RUNS: Double = Double::new(false, false);
/// A double whose engine will not take a module.
static REFUSES: Double = Double::new(true, false);
/// A double that forgets a handle between compiling it and entering it.
static FORGETS: Double = Double::new(false, true);
/// A double for the eviction test, which counts its own releases.
static EVICTS: Double = Double::new(false, false);

/// A block whose whole observable result is one published temporary.
fn published_sum() -> Block {
    let mut b = started();
    let x = b.imm(Type::I64, Const::Int(0x1234));
    let y = b.imm(Type::I64, Const::Int(0x5678));
    let s = b.binary(Opcode::ADD, Type::I64, x, y);
    wrap(b, &[(2, s)])
}

#[test]
fn an_installed_embedder_runs_the_module_and_the_answer_is_unchanged() {
    let block = published_sum();
    let mut plain = Engine::with_embedder(4, None);
    let mut embedded = Engine::with_embedder(4, Some(&RUNS));
    assert!(!plain.embedded());
    assert!(embedded.embedded());

    let a = plain.compile(&block).expect("compiles");
    let b = embedded.compile(&block).expect("compiles");
    let mut host_a = Host::new();
    let mut host_b = Host::new();
    let out_a = plain.run(&block, a, &mut host_a).expect("live");
    let out_b = embedded.run(&block, b, &mut host_b).expect("live");

    assert_eq!(
        out_a.ok(),
        out_b.ok(),
        "the outcome must not depend on who ran the module"
    );
    assert_eq!(host_a.slots, host_b.slots, "guest state");
    assert_eq!(plain.ticks(), embedded.ticks(), "ticks");

    // And the seam was actually used rather than quietly falling back, which
    // is the failure mode a test of the *answer* alone cannot see.
    assert_eq!(plain.stats().embedded, 0);
    assert_eq!(plain.stats().instantiated, 0);
    assert_eq!(embedded.stats().embedded, 1);
    assert_eq!(embedded.stats().instantiated, 1);
    assert!(RUNS.compiles.load(Ordering::Relaxed) >= 1);
    assert!(RUNS.enters.load(Ordering::Relaxed) >= 1);
}

#[test]
fn a_host_engine_that_refuses_a_module_leaves_the_block_running() {
    let block = published_sum();
    let mut engine = Engine::with_embedder(4, Some(&REFUSES));
    let code = engine.compile(&block).expect("the backend still lowers it");
    let mut host = Host::new();
    let out = engine.run(&block, code, &mut host).expect("live");
    assert!(
        out.is_ok(),
        "a refused instantiation is not a guest-visible event"
    );
    assert_eq!(engine.stats().instantiated, 0, "the host took nothing");
    assert_eq!(engine.stats().embedded, 0, "so nothing ran through it");
    assert_eq!(engine.stats().executed, 1, "the reference executor ran it");

    // Byte for byte what a host with no embedder at all produces.
    let mut plain = Engine::with_embedder(4, None);
    let other = plain.compile(&block).expect("compiles");
    let mut want = Host::new();
    let _ = plain.run(&block, other, &mut want).expect("live");
    assert_eq!(host.slots, want.slots);
}

#[test]
fn a_forgotten_handle_falls_back_to_the_reference_executor() {
    let block = published_sum();
    let mut engine = Engine::with_embedder(4, Some(&FORGETS));
    let code = engine.compile(&block).expect("compiles");
    let mut host = Host::new();
    let out = engine.run(&block, code, &mut host).expect("live");
    assert!(out.is_ok());
    assert_eq!(engine.stats().instantiated, 1, "the host took it");
    assert_eq!(engine.stats().embedded, 0, "but did not run it");
    assert_eq!(FORGETS.enters.load(Ordering::Relaxed), 1, "it was asked");
    // The fallback is a *choice of executor*, not a retry: the block's ticks
    // are charged once, which is the whole reason `enter` may only answer
    // `None` before an import has run.
    let mut plain = Engine::with_embedder(4, None);
    let other = plain.compile(&block).expect("compiles");
    let mut want = Host::new();
    let _ = plain.run(&block, other, &mut want).expect("live");
    assert_eq!(host.ticks, want.ticks);
    assert_eq!(host.slots, want.slots);
}

#[test]
fn eviction_and_drop_hand_every_handle_back() {
    let block = published_sum();
    let released = || EVICTS.releases.load(Ordering::Relaxed);
    let before = released();
    {
        // One slot, three compiles: two evictions, and the third handle is
        // still resident when the engine is dropped.
        let mut engine = Engine::with_embedder(1, Some(&EVICTS));
        for _ in 0..3 {
            engine.compile(&block).expect("compiles");
        }
        assert_eq!(engine.stats().evicted, 2);
        assert_eq!(released() - before, 2, "each eviction releases one handle");
    }
    assert_eq!(
        released() - before,
        3,
        "and dropping the engine releases what was still resident — a \
         browser's module table is not this crate's memory to leak"
    );
}

#[test]
fn install_is_what_an_engine_built_afterwards_picks_up() {
    // The `static` is process-wide, so this puts it back the way it found it
    // rather than assuming it ran alone.
    let previous = embed::install(&RUNS);
    assert!(Engine::new().embedded(), "a fresh engine reads the static");
    embed::uninstall();
    assert!(!Engine::new().embedded(), "and stops when it is cleared");
    if let Some(back) = previous {
        embed::install(back);
    }
}

// ---------------------------------------------------------------------------
// Random blocks
// ---------------------------------------------------------------------------

/// A tiny deterministic source of randomness: xorshift64*, so a seed
/// reproduces a case exactly.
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

const TYPES: [Type; 4] = [Type::I1, Type::I32, Type::I64, Type::I64];

/// A temporary of exactly `ty`.
fn typed(r: &mut Rng, pool: &[(Temp, Type)], ty: Type) -> Temp {
    let matching: Vec<Temp> = pool
        .iter()
        .filter(|(_, t)| *t == ty)
        .map(|(temp, _)| *temp)
        .collect();
    matching[r.below(matching.len() as u64) as usize]
}

/// A temporary of `ty` most of the time, and of *any* type the rest.
///
/// The IR lets an instruction's type differ from its operands' wherever
/// `verify` does not say otherwise, and `Interp` then computes on the
/// operand's own bits and masks at the instruction's width. A backend has to
/// reproduce that, so the generator has to ask for it.
fn loosely(r: &mut Rng, pool: &[(Temp, Type)], ty: Type) -> Temp {
    if r.below(4) == 0 {
        pool[r.below(pool.len() as u64) as usize].0
    } else {
        typed(r, pool, ty)
    }
}

/// Emit one random operation over the compiled set, returning what it defined.
#[allow(clippy::too_many_lines)]
fn emit_one(b: &mut BlockBuilder, r: &mut Rng, pool: &[(Temp, Type)]) -> Vec<(Temp, Type)> {
    let ty = r.pick(&TYPES);
    let w = ty.bits();
    // The destination is the instruction's type most of the time, and
    // sometimes narrower or **wider**: `Interp` masks an arithmetic result to
    // the instruction's width and then again to the destination's, and only
    // the second of those is the same thing as "what fits".
    let dst_ty = if r.below(4) == 0 { r.pick(&TYPES) } else { ty };
    let raw = |b: &mut BlockBuilder, op, srcs: &[Temp], imm, cond, aux| {
        let dst = b.temp(dst_ty);
        b.emit_raw(op, ty, Some(dst), None, srcs, imm, cond, aux);
        vec![(dst, dst_ty)]
    };

    match r.below(18) {
        0 | 1 => {
            let op = r.pick(&[
                Opcode::ADD,
                Opcode::SUB,
                Opcode::MUL,
                Opcode::AND,
                Opcode::OR,
                Opcode::XOR,
                Opcode::ANDC,
            ]);
            let (x, y) = (loosely(r, pool, ty), loosely(r, pool, ty));
            raw(b, op, &[x, y], None, None, 0)
        }
        2 => {
            let op = r.pick(&[Opcode::NOT, Opcode::NEG, Opcode::MOV]);
            let x = loosely(r, pool, ty);
            raw(b, op, &[x], None, None, 0)
        }
        3 => {
            let op = r.pick(&[Opcode::SHL, Opcode::SHR, Opcode::SAR]);
            let (x, y) = (loosely(r, pool, ty), loosely(r, pool, ty));
            raw(b, op, &[x, y], None, None, 0)
        }
        4 => {
            // A chosen amount, so the in-range path and the boundary at
            // exactly the width are reached on purpose rather than by luck.
            let op = r.pick(&[Opcode::SHL, Opcode::SHR, Opcode::SAR]);
            let x = loosely(r, pool, ty);
            let n = match r.below(6) {
                0 => u64::from(w) - 1,
                1 => u64::from(w),
                2 => u64::from(w) + 1,
                3 => 0,
                _ => r.below(u64::from(w)),
            };
            let amount = b.imm(Type::I64, Const::Int(u128::from(n)));
            raw(b, op, &[x, amount], None, None, 0)
        }
        5 => {
            // The value operand is the op's own type — `verify` insists — and
            // the amount is anything, a whole number of turns included.
            let op = r.pick(&[Opcode::ROTL, Opcode::ROTR]);
            let x = typed(r, pool, ty);
            let y = if r.below(3) == 0 {
                b.imm(Type::I64, Const::Int(u128::from(r.below(3) * u64::from(w))))
            } else {
                loosely(r, pool, ty)
            };
            raw(b, op, &[x, y], None, None, 0)
        }
        6 => {
            let op = r.pick(&[Opcode::CLZ, Opcode::CTZ, Opcode::POPCOUNT]);
            let x = if r.below(3) == 0 {
                b.imm(ty, Const::Int(0))
            } else {
                typed(r, pool, ty)
            };
            raw(b, op, &[x], None, None, 0)
        }
        7 => {
            let (x, y) = (loosely(r, pool, ty), loosely(r, pool, ty));
            vec![(b.setcond(r.pick(&CONDS), ty, x, y), Type::I1)]
        }
        8 => {
            let sel = loosely(r, pool, Type::I1);
            let (t, f) = (loosely(r, pool, ty), loosely(r, pool, ty));
            raw(b, Opcode::MOVCOND, &[sel, t, f], None, None, 0)
        }
        9 => {
            let (x, y) = (loosely(r, pool, ty), loosely(r, pool, ty));
            let (t, f) = (loosely(r, pool, ty), loosely(r, pool, ty));
            let cond = Some(r.pick(&CONDS));
            raw(b, Opcode::MOVCOND, &[x, y, t, f], None, cond, 0)
        }
        10 => {
            let op = r.pick(&[Opcode::EXT_S, Opcode::EXT_Z, Opcode::TRUNC]);
            let x = loosely(r, pool, ty);
            raw(b, op, &[x], None, None, 0)
        }
        11 if w >= 16 => {
            let x = typed(r, pool, ty);
            let lane = r.pick(&[8u32, 16, 32, 64]);
            let imm = (lane <= w && r.below(4) != 0).then(|| Const::Int(u128::from(lane)));
            raw(b, Opcode::BSWAP, &[x], imm, None, 0)
        }
        12 => {
            let len = 1 + r.below(u64::from(w)) as u32;
            let pos = r.below(u64::from(w - len) + 1) as u32;
            let x = loosely(r, pool, ty);
            raw(b, Opcode::EXTRACT, &[x], None, None, bitfield_aux(pos, len))
        }
        13 => {
            let len = 1 + r.below(u64::from(w)) as u32;
            let pos = r.below(u64::from(w - len) + 1) as u32;
            let (into, what) = (loosely(r, pool, ty), loosely(r, pool, ty));
            raw(
                b,
                Opcode::DEPOSIT,
                &[into, what],
                None,
                None,
                bitfield_aux(pos, len),
            )
        }
        14 => {
            let slot = RegSlot(r.below(u64::from(SLOTS)) as u16);
            let ty = r.pick(&[Type::I32, Type::I64]);
            vec![(b.get_slot(ty, slot), ty)]
        }
        15 => {
            let size = r.pick(&[Width::U8, Width::U16, Width::U32, Width::U64]);
            let addr = address(b, r);
            let mut mem = MemOp::load(size);
            if r.below(2) == 0 {
                mem.sign = Sign::Signed;
            }
            mem.volatile = r.below(2) == 0;
            let ty = r.pick(&[Type::I32, Type::I64]);
            vec![(b.load(ty, addr, mem), ty)]
        }
        16 => {
            let size = r.pick(&[Width::U8, Width::U16, Width::U32, Width::U64]);
            let addr = address(b, r);
            let value = loosely(r, pool, Type::I64);
            b.store(Type::I64, addr, value, MemOp::store(size));
            Vec::new()
        }
        _ => {
            let ty = r.pick(&TYPES);
            vec![(b.imm(ty, Const::Int(u128::from(r.next()))), ty)]
        }
    }
}

/// An address temporary: usually inside RAM, and sometimes off the end of it,
/// because the fault path is the half that is hard.
fn address(b: &mut BlockBuilder, r: &mut Rng) -> Temp {
    let value = if r.below(8) == 0 {
        BASE + RAM + r.below(64)
    } else {
        BASE + r.below(RAM - 8)
    };
    b.imm(Type::I64, Const::Int(u128::from(value)))
}

/// A random block shaped like a frontend's: boundaries, charges, a live map
/// that grows, one side exit, and each of the three terminators.
fn random_block(seed: u64, insns: usize) -> Block {
    let mut r = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut b = BlockBuilder::new(0x100, 0);
    let mut pool: Vec<(Temp, Type)> = Vec::new();
    let mut live: Vec<(RegSlot, Temp)> = Vec::new();
    let mut ticks = 0u64;
    let mut pc = 0x100u64;

    for ty in [Type::I1, Type::I32, Type::I64, Type::I32, Type::I64] {
        let t = b.imm(ty, Const::Int(u128::from(r.next())));
        pool.push((t, ty));
    }
    let mut side_exit_at = (insns > 4).then(|| 2 + r.below(insns as u64 - 3) as usize);

    for step in 0..insns {
        b.insn_start(InsnStart {
            pc,
            next_pc: pc + 4,
            ticks,
            live: live.clone(),
        });
        if r.below(4) != 0 {
            let charge = 1 + r.below(3);
            b.charge(charge);
            ticks += charge;
        }
        pc += 4;

        if side_exit_at == Some(step) {
            side_exit_at = None;
            // A side exit a `brcond` jumps over, in both of the branch's
            // shapes, on a condition that is opaque to the builder and
            // constant at run time: `x < x` never holds, `x == x` always does.
            let sel = typed(&mut r, &pool, Type::I64);
            let cond = if r.below(2) == 0 { Cond::LtU } else { Cond::Eq };
            let over = if r.below(2) == 0 {
                let taken = b.setcond(cond, Type::I64, sel, sel);
                brcond_sel(&mut b, taken)
            } else {
                b.emit_raw(
                    Opcode::BRCOND,
                    Type::I64,
                    None,
                    None,
                    &[sel, sel],
                    None,
                    Some(cond),
                    0,
                )
            };
            b.insn_start(InsnStart {
                pc,
                next_pc: pc,
                ticks,
                live: live.clone(),
            });
            b.exit_tb();
            b.patch_aux(over, b.next_index() as u32);
        }

        for (t, ty) in emit_one(&mut b, &mut r, &pool) {
            pool.push((t, ty));
            // Publish nearly everything: a temporary no boundary names lives
            // in a wasm local and cannot be compared at all.
            if r.below(5) != 0 {
                let slot = RegSlot(r.below(u64::from(SLOTS)) as u16);
                match live.iter_mut().find(|(s, _)| *s == slot) {
                    Some(entry) => entry.1 = t,
                    None => live.push((slot, t)),
                }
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
    match r.below(3) {
        0 => goto_tb(&mut b, pc),
        1 => lookup_and_goto(&mut b, t),
        _ => b.exit_tb(),
    }
    b.finish()
}

/// Run `block` both ways under a tick allowance and compare what the guest
/// can see. Returns whether the block left part-way through.
fn agree_within(block: &Block, allowance: u64) -> bool {
    let mut host = Host::new();
    host.allowance = allowance;
    let (want, interp) = interpreted(block, host.clone());
    let (got, engine, _) = compiled(block, host);
    assert_eq!(want, got, "allowance {allowance}\n{block}");
    assert_eq!(interp.ticks(), engine.ticks(), "{block}");
    assert_eq!(interp.boundaries(), engine.boundaries(), "{block}");
    assert_eq!(interp.mark(), engine.mark(), "{block}");
    matches!(want.outcome, Some(Outcome::Spent { .. }))
}

#[test]
fn two_thousand_random_blocks_agree_with_the_interpreter() {
    // The targeted tests above each pin one lowering at the operand types a
    // frontend would pick. This is the other half: every shape `verify`
    // accepts and this backend takes — operands that are not the
    // instruction's type, destinations narrower and wider than it, one-bit
    // arithmetic — against the oracle, on every temporary a boundary names.
    let mut seen = alloc::collections::BTreeSet::new();
    let mut faulted = 0;
    for seed in 0..2000u64 {
        let block = random_block(seed, 6 + (seed % 11) as usize);
        for inst in block.insts() {
            seen.insert(inst.op);
        }
        agree(&block);
        let mut host = Host::new();
        if matches!(Interp::new().run(&block, &mut host), Ok(Outcome::Fault(_))) {
            faulted += 1;
        }
    }
    // Non-vacuity: the generator reaches every op the backend claims, and the
    // fault path is really taken.
    for raw in 0..0x80u16 {
        let op = Opcode(raw);
        assert!(
            !compiles(op) || seen.contains(&op),
            "the generator never emitted `{op}`"
        );
    }
    assert!(faulted > 50, "only {faulted} of 2000 blocks faulted");
}

#[test]
fn two_thousand_random_blocks_leave_at_the_same_boundary_under_an_allowance() {
    let mut left_early = 0;
    for seed in 0..2000u64 {
        let block = random_block(seed, 6 + (seed % 11) as usize);
        if agree_within(&block, seed % 13) {
            left_early += 1;
        }
    }
    assert!(
        left_early > 800,
        "only {left_early} of 2000 blocks left part-way through"
    );
}
