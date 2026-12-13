use super::*;
use crate::wasm::emit::{Func, FuncType, module, ty};
use alloc::vec;

struct NoImports;
impl Env for NoImports {
    fn call(&mut self, _func: u32, _args: &[i64], _mem: &mut [u8]) -> i64 {
        unreachable!("this module imports no function")
    }
}

fn one(f: Func) -> Program {
    let types = vec![FuncType {
        params: vec![ty::I32, ty::I32],
        results: vec![ty::I64],
    }];
    let bytes = module(&types, &[], ("e", "m"), "b", 0, &f.finish());
    parse(&bytes).expect("the encoder produced a module this decodes")
}

#[test]
fn a_body_that_falls_through_returns_what_it_left_on_the_stack() {
    let mut f = Func::new(0, 0);
    f.i64_const(-7);
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert_eq!(run(&p, &[0, 0], &mut mem, &mut NoImports), Ok(-7));
}

#[test]
fn a_branch_leaves_its_block_and_skips_what_follows() {
    // block block (i64.const 1) (local.set 2) br 0 (i64.const 2)
    // (local.set 2) end (i64.const 3) (local.set 2) end (local.get 2)
    //
    // A `br 0` leaves the innermost block, so the middle store runs and
    // the inner one does not — the shape every `brcond` compiles to.
    let mut f = Func::new(1, 0);
    f.block();
    f.block();
    f.i64_const(1);
    f.op_u(op::LOCAL_SET, 2);
    f.op_u(op::BR, 0);
    f.i64_const(2);
    f.op_u(op::LOCAL_SET, 2);
    f.op(op::END);
    f.i64_const(3);
    f.op_u(op::LOCAL_SET, 2);
    f.op(op::END);
    f.op_u(op::LOCAL_GET, 2);
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert_eq!(run(&p, &[0, 0], &mut mem, &mut NoImports), Ok(3));
}

#[test]
fn an_if_whose_condition_is_false_skips_to_its_end() {
    let mut f = Func::new(0, 0);
    f.i32_const(0);
    f.if_();
    f.i64_const(1);
    f.op(op::RETURN);
    f.op(op::END);
    f.i64_const(2);
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert_eq!(run(&p, &[0, 0], &mut mem, &mut NoImports), Ok(2));
    // And a true one takes the branch.
    let mut f = Func::new(0, 0);
    f.i32_const(1);
    f.if_();
    f.i64_const(1);
    f.op(op::RETURN);
    f.op(op::END);
    f.i64_const(2);
    let p = one(f);
    assert_eq!(run(&p, &[0, 0], &mut mem, &mut NoImports), Ok(1));
}

#[test]
fn memory_is_reached_by_byte_offset_and_bounded() {
    let mut f = Func::new(0, 0);
    f.op_u(op::LOCAL_GET, 1);
    f.i64_const(0x0102_0304_0506_0708);
    f.mem64(op::I64_STORE, 8);
    f.op_u(op::LOCAL_GET, 1);
    f.mem64(op::I64_LOAD, 8);
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert_eq!(
        run(&p, &[0, 16], &mut mem, &mut NoImports),
        Ok(0x0102_0304_0506_0708)
    );
    // Little-endian, as §4.4.5 requires however the host is ordered.
    assert_eq!(mem[24], 0x08);
    assert_eq!(mem[31], 0x01);
    // And an access past the end is a trap, not a panic.
    assert!(matches!(
        run(&p, &[0, 60], &mut mem, &mut NoImports),
        Err(ExecError::Trap(_))
    ));
}

#[test]
fn a_shift_count_is_taken_modulo_the_operand_width() {
    // §4.4.1. The rule `compile`'s shift lowering exists to work around,
    // so it had better be the rule this executor implements.
    let mut f = Func::new(0, 0);
    f.i64_const(1);
    f.i64_const(64);
    f.op(op::I64_SHL);
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert_eq!(run(&p, &[0, 0], &mut mem, &mut NoImports), Ok(1));
}

#[test]
fn an_opcode_outside_the_subset_is_a_trap_rather_than_a_panic() {
    let mut f = Func::new(0, 0);
    f.op(0xa0); // f32.min — never emitted, and never will be
    let p = one(f);
    let mut mem = vec![0u8; 64];
    assert!(matches!(
        run(&p, &[0, 0], &mut mem, &mut NoImports),
        Err(ExecError::Trap(_))
    ));
}
