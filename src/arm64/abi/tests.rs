use super::*;

#[test]
fn the_context_layout_a_code_generator_bakes_in_is_the_one_rust_built() {
    // Generated code reaches every one of these with an immediate
    // displacement it cannot re-derive. Adding a field or reordering two
    // would silently point an `LDR` at the wrong one.
    assert_eq!(::core::mem::offset_of!(Ctx, temps) as u64, off::TEMPS);
    assert_eq!(::core::mem::offset_of!(Ctx, vt) as u64, off::VT);
    assert_eq!(::core::mem::offset_of!(Ctx, tlb_base) as u64, off::TLB_BASE);
    assert_eq!(::core::mem::offset_of!(Ctx, tlb_mask) as u64, off::TLB_MASK);
    assert_eq!(::core::mem::offset_of!(Ctx, tag_bits) as u64, off::TAG_BITS);
    assert_eq!(::core::mem::offset_of!(Ctx, out_pc) as u64, off::OUT_PC);
    assert_eq!(::core::mem::offset_of!(Ctx, fault_at) as u64, off::FAULT_AT);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, fault_error) as u64,
        off::FAULT_ERROR
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, committed) as u64,
        off::COMMITTED
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, fast_hits) as u64,
        off::FAST_HITS
    );
    assert_eq!(::core::mem::offset_of!(Ctx, st_base) as u64, off::ST_BASE);
    assert_eq!(::core::mem::offset_of!(Ctx, st_mask) as u64, off::ST_MASK);
    assert_eq!(::core::mem::offset_of!(Ctx, st_tag) as u64, off::ST_TAG);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, fast_writes) as u64,
        off::FAST_WRITES
    );
    assert!(::core::mem::offset_of!(Ctx, events) > off::FAST_WRITES as usize);
    // The direct link's two, which generated code reaches with a scaled
    // immediate exactly as it reaches the rest.
    assert_eq!(::core::mem::offset_of!(Ctx, chain) as u64, off::CHAIN);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, out_status) as u64,
        off::OUT_STATUS
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, published) as u64,
        off::PUBLISHED
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, blocks_run) as u64,
        off::BLOCKS_RUN
    );
    assert_eq!(::core::mem::offset_of!(Ctx, slots) as u64, off::SLOTS);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, helper_args) as u64,
        off::HELPER_ARGS
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, helper_out) as u64,
        off::HELPER_OUT
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, link_room) as u64,
        off::LINK_ROOM
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, link_budget) as u64,
        off::LINK_BUDGET
    );
    assert_eq!(::core::mem::offset_of!(Ctx, owed) as u64, off::OWED);
    assert_eq!(::core::mem::offset_of!(Ctx, linked) as u64, off::LINKED);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, linked_insns) as u64,
        off::LINKED_INSNS
    );
}

#[test]
fn every_context_offset_is_reachable_by_one_scaled_load() {
    // A64's only offset form for a 64-bit load is an unsigned 12-bit
    // immediate scaled by eight, so every field this backend names has to
    // be eight-aligned and inside 32 760 bytes. That is a property of the
    // *architecture* rather than of this struct, which is why it is
    // asserted rather than assumed: a context that grew past it would
    // still compile and would emit no load at all.
    for at in [
        off::TEMPS,
        off::VT,
        off::TLB_BASE,
        off::TLB_MASK,
        off::TAG_BITS,
        off::OUT_PC,
        off::FAULT_AT,
        off::FAULT_ERROR,
        off::COMMITTED,
        off::FAST_HITS,
        off::ST_BASE,
        off::ST_MASK,
        off::ST_TAG,
        off::FAST_WRITES,
        off::CHAIN,
        off::OUT_STATUS,
        off::PUBLISHED,
        off::BLOCKS_RUN,
        off::SLOTS,
        off::HELPER_ARGS,
        off::HELPER_ARGS + 8 * (HELPER_ARGS as u64 - 1),
        off::HELPER_OUT,
        off::HELPER_OUT + 8,
        off::LINK_ROOM,
        off::LINK_BUDGET,
        off::OWED,
        off::LINKED,
        off::LINKED_INSNS,
    ] {
        assert!(at.is_multiple_of(8) && at / 8 <= 4095, "{at} is reachable");
    }
}

#[test]
fn the_thunk_table_layout_is_the_one_generated_code_indexes() {
    assert_eq!(::core::mem::offset_of!(Vtable, flush) as u64, vt::FLUSH);
    assert_eq!(
        ::core::mem::offset_of!(Vtable, get_slot) as u64,
        vt::GET_SLOT
    );
    assert_eq!(::core::mem::offset_of!(Vtable, load) as u64, vt::LOAD);
    assert_eq!(::core::mem::offset_of!(Vtable, store) as u64, vt::STORE);
    assert_eq!(
        ::core::mem::offset_of!(Vtable, fast_tick) as u64,
        vt::FAST_TICK
    );
    assert_eq!(
        ::core::mem::offset_of!(Vtable, fast_store) as u64,
        vt::FAST_STORE
    );
    assert_eq!(::core::mem::offset_of!(Vtable, helper) as u64, vt::HELPER);
    assert_eq!(::core::mem::offset_of!(Vtable, link) as u64, vt::LINK);
    assert_eq!(
        ::core::mem::offset_of!(Vtable, hand_over) as u64,
        vt::HAND_OVER
    );
}

#[test]
fn every_bus_error_survives_the_round_trip() {
    for e in [
        BusError::Unassigned,
        BusError::BadAccess,
        BusError::Protected,
        BusError::Retry,
    ] {
        assert_eq!(error_of(error_code(e)), e);
        assert_ne!(error_code(e), 0, "zero is reserved for success");
    }
}

/// The two backends' contexts are the same layout, where both are built.
///
/// They are two `struct`s in two files today, and this is what stops them
/// from drifting apart while that is true: a field added to one and not
/// the other is a failure here rather than a divergence discovered on a
/// runner nobody was looking at. It only runs on an x86-64 Linux host with
/// `jit-x86` on — which is most of this project's CI — and the day the
/// pair is hoisted into one shared file it should be deleted, not kept.
#[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
#[test]
fn the_two_backends_agree_about_where_every_context_field_lives() {
    use crate::x86::rt::off as x86;
    assert_eq!(off::TEMPS as i32, x86::TEMPS);
    assert_eq!(off::VT as i32, x86::VT);
    assert_eq!(off::TLB_BASE as i32, x86::TLB_BASE);
    assert_eq!(off::TLB_MASK as i32, x86::TLB_MASK);
    assert_eq!(off::TAG_BITS as i32, x86::TAG_BITS);
    assert_eq!(off::OUT_PC as i32, x86::OUT_PC);
    assert_eq!(off::FAULT_AT as i32, x86::FAULT_AT);
    assert_eq!(off::FAULT_ERROR as i32, x86::FAULT_ERROR);
    assert_eq!(off::COMMITTED as i32, x86::COMMITTED);
    assert_eq!(off::FAST_HITS as i32, x86::FAST_HITS);
    assert_eq!(off::ST_BASE as i32, x86::ST_BASE);
    assert_eq!(off::ST_MASK as i32, x86::ST_MASK);
    assert_eq!(off::ST_TAG as i32, x86::ST_TAG);
    assert_eq!(off::FAST_WRITES as i32, x86::FAST_WRITES);
    assert_eq!(off::CHAIN as i32, x86::CHAIN);
    assert_eq!(off::OUT_STATUS as i32, x86::OUT_STATUS);
    assert_eq!(off::PUBLISHED as i32, x86::PUBLISHED);
    assert_eq!(off::BLOCKS_RUN as i32, x86::BLOCKS_RUN);
    assert_eq!(off::SLOTS as i32, x86::SLOTS);
    assert_eq!(off::HELPER_ARGS as i32, x86::HELPER_ARGS);
    assert_eq!(off::HELPER_OUT as i32, x86::HELPER_OUT);
    assert_eq!(off::LINK_ROOM as i32, x86::LINK_ROOM);
    assert_eq!(off::LINK_BUDGET as i32, x86::LINK_BUDGET);
    assert_eq!(off::OWED as i32, x86::OWED);
    assert_eq!(off::LINKED as i32, x86::LINKED);
    assert_eq!(off::LINKED_INSNS as i32, x86::LINKED_INSNS);
    assert_eq!(LINK_UNASKED, crate::x86::rt::LINK_UNASKED);
    {
        use crate::x86::rt::vt as x86vt;
        assert_eq!(vt::FLUSH as i32, x86vt::FLUSH);
        assert_eq!(vt::GET_SLOT as i32, x86vt::GET_SLOT);
        assert_eq!(vt::LOAD as i32, x86vt::LOAD);
        assert_eq!(vt::STORE as i32, x86vt::STORE);
        assert_eq!(vt::FAST_TICK as i32, x86vt::FAST_TICK);
        assert_eq!(vt::FAST_STORE as i32, x86vt::FAST_STORE);
        assert_eq!(vt::HELPER as i32, x86vt::HELPER);
        assert_eq!(vt::LINK as i32, x86vt::LINK);
        assert_eq!(vt::HAND_OVER as i32, x86vt::HAND_OVER);
    }
    assert_eq!(HELPER_ARGS, crate::x86::rt::HELPER_ARGS);
    assert_eq!(
        ::core::mem::offset_of!(Ctx, helper_args) as i32,
        x86::HELPER_ARGS
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, helper_out) as i32,
        x86::HELPER_OUT
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, helper_error),
        ::core::mem::offset_of!(crate::x86::rt::Ctx, helper_error)
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, link_room) as i32,
        x86::LINK_ROOM
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, linked_insns) as i32,
        x86::LINKED_INSNS
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, resume),
        ::core::mem::offset_of!(crate::x86::rt::Ctx, resume)
    );
    assert_eq!(
        ::core::mem::offset_of!(Ctx, fast_loaded),
        ::core::mem::offset_of!(crate::x86::rt::Ctx, fast_loaded)
    );
    assert_eq!(
        ::core::mem::size_of::<Ctx>(),
        ::core::mem::size_of::<crate::x86::rt::Ctx>(),
        "one context, two declarations"
    );
}

/// A host that keeps what every engine in `cpu/` keeps at a boundary, and
/// answers [`IrHost::headroom`] or not.
struct Standing {
    batched: bool,
    allowance: u64,
    ticks: u64,
    /// The last two boundaries announced, oldest first.
    seen: [Option<u64>; 2],
    /// `ticks` when the last one was.
    at_last: u64,
    stretches: u64,
}

impl IrHost for Standing {
    fn read_slot(&mut self, _: RegSlot) -> u128 {
        0
    }
    fn write_slot(&mut self, _: RegSlot, _: u128) {}
    fn load(&mut self, _: &MemOp, _: u64) -> rsemu_core::space::MemResult<u64> {
        Err(BusError::Unassigned)
    }
    fn store(&mut self, _: &MemOp, _: u64, _: u64) -> rsemu_core::space::MemResult {
        Err(BusError::Unassigned)
    }
    fn charge(&mut self, ticks: u64) {
        self.ticks += ticks;
    }
    fn insn_start(&mut self, mark: &InsnStart) {
        self.seen = [self.seen[1], Some(mark.pc)];
        self.at_last = self.ticks;
    }
    fn spent(&self) -> bool {
        self.ticks >= self.allowance
    }
    fn headroom(&self) -> Option<u64> {
        self.batched
            .then(|| self.allowance.saturating_sub(self.ticks))
    }
    fn stretch(&mut self, stretch: &Stretch<'_>) {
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

impl FastMem for Standing {}

/// The replay, **executed** — on whatever host is running the tests.
///
/// Nothing else in this backend can be: its generated code needs an
/// aarch64 processor, and `tests::executed` is not compiled anywhere
/// else. But `flush_thunk` is Rust, and what it is handed is a context
/// and a range, so the half of the batched replay that is *not* machine
/// code runs here against the event-by-event one it has to equal: every
/// range of a block, under every allowance from nothing to more than the
/// block spends, must leave the context and the host where the unbatched
/// replay leaves them, and stop — or not — at the same boundary.
#[test]
fn a_range_taken_whole_leaves_what_walking_it_leaves() {
    use alloc::vec::Vec;
    use rsemu_ir::{BlockBuilder, Const, Type};

    const BASE: u64 = 0x2000_0000;
    // Three guest instructions with a slot read after the second, so the
    // block has two flush ranges and the first is not the whole of it.
    let mut b = BlockBuilder::new(BASE, 0);
    let mut at = 0;
    for i in 0..3u64 {
        b.insn_start(InsnStart {
            pc: BASE + i * 4,
            next_pc: BASE + i * 4 + 4,
            ticks: at,
            live: Vec::new(),
        });
        b.charge(i + 1);
        at += i + 1;
        if i == 1 {
            let _ = b.get_slot(Type::I64, RegSlot(0));
        }
    }
    let t = b.imm(Type::I64, Const::Int(u128::from(BASE + 12)));
    b.insn_start(InsnStart {
        pc: BASE + 12,
        next_pc: BASE + 12,
        ticks: at,
        live: alloc::vec![(RegSlot(0), t)],
    });
    b.exit_tb();
    let block = b.finish();
    let compiled = crate::arm64::compile(&block).expect("compiles");
    let events = compiled.events();
    // The ranges, read back off the summaries that head them.
    let heads: Vec<usize> = (0..events.len())
        .filter(|&i| matches!(events[i], Event::Head { .. }))
        .collect();
    assert_eq!(heads.len(), 2, "two ranges, both summarised: {events:?}");
    let ranges = [(heads[0], heads[1]), (heads[1], events.len())];

    let run = |batched: bool, allowance: u64| {
        let mut host = Standing {
            batched,
            allowance,
            ticks: 0,
            seen: [None, None],
            at_last: 0,
            stretches: 0,
        };
        let vt = Vtable::of::<Standing>();
        let mut ctx = Ctx {
            temps: ::core::ptr::null_mut(),
            vt: &raw const vt,
            host: ::core::ptr::from_mut(&mut host).cast::<c_void>(),
            block: &raw const block,
            tlb_base: ::core::ptr::null(),
            tlb_mask: 0,
            tag_bits: 0,
            out_pc: 0,
            ticks: 0,
            retired: 0,
            boundaries: 0,
            boundary_pc: block.entry_pc,
            mark: -1,
            fault_at: 0,
            fault_error: 0,
            committed: 0,
            published: 1,
            fast_hits: 0,
            st_base: ::core::ptr::null(),
            st_mask: 0,
            st_tag: 0,
            fast_writes: 0,
            events: events.as_ptr(),
            event_count: events.len() as u64,
            chain: 0,
            chain_ctl: ::core::ptr::null_mut(),
            out_status: 0,
            blocks_run: 0,
            slots: ::core::ptr::null(),
            helper_args: [0; HELPER_ARGS],
            helper_out: [0; 2],
            helper_error: ::core::ptr::null_mut(),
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
        let mut stopped = None;
        for (i, &(lo, hi)) in ranges.iter().enumerate() {
            // SAFETY: `ctx` is a live context whose `host`, `block` and
            // `events` point at the three locals above, which outlive the
            // call and which nothing else borrows while it runs — exactly
            // what `flush_thunk` asks of `Engine::run`.
            let spent = unsafe {
                (vt.flush)(
                    ::core::ptr::from_mut(&mut ctx).cast::<c_void>(),
                    lo as u64,
                    hi as u64,
                )
            };
            if spent != 0 {
                stopped = Some(i);
                break;
            }
        }
        (
            stopped,
            (ctx.ticks, ctx.retired, ctx.boundaries, ctx.boundary_pc),
            (ctx.mark, ctx.committed, ctx.published),
            (host.ticks, host.seen, host.at_last),
            host.stretches,
        )
    };

    let mut taken_whole = 0;
    for allowance in 0..10 {
        let walked = run(false, allowance);
        let whole = run(true, allowance);
        assert_eq!(walked.4, 0, "a host that does not say is never batched");
        assert_eq!(
            (walked.0, walked.1, walked.2, walked.3),
            (whole.0, whole.1, whole.2, whole.3),
            "allowance {allowance}"
        );
        taken_whole += whole.4;
    }
    // Non-vacuity, both ways: the block spends six ticks, so the larger
    // allowances batch both ranges and the smaller ones stop inside one.
    assert_eq!(run(true, 9).4, 2);
    assert_eq!(run(true, 9).0, None);
    assert_eq!(run(true, 1).0, Some(0));
    assert!(taken_whole > 2);
}

/// And about what each status code means.
#[cfg(all(feature = "jit-x86", any(target_os = "linux", windows), target_arch = "x86_64"))]
#[test]
fn the_two_backends_agree_about_every_status_code() {
    use crate::x86::rt::status as x86;
    assert_eq!(status::EXIT, x86::EXIT);
    assert_eq!(status::GOTO, x86::GOTO);
    assert_eq!(status::LOOKUP, x86::LOOKUP);
    assert_eq!(status::FAULT, x86::FAULT);
    assert_eq!(status::SPENT, x86::SPENT);
    assert_eq!(status::HELPER, x86::HELPER);
}
