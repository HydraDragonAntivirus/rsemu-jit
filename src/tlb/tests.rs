use super::*;
use alloc::sync::Arc;
use rsemu_core::error::BusError;
use rsemu_core::space::{AccessPurpose, Region, RomStore, UnassignedPolicy};

const BASE: u64 = 0x2000_0000;
const SIZE: u64 = 8 * PAGE_SIZE;

#[test]
fn the_entry_layout_a_code_generator_bakes_in_is_the_one_rust_built() {
    // A backend indexes this array with a shift and reads two fields with
    // two `mov`s, from constants it cannot re-derive. Adding a field or
    // reordering two is then a miscompile rather than a build error, so
    // the agreement is asserted here where the layout is decided.
    assert_eq!(::core::mem::size_of::<Entry>() as u64, FastSet::STRIDE);
    assert!(FastSet::STRIDE.is_power_of_two());
    assert_eq!(::core::mem::offset_of!(Entry, tag) as u64, FastSet::TAG);
    assert_eq!(::core::mem::offset_of!(Entry, host) as u64, FastSet::HOST);
}

fn space() -> (Arc<AddressSpace>, Arc<RamStore>) {
    let ram = Arc::new(RamStore::new(SIZE));
    let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), BASE)
        .expect("one region maps");
    (Arc::new(space), ram)
}

fn tlb() -> (Tlb, Arc<RamStore>) {
    let (space, ram) = space();
    (Tlb::with_entries(space, 64), ram)
}

const BARE: Context = Context {
    level: 3,
    translating: false,
};

/// One page that may be fetched from and one that may not, so the three
/// paths that decide that can be asked the same question about the same
/// bytes.
fn split_space() -> Arc<AddressSpace> {
    let x = Arc::new(RamStore::new(PAGE_SIZE));
    let nx = Arc::new(RamStore::new(PAGE_SIZE));
    let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
    {
        let mut topo = space.topology();
        topo.map_with_perms(Region::ram("x", x), BASE, Perms::RX)
            .expect("one region maps");
        topo.map_with_perms(Region::ram("nx", nx), BASE + PAGE_SIZE, Perms::RW)
            .expect("it does not overlap the first");
    }
    Arc::new(space)
}

/// Three consumers ask whether a fetch is permitted, and none of them may
/// answer differently from the others.
///
/// * `AddressSpace::read` carrying `AccessPurpose::FETCH` — the
///   interpreter's fetch, and the only one of the three that is a real
///   access. It is the oracle.
/// * [`Tlb::fill`] for [`AccessKind::Fetch`] — the fast path. An entry
///   cached here is one the slow path never sees again, so a page it
///   accepted and the slow path refuses would be executable exactly when it
///   got hot.
/// * [`executable_run`] — what a translating engine's lifter asks, because
///   its own reads carry `MemAttrs::DEBUG` and a debug read never asks for
///   `Perms::EXEC`.
///
/// The three are separately written and there is no type that forces them
/// to agree, which is why the agreement is a test rather than an argument.
#[test]
fn the_three_paths_that_gate_a_fetch_agree_page_for_page() {
    let space = split_space();
    let fetch = MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH);
    for (addr, permitted) in [(BASE, true), (BASE + PAGE_SIZE, false)] {
        let slow = space.read(addr, Width::U32, fetch);
        assert_eq!(
            slow.is_ok(),
            permitted,
            "the slow path disagrees with the fixture at {addr:#x}"
        );
        if !permitted {
            assert_eq!(
                slow,
                Err(BusError::Protected),
                "a refused fetch is a protection fault, not a bad access"
            );
        }

        let mut tlb = Tlb::with_entries(Arc::clone(&space), 64);
        tlb.fill(AccessKind::Fetch, addr, addr, BARE);
        assert_eq!(
            tlb.stats().refused == 0,
            permitted,
            "the fast path cached a fetch page the slow path refuses, or \
                 refused one it permits, at {addr:#x}"
        );

        let run = executable_run(&space, addr);
        assert_eq!(
            run.is_some(),
            permitted,
            "a lifter would have read ahead through {addr:#x} against the \
                 slow path's answer"
        );
        if permitted {
            assert_eq!(
                run,
                Some((BASE, BASE + PAGE_SIZE)),
                "the memoised run is the flat entry, so a lifter that \
                     trusts it can leave the entry without probing again"
            );
        }
    }
}

/// An address nothing maps has no run, so a lifter stops there.
///
/// It would have stopped anyway — the read that follows fails — but the
/// answer has to be the conservative one rather than an empty `Some`, which
/// would memoise a range no entry backs.
#[test]
fn an_unmapped_address_permits_no_fetch() {
    let (space, _ram) = space();
    assert_eq!(executable_run(&space, BASE - PAGE_SIZE), None);
    assert_eq!(
        executable_run(&space, BASE),
        Some((BASE, BASE + SIZE)),
        "a mapping that never mentioned permission is `Perms::RWX`"
    );
}

#[test]
fn an_inlined_store_marks_the_bytes_it_wrote_and_names_where_they_landed() {
    // What generated code cannot do for itself, and what nothing else
    // would notice: `RamStore::host_ptr` is documented read-only *because*
    // a write through it skips the store's dirty bitmap, and the block
    // cache invalidates translations by guest-physical page. This is the
    // one place both are paid, so this is where both are asserted.
    let (mut tlb, ram) = tlb();
    let addr = BASE + PAGE_SIZE + 0x40;
    // Fill the store entry the way an access does, then start from clean:
    // the fill itself went through `AddressSpace::write`, which marks.
    tlb.write(addr, addr, Width::U64, 0, BARE, MemAttrs::DEFAULT)
        .expect("in RAM");
    ram.clear_dirty();
    assert_eq!(ram.dirty_page_count(), 0, "the fixture starts clean");

    let phys = tlb
        .note_fast_store(addr, 8)
        .expect("the entry resolves to RAM");
    assert_eq!(phys, addr, "the physical address the block cache is owed");
    assert_eq!(
        ram.dirty_page_count(),
        1,
        "an inlined store left the store's dirty bitmap alone"
    );
    // Exactly the page written, not the whole store, and not the page the
    // entry happens to be indexed under.
    assert!(ram.is_page_dirty((addr - BASE) / ram.page_size()));
}

#[test]
fn an_inlined_store_marks_its_own_bytes_and_not_the_translation_granule() {
    // The store's dirty granularity is its own — a framebuffer asks for a
    // finer one so a refresh redraws the rows that changed — and it has
    // nothing to do with the 4 KiB page this table is indexed by. Marking
    // the TLB's page instead of the access's bytes gives the same answer
    // at the default granularity and the wrong one here, which is why the
    // fixture sets it.
    let ram = Arc::new(RamStore::with_page_bits(SIZE, 8));
    assert_eq!(ram.page_size(), 256);
    let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
    space
        .topology()
        .map(Region::ram("ram", Arc::clone(&ram)), BASE)
        .expect("one region maps");
    let mut tlb = Tlb::with_entries(Arc::new(space), 64);
    let addr = BASE + 0x40;
    tlb.write(addr, addr, Width::U64, 0, BARE, MemAttrs::DEFAULT)
        .expect("in RAM");
    ram.clear_dirty();

    tlb.note_fast_store(addr, 8).expect("the entry holds RAM");
    assert_eq!(
        ram.dirty_page_count(),
        1,
        "eight bytes marked more than the one granule they lie in"
    );
    assert!(ram.is_page_dirty(0x40 / ram.page_size()));
}

#[test]
fn a_page_with_no_store_entry_names_nothing() {
    // The arm generated code cannot reach — it took the fast path only
    // after finding a host address — but a caller that reached it anyway
    // must be told, not handed a plausible page.
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x40;
    assert_eq!(tlb.note_fast_store(addr, 8), None, "nothing is cached yet");
    // A page remembered as uncacheable is still not a page a store may be
    // served from.
    tlb.refuse(AccessKind::Store, addr, BARE);
    assert_eq!(tlb.note_fast_store(addr, 8), None);
}

#[test]
fn the_store_set_answers_for_the_physical_page_it_was_filled_with() {
    // Bare mode makes the virtual and physical addresses the same number
    // and hides the whole question, so this fills the way a *paged* hart
    // does: one virtual address, a different physical one.
    let (space, _ram) = space();
    let mut tlb = Tlb::with_entries(space, 64);
    let virt = 0x1000_0000;
    let phys = BASE + 2 * PAGE_SIZE;
    tlb.fill(AccessKind::Store, virt, phys, BARE);
    assert_eq!(
        tlb.note_fast_store(virt + 0x18, 4),
        Some(phys + 0x18),
        "the page reported is the guest-physical one, offset included"
    );
}

#[test]
fn a_hit_returns_what_the_address_space_would_have_returned() {
    let (mut tlb, ram) = tlb();
    ram.write_at(0x40, &0x1122_3344_5566_7788u64.to_le_bytes())
        .expect("in range");
    let addr = BASE + 0x40;
    // First access misses and fills; the value still comes from the space.
    let first = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U64,
        BARE,
        MemAttrs::DEFAULT,
    );
    assert_eq!(first, Ok(0x1122_3344_5566_7788));
    assert_eq!(tlb.stats().misses, 1);
    // The second is served from the entry, and agrees.
    let second = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U64,
        BARE,
        MemAttrs::DEFAULT,
    );
    assert_eq!(second, first);
    assert_eq!(tlb.stats().hits, 1);
    assert_eq!(
        second,
        tlb.space().read(addr, Width::U64, MemAttrs::DEFAULT)
    );
}

/// A store served from an entry breaks a reservation covering its bytes,
/// exactly as one through [`AddressSpace::read`]'s sibling would.
///
/// The entry skips the permission and constraint checks because
/// [`Tlb::fill`] made them once. The monitor is not that kind of question:
/// the reservation is taken *after* the entry was filled, so nothing about
/// the fill can stand in for consulting it.
#[test]
fn a_store_served_from_an_entry_breaks_a_reservation_over_its_bytes() {
    use rsemu_core::space::MonitorSlot;

    let (mut tlb, _ram) = tlb();
    let space = Arc::clone(tlb.space());
    let addr = BASE + 0x2000;
    // Fill the entry first, so the store under test is a hit rather than a
    // miss that falls through to the address space.
    tlb.write(addr, addr, Width::U32, 0, BARE, MemAttrs::DEFAULT)
        .expect("the fill write lands");
    assert_eq!(tlb.stats().misses, 1);

    let slot = MonitorSlot::new(Arc::clone(&space), 4).expect("a free slot");
    slot.reserve(addr);
    assert!(slot.holds(), "the reservation is outstanding");
    tlb.write(addr, addr, Width::U32, 0xa5a5_a5a5, BARE, MemAttrs::DEFAULT)
        .expect("the write lands");
    assert_eq!(tlb.stats().hits, 1, "and it was served from the entry");
    assert!(
        !slot.holds(),
        "which broke the reservation over those bytes"
    );

    // A debug write must not: `MemAttrs::debug` promises no side effect,
    // and a reservation a monitor silently dropped is one.
    slot.reserve(addr);
    tlb.write(addr, addr, Width::U32, 0x5a5a_5a5a, BARE, MemAttrs::DEBUG)
        .expect("the debug write lands");
    assert!(slot.holds(), "a debug write leaves the reservation alone");
}

/// A second core can arrive after the entry was filled. Holding the
/// topology lock makes the shared write path observable without relying
/// on a race between two host threads.
#[test]
fn a_cached_store_uses_the_space_when_the_monitor_becomes_shared() {
    use rsemu_core::space::MonitorSlot;

    let (mut tlb, ram) = tlb();
    let space = Arc::clone(tlb.space());
    let phys = BASE + 0x2040;
    let addr = 0x4010_0040;
    let ctx = Context {
        translating: true,
        ..BARE
    };
    let first = MonitorSlot::new(Arc::clone(&space), 4).unwrap();
    tlb.write(addr, phys, Width::U32, 1, ctx, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(tlb.stats().misses, 1);

    // A solo hit still uses the cached addend and breaks the reservation.
    first.reserve(phys);
    {
        let _changing = space.topology();
        tlb.write(addr, phys, Width::U32, 2, ctx, MemAttrs::DEFAULT)
            .unwrap();
    }
    assert!(!first.holds());

    let second = MonitorSlot::new(Arc::clone(&space), 4).unwrap();
    assert!(space.monitor().is_shared());
    second.reserve(phys);
    {
        let _changing = space.topology();
        assert_eq!(
            tlb.write(addr, phys, Width::U32, 3, ctx, MemAttrs::DEFAULT),
            Err(BusError::Retry),
        );
        assert_eq!(ram.read_u8(phys - BASE), Ok(2));
        assert!(
            second.holds(),
            "a refused access must leave the claim alone"
        );

        // Debug writes remain direct, even in shared mode.
        tlb.write(addr, phys, Width::U32, 4, ctx, MemAttrs::DEBUG)
            .unwrap();
        assert_eq!(ram.read_u8(phys - BASE), Ok(4));
        assert!(second.holds());
    }

    tlb.write(addr, phys, Width::U32, 5, ctx, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(ram.read_u8(phys - BASE), Ok(5));
    assert!(!second.holds(), "the retry wrote to the physical address");
    assert_eq!(tlb.stats().hits, 4);
    assert_eq!(tlb.stats().slow, 0);
    assert_eq!(tlb.stats().misses, 1);
}

#[test]
fn a_write_through_the_fast_path_marks_the_store_dirty() {
    let (mut tlb, ram) = tlb();
    let addr = BASE + 0x1004;
    for _ in 0..2 {
        tlb.write(addr, addr, Width::U32, 0xdead_beef, BARE, MemAttrs::DEFAULT)
            .expect("the write lands");
    }
    assert_eq!(tlb.stats().hits, 1, "the second write hit");
    assert_eq!(ram.read_u8(0x1004), Ok(0xef));
    // Snapshots read this bitmap, so a fast-path write that skipped it
    // would produce a save state missing the guest's own memory.
    assert!(ram.is_page_dirty(0x1004 / ram.page_size()));
}

#[test]
fn loads_and_stores_do_not_share_a_set() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x2000;
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 1);
    // The store set has never seen this page, so the first store misses.
    let before = tlb.stats().misses;
    tlb.write(addr, addr, Width::U8, 1, BARE, MemAttrs::DEFAULT)
        .expect("the write lands");
    assert_eq!(tlb.stats().misses, before + 1);
}

#[test]
fn a_different_privilege_level_is_a_different_entry() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x3000;
    let user = Context {
        level: 0,
        translating: true,
    };
    let supervisor = Context {
        level: 1,
        translating: true,
    };
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            user,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 1);
    let before = tlb.stats().misses;
    let _ = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U8,
        supervisor,
        MemAttrs::DEFAULT,
    );
    assert_eq!(
        tlb.stats().misses,
        before + 1,
        "a supervisor access must not hit a user entry"
    );
}

#[test]
fn a_bare_access_never_hits_a_translated_entry_at_the_same_number() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x4000;
    let paged = Context {
        level: 1,
        translating: true,
    };
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            paged,
            MemAttrs::DEFAULT,
        );
    }
    let before = tlb.stats().misses;
    let _ = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U8,
        BARE,
        MemAttrs::DEFAULT,
    );
    assert_eq!(tlb.stats().misses, before + 1);
}

#[test]
fn an_access_that_spans_two_pages_is_never_served_from_an_entry() {
    let (mut tlb, ram) = tlb();
    ram.write_at(PAGE_SIZE - 4, &[1, 2, 3, 4, 5, 6, 7, 8])
        .expect("in range");
    let addr = BASE + PAGE_SIZE - 4;
    let want = tlb.space().read(addr, Width::U64, MemAttrs::DEFAULT);
    for _ in 0..4 {
        assert_eq!(
            tlb.read(
                AccessKind::Load,
                addr,
                addr,
                Width::U64,
                BARE,
                MemAttrs::DEFAULT
            ),
            want
        );
    }
    assert_eq!(tlb.stats().hits, 0);
    assert_eq!(tlb.stats().split, 4);
}

#[test]
fn a_rom_page_is_remembered_as_uncacheable_rather_than_reprobed() {
    let (space, _ram) = space();
    let rom = Arc::new(RomStore::zeroed(PAGE_SIZE));
    space
        .topology()
        .map(
            Region::rom("rom", rom, rsemu_core::space::RomWrite::Ignore),
            BASE + SIZE,
        )
        .expect("the rom maps");
    let mut tlb = Tlb::with_entries(Arc::clone(&space), 64);
    let addr = BASE + SIZE;
    for _ in 0..3 {
        assert_eq!(
            tlb.read(
                AccessKind::Load,
                addr,
                addr,
                Width::U8,
                BARE,
                MemAttrs::DEFAULT
            ),
            Ok(0)
        );
    }
    assert_eq!(tlb.stats().misses, 1, "the flat view is probed once");
    assert_eq!(tlb.stats().slow, 2, "and then remembered as uncacheable");
    assert_eq!(tlb.stats().refused, 1);
    assert_eq!(tlb.stats().hits, 0);
}

#[test]
fn a_rebasable_window_is_never_cached() {
    // A bank switch slides an alias's offset and bumps no generation
    // counter, so an addend taken from one would go stale invisibly. This
    // is the condition the design turns on; if it is ever relaxed, this
    // test is what says so.
    let (space, ram) = space();
    let window = Region::alias(
        "bank",
        Region::ram("backing", Arc::clone(&ram)),
        0,
        PAGE_SIZE,
    )
    .expect("an alias over the ram");
    space
        .topology()
        .map(window, BASE + SIZE)
        .expect("the window maps");
    let mut tlb = Tlb::with_entries(Arc::clone(&space), 64);
    let addr = BASE + SIZE;
    for _ in 0..3 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 0, "a rebasable leaf is never cached");
    assert_eq!(tlb.stats().refused, 1);
}

#[test]
fn a_read_only_mapping_is_not_cached_for_stores() {
    let (space, ram) = space();
    space
        .topology()
        .map_with_perms(
            Region::ram("ro", Arc::clone(&ram)),
            BASE + SIZE,
            Perms::READ,
        )
        .expect("the read-only view maps");
    let mut tlb = Tlb::with_entries(Arc::clone(&space), 64);
    let addr = BASE + SIZE;
    for _ in 0..3 {
        assert_eq!(
            tlb.write(addr, addr, Width::U8, 0xaa, BARE, MemAttrs::DEFAULT),
            Err(BusError::Protected),
            "the fast path must refuse exactly where the slow path does"
        );
    }
    assert_eq!(tlb.stats().hits, 0);
    // and the load side of the same page is cacheable.
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 1);
}

#[test]
fn a_write_only_mapping_never_answers_a_read_from_its_store_entry() {
    // A store entry is admitted on WRITE alone, so it must not be able to
    // answer a read. The set the read would land in is the one the store
    // filled, which is exactly why `read` refuses the store kind outright.
    let (space, ram) = space();
    space
        .topology()
        .map_with_perms(
            Region::ram("wo", Arc::clone(&ram)),
            BASE + SIZE,
            Perms::WRITE,
        )
        .expect("the write-only view maps");
    let mut tlb = Tlb::with_entries(Arc::clone(&space), 64);
    let addr = BASE + SIZE;
    for _ in 0..2 {
        tlb.write(addr, addr, Width::U8, 0x5a, BARE, MemAttrs::DEFAULT)
            .expect("the write lands");
    }
    assert_eq!(tlb.stats().hits, 1, "the store side is cached");
    for kind in [AccessKind::Load, AccessKind::Fetch, AccessKind::Store] {
        assert_eq!(
            tlb.read(kind, addr, addr, Width::U8, BARE, MemAttrs::DEFAULT),
            Err(BusError::Protected),
            "a {kind:?} through a write-only mapping must be refused"
        );
    }
}

#[test]
fn a_topology_change_invalidates_every_entry() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x5000;
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 1);
    let ram2 = Arc::new(RamStore::new(PAGE_SIZE));
    tlb.space()
        .topology()
        .map(Region::ram("other", ram2), BASE + 0x10_0000)
        .expect("a second region maps");
    let epoch = Epoch {
        topology: tlb.topology_generation(),
        translation: 0,
    };
    assert!(tlb.sync(epoch), "the generation moved");
    let before = tlb.stats().misses;
    let _ = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U8,
        BARE,
        MemAttrs::DEFAULT,
    );
    assert_eq!(tlb.stats().misses, before + 1);
}

const PAGED: Context = Context {
    level: 1,
    translating: true,
};

/// Read one byte through `tlb` and say whether it hit.
fn hit(tlb: &mut Tlb, addr: u64, ctx: Context) -> bool {
    let before = tlb.stats().hits;
    let _ = tlb.read(
        AccessKind::Load,
        addr,
        addr,
        Width::U8,
        ctx,
        MemAttrs::DEFAULT,
    );
    tlb.stats().hits != before
}

#[test]
fn a_translation_generation_bump_invalidates_every_entry() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x6000;
    assert!(!hit(&mut tlb, addr, PAGED), "the first access fills");
    assert!(hit(&mut tlb, addr, PAGED), "the second is served");
    // An SFENCE.VMA: the same virtual address now means something else.
    let mut epoch = tlb.epoch();
    epoch.translation += 1;
    // **Without a flush.** The generation is stamped into the tag, so one
    // bump invalidates every entry by making every tag disagree — the same
    // trick the hart's own TLB plays, and the reason a guest that fences
    // on every trap return does not memset this table thousands of times a
    // millisecond.
    let flushed = tlb.sync(epoch);
    assert!(!flushed, "a single bump must not throw the table away");
    assert!(!hit(&mut tlb, addr, PAGED), "but the entry is gone");
}

#[test]
fn a_generation_that_outruns_the_stamp_does_flush() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x6000;
    assert!(!hit(&mut tlb, addr, PAGED));
    assert!(hit(&mut tlb, addr, PAGED));
    let flushes = tlb.stats().flushes;
    // Seven bits wrap, so a stamp is only unique inside one window of
    // 2^STAMP_BITS generations. Leaving the window is what stops an entry
    // filled under generation `g` being hit under `g + 128`, and it is the
    // whole soundness argument for stamping rather than flushing.
    let mut epoch = tlb.epoch();
    epoch.translation += 1 << STAMP_BITS;
    assert!(tlb.sync(epoch), "leaving the window throws the table away");
    assert_eq!(tlb.stats().flushes, flushes + 1);
    assert!(!hit(&mut tlb, addr, PAGED));
}

#[test]
fn every_generation_in_one_window_gets_a_tag_of_its_own() {
    // The claim the stamp rests on, asserted rather than reasoned about:
    // inside a window no two generations produce the same tag, so no entry
    // can be reached from a generation it was not filled under.
    let (space, _ram) = space();
    let mut tlb = Tlb::with_entries(space, 64);
    let mut seen = Vec::new();
    for g in 0..(1u64 << STAMP_BITS) {
        tlb.sync(Epoch {
            topology: tlb.epoch().topology,
            translation: g,
        });
        let tag = tlb.tag(BASE, PAGED);
        assert!(!seen.contains(&tag), "generation {g} reuses a tag");
        // And the page number is untouched by any of it.
        assert_eq!(tag & !PAGE_MASK, BASE);
        seen.push(tag);
    }
    // And a generation far past the window still only ever writes the
    // seven bits it is allowed. The counter is a `u64` and the guest moves
    // it on every trap return, so by the time a Linux guest is at a shell
    // it is in the millions — a stamp that did not mask would OR those
    // bits straight into the **page number** of every tag, and since a tag
    // is built by `|` rather than `+`, two different pages in one slot
    // would then answer to the same tag. That is a wrong page's bytes, not
    // a slow lookup, and it is the one mutation of this expression the
    // loop above cannot see.
    for g in [1u64 << STAMP_BITS, 1 << 20, u64::MAX] {
        tlb.sync(Epoch {
            topology: tlb.epoch().topology,
            translation: g,
        });
        assert_eq!(
            tlb.tag(BASE, PAGED) & !PAGE_MASK,
            BASE,
            "generation {g:#x} reached the page number"
        );
        assert_eq!(
            tlb.tag_bits(PAGED) & !PAGE_MASK,
            0,
            "generation {g:#x} put a bit outside the page offset"
        );
    }
}

#[test]
fn a_refused_page_is_remembered_rather_than_reprobed() {
    // What a caller reaches for when its *own* rules refuse a page the
    // topology would have allowed — a RISC-V hart whose PMP is not
    // uniform over it. The slot is written, so a caller keeping this table
    // in lockstep with its own may use it wherever a fill would have gone.
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x3000;
    assert!(!tlb.caches(AccessKind::Load, addr, PAGED));
    tlb.refuse(AccessKind::Load, addr, PAGED);
    assert!(tlb.caches(AccessKind::Load, addr, PAGED));
    let slow = tlb.stats().slow;
    assert!(!hit(&mut tlb, addr, PAGED), "and it is never served fast");
    assert_eq!(tlb.stats().slow, slow + 1, "it went the slow way knowingly");
    // A refusal is a page's answer, not a permanent one: the next epoch
    // clears it like any other entry.
    let mut epoch = tlb.epoch();
    epoch.topology += 1;
    assert!(tlb.sync(epoch));
    assert!(!tlb.caches(AccessKind::Load, addr, PAGED));
}

#[test]
fn a_plan_names_the_set_and_the_whole_tag() {
    // Generated code gets a base, a mask and a tag; nothing else, and
    // nothing it has to re-derive. The tag it is given must be the one
    // this table writes, or a compiled load misses every time — or worse,
    // hits an entry from another world.
    let (mut tlb, _ram) = tlb();
    tlb.sync(Epoch {
        topology: tlb.epoch().topology,
        translation: 5,
    });
    let plan = tlb.plan(AccessKind::Load, PAGED);
    assert_eq!(plan.set.base, tlb.fast_set(AccessKind::Load).base);
    assert_eq!(plan.set.mask, tlb.mask);
    assert_eq!(plan.tag, tlb.tag_bits(PAGED));
    assert_eq!((BASE & !PAGE_MASK) | plan.tag, tlb.tag(BASE, PAGED));
    // A different world is a different tag, in the bits a page offset
    // leaves free and nowhere else.
    assert_ne!(plan.tag, tlb.tag_bits(BARE));
    assert_eq!(plan.tag & !PAGE_MASK, 0);
}

#[test]
fn a_table_says_how_many_entries_it_has() {
    // A caller keeping this table in lockstep with its own direct-mapped
    // TLB has to agree with it about the index, and it can only check that
    // if the number is published.
    let (space, _ram) = space();
    assert_eq!(Tlb::with_entries(Arc::clone(&space), 256).entries(), 256);
    // Rounded up to a power of two, as the constructor documents.
    assert_eq!(Tlb::with_entries(space, 300).entries(), 512);
}

#[test]
fn one_page_can_be_invalidated_without_the_rest() {
    let (mut tlb, _ram) = tlb();
    let a = BASE;
    let b = BASE + PAGE_SIZE;
    for addr in [a, b, a, b] {
        let _ = tlb.read(
            AccessKind::Load,
            addr,
            addr,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 2);
    tlb.invalidate_page(a);
    let before = tlb.stats();
    let _ = tlb.read(AccessKind::Load, b, b, Width::U8, BARE, MemAttrs::DEFAULT);
    assert_eq!(tlb.stats().hits, before.hits + 1, "b survived");
    let before = tlb.stats();
    let _ = tlb.read(AccessKind::Load, a, a, Width::U8, BARE, MemAttrs::DEFAULT);
    assert_eq!(tlb.stats().misses, before.misses + 1, "a did not");
}

#[test]
fn the_fast_path_and_the_slow_path_agree_on_every_width_and_offset() {
    let (mut tlb, ram) = tlb();
    for i in 0..256u64 {
        ram.write_u8(i, (i * 7) as u8).expect("in range");
    }
    for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
        for off in 0..64u64 {
            let addr = BASE + off;
            let want = tlb.space().read(addr, width, MemAttrs::DEFAULT);
            // Twice, so the second is a hit.
            for _ in 0..2 {
                assert_eq!(
                    tlb.read(AccessKind::Load, addr, addr, width, BARE, MemAttrs::DEFAULT),
                    want,
                    "width {width:?} at {addr:#x}"
                );
            }
        }
    }
    assert!(tlb.stats().hits > 0);
}

#[test]
fn an_unmapped_page_faults_the_same_way_twice() {
    let (mut tlb, _ram) = tlb();
    let addr = BASE + 0x100_0000;
    for _ in 0..3 {
        assert_eq!(
            tlb.read(
                AccessKind::Load,
                addr,
                addr,
                Width::U8,
                BARE,
                MemAttrs::DEFAULT
            ),
            Err(BusError::Unassigned)
        );
    }
}

#[test]
fn a_page_the_region_only_half_covers_is_not_cached() {
    // The region ends mid-page, so one addend cannot describe the page:
    // the top half is unmapped and must still fault.
    let space = AddressSpace::new("mem", 64).with_unassigned(UnassignedPolicy::FAULT);
    let ram = Arc::new(RamStore::new(PAGE_SIZE / 2));
    space
        .topology()
        .map(Region::ram("half", ram), BASE)
        .expect("the half page maps");
    let mut tlb = Tlb::with_entries(Arc::new(space), 64);
    for _ in 0..2 {
        let _ = tlb.read(
            AccessKind::Load,
            BASE,
            BASE,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT,
        );
    }
    assert_eq!(tlb.stats().hits, 0);
    assert_eq!(
        tlb.read(
            AccessKind::Load,
            BASE + PAGE_SIZE - 1,
            BASE + PAGE_SIZE - 1,
            Width::U8,
            BARE,
            MemAttrs::DEFAULT
        ),
        Err(BusError::Unassigned)
    );
}
