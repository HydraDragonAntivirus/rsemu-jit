use super::*;
use rsemu_ir::{BlockBuilder, Const, Type};

/// A distinguishable one-instruction block.
fn block(pc: u64) -> Block {
    let mut b = BlockBuilder::new(pc, 0);
    let _ = b.imm(Type::I64, Const::Int(u128::from(pc)));
    b.exit_tb();
    b.finish()
}

fn cache() -> BlockCache {
    BlockCache::with_capacity(16)
}

#[test]
fn a_block_comes_back_under_its_own_key_and_no_other() {
    let mut c = cache();
    let id = c.insert(0x1000, 7, 0x1000, 1, block(0x1000));
    assert_eq!(c.lookup(0x1000, 7), Some(id));
    assert_eq!(
        c.lookup(0x1000, 8),
        None,
        "a different key is a different block"
    );
    assert_eq!(c.lookup(0x1004, 7), None);
    assert_eq!(c.block(id).map(|b| b.entry_pc), Some(0x1000));
    c.check().expect("consistent");
}

#[test]
fn a_chained_exit_skips_the_lookup() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1004, 0, 0x1000, 1, block(0x1004));
    c.link(a, 0x1004, b);
    assert_eq!(c.follow(a, 0x1004, 0), Some(b));
    assert_eq!(c.stats().chained, 1);
    assert_eq!(c.follow(a, 0x2000, 0), None, "an unpatched exit");
    c.check().expect("consistent");
}

#[test]
fn following_to_a_resident_block_answers_what_three_calls_would_have() {
    // `follow_resident` is `follow`, `block` and `code` in one visit, so
    // it has to give each of their answers and count what `follow` counts
    // — in the hit, in the miss, and in the two cases that are neither.
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1004, 0, 0x1000, 1, block(0x1004));
    c.link(a, 0x1004, b);
    let code = CodeRef {
        index: 3,
        generation: 9,
        chain: 0x40,
        events: 0,
        event_count: 0,
    };

    let (id, found, none) = c.follow_resident(a, 0x1004, 0).expect("a patched exit");
    assert_eq!((id, found.entry_pc, none), (b, 0x1004, None));
    assert_eq!(
        c.resident(b).map(|(blk, code)| (blk.entry_pc, code)),
        Some((0x1004, None))
    );
    c.set_code(b, code);
    let (id, found, got) = c.follow_resident(a, 0x1004, 0).expect("still patched");
    assert_eq!((id, found.entry_pc, got), (b, 0x1004, Some(code)));
    assert_eq!(c.resident(b).map(|(_, code)| code), Some(Some(code)));
    assert_eq!(c.stats().chained, 2);

    // An unpatched exit, and a patched one under the wrong key: neither
    // is a hit and neither is counted as one.
    assert!(c.follow_resident(a, 0x2000, 0).is_none());
    assert!(c.follow_resident(a, 0x1004, 1).is_none());
    assert_eq!(c.stats().chained, 2);
    assert_eq!(c.follow(a, 0x1004, 0), Some(b), "and `follow` agrees");

    // The target gone: the back edge cleared the link, so there is
    // nothing to follow and nothing stale to count.
    assert_eq!(c.note_write(0x1004, 1), 2);
    assert!(c.follow_resident(a, 0x1004, 0).is_none());
    assert!(c.resident(b).is_none());
    assert_eq!(c.stats().stale_links, 0);
    c.check().expect("consistent");
}

#[test]
fn a_chain_link_is_cleared_when_its_target_is_invalidated() {
    // The unpatch. Without the back edges `a` keeps a live index into a
    // freed slot, and the next block to take that slot is executed at
    // `a`'s exit.
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1004, 0, 0x2000, 1, block(0x1004));
    c.link(a, 0x1004, b);
    assert_eq!(c.invalidate_page(0x2000), 1);
    assert_eq!(c.follow(a, 0x1004, 0), None);
    assert_eq!(c.stats().unlinks, 1);
    assert_eq!(c.stats().stale_links, 0, "cleared, not merely detected");
    c.check().expect("consistent");
}

#[test]
fn invalidating_a_predecessor_leaves_no_back_edge_behind() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1004, 0, 0x2000, 1, block(0x1004));
    c.link(a, 0x1004, b);
    c.invalidate(a);
    c.check().expect("b's back edge went with a");
    // The slot a occupied is reused; b must not now believe a points at it.
    let d = c.insert(0x3000, 0, 0x3000, 1, block(0x3000));
    assert_eq!(c.follow(d, 0x1004, 0), None);
    c.check().expect("consistent");
}

#[test]
fn a_reused_slot_is_never_reached_through_an_old_link() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1004, 0, 0x2000, 1, block(0x1004));
    c.link(a, 0x1004, b);
    c.invalidate(b);
    // The freed slot is taken by a completely different block.
    let e = c.insert(0x9000, 0, 0x9000, 1, block(0x9000));
    assert_ne!(c.follow(a, 0x1004, 0), Some(e));
    assert_eq!(c.stats().stale_links, 0);
    c.check().expect("consistent");
}

#[test]
fn a_guest_write_into_a_page_holding_translations_invalidates_them() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x1010, 0, 0x1000, 1, block(0x1010));
    let elsewhere = c.insert(0x5000, 0, 0x5000, 1, block(0x5000));
    assert_eq!(c.note_write(0x1008, 4), 2, "both blocks on the page went");
    assert_eq!(c.lookup(0x1000, 0), None);
    assert_eq!(c.lookup(0x1010, 0), None);
    assert_eq!(c.lookup(0x5000, 0), Some(elsewhere));
    let _ = (a, b);
    c.check().expect("consistent");
}

#[test]
fn a_write_spanning_two_pages_invalidates_both() {
    let mut c = cache();
    c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    c.insert(0x2000, 0, 0x2000, 1, block(0x2000));
    assert_eq!(c.note_write(0x1ffe, 8), 2);
    c.check().expect("consistent");
}

#[test]
fn a_write_into_a_page_with_no_translations_costs_a_filter_test() {
    let mut c = cache();
    c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    assert_eq!(c.note_write(0x8_0000, 8), 0);
    assert!(c.stats().filtered >= 1);
    c.check().expect("consistent");
}

#[test]
fn a_topology_change_invalidates_every_cached_block() {
    // `Origin::Bare` contributes nothing to `Block::key`, so a block
    // lifted before a remap keys identically to one lifted after. If this
    // flush goes away, a machine-mode guest gets its old translation of a
    // page that has since been replaced.
    let mut c = cache();
    c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    assert!(c.sync(Epoch {
        topology: 1,
        translation: 0
    }));
    assert_eq!(c.lookup(0x1000, 0), None);
    assert!(c.is_empty());
}

#[test]
fn a_translation_generation_bump_leaves_bare_blocks_alone() {
    // A block's key already carries the translation generation, so an
    // `SFENCE.VMA` makes a virtual block unreachable without touching the
    // physical ones. Flushing here would be correct and slow.
    let mut c = cache();
    let bare = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    assert!(!c.sync(Epoch {
        topology: 0,
        translation: 9
    }));
    assert_eq!(c.lookup(0x1000, 0), Some(bare));
}

#[test]
fn the_cache_evicts_in_insertion_order_and_stays_consistent() {
    let mut c = BlockCache::with_capacity(4);
    let mut ids = Vec::new();
    for n in 0..8u64 {
        ids.push(c.insert(n * 0x1000, 0, n * 0x1000, 1, block(n * 0x1000)));
        if n > 0 {
            c.link(ids[(n - 1) as usize], n * 0x1000, ids[n as usize]);
        }
        c.check().expect("consistent at every step");
    }
    assert_eq!(c.len(), 4);
    assert_eq!(c.lookup(0, 0), None, "the first went first");
    assert_eq!(c.stats().evictions, 4);
    assert_eq!(c.stats().stale_links, 0);
}

#[test]
fn reinserting_the_same_key_replaces_rather_than_duplicates() {
    let mut c = cache();
    let first = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let second = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    assert_ne!(first, second);
    assert_eq!(c.len(), 1);
    assert_eq!(c.lookup(0x1000, 0), Some(second));
    c.check().expect("consistent");
}

#[test]
fn a_block_with_more_successors_than_exits_keeps_two_and_looks_the_rest_up() {
    let mut c = cache();
    let a = c.insert(0x9_0000, 0, 0x9_0000, 1, block(0x9_0000));
    let targets: Vec<BlockId> = (1..4)
        .map(|n| c.insert(n * 0x1000, 0, n * 0x1000, 1, block(n * 0x1000)))
        .collect();
    for (n, t) in targets.iter().enumerate() {
        c.link(a, (n as u64 + 1) * 0x1000, *t);
    }
    let followed = (1..4)
        .filter(|n| c.follow(a, n * 0x1000, 0).is_some())
        .count();
    assert_eq!(followed, EXITS);
    c.check().expect("consistent");
}

#[test]
fn a_link_replaced_at_the_same_exit_pc_drops_the_old_back_edge() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x2000, 0, 0x2000, 1, block(0x2000));
    c.link(a, 0x2000, b);
    c.invalidate(b);
    // Same exit PC, a freshly translated successor.
    let b2 = c.insert(0x2000, 0, 0x2000, 1, block(0x2000));
    c.link(a, 0x2000, b2);
    assert_eq!(c.follow(a, 0x2000, 0), Some(b2));
    c.check().expect("consistent");
    assert_eq!(c.stats().stale_links, 0);
}

#[test]
fn a_flush_leaves_nothing_pointing_anywhere() {
    let mut c = cache();
    let a = c.insert(0x1000, 0, 0x1000, 1, block(0x1000));
    let b = c.insert(0x2000, 0, 0x2000, 1, block(0x2000));
    c.link(a, 0x2000, b);
    c.flush();
    assert!(c.is_empty());
    assert_eq!(c.lookup(0x1000, 0), None);
    c.check().expect("consistent");
}
