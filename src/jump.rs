//! The jump table: a chain's memory of the blocks it has already entered.
//!
//! A [`Chain`](crate::Chain) step is everything a block boundary owes — the
//! drain, the budget, the safe point, the tick allowance, the epoch, the
//! frontend's entry work, the key and the lookup — and for an exit whose
//! target is a run-time value (a return, a call through a register, a
//! switch) no patched exit shortens it: a block keeps two successors
//! ([`EXITS`](crate::EXITS)) and such an exit has many.
//!
//! This table is the other answer. It is direct-mapped on the guest PC and
//! the host's own **jump key** ([`FastMem::jump_key`](crate::FastMem::jump_key)),
//! filled by the steps a chain makes, and probed by a leaf thunk a block's
//! exit reaches *before* the step: a hit is the successor's chain entry and
//! the handful of context fields a step would have set, and the step is not
//! made at all.
//!
//! # What makes a hit the step it stands in for
//!
//! Three parties, each answering for what only it can know.
//!
//! * **The host** answers [`FastMem::jump_key`](crate::FastMem::jump_key) at
//!   every boundary, and `Some` is its promise that the step would have
//!   gone on — nothing to drain, the allowance not spent, the epoch where it
//!   was, the frontend's entry work nothing but what
//!   [`FastMem::jump_taken`](crate::FastMem::jump_taken) redoes — to the
//!   block the chain entered the last time this host gave the same key for
//!   the same PC. Everything a frontend keys its blocks on beside the PC
//!   goes in the key, and so does whatever tells one validation of its
//!   sources from the next.
//! * **The chain** answers for the block cache. A step that drained a store
//!   into translated code, or saw the epoch move, forgets the whole table
//!   ([`Jumps::forget`]): an entry names a block by address, and those are
//!   the two things that remove one while a chain runs. A chain that may not
//!   go on without asking — its block budget, a safe-point flag — gives no
//!   budget, and no probe is made.
//! * **The engine** answers for the code. A table lives for one entry into
//!   generated code, which never compiles, so the code buffer's generation
//!   and the temporary frame's length are what they were when the entry was
//!   filled.
//!
//! # Determinism
//!
//! The index is a function of the guest PC alone and a collision evicts, so
//! which entries are present depends only on the guest's own path. And a hit
//! and a miss are the same run by the promises above: a hit is taken only
//! where the step would have gone to that block.

use alloc::boxed::Box;
use alloc::vec;

use crate::cache::BlockId;

/// How many entries a table has. A power of two.
/// Sized to fit comfortably in L1d cache (256 × 88 B ≈ 22 KiB).
pub(crate) const ENTRIES: usize = 256;

/// One successor a chain has entered: where its code is, and what a step
/// sets in the context for it.
///
/// Addresses are plain integers, as [`CodeRef`](crate::CodeRef) carries its
/// own: the table is owned by an engine, and an engine moves between
/// threads.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Jump {
    /// The guest PC the block was entered at.
    pub(crate) pc: u64,
    /// What the host answered for it.
    pub(crate) key: u64,
    /// The [`Jumps::generation`] this was filled in. Zero is never one.
    pub(crate) generation: u64,
    /// The host address of the block's chain entry.
    pub(crate) target: u64,
    /// The address of the [`Block`](rsemu_ir::Block), where the cache holds
    /// it.
    pub(crate) block: u64,
    /// The address of its deferred bookkeeping, and how many events.
    pub(crate) events: u64,
    /// See [`Jump::events`].
    pub(crate) event_count: u64,
    /// The block's own entry PC, which a context starts its boundary at.
    pub(crate) entry_pc: u64,
    /// What the host asked to be handed back when the jump is taken.
    pub(crate) note: u64,
    /// The block's identity in the cache. `None` only in an entry nothing
    /// was ever filled into.
    pub(crate) id: Option<BlockId>,
}

/// Compact 64-byte (one cache line) jump entry probed directly by generated
/// machine code in `chain_pad`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FastJump {
    pub(crate) pc: u64,          // 0
    pub(crate) generation: u64,  // 8
    pub(crate) target: u64,      // 16
    pub(crate) block: u64,       // 24
    pub(crate) events: u64,      // 32
    pub(crate) event_count: u64, // 40
    pub(crate) entry_pc: u64,    // 48
    pub(crate) note: u64,        // 56
}

const _: () = assert!(::core::mem::size_of::<FastJump>() == 64);

pub(crate) type FastTable = Box<[FastJump; ENTRIES]>;

/// A table's storage. Boxed whole, so that an index masked to its length
/// needs no bounds test on the path every jump takes.
pub(crate) type Table = Box<[Jump; ENTRIES]>;

/// The table and the state of the chain it serves, for one entry into
/// generated code.
#[derive(Debug)]
pub(crate) struct Jumps {
    /// `None` for a chain whose host does not jump.
    table: Option<Table>,
    /// Cache-line aligned mirror of `table` probed directly by generated code.
    fast: Option<FastTable>,
    generation: u64,
    /// How many more blocks the chain may enter without a step, as of its
    /// last one ([`Chain::link_budget`](crate::Chain::link_budget)).
    pub(crate) budget: u64,
    /// Blocks entered through the table that the chain has not counted, and
    /// the guest instructions the blocks left that way retired.
    jumped: u64,
    /// See [`Jumps::jumped`].
    insns: u64,
    /// Where the entry the last jump took is. It is still that entry when
    /// the chain is told: an entry is written only by a step, and a step
    /// is told first.
    last: usize,
    /// The probe that missed at the boundary now being stepped, which the
    /// step fills if it goes on.
    fill: Option<(u64, u64)>,
}

/// Where a guest PC is looked for.
///
/// Guest code is two or four bytes to the instruction on every frontend in
/// the tree, so the low bit says nothing; the fold keeps two functions a
/// table's length apart from landing on each other.
#[inline]
fn index(pc: u64) -> usize {
    ((pc >> 1) ^ (pc >> 11)) as usize & (ENTRIES - 1)
}

impl Jumps {
    /// A table that answers nothing: for a chain whose host does not jump.
    pub(crate) fn off() -> Jumps {
        Jumps {
            table: None,
            fast: None,
            generation: 0,
            budget: 0,
            jumped: 0,
            insns: 0,
            last: 0,
            fill: None,
        }
    }

    /// A table over `table`'s storage — or new storage, the first time —
    /// with nothing in it: `generation` is one no entry there carries.
    pub(crate) fn new(table: Option<Table>, generation: u64, budget: u64) -> Jumps {
        let table = table.unwrap_or_else(|| {
            // Built on the heap: ninety kilobytes is not a local.
            let entries: Box<[Jump]> = vec![Jump::default(); ENTRIES].into_boxed_slice();
            match entries.try_into() {
                Ok(table) => table,
                Err(_) => unreachable!("a slice of `ENTRIES` entries is a table"),
            }
        });
        let fast_entries: Box<[FastJump]> = vec![FastJump::default(); ENTRIES].into_boxed_slice();
        let fast = match fast_entries.try_into() {
            Ok(t) => Some(t),
            Err(_) => unreachable!("a slice of `ENTRIES` entries is a fast table"),
        };
        Jumps {
            table: Some(table),
            fast,
            generation,
            budget,
            jumped: 0,
            insns: 0,
            last: 0,
            fill: None,
        }
    }

    #[inline]
    pub(crate) fn fast_ptr(&self) -> *const u8 {
        match &self.fast {
            Some(f) => f.as_ptr().cast::<u8>(),
            None => ::core::ptr::null(),
        }
    }

    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub(crate) fn add_pending(&mut self, blocks: u64, insns: u64, last_pc: u64) {
        self.jumped = self.jumped.wrapping_add(blocks);
        self.insns = self.insns.wrapping_add(insns);
        self.last = index(last_pc);
    }

    /// The storage back, and a generation no entry in it carries.
    pub(crate) fn into_parts(self) -> (Option<Table>, u64) {
        (self.table, self.generation.wrapping_add(1))
    }

    /// How many blocks have been entered through the table that the chain
    /// has not been told of ([`Jumps::settle`]).
    #[inline]
    pub(crate) fn pending(&self) -> u64 {
        self.jumped
    }

    /// The block this chain entered at `pc` under `key`, if it remembers
    /// one — and then the jump is counted as taken, from a block that
    /// retired `retired` guest instructions. A miss is remembered as the
    /// entry [`Jumps::fill`] writes.
    #[inline]
    pub(crate) fn take(&mut self, pc: u64, key: u64, retired: u64) -> Option<&Jump> {
        let at = index(pc);
        if let Some(table) = &self.table {
            let e = &table[at];
            if e.pc == pc && e.key == key && e.generation == self.generation {
                self.jumped += 1;
                self.insns = self.insns.wrapping_add(retired);
                self.last = at;
                return Some(e);
            }
        }
        self.fill = Some((pc, key));
        None
    }

    /// What the chain has not been told: how many blocks were entered
    /// through the table, what the blocks left that way retired, and which
    /// block the last jump entered. `None` when there were none.
    #[inline]
    pub(crate) fn settle(&mut self) -> Option<(u64, u64, BlockId)> {
        if self.jumped == 0 {
            return None;
        }
        let id = self.table.as_ref()?[self.last & (ENTRIES - 1)].id?;
        Some((
            ::core::mem::take(&mut self.jumped),
            ::core::mem::take(&mut self.insns),
            id,
        ))
    }

    /// Forget every entry: the block cache changed under them.
    pub(crate) fn forget(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// The step went on to a block: remember it for the probe that missed
    /// at this boundary, if one did. `entry` is built only then.
    #[inline]
    pub(crate) fn fill(&mut self, entry: impl FnOnce() -> Jump) {
        let Some((pc, key)) = self.fill.take() else {
            return;
        };
        let generation = self.generation;
        if let Some(table) = &mut self.table {
            let at = index(pc);
            let e = Jump {
                pc,
                key,
                generation,
                ..entry()
            };
            table[at] = e;
            if let Some(fast) = &mut self.fast {
                fast[at] = FastJump {
                    pc: e.pc,
                    generation: e.generation,
                    target: e.target,
                    block: e.block,
                    events: e.events,
                    event_count: e.event_count,
                    entry_pc: e.entry_pc,
                    note: e.note,
                };
            }
        }
    }
}

/// What a chained entry hands its thunks through
/// `Ctx::chain_ctl`: the dispatcher's [`Chain`](crate::Chain), type-erased
/// as that field always carried it, and the table beside it.
#[derive(Debug)]
pub(crate) struct Ctl {
    /// The `&mut Chain<'_, F, H>` the run was given.
    pub(crate) chain: *mut ::core::ffi::c_void,
    /// The chain's jump table.
    pub(crate) jumps: Jumps,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(target: u64) -> Jump {
        Jump {
            target,
            ..Jump::default()
        }
    }

    fn target(j: &mut Jumps, pc: u64, key: u64) -> Option<u64> {
        j.take(pc, key, 3).map(|e| e.target)
    }

    #[test]
    fn a_table_remembers_only_what_a_step_filled_after_a_miss() {
        let mut j = Jumps::new(None, 1, 8);
        assert_eq!(target(&mut j, 0x1000, 1), None);
        j.fill(|| entry(0xaa));
        assert_eq!(target(&mut j, 0x1000, 1), Some(0xaa));
        // The key is part of the name: the same PC in another state is
        // another block.
        assert_eq!(target(&mut j, 0x1000, 0), None);
        j.fill(|| entry(0xbb));
        assert_eq!(target(&mut j, 0x1000, 0), Some(0xbb));
        // And nothing is filled without a miss to fill it for.
        let mut built = false;
        j.fill(|| {
            built = true;
            entry(0xcc)
        });
        assert!(!built);
        // Two jumps were taken, and each said what its block retired.
        assert_eq!(j.pending(), 2);
        assert_eq!((j.jumped, j.insns), (2, 6));
    }

    #[test]
    fn forgetting_and_a_new_run_both_empty_the_table() {
        let mut j = Jumps::new(None, 1, 8);
        assert_eq!(target(&mut j, 0x2000, 7), None);
        j.fill(|| entry(0xaa));
        j.forget();
        assert_eq!(target(&mut j, 0x2000, 7), None);
        j.fill(|| entry(0xbb));
        assert_eq!(target(&mut j, 0x2000, 7), Some(0xbb));
        let (table, generation) = j.into_parts();
        assert!(table.is_some());
        let mut j = Jumps::new(table, generation, 8);
        assert_eq!(target(&mut j, 0x2000, 7), None);
    }

    #[test]
    fn a_table_that_is_off_answers_nothing() {
        let mut j = Jumps::off();
        assert_eq!(target(&mut j, 0, 0), None);
        j.fill(|| entry(1));
        assert_eq!(target(&mut j, 0, 0), None);
        assert!(j.settle().is_none());
    }

    #[test]
    fn a_collision_evicts_and_never_answers_for_the_other_pc() {
        let mut j = Jumps::new(None, 1, 8);
        let a = 0x4000u64;
        let b = (1..)
            .map(|n| a + 2 * n)
            .find(|&b| index(b) == index(a))
            .expect("a table this small has collisions");
        assert_eq!(target(&mut j, a, 0), None);
        j.fill(|| entry(0xaa));
        assert_eq!(target(&mut j, b, 0), None);
        j.fill(|| entry(0xbb));
        assert_eq!(target(&mut j, a, 0), None);
        j.fill(|| entry(0xcc));
        assert_eq!(target(&mut j, b, 0), None);
    }
}
