//! The software TLB: a guest address, resolved to a host addend, in a mask, a
//! compare and an add.
//!
//! `ROADMAP.md` §9.1's first mechanism, and the one it says everything else is
//! secondary to. Per-CPU, direct-mapped, [`DEFAULT_ENTRIES`] per set, split by
//! access type, and an entry is exactly the pair the roadmap names: a guest
//! page tag, and either a host addend or a marker saying this page has to go
//! the slow way.
//!
//! # What is cached, and what is not
//!
//! This caches the *host* half of an access — the part after the guest's own
//! MMU has answered. The caller translates (its own TLB, in
//! `cpu::riscv::mmu`, caches that half and charges the walk), and hands both
//! addresses in: the **virtual** one, which the tag is taken from, and the
//! **physical** one, which the resolution is taken from. In bare mode they are
//! the same number and nothing is lost.
//!
//! The resolution is only ever cached for **plain writable RAM covering the
//! whole guest page**, and the conditions in [`Tlb::fill`] are each there
//! because getting one wrong is a silent wrong answer rather than a slow one.
//! The most interesting is `is_rebasable`: an MMC3 cartridge slides an alias's
//! offset ~15 000 times a second and deliberately bumps **no** generation
//! counter (`core::space`, "Two kinds of change"), so an addend derived from
//! one would go stale with nothing to notice it. Such a page is marked
//! uncacheable and takes the slow path forever — which is the roadmap's "IO
//! slot" doing the job it exists for.
//!
//! # When a hit can skip the space's read guard
//!
//! [`AddressSpace::read`] takes the topology read guard, walks the dispatch
//! table to a [`FlatEntry`](rsemu_core::space::FlatEntry), checks permissions
//! and constraints, and then copies bytes out of a
//! [`RamStore`](rsemu_core::space::RamStore). A hit here does the last step
//! only. Every earlier step was performed once, at fill time, and is valid
//! until the topology generation changes — which is what [`Epoch`] carries and
//! [`Tlb::sync`] acts on. Under threads that is sound as far as the safe-point
//! protocol reaches, as the module docs explain.
//!
//! A cached [`Tlb::write`] still goes through the address space for ordinary
//! stores once its exclusive monitor is shared. The mapping can be cached,
//! but each transfer must take the same guard as a conditional store.
//!
//! # Exactness
//!
//! A hit must produce **bit-identical** results to the slow path, including
//! its errors, or the cache is a source of divergence rather than speed. The
//! fill conditions exist to make that provable rather than likely:
//! permissions are checked at fill time against the same
//! [`Perms`](rsemu_core::space::Perms) bits [`FlatLeaf::read`] checks;
//! constraints must be permissive, so there is no width or alignment rule left
//! to apply; the region's byte order travels in the entry and the same
//! [`Endian::load`] assembles the value; and an access that would cross the
//! page the entry describes takes the slow path.
//!
//! # What a caller may not reach through here
//!
//! There is no `read_driven`, and that is a refusal rather than an omission:
//! [`AccessConstraints::drives_data_bus`] says whether a read came from the far
//! side of the master's pins, a master that models an **open-bus latch** reads
//! it on every access, and the answer is a property of the region rather than
//! of the bytes. Serving such a master from an entry would silently make every
//! access look driven. The 6502 is that master; it also has no MMU, so it
//! wants a TLB indexed on physical addresses more than it wants this one. A
//! core that needs the bit calls the address space.
//!
//! [`AddressSpace::read`]: rsemu_core::space::AddressSpace::read
//! [`AccessConstraints::drives_data_bus`]: rsemu_core::space::AccessConstraints::drives_data_bus
//! [`FlatLeaf::read`]: rsemu_core::space::FlatLeaf::read

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use rsemu_core::space::{
    AccessConstraints, AddressSpace, EntryKind, FlatTarget, MemAttrs, MemResult, Perms, RamStore,
    SpaceView,
};
use rsemu_core::value::{Endian, Width};
use rsemu_ir::AccessKind;

/// The translation granule this TLB indexes by, in bytes.
///
/// 4 KiB: the smallest page every scheme any of our guests implements has
/// (Sv32 and Sv39 both, x86's non-PSE tables, ARM's small pages). A guest with
/// a larger page simply fills several entries, which costs entries and never
/// correctness; a guest with a *smaller* one would make an entry describe
/// memory it does not own, so the number is checked rather than assumed by
/// every frontend that fills this.
pub const PAGE_SIZE: u64 = 4096;

/// The mask selecting the offset within a [`PAGE_SIZE`] page.
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Entries per access-type set, and therefore three times this in total.
///
/// `ROADMAP.md` §9.1's number. A power of two, because the index is a mask.
pub const DEFAULT_ENTRIES: u64 = 4096;

/// The two counters a translation cache is stale against.
///
/// Both are read from things that already exist rather than maintained here:
/// [`topology`](Epoch::topology) is
/// [`AddressSpace::generation`](rsemu_core::space::AddressSpace::generation),
/// and [`translation`](Epoch::translation) is the guest MMU's own counter —
/// `Csrs::translation_gen` on RISC-V, the one `cpu::riscv::lift`'s
/// `Origin::Paged` already folds into a block's key. The module docs have the
/// table of what each invalidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, PartialOrd, Ord, Hash)]
pub struct Epoch {
    /// The address space's topology generation.
    pub topology: u64,
    /// The guest MMU's translation generation.
    pub translation: u64,
}

/// How many low tag bits [`Epoch::translation`] rides in.
///
/// Seven, which is what is left of a 4 KiB page's twelve offset bits once
/// [`Context`] and the valid bit have taken five. See [`Tlb::sync`] for why a
/// *stamp* rather than a flush, and why seven bits are enough to be exact.
pub const STAMP_BITS: u32 = 7;

/// Where the stamp sits in a tag: above [`Context`], below the page number.
const STAMP_SHIFT: u32 = 5;

/// The stamp, masked to the bits it is allowed.
const STAMP_MASK: u64 = (1 << STAMP_BITS) - 1;

/// The part of a CPU's world that changes too often to flush on.
///
/// Everything else — the ASID, `SUM`, `MXR`, which root page table is in
/// force — bumps the guest's translation generation, so it lands in [`Epoch`]
/// and is *stamped* into the tag ([`STAMP_BITS`]). Privilege does not: a
/// supervisor guest changes it on every trap and every return, and flushing
/// 12 288 entries per system call would cost more than the TLB saves. So it is
/// tagged instead, exactly, in bits the page number does not use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, PartialOrd, Ord, Hash)]
pub struct Context {
    /// The guest's privilege level, as the guest numbers it.
    ///
    /// Only the low three bits are kept, which covers every core in the tree:
    /// RISC-V has three levels, ARM four exception levels, x86 four rings. A
    /// guest with more would alias, so the number is stated rather than
    /// assumed.
    pub level: u8,
    /// Whether the guest address is virtual.
    ///
    /// Separates a bare-mode access at some number from a translated access at
    /// the same number, which is the [`Origin`] distinction one level down.
    ///
    /// [`Origin`]: https://docs.rs/rsemu-cpu-riscv/latest/rsemu_cpu_riscv/lift/enum.Origin.html
    pub translating: bool,
}

impl Context {
    /// The tag bits this context contributes, below the page number.
    #[inline]
    const fn bits(self) -> u64 {
        ((self.level as u64 & 7) << 2) | ((self.translating as u64) << 1)
    }

    /// The context's own half of a tag: this context, and the valid bit.
    ///
    /// **Not the whole tag.** The other half is the guest MMU's generation
    /// stamp, which belongs to the table rather than to the context, so
    /// [`Tlb::tag_bits`] is what a backend wants and this is what that method
    /// is built from. Public because both halves are one encoding and a
    /// second copy of either is how two of them drift apart.
    #[inline]
    #[must_use]
    pub const fn tag_bits(self) -> u64 {
        self.bits() | Entry::VALID
    }
}

/// One cached resolution.
///
/// `ROADMAP.md` §9.1's `{ guest page tag, host addend | IO slot }`, with the
/// store index standing in for the addend's other half: guest RAM is addressed
/// by byte offset into a store and never handed out as a slice
/// (`ROADMAP.md` §11.2), so "host addend" is `(which store, what offset)`.
///
/// **The layout is `#[repr(C)]` and load-bearing**, because generated code
/// indexes this array with an immediate shift and reads the first two fields
/// with two `mov`s. [`FastSet`] publishes the shift and the offsets; the test
/// `the_entry_layout_a_code_generator_bakes_in_is_the_one_rust_built` asserts
/// they still agree.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct Entry {
    /// `page | context | VALID`, or [`Entry::EMPTY`].
    ///
    /// The page's low twelve bits are zero by construction, so the context
    /// rides in them and one `u64` compare decides the whole tag. No hashing,
    /// so two different worlds cannot alias into one hit.
    tag: u64,
    /// `guest address + host` is the **host** address of that guest byte, or
    /// zero when there is no host address to have.
    ///
    /// The other half of `ROADMAP.md` §9.1's *"host addend"*, and the half the
    /// safe path deliberately does not use: `Tlb::read` reaches guest RAM by
    /// byte offset through a [`RamStore`], never as a slice, because that is
    /// what keeps it working when guest RAM lives in a `SharedArrayBuffer`
    /// (§11.2). Generated code has no such option — it is machine code, and a
    /// `mov` needs an address — so the address is precomputed here, once per
    /// fill, and is zero for every page a backend may not touch this way:
    /// anything not plain little-endian RAM, anything whose page is not wholly
    /// inside its store, and every page on a host where the pointer is
    /// meaningless.
    ///
    /// Reading through it is the JIT code buffer's obligation, stated in
    /// [`RamStore::host_ptr`](rsemu_core::space::RamStore::host_ptr).
    ///
    /// **Writing through it is allowed only for the store set, and only with
    /// [`Tlb::note_fast_store`] called after.** That method marks the
    /// `RamStore`'s own dirty bitmap and names the guest-physical page, which
    /// are the two things `host_ptr`'s "read-only on purpose" paragraph exists
    /// to protect: a framebuffer refresh and a live snapshot read the first,
    /// and the block cache invalidates translations from the second.
    host: u64,
    /// `guest address + addend` is the offset in [`Entry::store`].
    addend: u64,
    /// Index into [`Tlb::stores`], or [`Entry::SLOW`].
    store: u32,
    /// The region's byte order, so a hit assembles the value the way the slow
    /// path would.
    endian: Endian,
    /// Non-zero when a store to this page has already been marked dirty in the
    /// backing `RamStore` and host dirty log and is known not to be a code page
    /// (allowing generated code to skip `vt::FAST_STORE`).
    settled: u8,
}

impl Entry {
    /// No tag can equal this: a valid tag's low bit is set and its page number
    /// is bounded by the guest's address width.
    const EMPTY: u64 = 0;
    /// The tag's valid bit, in a bit the page number does not use.
    const VALID: u64 = 1;
    /// This page is known not to be cacheable. The roadmap's "IO slot": a
    /// resolution that says *go the slow way* is still worth remembering,
    /// because otherwise every MMIO access re-probes the flat view twice.
    const SLOW: u32 = u32::MAX;

    const fn empty() -> Entry {
        Entry {
            tag: Entry::EMPTY,
            host: 0,
            addend: 0,
            store: Entry::SLOW,
            endian: Endian::Little,
            settled: 0,
        }
    }
}

/// What a [`Tlb`] has been asked to do.
///
/// Derived state in the strict sense of `ROADMAP.md` §4.5 — never serialized,
/// safe to throw away — so these are for `rsemu`'s statistics and for tests
/// that assert a page was cached rather than that it happened to be fast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TlbStats {
    /// Accesses matching a cached RAM entry, including shared writes
    /// routed through the space to participate in its monitor protocol.
    pub hits: u64,
    /// Accesses whose page had no entry.
    pub misses: u64,
    /// Accesses whose page had an entry saying it is not cacheable.
    pub slow: u64,
    /// Accesses that spanned two pages and were not looked up at all.
    pub split: u64,
    /// Entries written.
    pub fills: u64,
    /// Fills refused because the page is not plain RAM covering the page.
    pub refused: u64,
    /// Whole-TLB invalidations, from an [`Epoch`] change or a reset.
    pub flushes: u64,
}

/// A per-CPU software TLB in front of one address space.
///
/// Not `Clone` and not shared: `ROADMAP.md` §9.1 says per-CPU, and a shared
/// one would need a lock on the path whose entire purpose is not having one.
#[derive(Debug)]
pub struct Tlb {
    space: Arc<AddressSpace>,
    /// One set per [`AccessKind`], indexed by `AccessKind` in declaration
    /// order. Split so a store stream cannot evict the loads it is
    /// interleaved with, and so the store set is the only one a
    /// self-modifying-code check has to consult.
    sets: [Box<[Entry]>; 3],
    /// `entries - 1`; the index is `(addr >> 12) & mask`.
    mask: u64,
    /// The stores entries point into, so an entry costs a `u32` rather than an
    /// `Arc` clone and a drop on every fill.
    stores: Vec<Arc<RamStore>>,
    /// The guest-**physical** page each store-set entry resolves to, parallel
    /// to `sets[2]` and valid exactly when that entry's tag matches.
    ///
    /// A side array rather than a fourth field in [`Entry`], and the reason is
    /// the layout: generated code indexes the entry array with a shift, so
    /// [`FastSet::STRIDE`] has to stay a power of two, and a fifth `u64` would
    /// take an entry from 32 bytes to 64 — doubling the footprint of the two
    /// sets that do not need it. Nothing generated ever reads this: it is for
    /// [`Tlb::note_fast_store`], which is Rust, called once per inlined store.
    ///
    /// Only the store set has one. A load does not need to know where it read
    /// from; a store does, because the block cache invalidates translations by
    /// guest-physical page and that is the only address that answers it.
    phys: Box<[u64]>,
    epoch: Epoch,
    stats: TlbStats,
}

/// How many distinct RAM stores one TLB will hold addends into.
///
/// A machine has a handful — main RAM, a framebuffer, an SRAM. The cap bounds
/// the linear scan a fill does, and a machine that exceeds it loses speed
/// rather than correctness: further pages are simply marked uncacheable.
const MAX_STORES: usize = 64;

impl Tlb {
    /// A TLB with [`DEFAULT_ENTRIES`] entries per access type.
    #[must_use]
    pub fn new(space: Arc<AddressSpace>) -> Tlb {
        Tlb::with_entries(space, DEFAULT_ENTRIES)
    }

    /// A TLB with `entries` entries per access type.
    ///
    /// `entries` is rounded up to a power of two and to at least one, because
    /// the index is a mask and a mask is the whole point.
    #[must_use]
    pub fn with_entries(space: Arc<AddressSpace>, entries: u64) -> Tlb {
        let entries = entries.max(1).next_power_of_two();
        let n = usize::try_from(entries).unwrap_or(usize::MAX);
        let epoch = Epoch {
            topology: space.generation(),
            translation: 0,
        };
        Tlb {
            space,
            sets: [
                vec![Entry::empty(); n].into_boxed_slice(),
                vec![Entry::empty(); n].into_boxed_slice(),
                vec![Entry::empty(); n].into_boxed_slice(),
            ],
            mask: entries - 1,
            stores: Vec::new(),
            phys: vec![0u64; n].into_boxed_slice(),
            epoch,
            stats: TlbStats::default(),
        }
    }

    /// The address space this TLB fronts.
    #[inline]
    #[must_use]
    pub fn space(&self) -> &Arc<AddressSpace> {
        &self.space
    }

    /// What this TLB has been asked to do.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> TlbStats {
        self.stats
    }

    /// The epoch every live entry was filled under.
    #[inline]
    #[must_use]
    pub fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// Adopt `epoch`, throwing everything away if it has moved far enough to
    /// matter.
    ///
    /// Called at a block boundary — the same place a CPU checks its
    /// [`ExitFlag`](rsemu_core::sched::ExitFlag) — so that a stop-the-world
    /// retopology or an `SFENCE.VMA` is observed before the next access, not
    /// after it. Returns whether anything was thrown away.
    ///
    /// # Why a moving translation generation is not a flush
    ///
    /// [`Epoch::topology`] is rare, so a change there flushes. The guest MMU's
    /// counter is not: on RISC-V it is bumped by every `SRET` and `MRET` and by
    /// every `sstatus` write, because `SUM`, `MXR` and `MPRV` change what a
    /// translation *permits*. A supervisor guest moves it thousands of times a
    /// millisecond, and a memset of every entry that often costs more than the
    /// table saves.
    ///
    /// So the counter is **stamped into the tag** instead, in [`STAMP_BITS`] of
    /// the twelve a page offset leaves free — the same trick the hart's own TLB
    /// plays with its generation, and the same one [`Context`] already plays
    /// with privilege. A bump changes every live entry's tag and invalidates
    /// the lot without touching them.
    ///
    /// Seven bits wrap, so the flush is not gone, only amortized: it happens
    /// when `translation >> STAMP_BITS` changes, which bounds a stamp's reuse.
    /// Every generation inside one such window has a distinct stamp, and
    /// leaving the window empties the table, so no entry filled under one
    /// generation can ever be hit under another. That is the whole soundness
    /// argument, and it is why the flush cannot simply be dropped.
    ///
    /// # Why the equal case is inlined and nothing else is
    ///
    /// This is called at **every** block boundary, and twice: a backend asks
    /// for a load plan and a store plan, and each of those resynchronises
    /// before it answers. Over twenty guest seconds of an arm64 Linux boot
    /// that is 30 075 820 calls — 14 284 095 blocks twice over, plus one per
    /// shadow refresh — against 634 833 473 host instructions. **21 per
    /// call**, for a function whose body in the overwhelming majority of cases
    /// is a sixteen-byte compare and a `false`. Almost all of that was the
    /// call itself.
    ///
    /// It is worth writing down what those 21 instructions were *not*, because
    /// the obvious reading is wrong and a round has now paid for finding out:
    /// they are **not the flush**. Making a cleared entry byte-uniform so that
    /// [`Tlb::flush`] became a `memset` rather than four scalar stores per
    /// entry moved this row by 1 225 728 instructions — 0.003% of the profile —
    /// because the stamp window is 128 guest translation generations wide and
    /// an arm64 Linux boot leaves one only a few hundred times in twenty
    /// seconds. A guest that fences its translations harder would flush more,
    /// and that is a measurement somebody should take on `riscv-virt` before
    /// spending anything on it.
    #[inline]
    pub fn sync(&mut self, epoch: Epoch) -> bool {
        if self.epoch == epoch {
            return false;
        }
        self.resync(epoch)
    }

    /// [`Tlb::sync`] when the epoch has actually moved. Deliberately out of
    /// line: it contains the flush, and inlining a whole-table fill into every
    /// block boundary is the opposite of the point.
    fn resync(&mut self, epoch: Epoch) -> bool {
        let stale = self.epoch.topology != epoch.topology
            || (self.epoch.translation >> STAMP_BITS) != (epoch.translation >> STAMP_BITS);
        self.epoch = epoch;
        if stale {
            self.flush();
        }
        stale
    }

    /// The topology half of the current epoch, read from the space itself.
    ///
    /// A caller that has no other source for it can build an [`Epoch`] from
    /// this and its own MMU's counter.
    #[inline]
    #[must_use]
    pub fn topology_generation(&self) -> u64 {
        self.space.generation()
    }

    /// Throw every entry away.
    pub fn flush(&mut self) {
        for set in &mut self.sets {
            set.fill(Entry::empty());
        }
        self.stores.clear();
        self.stats.flushes += 1;
    }

    /// Throw away whatever is cached for the page containing `addr`.
    ///
    /// Exact, and cheap: the index is a function of the page alone, so one
    /// page occupies exactly one entry per set however many contexts have
    /// touched it. What `SFENCE.VMA rs1, x0` — a flush of one address rather
    /// than the world — wants, when a core would rather not bump its
    /// translation generation for it.
    pub fn invalidate_page(&mut self, addr: u64) {
        let index = self.index(addr);
        for set in &mut self.sets {
            set[index] = Entry::empty();
        }
    }

    /// Read `width` bytes at guest address `addr`, whose physical address is
    /// `phys`.
    ///
    /// `phys` equals `addr` when translation is off. `kind` selects the set,
    /// and [`AccessKind::Store`] takes the slow path rather than reading out
    /// of the store set: a store entry was admitted on
    /// [`Perms::WRITE`](rsemu_core::space::Perms::WRITE) alone, so serving a
    /// read from one would answer where a write-only mapping must refuse.
    ///
    /// # Errors
    ///
    /// Exactly what [`AddressSpace::read`] would have said.
    ///
    /// [`AddressSpace::read`]: rsemu_core::space::AddressSpace::read
    pub fn read(
        &mut self,
        kind: AccessKind,
        addr: u64,
        phys: u64,
        width: Width,
        ctx: Context,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        if matches!(kind, AccessKind::Store) {
            return self.space.read(phys, width, attrs);
        }
        if !within_page(addr, width) {
            self.stats.split += 1;
            return self.space.read(phys, width, attrs);
        }
        match self.probe(kind, addr, ctx) {
            Probe::Ram {
                store,
                offset,
                endian,
            } => {
                self.stats.hits += 1;
                // The store assembles the value itself, in the order the
                // entry carries. `read_at` into a stack buffer and then
                // `Endian::load` was the same store-to-load round trip the
                // address space's own read path had, and the same fix: the
                // width is known here, so the shifts are immediates.
                self.stores[store].read_value(offset, width, endian)
            }
            Probe::Slow => {
                self.stats.slow += 1;
                self.space.read(phys, width, attrs)
            }
            Probe::Miss => {
                self.stats.misses += 1;
                self.fill(kind, addr, phys, ctx);
                self.space.read(phys, width, attrs)
            }
        }
    }

    /// Write the low `width` bytes of `value` at guest address `addr`, whose
    /// physical address is `phys`.
    ///
    /// # Reservations on a hit
    ///
    /// A cached translation can outlive a reservation or the arrival of
    /// another core. Check [`ExclusiveMonitor::is_shared`] at each guest
    /// store. In shared mode [`AddressSpace::write`] guards the physical
    /// RAM transfer against concurrent reservations and conditional stores.
    /// Notifications before and after a direct write alone would still
    /// allow the bytes to change during a conditional store.
    ///
    /// A solo hit writes directly and notifies the monitor on both sides
    /// of the transfer. Debug writes leave reservations untouched.
    ///
    /// # Errors
    ///
    /// Exactly what [`AddressSpace::write`] would have said.
    ///
    /// [`AddressSpace::write`]: rsemu_core::space::AddressSpace::write
    /// [`ExclusiveMonitor::is_shared`]: rsemu_core::space::ExclusiveMonitor::is_shared
    pub fn write(
        &mut self,
        addr: u64,
        phys: u64,
        width: Width,
        value: u64,
        ctx: Context,
        attrs: MemAttrs,
    ) -> MemResult {
        if !within_page(addr, width) {
            self.stats.split += 1;
            return self.space.write(phys, width, value, attrs);
        }
        match self.probe(AccessKind::Store, addr, ctx) {
            Probe::Ram {
                store,
                offset,
                endian,
            } => {
                self.stats.hits += 1;
                if attrs.debug {
                    return self.stores[store].write_value(offset, width, value, endian);
                }
                // Keyed on the physical address, because that is what the slow
                // path hands the space and what a sibling core's reservation
                // was taken on.
                let monitor = self.space.monitor();
                if monitor.is_shared() {
                    return self.space.write(phys, width, value, attrs);
                }
                monitor.note_store(phys, width.bytes());
                let res = self.stores[store].write_value(offset, width, value, endian);
                monitor.note_store(phys, width.bytes());
                res
            }
            Probe::Slow => {
                self.stats.slow += 1;
                self.space.write(phys, width, value, attrs)
            }
            Probe::Miss => {
                self.stats.misses += 1;
                self.fill(AccessKind::Store, addr, phys, ctx);
                self.space.write(phys, width, value, attrs)
            }
        }
    }

    /// Resolve the page holding `addr` and record the answer.
    ///
    /// Every condition below is a case where a cached addend would be a wrong
    /// answer rather than a slow one, so each is named:
    ///
    /// * The virtual and physical page offsets must agree — a translation
    ///   preserves them, and one that does not is not a page translation.
    /// * One flat entry must cover the **whole** guest page. A region that
    ///   ends mid-page would make the addend valid for part of it.
    /// * The entry must be [`is_direct_ram`] — one leaf, RAM, and no separate
    ///   write target, so there is nothing left to dispatch.
    /// * The leaf must not be **rebasable**. A bank switch slides its offset
    ///   and bumps no counter, so an addend taken from one goes stale
    ///   invisibly. This is the condition the whole design turns on.
    /// * The leaf must not **repeat**: a mirrored window wraps its offset
    ///   partway through, and an addend cannot express that.
    /// * The mapping must permit the direction, and a fetch is checked for
    ///   [`Perms::EXEC`](rsemu_core::space::Perms::EXEC) rather than `READ` —
    ///   matching the slow path exactly is the requirement, and the slow path
    ///   enforces execute permission against a read carrying
    ///   [`AccessPurpose::FETCH`](rsemu_core::space::AccessPurpose::FETCH).
    /// * The constraints must be permissive, so no width, alignment,
    ///   secure-only or privileged-only rule survives to be skipped.
    ///
    /// Anything else is remembered as uncacheable, which costs one entry and
    /// saves re-probing the flat view on every access to an MMIO page.
    ///
    /// [`is_direct_ram`]: rsemu_core::space::FlatEntry::is_direct_ram
    pub fn fill(&mut self, kind: AccessKind, addr: u64, phys: u64, ctx: Context) {
        let index = self.index(addr);
        let tag = self.tag(addr, ctx);
        let entry = self.resolve(kind, addr, phys);
        if entry.store == Entry::SLOW {
            self.stats.refused += 1;
        }
        self.stats.fills += 1;
        if matches!(kind, AccessKind::Store) {
            // Written under the same tag as the entry, so it is exactly as
            // valid as the entry is and needs no invalidation of its own.
            self.phys[index] = phys & !PAGE_MASK;
        }
        self.sets[set_of(kind)][index] = Entry { tag, ..entry };
    }

    /// [`Tlb::fill`] that writes the page's slot only where the page
    /// resolves to something generated code can serve, and answers whether
    /// it did.
    ///
    /// For a caller that remembers the uncacheable pages it has met on its
    /// own: the table is direct-mapped by page number, so a device page whose
    /// number shares the low bits of a RAM page's — a flash bank at
    /// `0x0800_0000` and SRAM at `0x2000_0000` — would otherwise evict the
    /// RAM page's entry every time it is refused, and the two would take
    /// turns being filled for as long as code reads both.
    pub fn fill_cacheable(&mut self, kind: AccessKind, addr: u64, phys: u64, ctx: Context) -> bool {
        let index = self.index(addr);
        let tag = self.tag(addr, ctx);
        let entry = self.resolve(kind, addr, phys);
        self.stats.fills += 1;
        if entry.store == Entry::SLOW {
            self.stats.refused += 1;
            return false;
        }
        if matches!(kind, AccessKind::Store) {
            self.phys[index] = phys & !PAGE_MASK;
        }
        self.sets[set_of(kind)][index] = Entry { tag, ..entry };
        true
    }

    /// The resolution for `phys`, or an uncacheable marker.
    fn resolve(&mut self, kind: AccessKind, addr: u64, phys: u64) -> Entry {
        let slow = Entry::empty();
        // The view's read guard is released before the store is interned, so
        // no path here holds the topology lock while touching this TLB.
        let Some((store, offset, endian)) = self.probe_space(kind, addr, phys) else {
            return slow;
        };
        let Some(index) = self.intern(&store) else {
            return slow;
        };
        let addend = offset.wrapping_sub(addr & !PAGE_MASK);
        // The host address, for a backend that inlines the fast path. Only for
        // a whole little-endian page: a big-endian region needs the byte swap
        // the safe path applies, and a page that runs off the end of its store
        // would hand generated code an address the bounds check no longer
        // covers.
        let host = match store.host_ptr(offset, PAGE_SIZE) {
            Some(p) if endian == Endian::Little => (p as u64).wrapping_sub(addr & !PAGE_MASK),
            _ => 0,
        };
        Entry {
            tag: Entry::EMPTY,
            host,
            addend,
            store: index,
            endian,
            settled: 0,
        }
    }

    /// Ask the address space what backs `phys`, under the conditions
    /// [`Tlb::fill`] documents. `None` means "not cacheable".
    ///
    /// A page in a **passage** — a filter region that publishes where it
    /// lets accesses through untouched, as the STM32 Firewall's `bus` does
    /// (`core::space`'s `passage` module) — is resolved through to the
    /// memory behind it when the filter publishes the whole page clear for
    /// this kind of access, under the same conditions applied there, and
    /// only while this space's generation is still the one the table is
    /// synchronised to. That is the contract a filter keeps: what it
    /// publishes clear is unobservable to skip, and any change to it bumps
    /// this space's generation before it takes effect, which empties the
    /// table at its next [`Tlb::sync`]. Every other access to the page —
    /// another kind, or any while the filter publishes it otherwise — still
    /// reaches the filter.
    fn probe_space(
        &self,
        kind: AccessKind,
        addr: u64,
        phys: u64,
    ) -> Option<(Arc<RamStore>, u64, Endian)> {
        if addr & PAGE_MASK != phys & PAGE_MASK {
            return None;
        }
        let page = phys & !PAGE_MASK;
        let need = match kind {
            // `FlatLeaf::read` checks EXEC rather than READ for a read the
            // master marked as a fetch, and this path exists to agree with it:
            // an entry cached here is one the slow path never sees again, so a
            // page that disagreed would be executable exactly when it got hot.
            AccessKind::Fetch => Perms::EXEC,
            AccessKind::Load => Perms::READ,
            AccessKind::Store => Perms::WRITE,
        };
        let view = self.space.try_view()?;
        let index = view.locate(page)?;
        if let Some(found) = direct_ram(&view, index, page, need) {
            return Some(found);
        }
        // Not plain RAM here; the memory behind a filter, perhaps.
        let through = view.through_passage(index, page, PAGE_SIZE, need)?;
        if through.generation != self.epoch.topology {
            return None;
        }
        let down = through.down.try_view()?;
        let (store, offset, _) = direct_ram(&down, down.locate(through.addr)?, through.addr, need)?;
        Some((store, offset, through.endian))
    }

    /// The index of `store` in the addend table, adding it if there is room.
    fn intern(&mut self, store: &Arc<RamStore>) -> Option<u32> {
        if let Some(i) = self.stores.iter().position(|s| Arc::ptr_eq(s, store)) {
            return u32::try_from(i).ok();
        }
        if self.stores.len() >= MAX_STORES {
            return None;
        }
        self.stores.push(Arc::clone(store));
        u32::try_from(self.stores.len() - 1).ok()
    }

    /// The raw parts of one access type's set, for a host code generator.
    ///
    /// `ROADMAP.md` §9.1 says of this TLB that *"the fast path is inlined into
    /// generated code: mask, compare, add, load"*, and that everything else
    /// about the JIT is secondary to it. Reaching it through a call is
    /// precisely what that sentence rules out, so the array is published in the
    /// shape machine code indexes it: a base, a mask, and the entry stride and
    /// field offsets [`FastSet`] documents.
    ///
    /// The pointer is valid while this TLB is alive and while no
    /// [`Tlb::flush`] has run. Both hold for exactly one block's execution: a
    /// flush comes from [`Tlb::sync`], which is called at a block boundary,
    /// and nothing else reallocates the sets — [`Tlb::fill`] writes entries in
    /// place.
    #[inline]
    #[must_use]
    pub fn fast_set(&self, kind: AccessKind) -> FastSet {
        FastSet {
            base: self.sets[set_of(kind)].as_ptr().cast::<u8>(),
            mask: self.mask,
        }
    }

    /// Everything a hit's tag carries besides the page number, as generated
    /// code has to build it: [`Context::tag_bits`] and the stamp
    /// [`Tlb::sync`] adopted.
    ///
    /// A backend loads this from its runtime context once per block and ORs it
    /// into `addr & !PAGE_MASK`. The stamp is *not* a compile-time constant —
    /// it moves every time the guest fences its own translations, and a block
    /// outlives many of those — so a backend that baked it into an immediate
    /// would serve a stale page after the first `SRET`.
    #[inline]
    #[must_use]
    pub const fn tag_bits(&self, ctx: Context) -> u64 {
        ctx.tag_bits() | ((self.epoch.translation & STAMP_MASK) << STAMP_SHIFT)
    }

    /// Pay what a store served out of this table's *host address* still owes,
    /// and say which guest-physical address it landed on.
    ///
    /// Generated code that writes through [`FastSet::HOST`] has moved the
    /// bytes and nothing else. Two things are missing at that point and both
    /// are silent:
    ///
    /// * the [`RamStore`]'s own dirty bitmap, which
    ///   [`RamStore::write_at`](rsemu_core::space::RamStore::write_at) marks
    ///   and a host pointer does not — the only record a framebuffer refresh
    ///   or a live snapshot has, which is *why*
    ///   [`RamStore::host_ptr`](rsemu_core::space::RamStore::host_ptr) is
    ///   documented read-only;
    /// * the guest-physical address, which the caller owes its own
    ///   [`StoreLog`](crate::StoreLog) so the block cache can invalidate
    ///   translations of a page the guest has just rewritten.
    ///
    /// This does the first and returns the second.
    ///
    /// **The tag is not re-checked, and must not be.** Generated code matched
    /// it one instruction ago and nothing has run since, so the entry at this
    /// index is by construction the entry the store used. Re-deriving the
    /// [`Context`] here to check it again would be a second copy of a
    /// computation that can only ever disagree with the first — the privilege
    /// and the stamp are read from live state, and a mismatch would silently
    /// drop the write from the dirty log rather than reporting anything.
    ///
    /// `None` means the entry does not resolve to RAM at all, which generated
    /// code cannot produce: it took the fast path only after finding a host
    /// address, and an entry has one only when it resolves to RAM. A caller
    /// that gets `None` anyway has a code-generation bug, not a guest one.
    #[inline]
    pub fn note_fast_store(&mut self, addr: u64, bytes: u64) -> Option<u64> {
        let index = self.index(addr);
        let entry = &self.sets[set_of(AccessKind::Store)][index];
        if entry.store == Entry::SLOW {
            return None;
        }
        let (store, offset) = (entry.store as usize, addr.wrapping_add(entry.addend));
        // Exactly the bytes written, not the page: over-marking would make a
        // framebuffer redraw rows nothing touched, and the granularity is the
        // store's to choose.
        self.stores[store].mark_dirty(offset, bytes);
        Some(self.phys[index] | (addr & PAGE_MASK))
    }

    /// Record whether a store entry has already been settled for fast stores.
    #[inline]
    pub fn set_store_settled(&mut self, addr: u64, settled: bool) {
        let index = self.index(addr);
        self.sets[set_of(AccessKind::Store)][index].settled = u8::from(settled);
    }

    /// This set and this world, in the shape [`FastMem`] publishes.
    ///
    /// [`FastMem`]: crate::FastMem
    #[inline]
    #[must_use]
    pub fn plan(&self, kind: AccessKind, ctx: Context) -> super::MemPlan {
        super::MemPlan {
            set: self.fast_set(kind),
            tag: self.tag_bits(ctx),
        }
    }

    /// [`Tlb::plan`] for the load set and for the store set, in that order.
    ///
    /// One context and one stamp, so one tag: the two plans differ only in
    /// which set they name.
    #[inline]
    #[must_use]
    pub fn plans(&self, ctx: Context) -> (super::MemPlan, super::MemPlan) {
        let tag = self.tag_bits(ctx);
        (
            super::MemPlan {
                set: self.fast_set(AccessKind::Load),
                tag,
            },
            super::MemPlan {
                set: self.fast_set(AccessKind::Store),
                tag,
            },
        )
    }

    /// How many entries each set holds.
    ///
    /// Published because a caller that keeps this table in lockstep with
    /// **its own** direct-mapped TLB has to agree with it about the index, and
    /// two tables that disagree by a factor of two evict at different moments
    /// — which is a wrong cycle count rather than a slow one. `cpu::riscv::mmu`
    /// asserts the two numbers are the same.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> u64 {
        self.mask + 1
    }

    /// Whether this page already has an entry under `ctx` — of either kind.
    ///
    /// A caller that fills on demand rather than on a signal from its own TLB
    /// asks this first, because a [`Tlb::fill`] probes the flat view and that
    /// is the expensive half. A page remembered as *uncacheable* answers true:
    /// it has an entry, and re-resolving it is exactly what the marker exists
    /// to avoid.
    #[inline]
    #[must_use]
    pub fn caches(&self, kind: AccessKind, addr: u64, ctx: Context) -> bool {
        self.sets[set_of(kind)][self.index(addr)].tag == self.tag(addr, ctx)
    }

    /// Record that this page has to go the slow way, without asking the space.
    ///
    /// [`Tlb::fill`] decides that from the *topology*; this is for a caller
    /// whose own rules refuse a page the topology would have allowed — a RISC-V
    /// hart whose PMP answers differently in different halves of it, say. It
    /// still writes the slot, so a caller keeping this table in lockstep with
    /// its own can use it wherever a fill would have gone.
    pub fn refuse(&mut self, kind: AccessKind, addr: u64, ctx: Context) {
        let index = self.index(addr);
        let tag = self.tag(addr, ctx);
        self.stats.refused += 1;
        self.stats.fills += 1;
        self.sets[set_of(kind)][index] = Entry {
            tag,
            ..Entry::empty()
        };
    }

    /// The tag for a page under a context, in this table's current epoch.
    #[inline]
    const fn tag(&self, addr: u64, ctx: Context) -> u64 {
        (addr & !PAGE_MASK) | self.tag_bits(ctx)
    }

    /// Look one page up. Mask, compare, add — and nothing else.
    #[inline]
    fn probe(&self, kind: AccessKind, addr: u64, ctx: Context) -> Probe {
        let entry = &self.sets[set_of(kind)][self.index(addr)];
        if entry.tag != self.tag(addr, ctx) {
            return Probe::Miss;
        }
        if entry.store == Entry::SLOW {
            return Probe::Slow;
        }
        Probe::Ram {
            store: entry.store as usize,
            offset: addr.wrapping_add(entry.addend),
            endian: entry.endian,
        }
    }

    #[inline]
    fn index(&self, addr: u64) -> usize {
        // `mask` is bounded by the allocation, so this always fits.
        ((addr >> 12) & self.mask) as usize
    }
}

/// One access type's entry array, as a code generator addresses it.
///
/// Deliberately a bag of numbers rather than a slice: the consumer is emitted
/// machine code, which cannot hold a Rust reference, and the whole point of
/// publishing it is that the probe becomes four instructions rather than a
/// call. Everything a backend needs to index it is here, so no backend has to
/// re-derive the encoding — the way `bitfield_aux` exists so two backends
/// cannot disagree about where a bitfield's position lives.
///
/// The [`FastSet::base`] pointer is only valid for the borrow it came from;
/// see [`Tlb::fast_set`].
#[derive(Debug, Clone, Copy)]
pub struct FastSet {
    /// The first entry.
    pub base: *const u8,
    /// `entries - 1`. The index is `(addr >> 12) & mask`.
    pub mask: u64,
}

impl FastSet {
    /// The size of one entry, in bytes — the shift an index needs.
    ///
    /// A power of two so that indexing is a shift; asserted against the real
    /// layout by a test rather than assumed.
    pub const STRIDE: u64 = 32;
    /// Byte offset of the tag within an entry.
    pub const TAG: u64 = 0;
    /// Byte offset of the host addend within an entry. Zero means *no inline
    /// path for this page*, which a backend tests for.
    pub const HOST: u64 = 8;
    /// Byte offset of the settled-store flag within an entry (offset 29 in
    /// `Entry`'s trailing padding).
    pub const SETTLED: u64 = 29;
}

/// What a probe found.
enum Probe {
    Ram {
        store: usize,
        offset: u64,
        endian: Endian,
    },
    Slow,
    Miss,
}

/// The RAM behind the whole page at `page`, flat entry `index` of `view`,
/// for an access that needs `need`: one leaf, plain RAM with no separate
/// write target, not rebasable, not repeating, granting `need`, with no
/// constraint left to check. [`Tlb::fill`] has why each condition is one.
fn direct_ram(
    view: &SpaceView<'_>,
    index: usize,
    page: u64,
    need: Perms,
) -> Option<(Arc<RamStore>, u64, Endian)> {
    let entry = view.flat_view().entry(index)?;
    if entry.start() > page || entry.end() < page.checked_add(PAGE_SIZE)? {
        return None;
    }
    if !entry.is_direct_ram() {
        return None;
    }
    let leaf = entry.leaf()?;
    if leaf.is_rebasable() || leaf.period().is_some() {
        return None;
    }
    if !leaf.perms().contains(need) || !permissive(leaf.constraints()) {
        return None;
    }
    let FlatTarget::Ram(store) = leaf.target() else {
        return None;
    };
    Some((
        Arc::clone(store),
        leaf.offset_of(page - entry.start()),
        entry.endian(),
    ))
}

/// The set an access type reads.
#[inline]
const fn set_of(kind: AccessKind) -> usize {
    match kind {
        AccessKind::Fetch => 0,
        AccessKind::Load => 1,
        AccessKind::Store => 2,
    }
}

/// Whether a `width`-byte access at `addr` stays inside one page.
#[inline]
const fn within_page(addr: u64, width: Width) -> bool {
    (addr & PAGE_MASK) + width.bytes() <= PAGE_SIZE
}

/// The run of guest-physical addresses around `phys` over which the bus would
/// answer an instruction fetch, or `None` if it would refuse one there.
///
/// # Why a translating engine needs this at all
///
/// [`Perms::EXEC`] is enforced in exactly one place — `FlatLeaf::read`, against
/// a read whose [`MemAttrs::purpose`](rsemu_core::space::MemAttrs::purpose) is
/// [`AccessPurpose::FETCH`](rsemu_core::space::AccessPurpose::FETCH) — and an
/// interpreter reaches it because its fetch *is* that read. A lifter's is not:
/// it reads ahead of the guest, up to a whole block of instructions the guest
/// has not asked for, so it reads with
/// [`MemAttrs::DEBUG`](rsemu_core::space::MemAttrs::DEBUG) to be sure of
/// having no side effects — and a debug read is a data read by design, so it
/// never asks for `EXEC`. Without something like this, a mapping whose fetch
/// the interpreter refuses would run as a translated block.
///
/// So the two questions are asked separately: the bytes come out with `DEBUG`,
/// and *may these bytes be fetched* comes out of here. Neither touches the
/// other's answer, and the side-effect freedom the lifter depends on is
/// untouched.
///
/// # Why it returns a run
///
/// A flat entry is contiguous and carries one set of permissions, so the answer
/// is uniform over `[start, end)` and a lifter reading sixty-four instructions
/// out of one entry pays for one probe. The bounds are the caller's memo, not a
/// promise about anything outside them: permissions change by retopology, which
/// bumps [`AddressSpace::generation`] and drops every block lifted under the old
/// terms, so a run outlives nothing it should not.
///
/// A combined entry permits a fetch if **any** member does, which is what
/// `FlatEntry::read` does with a wired bus: a member that refuses contributes
/// nothing and the read still succeeds if another answered. The match is
/// exhaustive rather than wildcarded — [`EntryKind`] is `#[non_exhaustive]`
/// only to outside crates, so a new kind is a build break here, which is what
/// a permission rule that has to be stated per kind should be.
///
/// `None` also covers an unmapped address and a topology lock held by a writer.
/// Both leave a lifter with nothing to read, which ends the block and hands the
/// instruction to the interpreter — the oracle, and the thing that raises the
/// architectural fault.
#[must_use]
pub fn executable_run(space: &AddressSpace, phys: u64) -> Option<(u64, u64)> {
    let view = space.try_view()?;
    let entry = view.flat_view().entry(view.locate(phys)?)?;
    let permitted = match entry.kind() {
        EntryKind::Single(leaf) => leaf.perms().contains(Perms::EXEC),
        EntryKind::Combine { members, .. } => {
            members.iter().any(|m| m.perms().contains(Perms::EXEC))
        }
        _ => panic!("every variant of this enum is matched above"),
    };
    permitted.then(|| (entry.start(), entry.end()))
}

/// Whether a region's constraints leave nothing for the fast path to check.
///
/// Deliberately conservative: a region that accepts every width at every
/// alignment from every requester has no rule an addend could skip. Anything
/// narrower takes the slow path, where the real check lives.
#[inline]
fn permissive(c: AccessConstraints) -> bool {
    c.min == Width::U8 && c.max == Width::U64 && !c.natural_alignment && c.any_master()
}

#[cfg(test)]
mod tests;
