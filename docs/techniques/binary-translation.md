# Dynamic binary translation and JIT compilation

Consumed by: `ir/`, `jit/`. This is the one area where the
primary sources are **academic papers rather than datasheets** — and where the
temptation to read a GPL implementation is strongest. The literature is
extensive, public, and enough.

## Foundational literature

Search by title; most are freely available from the authors or via ACM/USENIX
open archives.

| Topic | Representative work |
| --- | --- |
| DBT fundamentals | Smith & Nair, *Virtual Machines: Versatile Platforms for Systems and Processes* — the standard textbook, covering interpretation, translation, chaining, and precise exceptions |
| Translation caching and chaining | The Shade and Embra papers; the DynamoRIO and Pin literature on code caches |
| Register allocation | Poletto & Sarkar, *Linear Scan Register Allocation*; Wimmer & Franz on linear scan with SSA |
| Trace/superblock formation | Bala et al., *Dynamo: A Transparent Dynamic Optimization System* |
| Tiered execution and feedback | The HotSpot and V8 literature on tier-up, inline caches, and deoptimisation |
| Software MMU design | The literature on address-translation caching in system emulators |

## In-house prior art

[`kataan`](https://github.com/KarpelesLab/kataan) is ours and MIT: a JS engine
with a register bytecode VM, a machine-code JIT emitting into W^X memory via raw
syscalls, tiered execution, and a WebAssembly engine. For the questions "how do
we emit and protect code without libc" and "how should tiering be structured",
it is both a legitimate source and a tested one. Read it.

## Design decisions already made

Recorded in `ROADMAP.md` §9, from first principles rather than by imitation:

- ~60 architecture-neutral typed ops, SSA within a block, helper calls for
  anything rare. The op set is derived from what the target ISA manuals actually
  require, and it is small because breadth belongs in helpers.
- A **software TLB** in front of the address-space dispatch, inlined into
  generated code. This is the single largest determinant of performance;
  everything else is secondary.
- Translation-block cache keyed by `(guest PC, relevant flags)`, with block
  chaining, page-level dirty tracking for self-modifying code, and superblock
  formation at tier 2.
- Compilation runs on the task pool while the interpreter executes, published
  with one atomic store.

## What a block-to-block transition costs, and whose cost it is

Measured with callgrind over `rsemu-dev-platform/benches/a64_linux_boot.rs`'s default span
(`engine = "jit-host"`, 154 233 793 guest instructions in 14 266 700 compiled
blocks, 10.8 a block, the same census and the same `Machine::state_hash` in
every row below). Host instructions per **chained transition** — one call of
`jit::x86::rt::chain_thunk` and what it calls. The *before* column is summed
from per-instruction counts; the two after it move only the rows the changes
touched, by the function's measured total:

| what the transition does | before | now | with the front end's opt-in |
| --- | --- | --- | --- |
| publish the exit boundary (`IrHost::write_slot` per register written) | 131 | 131 | 2, plus 21 in the block |
| the cache: the drain, the predecessor, the patched exit, its code and block | 119 | 87 | 87 |
| the front end's own, inlined: `enter`'s glue 39, both `FastMem` plans 45, `spent` 8, the epoch 8 | 99 | 99 | 99 |
| the frame, the status, statistics, the budget, the context reset | 73 | 73 | 73 |
| **`chain_thunk` itself** | **423** | **390** | **261** |
| `Frontend::enter` → `cpu::arm::a64::engine::admit` (the entry fetch, the interrupt sample) | 187 | 187 | 187 |
| a hash lookup, a patch or an invalidation, where one is needed | 10 | 10 | 10 |
| **the transition** | **620** | **588** | **459** |

And beside it, per call: a summarised flush (`flush_thunk`, 3.97 a block) went
from 70 to 65, and `jit::Tlb::note_fast_store` is 62 of the 148 an inlined
store's bookkeeping costs. The whole boot, emulation only (`Cpu::advance`
inclusive): 25 457 M host instructions before, 24 719 M now (−2.9%), 23 235 M
with the opt-in (−8.7%). The same run-time serves the other two boots in
`benches/`, whole-run host instructions before and now: `riscv-virt`
17 394 762 465 → 16 968 453 771 (−2.5%), `pc64` 46 916 146 739 →
46 188 906 245 (−1.6%), each with its state hash unchanged.

**Two thirds of a transition is not the JIT's to remove.** `admit`, the plans
and the publish are the front end's contract, called through
`Frontend`/`IrHost`/`FastMem` on every block because nothing says when they
are no-ops. That is why there is still no patched direct jump: every guest in
the tree does guest-visible work in `Frontend::enter` — a translation that
charges on a miss, an interrupt sample — so a jump that skipped the thunk
would skip that. What a front end can hand over, in the order the profile
ranks it:

1. **`FastMem::slot_store_plan`** — done on the JIT's side
   (`jit::x86::Exits::Stored`), waiting on the hosts. A host whose
   `write_slot` is a store into a `[u64]` and nothing else adds

   ```rust
   fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
       Some(SlotStorePlan { base: self.slots.as_mut_ptr(), len: self.slots.len() })
   }
   ```

   and a block's exit stores what it wrote itself. `cpu::arm::a64::engine` and
   `cpu::riscv::engine` qualify as they stand; measured on the a64 boot with
   exactly that method added, the third column above. `cpu::x86::engine` has
   one slot that is not a cell (`OPEN_BUS`, the last) and would publish
   `len: OPEN_BUS.0 as usize` — which pays only at the exits whose boundary
   does not name it, since a boundary is stored whole or not at all; how many
   that is has not been counted. `cpu::m68k::engine` keeps `u32` slots and
   would have to widen them.
2. **`admit` at a boundary that changed nothing.** The successor of a direct
   branch is usually on the page the predecessor was fetched from, at the
   same exception level, with the same translation generation and nothing
   newly pending. A front end that can answer *that* in a handful of
   instructions — and only then skip the fetch translation — takes most of
   187 off every transition, and is the precondition for a patched jump:
   once `enter` can be proved a no-op for an edge, `Chain::step` can be
   bypassed for it and unpatched by whatever makes the proof stale.
3. **An inlined load's tick as a deferred charge.** A flush is emitted ahead
   of every access because the fast path then calls `note_fast_load`. Where a
   host can promise that call *is* `IrHost::charge(k)` for a constant `k` —
   true of the a64 host as it stands; not of the RISC-V or x86 ones, which
   also publish a position a lazily-advanced device is woken by — the tick
   can ride in the event stream and a load stops being a flush point. On this
   boot that is 18.9 M inlined loads against 56.6 M flushes; what it is worth
   is an **estimate**, not a measurement — a thunk call and most of a flush
   per load, somewhere near 5% of emulation. It needs the flush range to
   become dynamic (a load's slow path replays up to itself), so it is a
   redesign of `plan` and `flush_thunk`, not a patch.
4. **Both `FastMem` plans in one question.** `load_plan` and `store_plan` are
   asked back to back at every transition and each re-reads the level, the
   generation and the shadow's epoch: 45 instructions for what is one
   synchronisation and two table bases.

What was tried and what it came to, so the next round does not repeat it:

- Finding a summarised flush's two boundary records as one *window*
  (`marks.get(last - 1 ..= last)`) compiled to more instructions than the two
  `get`s it replaced. Taking the prefix (`marks.get(..= last)`) and reading
  both off its end is what shipped, at 70 → 65 a flush.
- Keeping `Chain::step`'s predecessor in a local rather than a field is 2.2
  instructions a transition — 0.11% of the run. Kept because it is also less
  state, not because it is a result.
- A second context field for the pointer an exit stores through moved the
  size of `Ctx`, which `jit::arm64::abi` asserts equal to its own. The store
  goes through `Ctx::slots` instead, and the engine refuses a host whose
  read and write plans name two arrays.

Not attempted, and why: `jit::Tlb::note_fast_store`'s 62 instructions are
mostly `RamStore::mark_dirty` inlined into it and the bounds tests around
three table lookups; the part that is the TLB's own is perhaps fifteen. The
other 86 of an inlined store's 148 are the core's — its reservation, the
global monitor, its own write log.

## ⚠ Do not consult

QEMU's translator is the obvious reference and is permanently off limits, as is
Unicorn Engine (derived from it) and every GPL emulator's JIT. The papers above
describe the same techniques — they are where those implementations got them
from too.
