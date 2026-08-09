# Why the Cortex-A53 changes how you write the code

The A53 is an in-order, dual-issue superscalar core. Three properties dominate
every decision in this repo.

- **In-order issue.** Instructions are issued in program order. The hardware
  cannot look ahead and reorder around a stalled instruction the way an
  out-of-order core (Cortex-A72, A78, Apple cores, and so on) does. If
  instruction *N* stalls waiting on a result or a load, the pipeline stalls, and
  instruction *N+1* does **not** sneak past it. So the programmer (or compiler)
  is responsible for scheduling: you have to manually interleave independent
  work so there is something useful to issue while a long-latency operation is
  in flight.

- **Dual-issue, but with restrictions.** The A53 can issue up to two
  instructions per cycle, but only for certain pairings. To benefit you need a
  steady supply of *mutually independent* instructions adjacent in the stream.
  Long dependency chains serialize and waste half the machine.

- **A shallow memory subsystem that stalls easily.** The L1 data cache can only
  keep a very small number of outstanding misses in flight at once (its
  linefill buffers, the MSHR-style slots, number around 3). Once those are
  occupied, the next miss cannot even be issued, and because the core is
  in-order the whole pipeline stalls behind it. The practical effect is that the
  A53 is not just slow on a single miss, it is slow on a *burst* of misses,
  because it cannot overlap many of them. This is exactly why software prefetch
  earns its keep: it spends those scarce slots ahead of time, on addresses you
  know you will need, instead of discovering the misses too late.

The practical consequences, all visible in the kernels here:

| Technique | Why it matters on A53 |
|---|---|
| **Loop unrolling** | Amortizes loop overhead and, more importantly, exposes more independent instructions per iteration so the dual-issue slots stay full. |
| **Multiple accumulator chains** | A single `fmla` accumulator creates a serial dependency. Each `fmla` waits on the previous one's result, and NEON FP latency on the A53 is about 4 cycles, so a single chain runs at roughly 1/4 of peak. Splitting into two or more independent accumulators lets the pipeline overlap them and hide that latency. |
| **Hoisting / batching loads** | NEON loads have multi-cycle latency and the core can't reorder around them. Issuing all the loads for an iteration *up front* gives the load/store unit time to retire them before the arithmetic that consumes them is reached. |
| **Software prefetch (`prfm`)** | The A53's hardware prefetcher is modest and, as noted above, only a handful of misses can be outstanding at once. Explicit `prfm pldl1keep` a few cache lines ahead spends those slots early and hides L2/DRAM latency for streaming workloads. |
| **Avoiding read-after-write hazards on NEON <-> scalar moves** | Reductions are written into *disjoint* scratch registers so the consuming move doesn't immediately depend on the just-written value. |

On an out-of-order core most of this is invisible, since the hardware recovers
the parallelism for you. On the A53 it is the difference between near-peak
throughput and a pipeline that idles on every dependency.

See [neon-routines.md](neon-routines.md) for these techniques applied.
