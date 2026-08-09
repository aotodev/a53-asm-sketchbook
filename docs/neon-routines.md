# NEON routines: layout rationale

Background on the pipeline properties these kernels are written against is in
[cortex-a53.md](cortex-a53.md).

## `simple_linear_regression.S` (`simple_linear_regression_neon8`)

```
int simple_linear_regression_neon8(
        const float* x,  // x0
        const float* y,  // x1
        size_t n,        // x2
        float* out_slope,      // x3
        float* out_intercept); // x4
// returns 0 on success, -1 if n <= 1, -2 if the denominator is zero
```

Computes the four running sums a least-squares fit needs (`sum_x`, `sum_y`,
`sum_xy`, `sum_x2`), then finishes with the closed-form slope and intercept. The
structure is a **three-stage descent**: an 8-wide vector main loop, a single
4-wide vector cleanup, and a scalar tail.

**Why it's laid out this way:**

- **8 elements per iteration with paired A/B accumulators.** Each of the four
  sums has *two* independent accumulators (`v0/v1` for `sum_x`, `v2/v3` for
  `sum_y`, `v4/v5` for `sum_xy`, `v6/v7` for `sum_x2`). The "A" chain works on
  lanes `i..i+3`, the "B" chain on `i+4..i+7`. A single accumulator would force
  every `fadd`/`fmla` to wait on the previous one (NEON FP latency about 4
  cycles, throughput about 1 per cycle), so the chain would run at roughly 1/4
  of peak. Two independent chains let the pipeline keep both in flight, roughly
  doubling utilization. The two partials are summed **once**, after the loop
  (`A + B`), so the per-iteration cost stays minimal.

- **All four loads issued up front.** The `ld1` for `xA`, `xB`, `yA`, `yB` are
  grouped before any arithmetic. Because the A53 is in-order, putting the loads
  first gives the load/store unit a head start. By the time the `fadd`/`fmla`
  that consume them are reached, the data is more likely to be ready, instead of
  stalling the whole pipeline.

- **`prfm pldl1keep` about 256 bytes ahead** on both streams. This is a pure
  streaming kernel, and with only a few outstanding misses possible, the
  prefetch hides L2/memory latency that the hardware prefetcher would not fully
  cover.

- **`fmla` for the products.** `sum_xy` and `sum_x2` are fused
  multiply-accumulates: one instruction, one rounding, and it keeps the
  accumulator dependency local to a single op.

- **Tail handling without re-doing work.** After the main loop, `n % 8` can
  still hold one full group of 4, processed vectorized in `vec4_setup`, then the
  final `0..3` elements run scalar. The fall-through is deliberate. If the main
  loop was skipped (`n < 8`) the merged sums in `v0/v2/v4/v6` are simply the
  zero-initialized partials, so the 4-wide stage is still correct.

- **Hazard-free horizontal reduction.** The `faddp` reductions write into
  **disjoint** scratch (`v20`-`v23`), and only then are the values `fmov`'d into
  the scalar registers the final math uses. Sourcing the move from a register
  *other* than the one just written avoids an immediate read-after-write stall
  on the NEON-to-scalar transfer.

- **Leaf-clean scratch in the final math.** The closed-form slope and intercept
  use `s6`/`s7` and `s16`-`s18` as scratch, all caller-saved. It deliberately
  avoids `s8`-`s15` (the low halves of `v8`-`v15`, which are **callee-saved**
  under AAPCS64), so the routine stays a true leaf with no prologue or epilogue
  and never corrupts a caller's `d8`-`d15`.

## `kmeans.S` (`kmeans_assign`)

```
void kmeans_assign(const float* xs,     // x0  point x coords (n floats)
                   const float* ys,     // x1  point y coords
                   const float* zs,     // x2  point z coords
                   const float* cents,  // x3  9 floats: c0x,c0y,c0z, c1.., c2..
                   uint32_t*    labels, // x4  n outputs, nearest centroid index 0..2
                   size_t       n);     // x5  point count, must be >= 4
```

The **assignment step** of k-means for 3 centroids over 3-D points. For every
point, find the nearest of 3 centroids by squared Euclidean distance and write
its index. This is the assignment half of Lloyd's algorithm; the
centroid-update half is a separate concern and is not included here. The
per-4-point distance and argmin kernel, the original "heart" of the file, is now
a `.macro` (`KM_KERNEL`) driven by a streaming loop.

**Why it's laid out this way:**

- **SoA (structure-of-arrays) lane layout.** X, Y, Z each live in their own
  array, loaded into `v0/v1/v2` with one point per lane. This makes the distance
  computation pure vertical SIMD, with no shuffles and no cross-lane work, so 4
  points are handled in lockstep per iteration.

- **Centroids broadcast once, before the loop.** Nine `ld1r` splat each centroid
  coordinate across all four lanes of `v31..v23`. Hoisting this out of the loop
  means the hot path is nothing but `fsub`/`fmul`/`fmla` with no `dup` in the
  critical path. The argmin constants `1` and `2` (`v21`/`v22`) are likewise
  materialized once. Because the whole routine is a leaf that makes no calls,
  these live happily in caller-saved `v16`-`v31` for its entire duration.

- **Loads issued up front.** The three `ld1`s for x/y/z lead each iteration,
  giving the in-order load/store unit a head start before the kernel's `fsub`s
  are reached.

- **`fmul` then two `fmla` per distance.** `dx^2` seeds the accumulator with
  `fmul`, then `+ dy^2` and `+ dz^2` are fused. Distances for the three
  centroids land in **separate** registers (`v16`, `v17`, `v18`), so the three
  blocks are independent and can interleave in the pipeline rather than chaining
  through one accumulator.

- **Branchless argmin via `bit`.** Instead of per-lane branches, which would
  defeat SIMD, the selection is a compare-and-blend. `fcmgt` builds a per-lane
  mask of "this distance beats the current best", and `bit` (bitwise
  insert-if-true) conditionally updates **both** the running index (`v20`) and
  the running best distance (`v19`). Critically, the **index is updated first**,
  using the still-valid mask, *before* `best` is overwritten. Otherwise the
  second update would key off the wrong comparison.

- **Squared distance, no `sqrt`.** The argmin of distance and of
  distance-squared are identical, because `sqrt` is monotonic, so the routine
  skips four `fsqrt`s per point.

- **Overlapping vector tail.** The main loop runs `n / 4` full groups. Any
  remainder (`n & 3`, that is 1 to 3 points) is handled by **rewinding the
  pointers** so one final 4-wide group covers the last 4 elements. The
  overlapped lanes are recomputed and rewritten with identical values, which is
  cheaper and simpler than a scalar tail and stays branch-light. This is why the
  contract requires `n >= 4`.

Verified against a scalar C reference for `n = 4..23`, covering every `n & 3`
remainder.

## `mat4_mul.S` (`mat4_mul`)

```
void mat4_mul(const float* A,  // x0  column-major 4x4
              const float* B,  // x1  column-major 4x4
              float* C);       // x2  = A * B
```

A classic 4x4 multiply built from broadcast-lane `fmul`/`fmla`,
**column-major**, where each `q` register is one column.

**Why it's laid out this way:**

- **Whole matrices loaded with `ldp q,q`.** Two `ldp` per matrix pull all four
  columns of A (`v31..v28`) and B (`v27..v24`) in just four instructions, issued
  up front so the load unit runs ahead of the arithmetic.

- **A column of C is a linear combination of A's columns.** Each output column
  `C[:,j]` is the sum over `k` of `A[:,k] * B[k,j]`. With B column-major,
  `B[k,j]` is lane `k` of B's column `j`, so the code uses the **broadcast
  form** `fmla v, A_col, B_col.s[k]`: multiply A's column by a single lane of B,
  broadcast across all 4 lanes. The first term seeds the column with `fmul`, the
  remaining three accumulate. No transposes, no horizontal adds.

- **Two output columns computed in parallel.** Columns 0 and 1 accumulate into
  `v0` and `v1` with their `fmla`s **interleaved**, so the two independent
  dependency chains overlap. The first pair `C[:,0..1]` is stored before the
  second pair is computed, freeing registers and spacing out the work.

- **Leaf function, no prologue.** It only touches `v0`-`v3` and `v24`-`v31`, all
  caller-saved, and makes no calls, so no frame setup is needed.
