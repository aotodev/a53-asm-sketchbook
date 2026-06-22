.text
.balign 16

.global kmeans_assign
.type kmeans_assign, %function

/*
 * k-means assignment step: 3 centroids, 3-D points, single precision.
 *
 *   void kmeans_assign(const float* xs,     // x0  point x coords (n floats)
 *                      const float* ys,     // x1  point y coords
 *                      const float* zs,     // x2  point z coords
 *                      const float* cents,  // x3  9 floats: c0x,c0y,c0z, c1.., c2..
 *                      uint32_t*    labels, // x4  n outputs, nearest centroid idx 0..2
 *                      size_t       n);     // x5  point count, must be >= 4
 *
 * Points are stored SoA (one array per axis) so the distance math is pure
 * vertical SIMD: 4 points per iteration, no cross-lane shuffles.
 * Squared L2 distance is used -- sqrt is monotonic, so the argmin is identical
 * and we skip 4 fsqrt's per point.
 *
 * Register map for the inner kernel (the original "heart" of the routine):
 *   v0/v1/v2          : 4 points' x/y/z   (one point per lane)
 *   v31/v30/v29       : centroid 0 x/y/z, pre-broadcast across all 4 lanes
 *   v28/v27/v26       : centroid 1 x/y/z
 *   v25/v24/v23       : centroid 2 x/y/z
 *   v21/v22           : integer constants 1 and 2 (loop-invariant, hoisted)
 *   v16/v17/v18       : squared distance to centroid 0/1/2
 *   v19               : running best (min) distance
 *   v20               : running per-lane cluster index  -> result
 *   v3/v4/v5, v6      : scratch (deltas, compare mask)
 */

// --- inner kernel: 4 points in v0/v1/v2 -> per-lane index in v20 -----------
.macro KM_KERNEL
    // dist0: 4 points vs centroid 0
    fsub  v3.4s,  v0.4s,  v31.4s        // dx
    fsub  v4.4s,  v1.4s,  v30.4s        // dy
    fsub  v5.4s,  v2.4s,  v29.4s        // dz
    fmul  v16.4s, v3.4s,  v3.4s         // dx*dx
    fmla  v16.4s, v4.4s,  v4.4s         // + dy*dy
    fmla  v16.4s, v5.4s,  v5.4s         // + dz*dz  -> dist0

    // dist1: 4 points vs centroid 1
    fsub  v3.4s,  v0.4s,  v28.4s
    fsub  v4.4s,  v1.4s,  v27.4s
    fsub  v5.4s,  v2.4s,  v26.4s
    fmul  v17.4s, v3.4s,  v3.4s
    fmla  v17.4s, v4.4s,  v4.4s
    fmla  v17.4s, v5.4s,  v5.4s         // -> dist1

    // dist2: 4 points vs centroid 2
    fsub  v3.4s,  v0.4s,  v25.4s
    fsub  v4.4s,  v1.4s,  v24.4s
    fsub  v5.4s,  v2.4s,  v23.4s
    fmul  v18.4s, v3.4s,  v3.4s
    fmla  v18.4s, v4.4s,  v4.4s
    fmla  v18.4s, v5.4s,  v5.4s         // -> dist2

    // argmin setup: seed best=dist0, idx=0  (consts v21/v22 hoisted by caller)
    mov   v19.16b, v16.16b              // best = dist0
    movi  v20.4s,  #0                   // idx  = 0

    // compare centroid 1: mask = (dist1 < best)
    fcmgt v6.4s,   v19.4s, v17.4s
    bit   v20.16b, v21.16b, v6.16b      // update idx FIRST (mask still valid)
    bit   v19.16b, v17.16b, v6.16b      // then best <- dist1

    // compare centroid 2: mask = (dist2 < best)
    fcmgt v6.4s,   v19.4s, v18.4s
    bit   v20.16b, v22.16b, v6.16b      // idx  <- 2 where smaller
    bit   v19.16b, v18.16b, v6.16b      // best <- dist2
.endm

kmeans_assign:
    // ---- broadcast the 9 centroid coords once into v31..v23 --------------
    // ld1r loads one float and replicates it across all 4 lanes.
    ld1r  {v31.4s}, [x3], #4            // c0x
    ld1r  {v30.4s}, [x3], #4            // c0y
    ld1r  {v29.4s}, [x3], #4            // c0z
    ld1r  {v28.4s}, [x3], #4            // c1x
    ld1r  {v27.4s}, [x3], #4            // c1y
    ld1r  {v26.4s}, [x3], #4            // c1z
    ld1r  {v25.4s}, [x3], #4            // c2x
    ld1r  {v24.4s}, [x3], #4            // c2y
    ld1r  {v23.4s}, [x3], #4            // c2z

    // ---- loop-invariant argmin constants ---------------------------------
    movi  v21.4s, #1
    movi  v22.4s, #2

    lsr   x6, x5, #2                    // x6 = n / 4  (full vector groups)

.Lkm_loop:
    // issue the three point loads up front -- on the in-order A53 this gives
    // the load/store unit a head start while the kernel's fsub's are decoded.
    ld1   {v0.4s}, [x0], #16            // x[i..i+3]
    ld1   {v1.4s}, [x1], #16            // y[i..i+3]
    ld1   {v2.4s}, [x2], #16            // z[i..i+3]

    KM_KERNEL

    st1   {v20.4s}, [x4], #16           // store 4 cluster indices
    subs  x6, x6, #1
    b.ne  .Lkm_loop

    // ---- tail: n & 3 leftover points (0..3) ------------------------------
    ands  x7, x5, #3
    b.eq  .Lkm_done

    // Re-process the final full group of 4 by rewinding (4 - r) elements, so
    // the leftover points fall in the high lanes. The overlapped low lanes are
    // recomputed and rewritten with identical values -- cheaper and simpler
    // than a scalar tail. Requires n >= 4 (the documented contract).
    mov   w8, #4
    sub   w8, w8, w7                    // 4 - r  (1..3)
    lsl   x8, x8, #2                    // bytes to rewind (float / u32 = 4)
    sub   x0, x0, x8
    sub   x1, x1, x8
    sub   x2, x2, x8
    sub   x4, x4, x8

    ld1   {v0.4s}, [x0]
    ld1   {v1.4s}, [x1]
    ld1   {v2.4s}, [x2]

    KM_KERNEL

    st1   {v20.4s}, [x4]

.Lkm_done:
    ret

.size kmeans_assign, .-kmeans_assign
