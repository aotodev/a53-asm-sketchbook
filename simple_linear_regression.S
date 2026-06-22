.global simple_linear_regression_neon8
.type simple_linear_regression_neon8, %function

// x0: x array, x1: y array, x2: n (size_t)
// x3: float* out_slope, x4: float* out_intercept
simple_linear_regression_neon8:
    cmp  x2, #1
    b.ls slr8_err_too_few

    // zero all 8 accumulators 
    movi v0.4s, #0          // sum_x  A
    movi v1.4s, #0          // sum_x  B
    movi v2.4s, #0          // sum_y  A
    movi v3.4s, #0          // sum_y  B
    movi v4.4s, #0          // sum_xy A
    movi v5.4s, #0          // sum_xy B
    movi v6.4s, #0          // sum_x2 A
    movi v7.4s, #0          // sum_x2 B

    // main loop: 8 elements / iteration 
    lsr  x5, x2, #3         // x5 = n / 8
    cbz  x5, vec4_setup     // skip if fewer than 8 elements

slr8_loop:
    // prefetch ~256 bytes ahead (~ 4 cache lines / a few iterations)
    prfm pldl1keep, [x0, #256]   // x stream, load, keep in L1
    prfm pldl1keep, [x1, #256]   // y stream

    // issue all four loads up front (hides load latency)
    ld1  {v16.4s}, [x0], #16    // x[i..i+3]   -> A
    ld1  {v17.4s}, [x0], #16    // x[i+4..i+7] -> B
    ld1  {v18.4s}, [x1], #16    // y[i..i+3]   -> A
    ld1  {v19.4s}, [x1], #16    // y[i+4..i+7] -> B

    // two independent chains per sum (A uses v16/v18, B uses v17/v19)
    fadd v0.4s, v0.4s, v16.4s   // sum_x  += xA
    fadd v1.4s, v1.4s, v17.4s   // sum_x  += xB
    fadd v2.4s, v2.4s, v18.4s   // sum_y  += yA
    fadd v3.4s, v3.4s, v19.4s   // sum_y  += yB
    fmla v4.4s, v16.4s, v18.4s  // sum_xy += xA * yA
    fmla v5.4s, v17.4s, v19.4s  // sum_xy += xB * yB
    fmla v6.4s, v16.4s, v16.4s  // sum_x2 += xA * xA
    fmla v7.4s, v17.4s, v17.4s  // sum_x2 += xB * xB

    subs x5, x5, #1
    b.ne slr8_loop

    // merge the A/B partial accumulators (paid once) 
    fadd v0.4s, v0.4s, v1.4s    // sum_x  : A + B
    fadd v2.4s, v2.4s, v3.4s    // sum_y  : A + B
    fadd v4.4s, v4.4s, v5.4s    // sum_xy : A + B
    fadd v6.4s, v6.4s, v7.4s    // sum_x2 : A + B

vec4_setup:
    // 4-wide vector tail: handle a leftover group of 4 
    // (n % 8) may still contain one full group of 4; process it vectorized.
    // We need the merged sums in v0/v2/v4/v6 even if the main loop was skipped.
    // If we jumped here via cbz, v1/v3/v5/v7 were zero, so v0..v6 already hold
    // the (zero) partials -- safe.

    and  x6, x2, #7         // x6 = n % 8  (0..7)
    cmp  x6, #4
    b.lt scalar_setup       // fewer than 4 leftover -> straight to scalar

    ld1  {v16.4s}, [x0], #16
    ld1  {v18.4s}, [x1], #16
    fadd v0.4s, v0.4s, v16.4s
    fadd v2.4s, v2.4s, v18.4s
    fmla v4.4s, v16.4s, v18.4s
    fmla v6.4s, v16.4s, v16.4s
    sub  x6, x6, #4         // 4 elements consumed; 0..3 remain

scalar_setup:
    // horizontal reduction into NON-overlapping scratch 
    // inputs:  v0=sum_x, v2=sum_y, v4=sum_xy, v6=sum_x2 (4 lanes each)
    faddp v20.4s, v0.4s, v0.4s
    faddp v20.4s, v20.4s, v20.4s   // s20 = sum_x
    faddp v21.4s, v2.4s, v2.4s
    faddp v21.4s, v21.4s, v21.4s   // s21 = sum_y
    faddp v22.4s, v4.4s, v4.4s
    faddp v22.4s, v22.4s, v22.4s   // s22 = sum_xy
    faddp v23.4s, v6.4s, v6.4s
    faddp v23.4s, v23.4s, v23.4s   // s23 = sum_x2

    // now place into the scalar regs the compute step uses, no hazard,
    // because sources (v20-v23) are disjoint from dests (s0-s3)
    fmov s0, s20          // sum_x
    fmov s1, s21          // sum_y
    fmov s2, s22          // sum_xy
    fmov s3, s23          // sum_x2

    cbz  x6, compute_output  // x6 = remaining scalar tail count (0..3)

scalar_loop:
    ldr  s16, [x0], #4
    ldr  s17, [x1], #4
    fadd s0, s0, s16        // sum_x  += x
    fadd s1, s1, s17        // sum_y  += y
    fmadd s2, s16, s17, s2  // sum_xy += x * y
    fmadd s3, s16, s16, s3  // sum_x2 += x * x
    subs x6, x6, #1
    b.ne scalar_loop

compute_output:
    // scratch lives in s6/s7 (v6/v7) and s16-s18 (v16-v18), all caller-saved.
    // NB: do NOT use s8-s15 here -- the low 64 bits of v8-v15 are callee-saved
    // under AAPCS64, and this routine has no prologue to preserve them.
    ucvtf s6, x2          // (float)n
    fmul  s7, s6, s3      // n * sum_x2
    fmul  s16, s0, s0     // sum_x^2
    fsub  s7, s7, s16     // denominator

    fcmp  s7, #0.0
    b.eq  slr8_err_dev_zero

    fmul  s17, s0, s1     // sum_x * sum_y
    fmul  s2,  s6, s2     // n * sum_xy
    fsub  s17, s2, s17    // numerator = n*sum_xy - sum_x*sum_y
    fdiv  s17, s17, s7    // slope

    fmsub s18, s17, s0, s1 // sum_y - slope*sum_x
    fdiv  s18, s18, s6     // intercept

    str   s17, [x3]
    str   s18, [x4]
    mov   w0, #0
    ret

slr8_err_too_few:
    mov   w0, #-1
    ret
slr8_err_dev_zero:
    mov   w0, #-2
    ret

.size simple_linear_regression_neon8, .-simple_linear_regression_neon8
