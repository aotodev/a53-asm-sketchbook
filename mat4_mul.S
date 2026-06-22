.text
.balign 16

.global mat4_mul
.type mat4_mul, %function

mat4_mul:
    // A's columns
    ldp q31, q30, [x0]
    ldp q29, q28, [x0, 32]

    // B's columns
    ldp q27, q26, [x1]
    ldp q25, q24, [x1, 32]

    fmul  v0.4s, v31.4s, v27.s[0]
    fmul  v1.4s, v31.4s, v26.s[0]
    fmla v0.4s, v30.4s, v27.s[1]
    fmla v1.4s, v30.4s, v26.s[1]
    fmla v0.4s, v29.4s, v27.s[2]
    fmla v1.4s, v29.4s, v26.s[2]
    fmla v0.4s, v28.4s, v27.s[3]
    fmla v1.4s, v28.4s, v26.s[3]

    stp q0, q1, [x2]

    fmul  v2.4s, v31.4s, v25.s[0]
    fmul  v3.4s, v31.4s, v24.s[0]
    fmla v2.4s, v30.4s, v25.s[1]
    fmla v3.4s, v30.4s, v24.s[1]
    fmla v2.4s, v29.4s, v25.s[2]
    fmla v3.4s, v29.4s, v24.s[2]
    fmla v2.4s, v28.4s, v25.s[3]
    fmla v3.4s, v28.4s, v24.s[3]

    stp q2, q3, [x2, 32]
    ret

.size mat4_mul, .-mat4_mul
