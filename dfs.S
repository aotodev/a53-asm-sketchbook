.global dfs_preorder_iter
.type dfs_preorder_iter, %function
/**
 * x0: root ptr   x1: max depth (slot count)
 */
dfs_preorder_iter:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]

    cbz x0, .Lpre_done

    lsl x1, x1, #3
    add x1, x1, #15
    and x1, x1, #0xFFFFFFFFFFFFFFF0
    sub sp, sp, x1
    mov x19, sp                 /* top */
    mov x20, sp                 /* base */

    str x0, [x19], #8           /* push root */

.Lpre_loop:
    ldr x21, [x19, #-8]!        /* pop into x21 (survives the call) */

    mov x0, x21
    bl visit

    ldr x0, [x21, #8]           /* push right if non-null */
    cbz x0, 1f
    str x0, [x19], #8
1:
    ldr x0, [x21, #0]           /* push left if non-null */
    cbz x0, 2f
    str x0, [x19], #8
2:
    cmp x19, x20
    b.ne .Lpre_loop

.Lpre_done:
    mov sp, x29                 /* discard VLA */
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

.size dfs_preorder_iter, .-dfs_preorder_iter
