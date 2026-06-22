.text
.balign 8

.global invert_binary_tree
.type invert_binary_tree, %function

/**
 * x0: tree ptr
 * expects left ptr at offset zero
 * and right prt at offset 8
 */
invert_binary_tree:
    // recursive function, prolog needed
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    // we need to use a callee-saved register
    // save the caller's on the stack
    str x19, [sp, #16]

    /* if tree == NULL, return */
    cbz x0, epilog

    mov x19, x0

    ldp x1, x0, [x0]
    stp x0, x1, [x19]
    
    // x0 contains the original 'right', but
    // since we've inverted it, it's now the current 'left'

    bl invert_binary_tree

    // after a call our volatile registers have been overriden
    // we must load it from our restore x19 callee-saved

    ldr x0, [x19, #8]
    bl invert_binary_tree    

epilog:
    mov x0, x19
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

