.text
.balign 8

.global invert_linked_list
.type invert_linked_list, %function

// x0: list head, expects next pointer at offset zero
invert_linked_list:
    // previous = NULL
    mov x1, xzr
    // current = head
    mov x2, x0

1:
    // if current == NULL, return
    cbz x2, 2f
    // cache next pointer in x3
    ldr x3, [x2]
    // exchange next with previous (reverse)
    str x1, [x2]
    // move previous forward
    mov x1, x2
    // move current forward
    mov x2, x3
    b 1b
    
2:
    mov x0, x1
    ret

.size invert_linked_list, .-invert_linked_list

