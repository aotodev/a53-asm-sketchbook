# Stack, recursion and ABI routines

Register conventions and frame rules are in [aapcs64.md](aapcs64.md).

## `dfs.S` (`dfs_preorder_iter`, variable-length stack allocation, `alloca`-style)

```
// x0: root node ptr   x1: stack slot count (capacity)
// node layout: left ptr at offset 0, right ptr at offset 8
// calls out to visit(node) for each node, pre-order
```

Iterative pre-order DFS that keeps its own explicit work-stack **in a
stack-allocated variable-length buffer**, the assembly equivalent of `alloca` or
a C99 VLA. This is the example to study for "how do I carve scratch space off
the stack at runtime?"

**Key mechanics:**

- **Frame setup with a saved FP.** The prologue saves `x29/x30`, the
  callee-saved registers it uses (`x19`, `x20`, `x21`), and sets `x29 = sp`.
  Keeping the frame pointer is what makes the VLA cleanup trivial.
- **Runtime-sized allocation.** `slots * 8`, rounded up to a 16-byte multiple
  (`+15, & ~15`), is subtracted from `sp`. This keeps `sp` 16-byte aligned
  regardless of the requested count, the rule you must never violate.
- **The explicit stack lives in that buffer.** `x20` is its base, `x19` its
  moving top. `str x0, [x19], #8` pushes (post-increment), and
  `ldr x21, [x19, #-8]!` pops (pre-decrement). Emptiness is detected by
  comparing the top against the base.
- **Pre-order with a LIFO twist.** The right child is pushed *before* the left,
  so the left is popped first, which yields node-before-children order. The
  popped node is kept in `x21`, a **callee-saved** register, precisely because
  it must survive the `bl visit` call.
- **O(1) teardown.** `mov sp, x29` discards the entire VLA in a single
  instruction, with no need to track how much was allocated, then the saved
  registers are restored.

> The caller must size the buffer for the **maximum simultaneous stack
> occupancy**, which for a push-both-children traversal is bounded by the number
> of pending nodes, not strictly the tree's depth.

## `invert_binary_tree.S` (`invert_binary_tree`, textbook recursion)

```
node* invert_binary_tree(node* root); // x0 in / x0 out; left@0, right@8
```

Mirrors a binary tree by swapping every node's children. The cleanest example of
a **recursive non-leaf** prologue and epilogue:

- Saves `x29/x30` and one callee-saved register `x19` in a 32-byte aligned
  frame.
- Caches the current node in `x19` because `x0` (volatile) is destroyed by the
  recursive `bl`s. The swap itself is a neat `ldp x1,x0,[x0]` then
  `stp x0,x1,[x19]`: load both children and store them back in swapped order in
  two instructions.
- After recursing left, it **reloads the (now-swapped) right child from `x19`**
  rather than trusting any volatile register to have survived the first
  recursive call. That is the single most common recursion bug, made explicit
  here.

## `invert_linked_list.S` (`invert_linked_list`, leaf, zero stack)

```
node* invert_linked_list(node* head); // x0 in / new head out; next ptr @0
```

In-place singly-linked-list reversal. Included as the **contrast case**: it is a
*leaf* function that needs **no stack frame at all**. The classic three-pointer
walk (`prev`/`curr`/`next`) lives entirely in volatile registers (`x1`, `x2`,
`x3`), so there is nothing to save and the prologue and epilogue collapse to a
single `ret`. When a routine makes no calls and fits in volatile registers, this
is what you want. Don't pay for a frame you don't need.
