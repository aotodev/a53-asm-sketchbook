# AAPCS64 cheat-sheet

The routines follow the standard AArch64 procedure call standard. Quick
reference for reading the prologues and epilogues.

## Registers

- **Argument / result GPRs:** `x0`-`x7`. Return value in `x0` (`w0` for 32-bit).
- **Caller-saved (volatile) GPRs:** `x0`-`x18`. Free to clobber, not preserved
  across a call.
- **Callee-saved GPRs:** `x19`-`x28`. Must be saved and restored if used.
- **`x29` = frame pointer, `x30` = link register.** Saved on entry for any
  non-leaf function.
- **Stack pointer `sp` must stay 16-byte aligned** at any public function
  boundary.
- **NEON/FP:** `v0`-`v7` args/results, `v16`-`v31` caller-saved (fully
  volatile), and `v8`-`v15` callee-saved **but only their low 64 bits**
  (`d8`-`d15`).
- **Leaf functions** (no calls of their own) need no frame and may freely use
  volatile registers without a prologue.

## Leaf or not

Whether a routine needs a frame at all is the first question, and the repo has
one of each case:

- `invert_linked_list.S` is a leaf whose whole working set fits in `x1`-`x3`, so
  the prologue and epilogue collapse to a single `ret`.
- `simple_linear_regression_neon8` is a leaf too, and stays one only because its
  final scalar math avoids `s8`-`s15`. Those are the low halves of the
  callee-saved `v8`-`v15`, so touching them would force a save/restore pair.
- `invert_binary_tree.S` and `dfs.S` call out, so both must save `x29/x30`.

## Frames

A non-leaf prologue saves `x29/x30` plus whichever callee-saved registers it
uses, in a frame that is a multiple of 16 bytes, then sets `x29 = sp`.

Anything that must survive a `bl` goes in `x19`-`x28`. A value left in a
volatile register across a call is the single most common recursion bug; both
`dfs.S` and `invert_binary_tree.S` are written to make that explicit.

Keeping the frame pointer also makes runtime-sized stack allocation cheap. Carve
the buffer by subtracting a 16-byte-rounded size from `sp`, and release it with
`mov sp, x29`, with no need to track how much was taken. See
[stack-and-recursion.md](stack-and-recursion.md).
