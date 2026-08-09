# a53 asm sketchbook

A collection of hand-written AArch64 (ARMv8-A) assembly routines targeting the
ARM Cortex-A53. Some are old, some are new. I decided to publish them as they
are, so think of this less as a library and more as a sketchbook of my
experiments with the core.

The point is mostly pedagogical. Each file is a worked example of *why* the
instructions are arranged the way they are on this particular in-order,
dual-issue core, not just *what* they compute. Two themes run through the code:
NEON data-parallel kernels tuned for the A53 pipeline, and stack, recursion and
ABI examples.

## What's here

| File | Symbol | Kind | One-liner |
|---|---|---|---|
| `simple_linear_regression.S` | `simple_linear_regression_neon8` | [NEON](docs/neon-routines.md) | Least-squares slope/intercept over `float` arrays, 8-wide unrolled with prefetch plus 4-wide plus scalar tails. |
| `kmeans.S` | `kmeans_assign` | [NEON](docs/neon-routines.md) | k-means assignment step, labels `n` 3-D points by nearest of 3 centroids (squared L2), branchless argmin via `bit`. |
| `mat4_mul.S` | `mat4_mul` | [NEON](docs/neon-routines.md) | 4x4 single-precision matrix multiply, column-major, broadcast-lane `fmla`. |
| `dfs.S` | `dfs_preorder_iter` | [Stack/ABI](docs/stack-and-recursion.md) | Iterative pre-order tree traversal using a stack-allocated (VLA / `alloca`-style) explicit stack. |
| `invert_binary_tree.S` | `invert_binary_tree` | [Stack/ABI](docs/stack-and-recursion.md) | Recursive binary-tree mirror, canonical callee-saved plus frame example. |
| `invert_linked_list.S` | `invert_linked_list` | [Stack/ABI](docs/stack-and-recursion.md) | In-place singly-linked-list reversal, leaf function, zero stack usage. |

## Building

These are GAS-syntax `.S` files. Assemble with an AArch64 toolchain:

```sh
# native aarch64 host
as -o mat4_mul.o mat4_mul.S
# cross from x86_64
aarch64-linux-gnu-gcc -c -march=armv8-a+simd mat4_mul.S -o mat4_mul.o
# with A53 scheduling
aarch64-linux-gnu-gcc -c -mcpu=cortex-a53 simple_linear_regression.S -o slr.o
```

There is no driver or test harness in the repo. Each file exports a symbol meant
to be linked into a larger program. The functions that call out (`dfs.S` calls
`visit`) expect you to provide the callee.

## Docs

- [Cortex-A53](docs/cortex-a53.md): in-order issue, dual-issue pairing, the shallow memory subsystem, and the techniques each one forces.
- [NEON routines](docs/neon-routines.md): per-kernel layout rationale for the regression, k-means and matrix-multiply files.
- [Stack and recursion](docs/stack-and-recursion.md): runtime-sized stack allocation, recursive frames, and the leaf contrast case.
- [AAPCS64](docs/aapcs64.md): register conventions, leaf versus non-leaf, frame rules.
