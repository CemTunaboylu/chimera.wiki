# Layout Planning, Lazy Materialization and Op/Layout fusing

❗ Chimera don't include GPU payloads, only CPU (parallelism allowed).

Chimera now treats layout as a first-class concern:

- Buffers/tensors are materialized after layout planning
- Layout changes or operations are fused to other operations
- `Blocked` layout is the default for general performance.
- Heuristics guide layout choice based on usage and function heat.

This architecture lays the groundwork for smarter fusion, SIMD specialization, and cache-aware execution — making Chimera leaner and faster by design.

## Table of Contents

<a href="#overview">Overview</a><br>
<a href="#memory_layouts_in_chimera">Memory Layouts in Chimera</a><br>
<a href="#delaying_memory_layout_materialization">Delaying Memory Layout Materialization</a><br>
<a href="#op_tiling_analysis_for_layout_choice">Op-Tiling Analysis for Layout Choice</a><br>
<a href="#lazy_initialization">Lazy Initialization</a><br>
<a href="#fusing_layouts_with_operations_or_operations_with_operations">Fusing Layouts/Operations With Operations</a><br>
<a href="#further_optimizations">Further Optimizations</a><br>

<a name="overview"></a>

## Overview

In deep learning workloads, tensor layout plays a critical role in performance. Choosing an efficient layout early prevents unnecessary memory traversals, conversions, and cache-miss penalties later. In Chimera, I aim to:

- Minimize memory movement
- Avoid premature layout decisions
- Fuse layout with execution when possible
- Fuse execution with execution when possible
- Default to high-performance layouts when in doubt

<a name="memory_layouts_in_chimera"></a>

## Memory Layouts in Chimera

🔖 Note: Chimera distinguishes collections as buffers that are of known, and tensors of unknown size. It is parallel to array (buffer) and vector (tensor) in common languages. I chose buffer and tensor to hint that collections are of high dimensionality and correspond to deep learning constructs.

We have 3 main memory layouts in Chimera. Whatever the dimensionality of the buffer/tensor, we flatten it in certain ways to put into the memory. This is what the memory layout refers to.

```rust

pub enum Layout {
    RowMajor(..),           /// C order
    ColumnMajor(Strides),   /// Fortran order
    Blocked {..},           /// Enables the tiled access
}
```

**`RowMajor`** where each row or in more general sense, the inner most array of the tensor, laid out in memory contiguously. 1st row comes right after the 0th row, each element in a specific row also laid out contiguously. This is a more intuitive layout for us.

Given a 2D buffer of ordered enumerated elements:

```rust
[
    [0,1,2],
    [3,4,5],
    [6,7,8],
]
```

It is flattened as follows:

```rust
[0,1,2,3,4,5,6,7,8]
```

**`ColumnMajor`** where each column or in more general sense, the elements of the same indice in the inner most arrays of the tensor, laid out in memory contiguously. 0th element of the 1st row comes right after the 0th element of the 0th row.

Given a 2D buffer of ordered enumerated elements:

```rust
[
    [0,1,2],
    [3,4,5],
    [6,7,8],
]
```

It is flattened as follows:

```rust
[0,3,6,1,4,7,2,5,8]
```

**`Blocked`** where we divide the buffer/tensor into smaller pieces (with the same dimensionality) and order those smaller buffers/tensors in either row-major or column-major order as if they are separate tensors/buffers.

Given a 3D buffer having its elements yet again ordered, they also have the 'group' mask alongside them which indicate which group the element in w.r.t it's position in the tensor:

```rust
[
    [
        [0,1,2,3],                              // [0,0,1,1]
        [4,5,6,7],                              // [0,0,1,1]
        [8,9,10,11],                            // [2,2,3,3]
        [12,13,14,15],                          // [2,2,3,3]
    ],
    [
        [16,17,18,19],                          // [0,0,1,1]
        [20,21,22,23],                          // [0,0,1,1]
        [24,25,26,27],                          // [2,2,3,3]
        [28,29,30,31],                          // [2,2,3,3]
    ],
]
```

The flattened tensor with a Blocked layout with a block size of 2 would be as follows:

```rust
[ 0,1,4,5,16,17,20,21, 2,3,6,7,18,19,22,23, 8,9,12,13,24,25,28,29, 10,11,14,15,26,27,30,31]
```

To further make things easier to easy, we have the group of each element next to each other in the comment. The 0th group is the first 8 elements `0,1,4,5,16,17,20,21`. The 3D tensor - the 'rectangle' - is divided into smaller chunks - 'cubes' -, and then each flattened either row or column major order.

<a name="delaying_memory_layout_materialization"></a>

## Delaying Memory Layout Materialization

To avoid premature layout decisions and minimize memory movement, I introduced delayed buffer materialization that occurs **after** layout planning, and I assume `Blocked` (tiled) layout as a general-purpose, performant default.

Delaying materialization has a couple of levels into its implementation:

<a name="op_tiling_analysis_for_layout_choice"></a>

## Op-Tiling Analysis for Layout Choice

- Given a buffer literal, lowering it's `AST` into `HIR` is delayed **after** finishing a specific pass to analyze the data flow i.e. the path the literal follows in terms of calculations/computations through the given code/payload. The effort for deciding the 'best' memory layout is w.r.t. heuristic assigning layout preferences to the operations/computations. For example, a matrix multiplication has high affinity to Blocked layouts (further explained in detail <a href="#SpecializedOptimizations">below</a>).

The analyzing pass for buffer/tensor usage across IR scores operations by their tile-friendliness. Operations like matmul, add, relu, and broadcast score high, while gather, scatter, and dynamic shape ops score low.

Cold-marked functions (via `#[cold]`) are deprioritized in this analysis. This allows the layout planner to make smarter trade-offs.

- The buffer/tensor analysis pass also enables fusion to eliminate redundant memory layout changes or other allocations such as broadcasting an operation with a scalar by fusing it to the next operation if it is provable that the intermediate result of the tensor is not needed in any other.

The memory layout and materialization of buffers are planned around the fusion. Memory layout is decided according to operations that will follow. Later on, I will implement a profiling step as well which will run the code and try to infer which paths are taken more frequently and weigh this information in to further optimize the memory layout. Materialization is handled in 2 perspectives:

1. parsing the literal (code -> CST -> AST -> HIR)
2. allocating the memory
3. filling the memory according to the layout decided for the buffer by flattening it

For example, constructing zeros, external tensors (I/O) etc. are all represented as Lazy initialization constructs.

🔖 Note: The default layout is `Blocked` unless proven otherwise. `Blocked` layout is great for matmul, conv and elementwise fusion. It also is cache- and SIMD- friendly. It also is tolerable for tile-hostile Ops like gather, scatter, reshape or reduce with minimal overhead. Thus, the system is biased toward high-performance memory access patterns.

🔖 Note: Every decision, optimization including materialization takes place in `HIR` level. The pass to analyse the data flow operates on `HIR` constructs. The fusion itself is a `HIR` construct.

<a name="lazy_initialization"></a>

## Lazy Initialization

```rust
pub enum LazyInit {
    FromLiteral(LazyCollection),
    WithAll(Expr, Shape),
    FromStream(SmolStr), /// from a file
    FromOp(Op), /// from op
}

pub struct Uninitialized {
    pub shape: ThinVec<usize>,
    pub data_type: Maybe<Type>,
    pub layout: Layout,
    pub lazy_init: LazyInit,
}
```

Each variant can be lowered into a concrete HIR canonical buffer/tensor after a layout is decided. We ensure that

- allocations are layout-aware
- layouts across fused Ops are consistent
- temporary or misaligned buffers/tensors are avoided

<a name="fusing_layouts_with_operations_or_operations_with_operations"></a>

## Fusing Layouts/Operations With Operations

If we have the following:

```rust

let a_t = a.T;              // transpose a, stride-swapped layout or copied
let result = a_t.add(b);    // now b must match a_t's layout
```

we will merge these 2 steps into a single loop:

```rust

for i in 0..rows {
    for j in 0..cols {
        result[i][j] = a[j][i] + b[i][j];  // Apply transpose while adding
    }
}
```

The key idea is that we don’t store the transposed tensor,  we apply the logic on the fly.

Or another case:

```rust

let expanded = broadcast(bias, shape_of(x));
let result = x.matmul(expanded);
```

we will merge it into a single loop:

```rust

for i in 0..BATCH {
    for j in 0..FEATURES {
        result[i][j] = x[i][j] * bias[j];
    }
}
```

❗ Note that fusion still suffers performance-wise compared to cache friendly case where  the layout is optimized beforehand for the operation at hand. Nevertheless, fusion is orders of magnitude faster compared to the case where first the layout optimization is performed.

> Without fusion we have:

- First pass: materialize layout change (e.g., transpose), we will be reading from and writing into memory (where the tensor cannot be fully fetched because of its size)
- Second pass: compute on it (e.g., elementwise add)

> Total memory traffic:

- Read A → Write A’
- Read A’ + B → Write C
- 3 memory traversals, possibly all touching RAM

> With Fusion:

- We only read from the original layout once
- Possibly read from other memories as well
  - for broadcasted case, we will not materialise the buffer, it is a single variable
  - for add or matmul, we will have the other tensor optimized

❗ We still may have cache misses (from strided `a[j][i]` where CPU cannot prefetch optimally), but:

- No intermediate allocation
- One pass traversal
- Can prefetch or block more easily
- Memory write-back is reduced

So while fusion doesn’t solve cache layout mismatch, it reduces total memory load/store and improves cache reuse opportunities, especially with loop blocking.

<a name="further_optimizations"></a>

## Further optimizations

Further optimizations with a Blocked memory layout, will include 'cleverly' choosing block sizes to fit in SIMD vector width, effectively tiling the memory access to make it SIMD compatible. Another analysis pass will mark operations as “SIMD candidate” (contiguity + shape check).

With Blocked layout, the CPU can speculatively prefetch next blocks without manual `_mm_prefetch()` since the tiles are contiguously stored. Next tile still can optionally be prefetched at top of loop if L2-miss bottlenecks are found or memory stride isn’t predictable enough.

🔖 Note: When we have a non-contiguous slice of a tile, a temporary buffer will be needed to first store the values in so that they become contiguous (e.g. in a row-major block, the column is not SIMD aligned). Then SIMD the operation that is been fused. (AFAIK, this is how Intel MKL, cuBLAS, and other HPC libraries handle it as well). This also makes compiler transformations predictable.

💧 In short, we fallback to copy-to-buffer + SIMD for layout-divergent reads.

## Pseudo-code

A rough pseudo-code:

```rust

for i in (0..N).step_by(TILE_SIZE) {
    for j in (0..N).step_by(TILE_SIZE) {
        // 1. Prefetch next tile (optional), we should be able to delegate this to CPU since 
        // the memory access pattern is predictable enough, possibly reducing our unsafe code. 
        _mm_prefetch(src[i+TILE_SIZE][j..], _MM_HINT_T0);

        // 2. Copy tile into buffer if strided
        copy_tile_to_buffer(&src, i, j, &mut tile_buf);

        // 3. Apply fused operation (e.g., +bias, scale, relu)
        for t in tile_buf.chunks_exact(8) {
            let v = _mm256_loadu_ps(t.as_ptr());
            let v = _mm256_add_ps(v, bias_vec); // Fused op
            _mm256_storeu_ps(t_out.as_mut_ptr(), v);
        }

        // 4. Write back tile to destination
        copy_tile_from_buffer(&mut dst, i, j, &tile_buf);
    }
}
```

## Indexing

```rust

impl LayoutIndexing for Layout {
    fn indexing(&self, indices: &[usize]) -> usize {}
}
```

We implement a trait `LayoutIndexing` where given an indexing, the layout calculates the corresponding index within the flattened buffer (does not have to be materialized). Without actually changing the layout, being able to 'translate'the indexing, renders runtime kernels kernels layout agnostic.

Transforming this:

```rust

tile[ti][tj] = src[j + tj][i + ti]; // Manual access
```

into this

```rust
let indices = thin_vec![j + tj, i + ti]; // runtime indices
let flat_idx = layout.flatten_indexing(indices);
tile[ti][tj] = buffer[flat_idx];
```

<a name="SpecializedOptimizations" /></a>

## Specialised optimizations

Matrix  multiplication can be further optimized with Strassen or Moosbauer-Pool algorithms reducing the total number of multiplications to perform. Since the buffers are in block layout, recursing into them is cache-friendly and parallelisable.  

🔖 Note: Strassen and Moosbauer-Pool basically eliminates 'unnecessary' multiplication within the matmul by adding more additions to form intermediate terms. There are theoretical limits to this. It is proven that Strassen's algorithm has found the theoretical limit for min. number of multiplications. When hit the known size of matrices, multiplication can directly be performed with the known algorithm.

## Buffers/Tensors with Expressions

Another step to decide is whether to store the expression by itself or as an index to an expression to its corresponding place in the arena. Storing the index has certain advantages such as deduplicating the repeating elements with minimal memory footprint.

Further materialization of buffers will be omitted or defered to the execution where we actually need it to be materialized. For example:

```rust

    let uninit = tensor[huge.complex_method(); [x, y]];
```

By analyzing the control flow, the following can be performed:

- defer the execution of the method `complex_method` if it is provably pure i.e. not mutating and until the point the method execution is defered to, execution result does not change,
- defer the materialization of the tensor i.e. allocating the memory for a `x` x `y` tensor if it is ever needed (we may indeed never need to)
- compute `complex_method` when it will be a parameter to an Op, but only feed the result to the Op rather than the tensor reducing the memory footprint after ensuring that Op can be performed i.e. shape assertions are passed

<a name="further_optimizations"></a>

## Future Extensions

- For NCHW/NHWC layout switches, consider a permutation matrix codegen later
- `#[layout(...)]` and `#[cold]` attributes to guide layout and heat-based optimization
- Region-based fusion (tile regions vs scalar regions)
- Profile-guided layout tuning
