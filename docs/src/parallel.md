# Parallelization

This document explains how to use parallelization features in MetaQCD, including both single-node and distributed computing capabilities.

## Overview

All parallelization is handled through two main functions:
- `parallelfor` - For general parallel operations
- `parallelfor_sum` - For parallel reductions

Both functions are located in [`src/fields/utils/parallel.jl`](../../src/fields/utils/parallel.jl).

## Core Functions

### `parallelfor`

The main parallelization function with the following signature:

```julia
function parallelfor(
    f,                    # Kernel function to parallelize
    itr,                  # Iterator over lattice indices
    ::Type{B},            # Backend type (CPU/GPU)
    ::Val{M},             # MPI distribution flag (compile-time)
    to_validate::Tuple,   # Fields requiring halo validation before execution
    invalidated::Tuple,   # Fields whose halos become invalid after execution
    captured::Tuple;      # Fields captured by kernel f
    block_size=min(256, length(itr)),  # GPU block size (optional)
    do_edges=Val(false),  # Whether the edges and corners need to be respected in the halo exchange
    stream=default_stream(B())  # Which GPU stream to launch the kernel on
) where {B,M}
```

### Parameters

- **`f`**: The kernel function that will be executed in parallel
- **`itr`**: The space of lattice indices to iterate over
- **`B`**: Backend type, automatically embedded in parsed fields at compile time
- **`M`**: Boolean flag (wrapped in `Val`) indicating MPI distribution status
- **`to_validate`**: Tuple of fields whose halos must be validated before kernel execution
- **`invalidated`**: Tuple of fields whose halos become invalid after kernel execution
- **`captured`**: Fields that the kernel function `f` will access

## Backend Support

### CPU (Multithreading)
- Uses [Polyester.jl](https://github.com/JuliaSIMD/Polyester.jl)'s `@batch` macro
- Automatically handles thread distribution

### GPU Support
- Implemented via Julia extensions (loaded only when GPU packages are available)
- Key functions: `launch_foreachindex_global!` and `launch_foreachindex_reduce_global!`
- See [CUDA example](../../ext/MetaCUDAExt.jl) for implementation details

### Halo Exchange Optimization

Distributed fields track face validity and edge/corner validity. A face exchange
can satisfy nearest-neighbor kernels such as staggered hopping. Gauge staples, Clover
field strength, and stout smearing require `do_edges=Val(true)`. A write to the field's
bulk invalidates both kinds of halos. For kernel writes, list the output field in
`invalidated`. For direct writes, call `invalidate_halo!` on every rank before using
the field in another distributed stencil. Fields with a legacy single validity flag
cache full exchanges and repeat face-only exchanges.

The Clover force reads neighboring gauge links and field-strength tensors. Its
kernel validates both inputs with edges enabled and invalidates the force field
after writing it.

## Communication Hiding

Set `MPI_HIDE_COMMUNICATION` in `LocalPreferences.toml` before loading MetaQCD.

```toml
[MetaQCD]
MPI_HIDE_COMMUNICATION = true
```

With this option, `parallelfor` launches the interior on a separate GPU stream while
MPI exchanges halos. The remaining sites are covered by disjoint boundary slabs.
The interior removes a band of the widest invalid halo in each partitioned lattice
dimension. A five-dimensional GPU iterator uses `(x, y, z, t, direction)` and keeps
the direction range intact. Thin partitions and subdomain iterators
use the full kernel after exchange. The GPU sum path uses the same interior and
boundary decomposition. Its fused ROCm boundary reduction indexes sites using
both the block and lane index and performs scratch initialization, kernel launches,
and the final reduction on the selected stream.

### Kernel Tuning

Enable automatic kernel tuning in `LocalPreferences.toml`:

```toml
[MetaQCD]
TUNE_KERNELS = true
```

The tuning system uses built-in occupancy checkers from CUDA and ROCm to optimize performance beyond the default block size of 256.

## Usage Examples

### Parallel Reduction Example

```julia
function plaquette_trace_sum(U::Gaugefield{B,T,M}) where {B,T,M}
    P = parallelfor_sum(eachindex(U), 0.0, B, Val(M), (U,), (), (U,)) do pₙ, site, (U,)
        for μ in 1:3
            for ν in (μ+1):4
                pₙ += real(tr(plaquette(U, μ, ν, site)))
            end
        end
        return pₙ  # Must return reduction variable
    end
    return distributed_reduce(P, +, U)  # Reduce across all MPI ranks
end
```

**Note**: For reductions with `parallelfor_sum`, include an initial value (`0.0` in this example) after the iterator.

### Parallel Field Copy Example

```julia
function Base.copy!(a::AbstractField{B,T,M}, b::AbstractField{B,T,M}) where {B,T,M}
    parallelfor(allindices(a, b), B, Val(M), (), (a,), (a, b)) do μsite, (a, b)
        a[μsite] = b[μsite]
    end
    return nothing
end
```

### Understanding the `do` Syntax

Julia's `do` syntax creates an anonymous function as the first argument:
- The code inside the `do` block becomes the kernel function `f`
- Arguments after `do` (like `pₙ, site, (U,)`) are the function parameters
- For reductions, the reduction variable must be the return value

## MPI Distributed Computing

### Domain Decomposition

Fields are distributed across MPI processes using a 4D tuple `numprocs_cart` that specifies the number of processes per spatial dimension.

### Topology Management

All topology information is stored in a [`FieldTopology`](../../src/fields/distributed/topology.jl) object, including:
- Halo width specifications
- Global and local dimensions/volumes

### Halo Implementation

The field stores its bulk and ghosts in an offset-indexed array. Stencils use global
lattice coordinates, with padded coordinates at the boundary of each partition.
Ghosts are exchanged only on partitioned axes.

### Halo Exchange Strategy

- Face-only exchange packs the two bulk faces of each partitioned axis and transfers
  them in one phase. The ranges transverse to each face are restricted to the bulk.
- Full exchange processes partitioned axes in x, y, z, t order. Each slab extends into
  halos from earlier axes, so unpacking one axis must finish before the next axis packs
  its slabs. The two sides use distinct MPI tags, including when both neighbors are
  the same rank.
- The exchange plan uses each field's storage layout for both packing and unpacking.
  The MPI count covers the actual slab, including its stored components. An even–odd
  spinor maps physical sites into its checkerboard storage on both ends and transfers
  each stored component unchanged.
- The pack stream waits for the caller's prior work. The host waits for packing before
  posting MPI requests. With `MPI_IS_GPUAWARE = false`, only the active buffer
  prefixes are copied through host memory. Once a receive completes, the fill stream
  writes the ghost sites. Stream events order any dependent pack and boundary work
  after the fill. The public `update_halo!` waits for both sends and fills before
  returning.

### ROCm Regression Checks

From the repository root, precompile once before launching MPI:

```sh
julia --project -e 'using AMDGPU; using MetaQCD'
```

Use the launcher configured for MPI.jl. For example, with `mpiexecjl` on the path:

```sh
mpiexecjl --project -n 4 julia test/test_halo_gpu_control.jl rocm 2,2,1,1
mpiexecjl --project -n 4 julia test/test_derivative.jl rocm 2,2,1,1
mpiexecjl --project -n 4 julia test/test_fderivative.jl rocm 2,2,1,1
```

Repeat with `1,1,1,4` for a time-only split. The halo check compares raw values
across the entire padded region after consecutive face and corner exchanges. It also
checks a multi-block directional reduction. The derivative tests compare the owning
rank's force projection with a global central finite difference for all eight SU(3)
generators, with and without stout smearing. To exercise host staging or the
communication-hiding preference in the derivative tests, set `MPI_IS_GPUAWARE` or
`MPI_HIDE_COMMUNICATION` in `LocalPreferences.toml` and repeat precompilation.
