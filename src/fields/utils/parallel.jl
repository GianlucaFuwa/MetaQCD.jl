const HIDE_COMMS = Val(@load_preference("MPI_HIDE_COMMUNICATION", false))
const TUNE_KERNELS = Val(@load_preference("TUNE_KERNELS", false))

const KERNEL_CACHE = Dict{Tuple,Int64}() # (launch kind, function, precision, iterator type) => block size
const MAX_SHMEM = Base.RefValue{Int64}(0)

function groupreduce end    #
function threadidx end      #
function groupidx end       # These functions need to be overwritten in the extension
function groupdim end       # file of the GPU backends
function griddim end        #
function SharedMemory end   #

# From KernelAbstractions.jl
macro localmem(T, dims)
    id = gensym("static_shmem")
    return quote
        $SharedMemory($(esc(T)), Val($(esc(dims))), Val($(QuoteNode(id))))
    end
end

function parallelfor(
    f, # Kernel function (usually anonymous functions defined with "do" block)
    itr,
    ::Type{B}, # backend
    ::Val{M}, # whether field is mpi-distributed
    to_validate::Tuple,
    invalidated::Tuple,
    captured::Tuple;
    block_size=min(256, length(itr)),
    do_edges::Val{E}=Val(false),
    stream=default_stream(B())
) where {B,M,E}
    return parallelfor(
        f, itr, B, Val(M), HIDE_COMMS, to_validate, invalidated, captured;
        block_size, do_edges, stream
    )
end

function parallelfor(
    f,
    itr,
    ::Type{B},
    ::Val{M},
    ::Val{hide},
    to_validate::Tuple,
    invalidated::Tuple,
    captured::Tuple;
    block_size=min(256, length(itr)),
    do_edges::Val{E}=Val(false),
    stream=default_stream(B())
) where {B,M,hide,E}
    if M && (hide && B!=CPU) && length(to_validate) > 0 &&
        any(u -> !halo_is_valid(u, do_edges), to_validate) &&
        can_overlap_halo(itr, to_validate, do_edges)

        hw, idx = findmax(
            u -> halo_is_valid(u, do_edges) ? 0 : get_halo_width(u), to_validate
        )
        inner_bulk = shrink_bulk(itr, hw, to_validate[1].topology.numprocs_cart)
        compute_stream = get_stream(B(), 1)
        first_invalid = findfirst(u -> !halo_is_valid(u, do_edges), to_validate)
        event = halo_plan(to_validate[first_invalid], do_edges).done_event
        record_stream_event!(B(), event, stream)
        wait_stream_event!(B(), compute_stream, event)
        _parallelfor(
            f, captured, inner_bulk, B, min(block_size, 256); stream=compute_stream
        )

        plans = begin_halo_update!(
            to_validate; do_edges, stream, destination=compute_stream
        )
        # All disjoint boundary slabs share a launch and the same GPU queue.
        borders = kernel_border_iterators(itr, to_validate[idx].topology.border_iterators)
        _parallelfor(f, captured, borders, B, min(block_size, 256); stream=compute_stream)
        record_stream_event!(B(), event, compute_stream)
        wait_stream_event!(B(), stream, event)
        # MPI reads only packed buffers; boundary computation can run while
        # outstanding sends complete, before those buffers are reused.
        finish_halo_sends!(plans)
    elseif M && length(to_validate)>0 && any(u -> !halo_is_valid(u, do_edges), to_validate)
        update_halo!(to_validate; do_edges, stream)
        _parallelfor(f, captured, itr, B, block_size; stream)
    else
        _parallelfor(f, captured, itr, B, block_size; stream)
    end

    invalidate_halo!.(invalidated)
    return nothing
end

@inline can_overlap_halo(itr, fields, edges) = false
@inline function can_overlap_halo(itr::CartesianIndices, fields, edges)
    # Topology border iterators cover the full bulk, not arbitrary subdomains
    # (for example the even half of a checkerboard field).
    ndims(itr) in (4, 5) || return false
    sites = itr.indices[1:4]
    parts = fields[1].topology.numprocs_cart
    all(fields) do u
        halo_is_valid(u, edges) ||
            (u.topology.bulk_sites.indices == sites && u.topology.numprocs_cart == parts)
    end || return false
    hw = maximum(u -> halo_is_valid(u, edges) ? 0 : get_halo_width(u), fields)
    return all(d -> parts[d] == 1 || length(sites[d]) > 2hw, 1:4)
end

# GPU gauge/tensor kernels carry the direction as the last iterator dimension.
@inline kernel_border_iterators(::CartesianIndices{4}, borders) = borders
@inline function kernel_border_iterators(itr::CartesianIndices{5}, borders)
    return map(b -> CartesianIndices((b.indices..., itr.indices[5])), borders)
end

function _parallelfor(f, captured, itr, ::Type{CPU}, ::Int; kwargs...)
    @batch for i in eachindex(IndexLinear(), itr)
        @inbounds site = itr[i]
        @inline f(site, captured)
    end

    return nothing
end

function _parallelfor(f, captured, itrs::Tuple, ::Type{CPU}, ::Int; kwargs...)
    for itr in itrs
        @batch for i in eachindex(IndexLinear(), itr)
            @inbounds site = itr[i]
            @inline f(site, captured)
        end
    end

    return nothing
end

function _parallelfor(
    f,
    captured,
    itr,
    ::Type{backend},
    block_size::Int=min(256, length(itr));
    stream=default_stream(backend()),
) where {backend}
    itr_tup = itr isa Tuple ? itr : (itr,)
    all(isempty, itr_tup) && return nothing
    @assert block_size > 0
    launch_foreachindex_global!(backend(), f, captured, itr_tup, block_size, stream)
    return nothing
end

"""
    launch_foreachindex_global!(
        backend, f, captured, itr::Tuple, groupsize, stream=default_stream(backend)
    )
Call the kernel function `f` with captured input arguments `captured` on `backend`
using the queue `stream` on each index of the iterators `itr`.
`itr` has to be a tuple of iterable objects that specify the indices or sites at which the
kernel is to be called.

The API calls for each backend are defined in their respective extension files under the 
directory ../ext/
"""
function launch_foreachindex_global! end

# KERNEL:
@inline function _foreachindex_global!(f, captured, itr)
    i = threadidx().x + (groupidx().x - Int32(1)) * groupdim().x

    if i <= length(itr)
        #= @inbounds =# site = itr[i]
        @inline f(site, captured)
    end

    return nothing
end

@inline function _foreachindex_global!(f, captured, itr...)
    ithread = threadidx().x + (groupidx().x - Int32(1)) * groupdim().x
    itr_lengths = length.(itr)

    if ithread <= sum(itr_lengths)
        iitr, i = get_iterator_index(ithread, itr_lengths)
        #= @inbounds =# site = itr[iitr][i]
        @inline f(site, captured)
    end

    return nothing
end

@inline function _foreachindex_fused!(f, captured, itrs::Tuple)
    _foreachindex_global!(f, captured, itrs...)
    return nothing
end

function parallelfor_sum(
    f,
    itr,
    init,
    ::Type{B},
    ::Val{M},
    to_validate::Tuple,
    invalidated::Tuple,
    captured::Tuple;
    block_size=min(256, length(itr)),
    do_edges::Val{E}=Val(false),
    stream=default_stream(B())
) where {B,M,E}
    return parallelfor_sum(
        f, itr, init, B, Val(M), HIDE_COMMS, to_validate, invalidated, captured;
        block_size, do_edges, stream
    )
end

function parallelfor_sum(
    f,
    itr,
    init,
    ::Type{B},
    ::Val{M},
    ::Val{hide},
    to_validate::Tuple,
    invalidated::Tuple,
    captured::Tuple;
    block_size=min(256, length(itr)),
    do_edges::Val{E}=Val(false),
    stream=default_stream(B())
) where {B,M,hide,E}
    if M &&
        (hide && B != CPU) &&
        length(to_validate) > 0 &&
        any(u -> !halo_is_valid(u, do_edges), to_validate) &&
        can_overlap_halo(itr, to_validate, do_edges)

        # inner work
        hw, idx = findmax(
            u -> halo_is_valid(u, do_edges) ? 0 : get_halo_width(u), to_validate
        )
        inner_bulk = shrink_bulk(itr, hw, to_validate[1].topology.numprocs_cart)
        new_block_size = min(block_size, min(256, length(inner_bulk)))
        result = _parallelfor_sum(f, captured, inner_bulk, init, B, new_block_size; stream)

        start_halo_update!(to_validate; do_edges, stream)

        # outer work
        border_iterators = kernel_border_iterators(
            itr, to_validate[idx].topology.border_iterators
        )
        # Reduce every boundary exactly once, sharing one scratch vector and one
        # final device-to-host reduction across all boundary slabs.
        result += _parallelfor_sum(
            f, captured, border_iterators, init, B, block_size; stream
        )
    elseif M && length(to_validate)>0 && any(u -> !halo_is_valid(u, do_edges), to_validate)
        update_halo!(to_validate; do_edges, stream)
        result = _parallelfor_sum(f, captured, itr, init, B, block_size; stream)
    else
        result = _parallelfor_sum(f, captured, itr, init, B, block_size; stream)
    end

    invalidate_halo!.(invalidated)
    return result
end

function _parallelfor_sum(f, captured, itr, init, ::Type{CPU}, ::Int; kwargs...)
    result = init

    @batch reduction = (+, result) for i in eachindex(IndexLinear(), itr)
        @inbounds site = itr[i]
        result += @inline f(init, site, captured)
    end

    return result
end

function _parallelfor_sum(f, captured, itrs::Tuple, init, ::Type{CPU}, ::Int; kwargs...)
    result = init

    for itr in itrs
        @batch reduction = (+, result) for i in eachindex(IndexLinear(), itr)
            @inbounds site = itr[i]
            result += @inline f(init, site, captured)
        end
    end

    return result
end

function _parallelfor_sum(
    f,
    captured,
    itr,
    init,
    ::Type{backend},
    block_size::Int=min(256, length(itr));
    stream=default_stream(backend()),
) where {backend}
    itr_tup = itr isa Tuple ? itr : (itr,)
    all(isempty, itr_tup) && return init
    @assert block_size > 0
    result = launch_foreachindex_reduce_global!(
        backend(), init, +, f, captured, itr_tup, block_size, stream
    )
    return result
end

function launch_foreachindex_reduce_global! end

# KERNEL:
@inline function _foreachindex_reduce_global!(out, init, op, f, captured, itr)
    iblock = groupidx().x
    ithread = threadidx().x
    i = ithread + (iblock - Int32(1)) * groupdim().x

    if i <= length(itr)
        out_i = @inline f(init, itr[i], captured)
    else
        out_i = init
    end

    out_group = groupreduce(op, out_i, init)

    # We need the size of the grid here, in case we are launching the same kernel over
    # multiple iterators, since we still only use one out vector
    if ithread == 1
        #= @inbounds =# out[iblock] = op(out_group, out[iblock])
    end

    return nothing
end

@inline function _foreachindex_reduce_global!(out, init, op, f, captured, itr...)
    iblock = groupidx().x
    ithread = threadidx().x
    i = ithread + (iblock - Int32(1)) * groupdim().x
    itr_lengths = length.(itr)

    if i <= sum(itr_lengths)
        iitr, local_index = get_iterator_index(i, itr_lengths)
        out_i = @inline f(init, itr[iitr][local_index], captured)
    else
        out_i = init
    end

    out_group = groupreduce(op, out_i, init)

    # We need the size of the grid here, in case we are launching the same kernel over
    # multiple iterators, since we still only use one out vector
    if ithread == 1
        #= @inbounds =# out[iblock] = op(out_group, out[iblock])
    end

    return nothing
end

@inline function _foreachindex_reduce_fused!(out, init, op, f, captured, itrs::Tuple)
    _foreachindex_reduce_global!(out, init, op, f, captured, itrs...)
    return nothing
end

function parallelfor_max(
    f, itr, init, ::Type{backend}, captured::Tuple, block_size::Int=min(256, length(itr))
) where {backend}
    if backend == CPU
        result = init

        @batch reduction = (max, result) for i in eachindex(IndexLinear(), itr)
            @inbounds site = itr[i]
            res = @inline f(init, site, captured)
            result = max(result, res)
        end

        return result
    else
        return launch_foreachindex_reduce_global!(
            backend(), init, max, f, captured, (itr,), block_size
        )
    end
end

@inline function get_iterator_index(ithread, itr_lengths)
    cumsums = (0, cumsum(itr_lengths)...)

    for i in 1:(length(itr_lengths))
        if ithread <= cumsums[i+1]
            iter_idx = i
            local_index = ithread - cumsums[i]
            return iter_idx, local_index
        end
    end

    throw(AssertionError("Out of Index in get_iterator_index"))
    return 0, 0
end
