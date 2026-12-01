@inline function distributed_reduce(var, op, u::AbstractField)
    return mpi_allreduce(var, op, u.topology.comm_cart)
end

@inline function shrink_bulk_tup(bulk, stencil_radius)
    new_ranges = ntuple(Val(4)) do i
        irange = bulk.indices[i]
        new_first = first(irange) + stencil_radius[1]
        new_last = last(irange) - stencil_radius[1]
        @assert new_first <= new_last
        range(new_first, new_last)
    end

    return CartesianIndices(new_ranges)
end

@inline function shrink_bulk(
    bulk::CartesianIndices{4}, stencil_radius, numprocs_cart=(2, 2, 2, 2)
)
    new_ranges = ntuple(Val(4)) do i
        irange = bulk.indices[i]
        width = stencil_radius * (numprocs_cart[i] > 1)
        (first(irange) + width):(last(irange) - width)
    end

    return CartesianIndices(new_ranges)
end

@inline function shrink_bulk(
    bulk::CartesianIndices{5}, stencil_radius, numprocs_cart=(2, 2, 2, 2)
)
    sites = shrink_bulk(CartesianIndices(bulk.indices[1:4]), stencil_radius, numprocs_cart)
    return CartesianIndices((sites.indices..., bulk.indices[5]))
end

function next_div32(n::Integer)
    return ((n ÷ 32) + 1) * 32
end
