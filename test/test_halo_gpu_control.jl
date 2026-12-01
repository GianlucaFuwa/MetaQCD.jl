using MetaQCD.Utils

module HaloControlTests
using MetaQCD
using MetaQCD.Utils
using SIMD: Vec
using StaticArrays: SArray
using Test
import MetaQCD.Fields as F

payload(::Type{Vec{N,T}}, n) where {N,T} = Vec(ntuple(i -> T(n + i), Val(N)))
payload(::Type{A}, n) where {S,T,N,L,A<:SArray{S,T,N,L}} =
    A(ntuple(i -> T(n + i), Val(L)))

function check_halo(u, epoch, mode; check_only=false)
    field = F.halo_storage_field(u)
    mapping = F.halo_storage_map(u)
    topo = field.topology
    storage = parent(field.U)
    expected = fill(zero(eltype(storage)), length(storage))
    dims = topo.global_dims
    global_sites = LinearIndices(dims)

    for site in topo.bulk_sites_padded
        outside = count(d -> site[d] ∉ topo.bulk_sites.indices[d], 1:4)
        outside <= mode || continue
        global_site = CartesianIndex(mod1.(Tuple(site), dims))
        site_id = global_sites[global_site]
        single_site = CartesianIndices(map(x -> x:x, Tuple(site)))
        for (slot, index) in enumerate(F.add_all_indices(field, single_site))
            i = F.halo_storage_index(field, index, mapping)
            expected[i] = payload(eltype(storage), epoch * 10^6 + 64site_id + slot)
        end
    end

    if check_only
        # SIMD equality returns a vector of lane comparisons.
        matches = reinterpret(UInt8, vec(Array(storage))) == reinterpret(UInt8, expected)
        @test matches
    else
        copyto!(storage, 1, expected, 1, length(expected))
        F.invalidate_halo!(u)
    end
end

function test_halo(; backend=CPU, numprocs_cart)
    parts = numprocs_cart
    prod(parts) == 1 && return
    dims = (6, 6, 6, 8) .* parts
    @testset "Halo exchange and directional reduction ($backend, $parts)" begin
        U = Gaugefield{backend,Float64,WilsonGaugeAction,12}(
            dims..., 6.0; numprocs_cart=parts, halo_width=2
        )
        Fμν = Tensorfield(U; halo_width=1)
        ϕ = F.even_odd(Spinorfield(U))
        fields = (U, Fμν, ϕ)

        for epoch in 1:2
            for u in fields
                check_halo(u, epoch, 0)
            end
            F.update_halo!(fields; do_edges=Val(false))
            for u in fields
                @test F.halo_is_valid(u, Val(false))
                @test !F.halo_is_valid(u, Val(true))
                check_halo(u, epoch, 1; check_only=true)
            end

            F.update_halo!(fields; do_edges=Val(true))
            for u in fields
                @test F.halo_is_valid(u, Val(true))
                check_halo(u, epoch, 4; check_only=true)
            end
        end

        # A nonuniform five-dimensional sum exposes duplicated or missing slabs.
        # Run on a non-default stream and use enough sites for several GPU blocks.
        stream = F.get_stream(backend(), 1)
        itr = F.allindices(U)
        F.invalidate_halo!(U)
        result = F.parallelfor_sum(
            itr, 0.0, backend, Val(true), Val(true), (U,), (), (U,);
            do_edges=Val(true), block_size=64, stream,
        ) do _, index, (U,)
            real(U[index][1, 1])
        end
        expected = 0.0
        global_sites = LinearIndices(dims)
        for site in eachindex(U), μ in 1:4
            site_id = global_sites[site]
            # Each raw link contains one SMatrix on CPU and three Vecs on GPU.
            slot = backend == CPU ? μ : 3(μ - 1) + 1
            expected += 2 * 10^6 + 64site_id + slot + 1
        end
        @test result == expected
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    include("run_derivative_test.jl")
    run_derivative_test(HaloControlTests.test_halo)
else
    n = mpi_size()
    test_parts = n == 4 ? (2, 2, 1, 1) : (1, 1, 1, n)
    HaloControlTests.test_halo(; numprocs_cart=test_parts)
end
