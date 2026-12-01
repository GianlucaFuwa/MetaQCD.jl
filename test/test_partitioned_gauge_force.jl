using MetaQCD
using MetaQCD.Utils: expλ, mpi_amroot
using Random
using Test

# Compare every local force link, including intersections of two partition faces,
# against the same nonuniform periodic field with no decomposition.
function test_partitioned_gauge_force(backend)
    dims = (10, 10, 10, 4)
    params = (dims..., 4.1479)
    reference = Gaugefield{CPU,Float32,SymanzikTreeGaugeAction,12}(params...)
    local_cpu = Gaugefield{CPU,Float32,SymanzikTreeGaugeAction,12}(
        params...; numprocs_cart=(2, 2, 1, 1), halo_width=2
    )
    rng = Xoshiro(37)
    for site in eachindex(reference), μ in 1:4
        link = expλ(rand(rng, 1:8), randn(rng))
        reference[μ, site] = link
        if site in eachindex(local_cpu)
            local_cpu[μ, site] = link
        end
    end

    U = MetaQCD.convert_field(backend, local_cpu)
    force = Colorfield(U)
    reference_force = Colorfield(reference)
    # Evaluate the force first: measuring the action would populate the corners.
    calc_dSdU_bare!(force, Colorfield(U), U, nothing, NoSmearing())
    calc_dSdU_bare!(reference_force, Colorfield(reference), reference, nothing, NoSmearing())
    result = MetaQCD.convert_field(CPU, force)
    max_error = maximum(maximum(abs, result[μ, site] - reference_force[μ, site])
                        for site in eachindex(result) for μ in 1:4)
    @test max_error < 1e-5

    # Exercise the split boundary reduction when communication hiding is enabled.
    MetaQCD.Fields.invalidate_halo!(U)
    action = calc_gauge_action(U)
    if mpi_amroot()
        @test action ≈ calc_gauge_action(reference) rtol=1e-5
    end
end
