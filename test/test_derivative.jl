using Random
using MetaQCD
using MetaQCD.Utils
using MetaQCD.Measurements: top_charge_deriv!
using Test

function test_derivative(
    ; backend=CPU,
    GA=WilsonGaugeAction,
    numprocs_cart=(1, 1, 1, 1),
    halo_width=1,
    N=4
)
    Random.seed!(123)
    mpi_amroot() && println("Gauge and Clover derivative test")
    @assert N in (4, 16)

    relerrors = Matrix{Float64}(undef, 8, 4)

    @testset "Gauge derivative" begin
        NX = NY = NZ = NT = N
        Ucpu = Gaugefield{CPU,Float64,GA,12}(
            NX, NY, NZ, NT, 6.0; numprocs_cart, halo_width
        )

        filename = if numprocs_cart != (1, 1, 1, 1)
            pkgdir(MetaQCD, "test", NX==4 ? "testconf_mpi" : "testconf_16_mpi")
        else
            pkgdir(MetaQCD, "test", NX==4 ? "testconf.txt" : "testconf_16.txt")
        end

        load_field!(BridgeFormat(), Ucpu, filename)

        if backend !== CPU
            U = MetaQCD.convert_field(backend, Ucpu)
        else
            U = Ucpu
        end

        # gaction_old = calc_gauge_action(U)
        # topcharge_old = top_charge(U)

        smearing = StoutSmearing(U; numlayers=5, rho=0.12)

        staples = Colorfield(U)
        fieldstrength = Tensorfield(U)
        temp_force = Colorfield(U)
        dSdU = Colorfield(U)
        dSdU_smeared = Colorfield(U)
        dQdU = Colorfield(U)
        dQdU_smeared = Colorfield(U)

        coord = (2, 3, 1, 2)
        site = SiteCoords(coord...)
        owns_link = site in eachindex(U)
        comm = U.topology.comm_cart
        @test mpi_allreduce(Int(owns_link), +, comm) == 1
        μ = 3
        ΔH = 0.00001

        calc_dSdU_bare!(dSdU, staples, U, nothing, NoSmearing())
        calc_dSdU_bare!(dSdU_smeared, staples, U, temp_force, smearing)
        top_charge_deriv_bare!(Clover(), dQdU, fieldstrength, U, nothing, NoSmearing())
        top_charge_deriv_bare!(Clover(), dQdU_smeared, fieldstrength, U, temp_force, smearing)

        for group_direction in 1:8
            # Unsmeared
            Ufwdcpu = deepcopy(Ucpu)
            if site in eachindex(Ucpu)
                Ufwdcpu[μ, site] = expλ(group_direction, ΔH) * Ufwdcpu[μ, site]
            end
            Ufwd = convert_field(backend, Ufwdcpu)
            gaction_new_fwd = calc_gauge_action(Ufwd)
            topcharge_new_fwd = top_charge(Clover(), Ufwd)

            Ubwdcpu = deepcopy(Ucpu)
            if site in eachindex(Ucpu)
                Ubwdcpu[μ, site] = expλ(group_direction, -ΔH) * Ubwdcpu[μ, site]
            end
            Ubwd = convert_field(backend, Ubwdcpu)
            gaction_new_bwd = calc_gauge_action(Ubwd)
            topcharge_new_bwd = top_charge(Clover(), Ubwd)

            # Smeared
            calc_smearedU!(smearing, Ufwd)
            gaction_new_fwd_smeared = calc_gauge_action(smearing.Usmeared_multi[end])
            topcharge_new_fwd_smeared = top_charge(Clover(), smearing.Usmeared_multi[end])

            calc_smearedU!(smearing, Ubwd)
            gaction_new_bwd_smeared = calc_gauge_action(smearing.Usmeared_multi[end])
            topcharge_new_bwd_smeared = top_charge(Clover(), smearing.Usmeared_multi[end])

            generator = im * λ[group_direction]
            local_projections = if owns_link
                [real(multr(generator, force[μ, site]))
                 for force in (dSdU, dSdU_smeared, dQdU, dQdU_smeared)]
            else
                zeros(4)
            end
            projections = mpi_allreduce(local_projections, +, comm)
            differences = (
                (gaction_new_fwd - gaction_new_bwd) / 2ΔH,
                (gaction_new_fwd_smeared - gaction_new_bwd_smeared) / 2ΔH,
                (topcharge_new_fwd - topcharge_new_bwd) / 2ΔH,
                (topcharge_new_fwd_smeared - topcharge_new_bwd_smeared) / 2ΔH,
            )

            for (i, label) in enumerate(("gauge", "smeared gauge", "Clover", "smeared Clover"))
                fd, force = differences[i], projections[i]
                relerrors[group_direction, i] = (fd - force) / fd
                if mpi_amroot()
                    @testset "$label, generator $group_direction" begin
                        @test isapprox(fd, force; rtol=1e-4, atol=1e-8)
                    end
                end
            end
        end
    end

    mpi_barrier()
    return relerrors
end

function top_charge_deriv_bare!(kind_of_charge, dU, F, U, temp_force, smearing)
    if isnothing(temp_force)
        top_charge_deriv!(dU, F, U, kind_of_charge)
    else
        calc_smearedU!(smearing, U)
        fully_smeared_U = smearing.Usmeared_multi[end]
        top_charge_deriv!(dU, F, fully_smeared_U, kind_of_charge)
        stout_backprop!(dU, temp_force, smearing)
    end

    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    include("run_derivative_test.jl")
    run_derivative_test(test_derivative)
end
