using MetaQCD
using MetaQCD.Utils
# using Aqua
using Random
using Test
using Polyester

include("./test_fermion_field_cache.jl")
include("./test_io.jl")
include("./test_checkpoint.jl")
include("./test_meas.jl")
include("./test_derivative.jl")
include("./test_partitioned_gauge_force.jl")
include("./test_fderivative.jl")
include("./test_update.jl")
include("./test_gflow.jl")
include("./test_clinalg.jl")
# include("test_reversibility.jl")

function runtests(; backend=CPU, numprocs_cart=(1, 1, 1, 1))
    # FIXME: partioning on CPU deadlocks
    backend == CPU && prod(numprocs_cart) > 1 && return nothing

    @testset verbose = true "$backend Tests" begin
        mpi_size() != 1 && @level1("\nMPI Tests...")

        # INFO: Cant partition in time dimension if we want to measure polyakov loop
        if mpi_size() == 1
            test_measurements(; backend)
        elseif mpi_size() == 2
            test_measurements(; backend, numprocs_cart=(1, 1, 2, 1), halo_width=2)
        elseif mpi_size() == 4
            test_partitioned_gauge_force(backend)
            test_measurements(; backend, numprocs_cart=(1, 2, 2, 1), halo_width=2)
        elseif mpi_size() == 8
            test_measurements(; backend, numprocs_cart=(2, 2, 2, 1), halo_width=2)
        else
            error("mpi_size has to be 1, 2, 4 or 8 in tests")
        end

        N = mpi_size() == 1 ? 4 : 16
        # gauge derivative
        test_derivative(; backend, numprocs_cart, halo_width=2, N)

        # staggered derivative
        test_fderivative(; 
            backend,
            numprocs_cart,
            halo_width=1,
            dirac="staggered",
            mass=0.01,
            single_flavor=true,
            N
        )

        # staggered-hoelbling1234 derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=2,
            dirac="staggered_h1234",
            mass=0.01,
            single_flavor=true,
            N
        )

        # staggered-hoelbling1342 derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=2,
            dirac="staggered_h1342",
            mass=0.01,
            single_flavor=true,
            N
        )

        # wilson derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=1,
            dirac="wilson",
            mass=0.01,
            single_flavor=true,
            csw=0,
            N
        )

        # wilson-clover derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=2, # INFO: Halo width has to be 2 here
            dirac="wilson",
            mass=0.01,
            single_flavor=true,
            csw=1.78,
            N
        )

        # staggered eo-pre derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=1,
            dirac="staggered",
            mass=0.01,
            single_flavor=true,
            eoprec=true,
            N
        )

        # wilson eo-pre derivative
        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=1,
            dirac="wilson",
            mass=0.01,
            single_flavor=false,
            eoprec=true,
            csw=0,
            N
        )

        test_fderivative(;
            backend,
            numprocs_cart,
            halo_width=2, # INFO: Halo width has to be 2 here
            dirac="wilson",
            mass=0.01,
            single_flavor=false,
            eoprec=true,
            csw=1.78,
            N
        )

        test_gradflow(; backend, numprocs_cart, halo_width=1)

        if mpi_size() == 1 # INFO: Local updates only without distributed fields
            test_update(backend; update_method="heatbath")
            # test_update(backend; update_method="metropolis", gaction=IwasakiGaugeAction)
        end

        test_update(backend; update_method="hmc", hmc_integrator="Leapfrog", numprocs_cart)
        test_update(backend; update_method="hmc", hmc_integrator="OMF2", numprocs_cart)
        test_update(backend; update_method="hmc", hmc_integrator="OMF4", numprocs_cart)

        # Run a short simulation as final test (doesnt work on github actions)
        @testset "simulation" begin
            ext = backend == CPU ? "" : "_gpu"
            if mpi_size() == 1 # INFO: Local updates only without distributed fields
                run_sim(joinpath(pkgdir(MetaQCD, "test", "parameters_test$ext.toml")))
            elseif mpi_size() == 2
                run_sim(joinpath(pkgdir(MetaQCD, "test", "parameters_test_mpi$ext.toml")))
            end
            @test true
        end
    end
end

sout = mpi_amroot() ? stdout : devnull
redirect_stdout(sout) do
    if mpi_size() == 1
        @testset "Linear Algebra Tests" begin
            test_cdot()
            test_ckron()
            test_cmvmul()
            # test_spin_color() # FIXME: Fix these tests
            test_cmatmul()
        end

        @testset "IO Tests" begin
            test_io()
            # test_checkpoint()
        end
    end

    runtests(; numprocs_cart=(1, 1, 1, mpi_size()))
end

# using AMDGPU
# using AMDGPU: @allowscalar
# using CUDA
# using CUDA: allowscalar
# @allowscalar runtests(; backend=ROCBackend, numprocs_cart=(1, 1, 1, mpi_size()))

# if mpi_amroot() && mpi_size() == 1
#     if VERSION >= v"1.9"
#         Aqua.test_all(MetaQCD; stale_deps=false, ambiguities=false)
#     end
# end

if mpi_size() == 1
    cmd = Base.julia_cmd()
    path = joinpath(@__DIR__, "runtests.jl")
    run(`$(Utils.MPI.mpiexec()) -n 2 $(cmd) --project --startup-file=no $(path)`)
end
