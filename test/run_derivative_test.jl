if get(ARGS, 1, "cpu") == "rocm"
    import AMDGPU
elseif get(ARGS, 1, "cpu") == "cuda"
    import CUDA
end

function run_derivative_test(test; kwargs...)
    backend_name = get(ARGS, 1, "cpu")
    parts = length(ARGS) >= 2 ? Tuple(parse.(Int, split(ARGS[2], ','))) : (1, 1, 1, mpi_size())
    @assert length(parts) == 4 && all(>(0), parts) && prod(parts) == mpi_size()
    if backend_name == "rocm"
        AMDGPU.allowscalar() do
            test(; backend=AMDGPU.ROCBackend, numprocs_cart=parts, kwargs...)
        end
    elseif backend_name == "cuda"
        CUDA.allowscalar() do
            test(; backend=CUDA.CUDABackend, numprocs_cart=parts, kwargs...)
        end
    else
        @assert backend_name == "cpu"
        test(; numprocs_cart=parts, kwargs...)
    end
end
