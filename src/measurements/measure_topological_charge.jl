struct TopologicalChargeMeasurement{T,TP} <: AbstractMeasurement
    TC_dict::Dict{String,Float64} # topological charge definition => value
    filename::T
    projector::TP
    function TopologicalChargeMeasurement(
        U::Gaugefield;
        filename="",
        TC_methods=["clover"],
        flow=NoSmearing(),
        spectral_options...,
    )
        TC_dict = Dict{String,Float64}()

        for method in TC_methods
            @level1("|    type: $(method)")

            if method == "plaquette"
                TC_dict["plaquette"] = 0.0
            elseif method == "clover"
                TC_dict["clover"] = 0.0
            elseif method == "improved"
                if is_distributed(U)
                    @assert U.topology.halo_width >= 2 "improved topological charge requires a halo width of at least 2"
                end

                TC_dict["improved"] = 0.0
            elseif method == "spectral_projector"
                TC_dict["spectral_projector"] = 0.0
            else
                error("Topological charge method $method not supported")
            end
        end

        projector = if haskey(TC_dict, "spectral_projector")
            SpectralProjector(U; cutoff=nothing, spectral_options...)
        else
            nothing
        end

        if !isnothing(filename) && filename != "" && mpi_amroot(mpi_comm_instance())
            rpath = SStaticString(filename)

            if !is_distributed(U) || mpi_amroot(mpi_comm_instance())
                fp = fopen(filename, "w")
                printf(fp, ITRJ_STR_FMT, "itrj")

                if flow == true || flow !== NoSmearing()
                    printf(fp, IFLOW_STR_FMT, "iflow")
                    printf(fp, TFLOW_STR_FMT, "tflow")
                end

                for method in keys(TC_dict)
                    printf(fp, METHOD_STR_FMT, "Q_$(method)")
                end

                newline(fp)
                fclose(fp)
            end
        else
            rpath = nothing
        end

        T = typeof(rpath)
        return new{T,typeof(projector)}(TC_dict, rpath, projector)
    end
end

function TopologicalChargeMeasurement(
    U, params::TopologicalChargeParameters, filename, flow=false
)
    return TopologicalChargeMeasurement(
        U;
        filename=filename,
        TC_methods=params.type,
        flow=flow,
        cutoff=params.cutoff,
        dirac_type=params.dirac_type,
        mass=params.mass,
        boundary_condition=params.boundary_condition,
        r=params.r,
        csw=params.csw,
        nev=params.nev,
        maxdim=params.maxdim,
        tol=isnothing(params.tol) ? sqrt(eps(float_type(U))) : params.tol,
        restarts=params.restarts,
        renormalization=params.renormalization,
    )
end

function measure(
    m::TopologicalChargeMeasurement{T},
    U,
    itrj=0,
    flow=nothing;
    mpi_multi_sim=false,
    fstr="",
) where {T}
    TC_dict = m.TC_dict
    iflow, τ = isnothing(flow) ? (0, 0.0) : flow

    for method in keys(TC_dict)
        TC_dict[method] = if method == "spectral_projector"
            top_charge(m.projector, U)
        else
            top_charge(U, method)
        end
    end

    for method in keys(TC_dict)
        Q = TC_dict[method]

        if !isnothing(flow)
            @level2("$itrj\t$Q # topcharge_$(method)$(fstr)_$(τ)")
        else
            @level2("$itrj\t$Q # topcharge_$(method)")
        end
    end

    if T !== Nothing
        filename = if mpi_multi_sim
            set_ext!(m.filename)
        else
            m.filename
        end

        fp = fopen(filename, "a")
        printf(fp, ITRJ_FMT, itrj)

        if !isnothing(flow)
            printf(fp, IFLOW_FMT, iflow)
            printf(fp, TFLOW_FMT, τ)
        end

        for method in keys(TC_dict)
            printf(fp, METHOD_FMT, TC_dict[method])
        end

        newline(fp)
        fclose(fp)
    end

    return TC_dict
end

# Topological charge definitions from: https://arxiv.org/pdf/1708.00696.pdf
function top_charge(U::Gaugefield, methodname::String)
    if methodname == "plaquette"
        Q = top_charge(Plaquette(), U)
    elseif methodname == "clover"
        Q = top_charge(Clover(), U)
    elseif methodname == "improved"
        Q = top_charge(Improved(), U)
    else
        error("Topological charge method '$(methodname)' not supported")
    end

    return Q
end

function top_charge(::Plaquette, U::Gaugefield{B,T,M}) where {B,T,M}
    itr = eachindex(U)
    Q = parallelfor_sum(itr, 0.0, B, Val(M), (U,), (), (U,); do_edges=Val(true)) do q, site, (U,)
        q += top_charge_density_plaq(U, site)
    end

    return distributed_reduce(Q/4π^2, +, U)
end

function top_charge(::Clover, U::Gaugefield{B,T,M}) where {B,T,M}
    itr = eachindex(U)
    Q = parallelfor_sum(itr, 0.0, B, Val(M), (U,), (), (U,); do_edges=Val(true)) do q, site, (U,)
        q += top_charge_density_clover(U, site)
    end

    return distributed_reduce(Q/4π^2, +, U)
end

function top_charge(::Improved, U::Gaugefield{B,T,M}) where {B,T,M}
    is_distributed(U) && @assert(U.topology.halo_width>=2)
    c₀ = T(5/3)
    c₁ = T(-2/12)
    itr = eachindex(U)
    Q = parallelfor_sum(itr, 0.0, B, Val(M), (U,), (), (U,); do_edges=Val(true)) do q, site, (U,)
        q += top_charge_density_imp(U, site, c₀, c₁)
    end

    return distributed_reduce(Q/4π^2, +, U)
end

function top_charge_density_plaq(U, site)
    C₁₂ = plaquette(U, 1, 2, site)
    F₁₂ = C₁₂ - C₁₂'
    C₁₃ = plaquette(U, 1, 3, site)
    F₁₃ = C₁₃ - C₁₃'
    C₂₃ = plaquette(U, 2, 3, site)
    F₂₃ = C₂₃ - C₂₃'
    C₁₄ = plaquette(U, 1, 4, site)
    F₁₄ = C₁₄ - C₁₄'
    C₂₄ = plaquette(U, 2, 4, site)
    F₂₄ = C₂₄ - C₂₄'
    C₃₄ = plaquette(U, 3, 4, site)
    F₃₄ = C₃₄ - C₃₄'

    qₙ = real(multr(F₁₂, F₃₄)) - real(multr(F₁₃, F₂₄)) + real(multr(F₁₄, F₂₃))
    return -qₙ
end

function top_charge_density_clover(U, site)
    C₁₂ = clover_1x1(U, 1, 2, site)
    F₁₂ = C₁₂ - C₁₂'
    C₁₃ = clover_1x1(U, 1, 3, site)
    F₁₃ = C₁₃ - C₁₃'
    C₂₃ = clover_1x1(U, 2, 3, site)
    F₂₃ = C₂₃ - C₂₃'
    C₁₄ = clover_1x1(U, 1, 4, site)
    F₁₄ = C₁₄ - C₁₄'
    C₂₄ = clover_1x1(U, 2, 4, site)
    F₂₄ = C₂₄ - C₂₄'
    C₃₄ = clover_1x1(U, 3, 4, site)
    F₃₄ = C₃₄ - C₃₄'

    qₙ = real(multr(F₁₂, F₃₄)) - real(multr(F₁₃, F₂₄)) + real(multr(F₁₄, F₂₃))
    return -1/64 * qₙ
end

@inline function top_charge_density_imp(U, site, c₀, c₁)
    q_clov = top_charge_density_clover(U, site)
    q_rect = top_charge_density_rect(U, site)
    q_imp = c₀ * q_clov + c₁ * q_rect
    return q_imp
end

 function top_charge_density_rect(U, site)
    C₁₂ = clover_2x1(U, 1, 2, site) + clover_1x2(U, 1, 2, site)
    F₁₂ = C₁₂ - C₁₂'
    C₁₃ = clover_2x1(U, 1, 3, site) + clover_1x2(U, 1, 3, site)
    F₁₃ = C₁₃ - C₁₃'
    C₂₃ = clover_2x1(U, 2, 3, site) + clover_1x2(U, 2, 3, site)
    F₂₃ = C₂₃ - C₂₃'
    C₁₄ = clover_2x1(U, 1, 4, site) + clover_1x2(U, 1, 4, site)
    F₁₄ = C₁₄ - C₁₄'
    C₂₄ = clover_2x1(U, 2, 4, site) + clover_1x2(U, 2, 4, site)
    F₂₄ = C₂₄ - C₂₄'
    C₃₄ = clover_2x1(U, 3, 4, site) + clover_1x2(U, 3, 4, site)
    F₃₄ = C₃₄ - C₃₄'

    qₙ = real(multr(F₁₂, F₃₄)) - real(multr(F₁₃, F₂₄)) + real(multr(F₁₄, F₂₃))
    return -1/256 * qₙ
end

function top_charge_deriv!(
    dU::Colorfield{B,T}, F::Tensorfield{B,TF,M}, U::Gaugefield{B,TU}, kind_of_charge, fac=1.0
) where {B,T,M,TF,TU}
    c = T(fac / 4π^2)
    fieldstrength_eachsite!(kind_of_charge, F, U)

    parallelfor(eachindex(dU, F, U), B, Val(M), (U, F), (dU,), (U, F, dU); do_edges=Val(true)) do site, (U, F, dU)
        tmp = top_charge_deriv_kernel(U, F, site, kind_of_charge, Val(1))
        dU[1, site] = c * tmp
    end

    parallelfor(eachindex(dU, F, U), B, Val(M), (U, F), (dU,), (U, F, dU); do_edges=Val(true)) do site, (U, F, dU)
        tmp = top_charge_deriv_kernel(U, F, site, kind_of_charge, Val(2))
        dU[2, site] = c * tmp
    end

    parallelfor(eachindex(dU, F, U), B, Val(M), (U, F), (dU,), (U, F, dU); do_edges=Val(true)) do site, (U, F, dU)
        tmp = top_charge_deriv_kernel(U, F, site, kind_of_charge, Val(3))
        dU[3, site] = c * tmp
    end

    parallelfor(eachindex(dU, F, U), B, Val(M), (U, F), (dU,), (U, F, dU); do_edges=Val(true)) do site, (U, F, dU)
        tmp = top_charge_deriv_kernel(U, F, site, kind_of_charge, Val(4))
        dU[4, site] = c * tmp
    end

    return nothing
end

function top_charge_deriv_kernel(U, F, site, kind_of_charge, ::Val{1})
    out = cmatmul_oo(
        U[1, site],
        (
            ∇trFμνFρσ(kind_of_charge, U, F, 1, 2, 3, 4, site, 6) -
            ∇trFμνFρσ(kind_of_charge, U, F, 1, 3, 2, 4, site, 5) +
            ∇trFμνFρσ(kind_of_charge, U, F, 1, 4, 2, 3, site, 4)
        ),
    )
    return traceless_antihermitian(out)
end

function top_charge_deriv_kernel(U, F, site, kind_of_charge, ::Val{2})
    out = cmatmul_oo(
        U[2, site],
        (
            ∇trFμνFρσ(kind_of_charge, U, F, 2, 3, 1, 4, site, 3) -
            ∇trFμνFρσ(kind_of_charge, U, F, 2, 1, 3, 4, site, 6) -
            ∇trFμνFρσ(kind_of_charge, U, F, 2, 4, 1, 3, site, 2)
        ),
    )
    return traceless_antihermitian(out)
end

function top_charge_deriv_kernel(U, F, site, kind_of_charge, ::Val{3})
    out = cmatmul_oo(
        U[3, site],
        (
            ∇trFμνFρσ(kind_of_charge, U, F, 3, 1, 2, 4, site, 5) -
            ∇trFμνFρσ(kind_of_charge, U, F, 3, 2, 1, 4, site, 3) +
            ∇trFμνFρσ(kind_of_charge, U, F, 3, 4, 1, 2, site, 1)
        ),
    )
    return traceless_antihermitian(out)
end

function top_charge_deriv_kernel(U, F, site, kind_of_charge, ::Val{4})
    out = cmatmul_oo(
        U[4, site],
        (
            ∇trFμνFρσ(kind_of_charge, U, F, 4, 2, 1, 3, site, 2) -
            ∇trFμνFρσ(kind_of_charge, U, F, 4, 1, 2, 3, site, 4) -
            ∇trFμνFρσ(kind_of_charge, U, F, 4, 3, 1, 2, site, 1)
        ),
    )
    return traceless_antihermitian(out)
end

# """
# Derivative of the FμνFρσ term for Field strength tensor given by plaquette
# """
function ∇trFμνFρσ(::Plaquette, U::Gaugefield{B,T}, F, μ, ν, ρ, σ, site, i) where {B,T}
    Nμ = axes(U, μ)
    Nν = axes(U, ν)
    siteμ⁺ = move(site, μ, 1, Nμ)
    siteν⁺ = move(site, ν, 1, Nν)
    siteν⁻ = move(site, ν, -1, Nν)
    siteμ⁺ν⁻ = move(siteμ⁺, ν, -1, Nν)

    component =
        cmatmul_oddo(U[ν, siteμ⁺], U[μ, siteν⁺], U[ν, site], F[i, site]) +
        cmatmul_ddoo(U[ν, siteμ⁺ν⁻], U[μ, siteν⁻], F[i, siteν⁻], U[ν, siteν⁻])

    return Complex{T}(im / 2) * component
end

# """
# Derivative of the FμνFρσ term for Field strength tensor given by 1x1-Clover
# """
function ∇trFμνFρσ(::Clover, U::Gaugefield{B,T}, F, μ, ν, ρ, σ, site, i) where {B,T}
    Nμ = axes(U, μ)
    Nν = axes(U, ν)
    siteμ⁺ = move(site, μ, 1, Nμ)
    siteν⁺ = move(site, ν, 1, Nν)
    siteν⁻ = move(site, ν, -1, Nν)
    siteμ⁺ν⁺ = move(siteμ⁺, ν, 1, Nν)
    siteμ⁺ν⁻ = move(siteμ⁺, ν, -1, Nν)

    # get reused matrices up to cache (can precalculate some products too)
    # Uνsiteμ⁺ = U[ν,siteμ⁺]
    # Uμsiteν⁺ = U[μ,siteν⁺]
    # Uνsite = U[ν,site]
    # Uνsiteμ⁺ν⁻ = U[ν,siteμ⁺ν⁻]
    # Uμsiteν⁻ = U[μ,siteν⁻]
    # Uνsiteν⁻ = U[ν,siteν⁻]

    component =
        cmatmul_oddo(U[ν, siteμ⁺], U[μ, siteν⁺], U[ν, site], F[i, site]) +
        cmatmul_odod(U[ν, siteμ⁺], U[μ, siteν⁺], F[i, siteν⁺], U[ν, site]) +
        cmatmul_oodd(U[ν, siteμ⁺], F[i, siteμ⁺ν⁺], U[μ, siteν⁺], U[ν, site]) +
        cmatmul_oodd(F[i, siteμ⁺], U[ν, siteμ⁺], U[μ, siteν⁺], U[ν, site]) -
        cmatmul_ddoo(U[ν, siteμ⁺ν⁻], U[μ, siteν⁻], U[ν, siteν⁻], F[i, site]) -
        cmatmul_ddoo(U[ν, siteμ⁺ν⁻], U[μ, siteν⁻], F[i, siteν⁻], U[ν, siteν⁻]) -
        cmatmul_dodo(U[ν, siteμ⁺ν⁻], F[i, siteμ⁺ν⁻], U[μ, siteν⁻], U[ν, siteν⁻]) -
        cmatmul_oddo(F[i, siteμ⁺], U[ν, siteμ⁺ν⁻], U[μ, siteν⁻], U[ν, siteν⁻])

    return Complex{T}(im / 8) * component
end
