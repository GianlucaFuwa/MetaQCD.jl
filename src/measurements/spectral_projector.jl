"""
    SpectralProjector(
        U;
        cutoff,
        dirac_type="staggered",
        mass=0.0,
        boundary_condition="antiperiodic",
        r=1.0,
        csw=0.0,
        nev=16,
        maxdim=4nev,
        tol=sqrt(eps(float_type(U))),
        restarts=200,
        renormalization=1.0
    )

Prepare a low-mode spectral projector for repeated calls to `top_charge(projector, U)`.
The cutoff is a singular value of the configured Dirac operator in lattice units.
Request enough modes with `nev` to converge at least one mode above the cutoff.
The single-vector Arnoldi solver can miss multiplicities in exactly degenerate
spectra.
The charge is the chirality trace of the retained subspace, divided by four for
staggered tastes and multiplied by the supplied renormalization factor.
See Bonanno et al., arXiv:1908.11832, equations (13) and (23).
"""
struct SpectralProjector{D,A,S}
    dirac::D
    arnoldi::A
    chirality_workspace::S
    cutoff::Float64
    nev::Int
    tol::Float64
    restarts::Int
    renormalization::Float64
end

function SpectralProjector(
    U::Gaugefield;
    cutoff,
    dirac_type="staggered",
    mass=0.0,
    boundary_condition="antiperiodic",
    r=1.0,
    csw=0.0,
    nev=16,
    maxdim=4nev,
    tol=sqrt(eps(float_type(U))),
    restarts=200,
    renormalization=1.0,
)
    if !(cutoff isa Real && isfinite(cutoff) && cutoff > 0)
        throw(ArgumentError("spectral_projector requires a positive finite cutoff"))
    end

    1 <= nev < maxdim || throw(ArgumentError("spectral_projector requires 1 ≤ nev < maxdim"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be positive and finite"))
    restarts > 0 || throw(ArgumentError("restarts must be positive"))
    isfinite(renormalization) || throw(ArgumentError("renormalization must be finite"))

    if dirac_type == "staggered"
        D = StaggeredDiracOperator(U, mass; bc_str=boundary_condition)
        #TODO: use FermionFieldCache
        scratch = [similar(D.temp) for _ in 1:15]
    elseif dirac_type == "wilson"
        D = WilsonDiracOperator(U, mass; bc_str=boundary_condition, r, csw)
        scratch = nothing
    else
        throw(ArgumentError("spectral_projector does not support Dirac operator \"$dirac_type\""))
    end

    maxdim = min(maxdim, LinearAlgebra.checksquare(D) - 1)
    nev < maxdim || throw(ArgumentError("nev is too large for the Dirac operator dimension"))
    arnoldi = ArnoldiWorkspaceMeta(D, maxdim)
    return SpectralProjector(D, arnoldi, scratch, cutoff, nev, tol, restarts, renormalization)
end

function top_charge(projector::SpectralProjector, U::Gaugefield)
    D = projector.dirac(U)
    operator, threshold = projector_spectrum(D, projector.cutoff)
    schur, history = partialschur!(
        operator, 
        projector.arnoldi;
        nev=projector.nev,
        which=:SM,
        tol=projector.tol,
        restarts=projector.restarts,
    )
    history.converged || error("Spectral projector Arnoldi solve did not converge. Increase maxdim or restarts.")

    # The Schur vectors are orthonormal. Their leading columns span the selected
    # invariant subspace, so their chirality trace also works for degenerate modes.
    first_excluded = findfirst(λ -> abs(λ) > threshold, schur.eigenvalues)
    isnothing(first_excluded) &&
        error("Spectral projector cutoff was not reached. Increase nev and maxdim or lower cutoff.")

    charge = 0.0

    for i in 1:(first_excluded - 1)
        charge += projector_chirality(D, schur.Q[i], projector.chirality_workspace)
    end

    return projector.renormalization * charge
end

# Staggered D is normal and |λ(D)| gives its singular values. Using D also
# preserves the opposite imaginary eigenvalues of the staggered ±iλ pairs.
projector_spectrum(D::StaggeredDiracOperator, cutoff) = (D, cutoff)
projector_spectrum(D::WilsonDiracOperator, cutoff) = (DdaggerD(D), cutoff^2)

function projector_chirality(
    ::WilsonDiracOperator, v::Spinorfield{B,T,M,4}, ::Nothing
) where {B,T,M}
    chirality = parallelfor_sum(eachindex(v), zero(T), B, Val(M), (), (), (v,)) do q, site, (v,)
        spinor = v[site]
        for i in 1:6
            q += abs2(spinor[i]) - abs2(spinor[i+6])
        end
        q
    end

    return distributed_reduce(chirality, +, v)
end

function projector_chirality(
    D::StaggeredDiracOperator, v::Spinorfield{B,T,M,1}, scratch
) where {B,T,M}
    # Γ₅ is the antisymmetrized product of the four staggered Γμ shifts.
    # Each mask stores the normalized antisymmetrized product for its directions.
    for mask in 1:15
        dest = scratch[mask]
        clear!(dest)
        sign = one(T)

        for μ in 1:4
            bit = 1 << (μ - 1)
            iszero(mask & bit) && continue
            rest = mask ⊻ bit
            src = iszero(rest) ? v : scratch[rest]
            staggered_gamma_add!(dest, src, D.U, D.boundary_condition, Val(μ), sign / count_ones(mask))
            sign = -sign
        end
    end

    return real(dot(v, scratch[15])) / 4
end

function staggered_gamma_add!(
    dest::Spinorfield{B,T,M,1}, src, U, bc, dir::Val{μ}, coeff
) where {B,T,M,μ}
    NT = size(U, 4)
    sites = axes(U, μ)

    parallelfor(eachindex(dest, src, U), B, Val(M), (U, src), (dest,), (U, src, dest)) do site, (U, src, dest)
        forward = move(site, dir, 1, sites)
        backward = move(site, dir, -1, sites)
        ϕ⁺ = apply_bc(src[forward], bc, site, Val(1), NT, dir)
        ϕ⁻ = apply_bc(src[backward], bc, site, Val(-1), NT, dir)
        phase = coeff * T(0.5) * staggered_η(dir, site, T)
        dest[site] += phase * (cmvmul(U[μ, site], ϕ⁺) + cmvmul_d(U[μ, backward], ϕ⁻))
    end

    return nothing
end
