module Forces

using Base.Cartesian: @nexprs
using LinearAlgebra
using StaticArrays
using Polyester: @batch
using ..Logs
using ..RHMCParameters
using ..Utils

import ..BiasModule: Bias, calc_cv, calc_cv_deriv!, ∂V∂Q
import ..DiracOperators: StaggeredDiracOperator, StaggeredEOPreDiracOperator
import ..DiracOperators: StaggeredHoelblingDiracOperator, WilsonDiracOperator
import ..DiracOperators: WilsonEOPreDiracOperator, FermionAction, has_clover_term
import ..DiracOperators: Daggered, DdaggerD, Spinorfield, SpinorfieldEO, apply_bc
import ..DiracOperators: staggered_η, staggered_ημν, solve_dirac!, solve_dirac_multishift!
import ..DiracOperators: solve_dirac_mixed!, solve_dirac_multishift_mixed!
import ..DiracOperators: mul_oe!, mul_eo!, mul_oo_inv!, get_mass_term, get_info
import ..Fields: AbstractGaugeAction, Gaugefield, Colorfield, add!, get_global_dims
import ..Fields: allindices, clear!, normalize!, fieldstrength_eachsite!, float_type
import ..Fields: check_dims, even_odd, mul!, staple, staple_eachsite!, get_local_dims
import ..Fields: parallelfor, gauge_action, is_distributed, update_halo!
import ..Fields: AbstractField, Plaquette, Clover, Spinorfield, Tensorfield
import ..Fields: Paulifield, MultiSpinorfield, gauge_action_deriv!, size
import ..Smearing: AbstractSmearing, NoSmearing, StoutSmearing
import ..Smearing: calc_smearedU!, get_layer, stout_backprop!

# some aliases
const StaggeredSpinorfield{B,T,M} = Spinorfield{B,T,M,1}
const StaggeredEOPreSpinorfield{B,T,M} = SpinorfieldEO{B,T,M,1}
const WilsonSpinorfield{B,T,M} = Spinorfield{B,T,M,4}
const WilsonEOPreSpinorfield{B,T,M} = SpinorfieldEO{B,T,M,4}

"""
    calc_dSfdU_bare!(dU::Colorfield, fermion_action, U, ϕ, ::Any, ::NoSmearing)
    calc_dSfdU_bare!(dU::Colorfield, fermion_action, U, ϕ, temp_force, smearing, is_smeared)

Calculate the derivative of `fermion_action` w.r.t. the gauge field `U` on the pseudofermion
background `ϕ` and store the result in `dU`.

If `temp_force isa Colorfield` and `bias.smearing != nothing`, the derivative is calculated
w.r.t. the fully smeared field V = 𝔉(U) using Stout smearing and Stout force recursion.

If `is_smeared = true`, it is assumed that smearing has already been applied to `U`,
meaning that the gauge fields in `smearing` are the smeared versions of `U`

# References

Daming Li "The Calulation of Force in Lattice Quantum Chromodynamics" (2022)
[doi:10.11648/j.ajpa.20221001.12](https://doi.org/10.11648/j.ajpa.20221001.12)
"""
function calc_dSfdU_bare!(dU, fermion_action, U, ϕ, ::Any, ::NoSmearing, ::Bool=false)
    calc_dSfdU!(dU, fermion_action, U, ϕ) # Defined in each operators respective file
    return nothing
end

function calc_dSfdU_bare!(dU, fermion_action, U, ϕ, temp_force, smearing, is_smeared=false)
    is_smeared || calc_smearedU!(smearing, U)
    fully_smeared_U = smearing.Usmeared_multi[end]
    calc_dSfdU!(dU, fermion_action, fully_smeared_U, ϕ) # Defined in each operators respective file
    stout_backprop!(dU, temp_force, smearing)
    return nothing
end

function calc_dSfdU_top!(
    dU, fermion_action, U, ϕ, smearing, is_smeared=false; level=smearing.numlayers
)
    is_smeared || calc_smearedU!(smearing, U)
    fully_smeared_U = smearing.Usmeared_multi[level+1]
    calc_dSfdU!(dU, fermion_action, fully_smeared_U, ϕ) # Defined in each operators respective file
    return nothing
end

function calc_dSfdU_top!(dU, fermion_action, U, ϕ, ::NoSmearing, ::Bool; kwargs...)
    calc_dSfdU!(dU, fermion_action, U, ϕ) # Defined in each operators respective file
    return nothing
end

include("gauge_force.jl")
include("bias_force.jl")
include("wilson_force.jl")
include("wilson_eo_force.jl")
include("staggered_force.jl")
include("staggered_eo_force.jl")
include("staggered_hoelbling_force.jl")
include("constraint_force.jl")

end
