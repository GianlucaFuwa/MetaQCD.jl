abstract type MeasurementParameters end

@kwdef mutable struct EnergyDensityParameters <: MeasurementParameters
    measure_every::Int64 = 10
    type::Vector{String} = ["clover"]
    methodname::String = "energy_density"
end

@kwdef mutable struct GaugeActionParameters <: MeasurementParameters
    measure_every::Int64 = 1
    type::Vector{String} = ["wilson"]
    methodname::String = "gauge_action"
end

@kwdef mutable struct PlaquetteParameters <: MeasurementParameters
    measure_every::Int64 = 1
    methodname::String = "plaquette"
end

@kwdef mutable struct PolyakovParameters <: MeasurementParameters
    measure_every::Int64 = 1
    methodname::String = "polyakov_loop"
end

@kwdef mutable struct TopologicalChargeParameters <: MeasurementParameters
    measure_every::Int64 = 10
    type::Vector{String} = ["clover"]
    methodname::String = "topological_charge"
    cutoff::Union{Nothing,Float64} = nothing
    dirac_type::String = "staggered"
    mass::Float64 = 0.0
    boundary_condition::String = "antiperiodic"
    r::Float64 = 1.0
    csw::Float64 = 0.0
    nev::Int64 = 16
    maxdim::Int64 = 4nev
    tol::Union{Nothing,Float64} = nothing
    restarts::Int64 = 200
    renormalization::Float64 = 1.0
end

@kwdef mutable struct WilsonLoopParameters <: MeasurementParameters
    Tmax::Int64 = 4
    Rmax::Int64 = 4
    measure_every::Int64 = 10
    methodname::String = "wilson_loop"
end

@kwdef mutable struct LogDetParameters <: MeasurementParameters
    type::Vector{String} = ["staggered"]
    Nf::Union{Int64,Vector{Int64}} = 2
    mass::Union{Float64,Vector{Float64}} = 0.1
    r::Float64 = 1.0
    csw::Float64 = 0.0
    eo_precon::Union{Bool,Vector{Bool}} = false
    cg_tol::Float64 = 1e-8
    cg_maxiters::Int64 = 1000
    rhmc_order::Union{Int64,Vector{Int64}} = 15
    rhmc_prec::Union{Int64,Vector{Int64}} = 64
    rhmc_spectral_bound::Union{NTuple{2,Float64},Vector{NTuple{2,Float64}}} = (0.001, 6.0)
    boundary_condition::String = "antiperiodic"
    measure_every::Int64 = 10
    methodname::String = "logdet"
end

@kwdef mutable struct MesonCorrelatorParameters <: MeasurementParameters
    type::Vector{String} = ["pseudo_pseudo"]
    dirac_type::String = "staggered"
    mass::Float64 = 0.1
    directions::Vector{Int64} = [4]
    r::Float64 = 1.0
    csw::Float64 = 0.0
    eo_precon::Bool = false
    cg_tol::Float64 = 1e-8
    cg_maxiters::Int64 = 1000
    boundary_condition::String = "antiperiodic"
    measure_every::Int64 = 10
    methodname::String = "meson_correlator"
end

@kwdef mutable struct EigenvaluesParameters <: MeasurementParameters
    dirac_type::String = "staggered"
    mass::Float64 = 0.1
    r::Float64 = 1.0
    csw::Float64 = 0.0
    eo_precon::Bool = false
    boundary_condition::String = "antiperiodic"
    nev::Int64 = 10
    which::String = "LM"
    mindim::Int64 = max(10, nev)
    maxdim::Int64 = max(20, 2nev)
    tol::Float64 = sqrt(eps(Float64))
    restarts::Int64 = 200
    ddaggerd::Bool = false
    measure_every::Int64 = 10
    methodname::String = "eigenvalues"
end

function initialize_measurement_parameters(methodname)
    if lowercase(methodname) == "gauge_action"
        method = GaugeActionParameters()
    elseif lowercase(methodname) == "plaquette"
        method = PlaquetteParameters()
    elseif lowercase(methodname) == "polyakov_loop"
        method = PolyakovParameters()
    elseif lowercase(methodname) == "wilson_loop"
        method = WilsonLoopParameters()
    elseif lowercase(methodname) == "topological_charge"
        method = TopologicalChargeParameters()
    elseif lowercase(methodname) == "energy_density"
        method = EnergyDensityParameters()
    elseif lowercase(methodname) == "logdet"
        method = LogDetParameters()
    elseif lowercase(methodname) == "meson_correlator"
        method = MesonCorrelatorParameters()
    elseif lowercase(methodname) == "eigenvalues"
        method = EigenvaluesParameters()
    else
        error("$methodname is not implemented")
    end

    return method
end

function meas_parameters_from_dict(value_i::Dict)
    methodname = value_i["observable"]
    method = initialize_measurement_parameters(methodname)
    method_dict = struct2dict(method)

    for (key_ii, value_ii) in value_i
        if haskey(method_dict, key_ii)
            if !isnothing(typeof(value_ii))
                keytype = fieldtype(typeof(method), Symbol(key_ii))
                setfield!(method, Symbol(key_ii), convert(keytype, value_ii))
            end
        end
    end

    value_out = deepcopy(method)
    return value_out
end

function prepare_measurement(
    U, meas_parameters::T, filename="", flow=false
) where {T<:MeasurementParameters}
    if T == GaugeActionParameters
        filename_input = ifelse(filename == "", "gauge_action.txt", filename)
        measurement = GaugeActionMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == PlaquetteParameters
        filename_input = ifelse(filename == "", "plaquette.txt", filename)
        measurement = PlaquetteMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == PolyakovParameters
        filename_input = ifelse(filename == "", "polyakov_loop.txt", filename)
        measurement = PolyakovMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == TopologicalChargeParameters
        filename_input = ifelse(filename == "", "topological_charge.txt", filename)
        measurement = TopologicalChargeMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == WilsonLoopParameters
        filename_input = ifelse(filename == "", "wilson_loop.txt", filename)
        measurement = WilsonLoopMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == EnergyDensityParameters
        filename_input = ifelse(filename == "", "energy_density.txt", filename)
        measurement = EnergyDensityMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == LogDetParameters
        filename_input = ifelse(filename == "", "logdet.txt", filename)
        measurement = LogDetMeasurement(U, meas_parameters, filename_input, flow)
    elseif T == MesonCorrelatorParameters
        filename_input = ifelse(filename == "", "meson_correlator.txt", filename)
        measurement = MesonCorrelatorMeasurement(U, meas_parameters, filename_input, flow)
    # elseif T == EigenvaluesParameters
    #     filename_input = ifelse(filename == "", "eigenvalues.txt", filename)
    #     measurement = EigenvaluesMeasurement(U, meas_parameters, filename_input, flow)
    else
        error("$T is not supported in measurements")
    end

    return measurement
end
