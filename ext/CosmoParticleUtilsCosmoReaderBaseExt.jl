module CosmoParticleUtilsCosmoReaderBaseExt

using CosmoParticles: particle_number
using CosmoParticleUtils
using CosmoParticleUtils: _get_property, _periodic_distances2
using CosmoReaderBase:
    AbstractHalo,
    AbstractSimulationParticleCollection,
    AbstractSnapshot,
    boxlengths,
    get_center,
    get_simulation,
    get_snapshot,
    get_units,
    is_cosmological,
    isperiodic,
    particle_types,
    redshift
using Cosmology: cosmology

# The cosmology and redshift of the snapshot, which have to be those of a cosmological simulation.
function _cosmology_and_redshift(snapshot::AbstractSnapshot)
    sim = get_simulation(snapshot)
    is_cosmological(sim) || throw(ArgumentError("the simulation of the snapshot is not cosmological"))
    return cosmology(sim), redshift(snapshot)
end

CosmoParticleUtils.stellar_ages(a_form::AbstractArray{<:Real}, snapshot::AbstractSnapshot; kwargs...) =
    stellar_ages(a_form, _cosmology_and_redshift(snapshot)...; kwargs...)

function CosmoParticleUtils.add_stellar_ages!(
    pc::AbstractSimulationParticleCollection;
    ptype::Symbol=:stars,
    aprop::Symbol=:a_form,
    ageprop::Symbol=:age,
    future::Symbol=:negative,
    rtol::Real=1e-7,
)
    snapshot = get_snapshot(pc)
    if !haskey(pc, ptype)
        types = particle_types(snapshot)
        ptype in types || throw(
            ArgumentError("the simulation has no particle type :$ptype, only $(join(repr.(types), ", "))"),
        )
        return pc
    end
    stars = pc[ptype]
    if !haskey(stars, aprop)
        iszero(particle_number(stars)) && return pc
        throw(ArgumentError("the particles of type :$ptype do not have the property :$aprop"))
    end
    recorded = get_units(pc)
    unitful = !isnothing(recorded) && recorded.unitful
    stars[ageprop] = stellar_ages(stars[aprop], snapshot; unitful, future, rtol)
    return pc
end

CosmoParticleUtils.critical_density(snapshot::AbstractSnapshot; kwargs...) =
    critical_density(_cosmology_and_redshift(snapshot)...; kwargs...)

CosmoParticleUtils.mean_density(snapshot::AbstractSnapshot; kwargs...) =
    mean_density(_cosmology_and_redshift(snapshot)...; kwargs...)

CosmoParticleUtils.virial_overdensity(snapshot::AbstractSnapshot) =
    virial_overdensity(_cosmology_and_redshift(snapshot)...)

CosmoParticleUtils.overdensity_threshold(snapshot::AbstractSnapshot, definition::AbstractString; kwargs...) =
    overdensity_threshold(_cosmology_and_redshift(snapshot)..., definition; kwargs...)

function CosmoParticleUtils.spherical_overdensity(
    pc::AbstractSimulationParticleCollection,
    definition::AbstractString;
    kwargs...,
)
    recorded = _recorded_units(pc)
    recorded.units in (:physical, :comoving) || throw(
        ArgumentError(
            "the particles have to be read with units=:physical or units=:comoving, but were read with units=:$(recorded.units)",
        ),
    )
    ρ = overdensity_threshold(get_snapshot(pc), definition; recorded...)
    return spherical_overdensity(pc, ρ; kwargs...)
end

# The positions of a halo are not split by the border of the box, unlike those of other collections.
function CosmoParticleUtils.spherical_overdensity(
    halo::AbstractHalo,
    ρ::Number;
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
    posprop::Symbol=:pos,
    massprop::Symbol=:mass,
)
    center = isnothing(r0) ? get_center(halo; posprop) : r0
    return spherical_overdensity(halo.all, ρ; r0=center, posprop, massprop)
end

function CosmoParticleUtils.spherical_overdensity(
    pc::AbstractSimulationParticleCollection,
    ρ::Number;
    r0::AbstractVector{<:Number},
    posprop::Symbol=:pos,
    massprop::Symbol=:mass,
)
    snapshot = get_snapshot(pc)
    isperiodic(get_simulation(snapshot)) || return spherical_overdensity(pc.all, ρ; r0, posprop, massprop)
    lengths = boxlengths(snapshot; _recorded_units(pc)...)
    r² = _periodic_distances2(_get_property(pc.all, posprop), r0, lengths)
    return spherical_overdensity(r², _get_property(pc.all, massprop), ρ)
end

function _recorded_units(pc::AbstractSimulationParticleCollection)
    recorded = get_units(pc)
    isnothing(recorded) && throw(ArgumentError("the units of the particles are not recorded"))
    return recorded
end

CosmoParticleUtils.virial_radius(m::Number, snapshot::AbstractSnapshot, definition::AbstractString) =
    virial_radius(m, _cosmology_and_redshift(snapshot)..., definition)

CosmoParticleUtils.virial_velocity(m::Number, snapshot::AbstractSnapshot, definition::AbstractString) =
    virial_velocity(m, _cosmology_and_redshift(snapshot)..., definition)

CosmoParticleUtils.virial_temperature(
    m::Number,
    snapshot::AbstractSnapshot,
    definition::AbstractString;
    kwargs...,
) = virial_temperature(m, _cosmology_and_redshift(snapshot)..., definition; kwargs...)

end
