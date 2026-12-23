module CosmoParticleUtilsCosmoReaderBaseExt

using CosmoParticles: particle_number
using CosmoParticleUtils
using CosmoReaderBase:
    AbstractHalo,
    AbstractSimulationParticleCollection,
    AbstractSnapshot,
    get_center,
    get_simulation,
    get_snapshot,
    get_units,
    is_cosmological,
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
    stars[ageprop] = stellar_ages(stars[aprop], snapshot; unitful, future)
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
    halo::AbstractHalo,
    definition::AbstractString;
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
    posprop::Symbol=:pos,
    massprop::Symbol=:mass,
)
    recorded = get_units(halo)
    isnothing(recorded) && throw(ArgumentError("the units of the particles of the halo are not recorded"))
    recorded.units in (:physical, :comoving) || throw(
        ArgumentError(
            "the particles of the halo have to be read with units=:physical or units=:comoving, but were read with units=:$(recorded.units)",
        ),
    )
    ρ = overdensity_threshold(get_snapshot(halo), definition; recorded...)
    center = isnothing(r0) ? get_center(halo; posprop) : r0
    return spherical_overdensity(halo.all, ρ; r0=center, posprop, massprop)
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
