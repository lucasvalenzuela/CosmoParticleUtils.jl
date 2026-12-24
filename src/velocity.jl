"""
    center_of_velocity(vel::AbstractMatrix{<:Number}, mass; p=0.9)
    center_of_velocity(pos::AbstractMatrix{<:Number}, vel::AbstractMatrix{<:Number}, mass; kwargs...)
    center_of_velocity(particles::AbstractParticles; posprop=:pos, velprop=:vel, massprop=:mass, kwargs...)

Returns the [mass-weighted mean](@extref StatsBase Statistics.mean) velocity vector of the
particles within radius `rmax` around `r0`, or of all particles if `rmax` is `nothing`.

Only the particles whose velocities deviate least from the
[`median`](@extref Statistics.median) velocity are included: those for which the absolute
velocity relative to the median velocity is at most the `p`th
[`quantile`](@extref Statistics.quantile) of these magnitudes. The median and the quantile are
not weighted, so `p` is a fraction of the particles and not of the mass: a single massive particle
with a deviating velocity, such as a low-resolution particle in a zoom simulation, cannot make up
the excluded fraction by itself, and particles of substructures with deviating velocities are
excluded as well.

The particles are given by their velocities `vel` and positions `pos`, ``d × N`` matrices for any
dimension ``d``, or as [`AbstractParticles`](@extref CosmoParticles.AbstractParticles) with the
properties `posprop`, `velprop` and `massprop`. The positions are only needed if `rmax` is given.
The masses are a vector, or a number, a [`Fill`](@extref FillArrays.Fill) vector or `nothing` for
equal masses. Throws an error if there are no particles.

# Keyword arguments
- `rmax::Union{Number,Nothing}=nothing`: radius within which the particles are considered
- `r0::Union{AbstractVector{<:Number},Nothing}=nothing`: center of the sphere; `nothing` means it
  uses the origin. Only used with `rmax`.
- `p::Real=0.9`: fraction of the particles that are included, between 0 and 1

# Examples
```jldoctest
julia> using FillArrays

julia> vel = [1.0 2.0 3.0 2.0 50.0; 0.0 1.0 0.0 -1.0 0.0];

julia> mass = Fill(1.0, 5);

julia> center_of_velocity(vel, mass)
2-element Vector{Float64}:
 2.0
 0.0

julia> center_of_velocity(vel, mass; p=1.0)
2-element Vector{Float64}:
 11.6
  0.0

julia> pos = [0.5 1.0 -1.0 0.0 8.0; 0.0 0.5 0.0 -1.0 0.0];

julia> center_of_velocity(pos, vel, [2.0, 1.0, 1.0, 1.0, 1.0]; rmax=2.0)
2-element Vector{Float64}:
 1.8
 0.0
```
"""
function center_of_velocity(vel::AbstractMatrix{<:Number}, mass; p::Real=0.9)
    _check_same_particles("vel", vel, "mass", mass)
    size(vel, 2) > 0 || _throw_no_particles(nothing)
    return _center_of_velocity(_dense(vel), mass, (:), p)
end

function center_of_velocity(
    pos::AbstractMatrix{<:Number},
    vel::AbstractMatrix{<:Number},
    mass;
    rmax::Union{Number,Nothing}=nothing,
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
    p::Real=0.9,
)
    _check_same_particles("pos", pos, "vel", vel)
    isnothing(rmax) && return center_of_velocity(vel, mass; p)
    _check_radius("rmax", rmax)

    _check_same_particles("vel", vel, "mass", mass)
    r² = isnothing(r0) ? colnorm2(pos) : colnorm2(pos, r0)
    _check_no_nan(r²)
    mask = r² .≤ rmax^2
    any(mask) || _throw_no_particles(rmax)
    return _center_of_velocity(vel[:, mask], mass, mask, p)
end

function center_of_velocity(
    particles::AbstractParticles;
    rmax::Union{Number,Nothing}=nothing,
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
    p::Real=0.9,
    posprop=:pos,
    velprop=:vel,
    massprop=:mass,
)
    vel, mass = _get_property(particles, velprop), _get_property(particles, massprop)
    isnothing(rmax) && return center_of_velocity(vel, mass; p)
    return center_of_velocity(_get_property(particles, posprop), vel, mass; rmax, r0, p)
end

# The velocities are read several times, which is slow for lazy arrays like those of all particles of a collection.
_dense(x::DenseMatrix) = x
_dense(x::AbstractMatrix) = x[:, :]

function _center_of_velocity(vel_mask, mass, mask, p)
    v² = colnorm2(vel_mask, dropdims(median(vel_mask; dims=2); dims=2))
    v²_max = quantile(v², p)
    mask2 = v² .≤ v²_max

    return _mean_velocity(vel_mask, mass, mask, mask2)
end

# Weighted mean of the velocities selected by `mask2`, summed in at least Float64 precision. The masses are those of the
# velocities for the indices `mask`.
function _mean_velocity(vel_mask::AbstractMatrix{T}, mass, mask, mask2) where {T<:Number}
    _check_equal_mass(mass)
    w = _sphere_weights(mass, mask)
    total = zeros(typeof(oneunit(float(T)) * 1.0), size(vel_mask, 1))
    wsum = 0.0
    for j in eachindex(mask2)
        mask2[j] || continue
        wj = _weight(w, j)
        for d in eachindex(total)
            total[d] += wj * vel_mask[d, j]
        end
        wsum += wj
    end
    _check_total_mass(wsum)
    total ./= wsum
    return map(x -> _with_precision_of(T, x), total)
end
