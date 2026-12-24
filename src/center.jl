@doc raw"""
    center_of_mass_iterative(pos::AbstractMatrix{<:Number}, mass, r_start::Number; kwargs...)
    center_of_mass_iterative(p::AbstractParticles, r_start::Number; posprop=:pos, massprop=:mass, kwargs...)

Returns the center of mass by applying the shrinking sphere method
([Power et al. 2003](https://arxiv.org/abs/astro-ph/0201544)).

The particles are given by their positions `pos`, a ``d × N`` matrix for any dimension ``d``, or
as [`AbstractParticles`](@extref CosmoParticles.AbstractParticles) with the properties `posprop`
and `massprop`. The masses are a vector, or a number, a [`Fill`](@extref FillArrays.Fill) vector or
`nothing` for equal masses.

The sphere starts centered at `r0` with a radius of `r_start` and moves to the center of mass of
the particles within it, while it shrinks by `shrinking_factor` every iteration. The iteration
is stopped when the sphere contains fewer than `limit_number` and fewer than `limit_fraction`
times the number of particles in the starting sphere, whichever is smaller. In addition, the
iteration is stopped when the radius of the sphere drops below `limit_radius`, which has the same
unit as `r_start`. Throws an error if the starting sphere contains no particles.

The radius of the sphere in iteration step ``i`` is ``r_\mathrm{start} (1 - f_\mathrm{shrink})^i``.
The center is returned as a vector of floating-point numbers.
[`center_of_mass_iterative_info`](@ref) also returns the final radius, the number of particles, and
why the iteration stopped.

# Keyword arguments
- `r0::Union{AbstractVector{<:Number},Nothing}=nothing`: center of the starting sphere; `nothing`
  means it uses the origin
- `shrinking_factor::Real=0.025`
- `limit_fraction::Real=0.01`
- `limit_number::Integer=1000`
- `limit_radius::Number=0`

# Examples
```jldoctest
julia> using FillArrays

julia> pos = [4.0 4.2 3.8 4.0 4.0 -6.0 0.0 7.0; 3.0 3.0 3.0 3.2 2.8 0.0 -5.0 -6.0];

julia> center_of_mass_iterative(pos, Fill(1.0, 8), 10.0)
2-element Vector{Float64}:
 4.0
 3.0
```
"""
function center_of_mass_iterative(pos::AbstractMatrix{<:Number}, mass, r_start::Number; kwargs...)
    return center_of_mass_iterative_info(pos, mass, r_start; kwargs...).center
end

function center_of_mass_iterative(
    p::AbstractParticles,
    r_start::Number;
    posprop=:pos,
    massprop=:mass,
    kwargs...,
)
    center_of_mass_iterative(_get_property(p, posprop), _get_property(p, massprop), r_start; kwargs...)
end

"""
    center_of_mass_iterative_info(pos::AbstractMatrix{<:Number}, mass, r_start::Number; kwargs...)
    center_of_mass_iterative_info(p::AbstractParticles, r_start::Number; posprop=:pos, massprop=:mass, kwargs...)

Returns the center of mass of [`center_of_mass_iterative`](@ref) together with information on
the iteration, as a named tuple with the fields

- `center`: the center of mass, or `r0` if `r_start` is below `limit_radius`
- `radius`: the radius of the last sphere, whose particles determine the center
- `n`: the number of particles in that sphere
- `iterations`: the number of times the center was updated
- `reason`: why the iteration stopped: `:limit_number` if the next sphere contains too few
  particles, `:limit_radius` if its radius is below the limit, `:single_particle` if the last
  sphere contains a single particle, or `:same_position` if all its particles are at the same position

The center and the radius have the floating-point type of the positions.

The arguments and keyword arguments are the same as for [`center_of_mass_iterative`](@ref).

# Examples
```jldoctest
julia> using FillArrays

julia> pos = [4.0 4.2 3.8 4.0 4.0 -6.0 0.0 7.0; 3.0 3.0 3.0 3.2 2.8 0.0 -5.0 -6.0];

julia> mass = Fill(1.0, 8);

julia> info = center_of_mass_iterative_info(pos, mass, 10.0);

julia> info.center
2-element Vector{Float64}:
 4.0
 3.0

julia> info.n, info.reason
(1, :single_particle)

julia> info = center_of_mass_iterative_info(pos, mass, 10.0; limit_fraction=0.5);

julia> info.n, info.reason
(5, :limit_number)
```
"""
function center_of_mass_iterative_info(
    pos::AbstractMatrix{T},
    mass,
    r_start::R;
    shrinking_factor::S=0.025,
    limit_fraction::Real=0.01,
    limit_number::Integer=1000,
    limit_radius::Number=zero(R),
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
) where {T<:Number,R<:Number,S<:Real}
    0 < shrinking_factor < 1 ||
        throw(ArgumentError("shrinking_factor must be between 0 and 1, got $shrinking_factor"))
    0 ≤ limit_fraction ≤ 1 ||
        throw(ArgumentError("limit_fraction must be between 0 and 1, got $limit_fraction"))
    _check_radius("r_start", r_start)
    _check_radius("limit_radius", limit_radius)

    # colnorm2 converts the center to the element type of the positions; float returns float
    # arrays without copying
    pos = float(pos)
    Base.require_one_based_indexing(pos)
    _check_same_particles("pos", pos, "mass", mass)

    # the center is updated in place, so it is a new vector even if r0 is given
    r₀ = zeros(float(T), size(pos, 1))
    if !isnothing(r0)
        length(r0) == length(r₀) ||
            throw(DimensionMismatch("r0 must have $(length(r₀)) elements, got $(length(r0))"))
        copyto!(r₀, r0)
    end
    r₀_prev = similar(r₀)
    shrink = oneunit(S) - shrinking_factor
    r²_max = r_start^2
    r²_limit = limit_radius^2

    # positions and weights (masses without units) of the particles in the current sphere; the
    # first n columns are used, and particles leaving the sphere are removed in place
    r² = colnorm2(pos, r₀)
    _check_no_nan(r²)
    ind = findall(≤(r²_max), r²)
    n = length(ind)
    n > 0 || throw(ArgumentError("no particles within r_start = $r_start of r0"))
    _check_equal_mass(mass)
    sphere_pos = pos[:, ind]
    sphere_w = _sphere_weights(mass, ind)
    # weighted sum of the positions in the sphere, in at least Float64 precision
    possum = zeros(typeof(oneunit(float(T)) * 1.0), size(pos, 1))
    wsum = _weighted_sum!(possum, sphere_pos, sphere_w, n)

    # get number limit for when the algorithm should stop; at least 1, so that the loop ends when
    # the sphere is empty
    nlimit = max(1, min(limit_number, ceil(Int, limit_fraction * n)))
    r²_last = r²_max
    n_last = n
    iterations = 0
    while n ≥ nlimit && r²_max ≥ r²_limit
        _check_total_mass(wsum)
        copyto!(r₀_prev, r₀)
        r₀ .= possum ./ wsum
        iterations += 1
        r²_last = r²_max
        n_last = n
        # the center of a single particle or of particles at the same position is their position, which stays within
        # every smaller sphere
        if _have_same_position(sphere_pos, n)
            reason = n == 1 ? :single_particle : :same_position
            return (; center=r₀, radius=_with_precision_of(T, sqrt(r²_last)), n=n_last, iterations, reason)
        end
        r²_max *= shrink^2

        # the new sphere lies within the last one if the center moved by less than the difference
        # of their radii; then only the particles of the last sphere can be in the new one
        shift = sqrt(sum(i -> abs2(r₀[i] - r₀_prev[i]), eachindex(r₀, r₀_prev)))
        if sqrt(r²_max) + shift ≤ sqrt(r²_last)
            n, wsum = _keep_within!(possum, sphere_pos, sphere_w, n, r₀, r²_max)
        else
            ind = findall(≤(r²_max), colnorm2(pos, r₀))
            n = length(ind)
            sphere_pos = pos[:, ind]
            sphere_w = _sphere_weights(mass, ind)
            wsum = _weighted_sum!(possum, sphere_pos, sphere_w, n)
        end
    end

    reason = n < nlimit ? :limit_number : :limit_radius
    return (; center=r₀, radius=_with_precision_of(T, sqrt(r²_last)), n=n_last, iterations, reason)
end

function center_of_mass_iterative_info(
    p::AbstractParticles,
    r_start::Number;
    posprop=:pos,
    massprop=:mass,
    kwargs...,
)
    center_of_mass_iterative_info(_get_property(p, posprop), _get_property(p, massprop), r_start; kwargs...)
end

# Weights of the particles in the sphere, or `nothing` for equal masses, which do not affect the mean position. The weights
# are changed in place, so they are copied to a `Vector`, also from lazy arrays like the masses of all particles of a
# collection.
function _sphere_weights(mass::AbstractVector, ind)
    w = CosmoParticles.ustrip_lazy(view(mass, ind))
    return copyto!(Vector{float(eltype(w))}(undef, length(w)), w)
end
_sphere_weights(::Union{Number,Nothing,AbstractFillVector}, _) = nothing

_weight(w::AbstractVector, j) = w[j]
_weight(::Nothing, _) = true

# Whether the first n positions are all the same
_have_same_position(sphere_pos, n) =
    all(j -> all(d -> sphere_pos[d, j] == sphere_pos[d, 1], axes(sphere_pos, 1)), 2:n)

# Sets `possum` to the weighted sum of the first n positions and returns the sum of the weights.
function _weighted_sum!(possum, sphere_pos, sphere_w, n)
    fill!(possum, zero(eltype(possum)))
    wsum = 0.0
    for j in 1:n
        wj = _weight(sphere_w, j)
        for d in eachindex(possum)
            possum[d] += wj * sphere_pos[d, j]
        end
        wsum += wj
    end
    return wsum
end

# Moves the particles among the first n that lie within the sphere to the front, sets `possum` to
# their weighted sum of positions, and returns their number and the sum of their weights.
function _keep_within!(possum, sphere_pos, sphere_w, n, r₀, r²_max)
    fill!(possum, zero(eltype(possum)))
    wsum = 0.0
    k = 0
    for j in 1:n
        r² = zero(abs2(zero(eltype(sphere_pos))))
        for d in eachindex(r₀)
            r² += abs2(sphere_pos[d, j] - r₀[d])
        end
        r² ≤ r²_max || continue
        k += 1
        wj = _weight(sphere_w, j)
        for d in eachindex(possum)
            sphere_pos[d, k] = sphere_pos[d, j]
            possum[d] += wj * sphere_pos[d, k]
        end
        isnothing(sphere_w) || (sphere_w[k] = wj)
        wsum += wj
    end
    return k, wsum
end
