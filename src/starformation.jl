"""
    star_formation_history(t::AbstractVector, mass_init::AbstractVector, edges::AbstractVector)
    star_formation_history(p::AbstractParticles, edges::AbstractVector; ageprop=:age, massprop=:iM)

Returns the star formation rate in M⊙/yr in each of the bins between consecutive `edges`: the initial mass of the
stars with `t` in the bin, divided by the width of the bin.

`t` are either the ages of the stars (see [`stellar_ages`](@ref)) or the times at which they formed, and `mass_init`
their initial masses. Times are in Gyr and masses in M⊙, unless both have units. The `edges` have to be in strictly
increasing order. A bin includes its lower edge, but not its upper edge, except for the last bin, which includes both.
Stars outside the edges are left out. The rates have the floating-point type of the masses.

For [`AbstractParticles`](@extref CosmoParticles.AbstractParticles), e.g., the stars of a halo after
[`add_stellar_ages!`](@ref), these are the properties `ageprop` and `massprop`.

# Examples
```jldoctest
julia> ages = [0.0, 0.5, 1.5, 3.0];

julia> mass_init = [1e9, 1e9, 4e9, 2e9];

julia> star_formation_history(ages, mass_init, [0.0, 1.0, 2.0])
2-element Vector{Float64}:
 2.0
 4.0

julia> star_formation_history(ages * u"Gyr", mass_init * u"Msun", [0, 2000] * u"Myr")
1-element Vector{Quantity{Float64, 𝐌 𝐓^-1, Unitful.FreeUnits{(M⊙, yr^-1), 𝐌 𝐓^-1, nothing}}}:
 3.0 M⊙ yr^-1
```
"""
function star_formation_history(
    t::AbstractVector{<:Number},
    mass_init::AbstractVector{<:Number},
    edges::AbstractVector{<:Number},
)
    _check_same_particles("t", t, "mass_init", mass_init)
    _check_same_unitful("t", t, "mass_init", mass_init)
    _check_same_unitful("t", t, "edges", edges)
    length(edges) >= 2 || throw(ArgumentError("there must be at least two edges, got $(length(edges))"))
    issorted(edges; lt=(<=)) && !any(isnan, edges) ||
        throw(ArgumentError("the edges must be in strictly increasing order"))
    any(isnan, t) && throw(ArgumentError("the ages or times must not contain NaN"))

    # one-based edges in the unit of `t`, so that finding the bins needs no conversions
    bins = _strip_to(eltype(t), edges)
    masses = zeros(length(bins) - 1)
    for i in eachindex(t, mass_init)
        x = ustrip(t[i])
        first(bins) <= x <= last(bins) || continue
        masses[min(searchsortedlast(bins, x), length(masses))] += ustrip(mass_init[i])
    end
    widths = diff(collect(edges))
    M = eltype(mass_init)
    return map((m, Δt) -> _with_precision_of(M, _formation_rate(m * oneunit(M), Δt)), masses, widths)
end

star_formation_history(
    p::AbstractParticles,
    edges::AbstractVector{<:Number};
    ageprop::Symbol=:age,
    massprop::Symbol=:iM,
) = star_formation_history(_get_property(p, ageprop), _get_property(p, massprop), edges)

_strip_to(::Type{<:Real}, edges) = collect(edges)
_strip_to(::Type{T}, edges) where {T<:Number} = ustrip.(unit(T), collect(edges))

_formation_rate(mass::Real, Δt::Real) = mass / (1e9 * Δt)
_formation_rate(mass::Number, Δt::Number) = uconvert(u"Msun/yr", mass / Δt)

"""
    star_formation_rate(ages::AbstractVector, mass_init::AbstractVector, Δt::Number)
    star_formation_rate(p::AbstractParticles, Δt::Number; ageprop=:age, massprop=:iM)

Returns the star formation rate in M⊙/yr averaged over the last `Δt`: the initial mass of the stars with ages between
0 and `Δt`, divided by `Δt`.

Stars with negative ages, which form after the snapshot, are left out. The ages (see [`stellar_ages`](@ref)) and `Δt`
are in Gyr and the initial masses `mass_init` in M⊙, unless all have units. The rate has the floating-point type of the
masses.

For [`AbstractParticles`](@extref CosmoParticles.AbstractParticles), e.g., the stars of a halo after
[`add_stellar_ages!`](@ref), these are the properties `ageprop` and `massprop`.

# Examples
```jldoctest
julia> ages = [0.02, 0.05, 1.5];

julia> mass_init = [1e8, 2e8, 4e9];

julia> star_formation_rate(ages, mass_init, 0.1)
3.0

julia> stars = Particles(:stars, :age => ages, :iM => mass_init);

julia> star_formation_rate(stars, 0.1)
3.0

julia> star_formation_rate(ages * u"Gyr", mass_init * u"Msun", 100u"Myr")
3.0 M⊙ yr^-1
```
"""
function star_formation_rate(ages::AbstractVector{<:Number}, mass_init::AbstractVector{<:Number}, Δt::Number)
    _check_same_particles("ages", ages, "mass_init", mass_init)
    _check_same_unitful("ages", ages, "mass_init", mass_init)
    _check_same_unitful("ages", ages, "Δt", Δt)
    Δt > zero(Δt) || throw(ArgumentError("Δt must be positive, got $Δt"))
    return only(star_formation_history(ages, mass_init, [zero(Δt), Δt]))
end

star_formation_rate(p::AbstractParticles, Δt::Number; ageprop::Symbol=:age, massprop::Symbol=:iM) =
    star_formation_rate(_get_property(p, ageprop), _get_property(p, massprop), Δt)
