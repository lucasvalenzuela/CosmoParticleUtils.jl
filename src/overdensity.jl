# Physical densities in M⊙/kpc³
function _critical_density(c::AbstractCosmology, z::Real)
    _check_redshift(z)
    return ustrip(u"Msun/kpc^3", 3 * Cosmology.H(c, z)^2 / (8π * Unitful.G))
end
function _mean_density(c::AbstractCosmology, z::Real)
    _check_redshift(z)
    return c.Ω_m * _critical_density(c, 0) * (1 + z)^3
end

function _overdensity_threshold(c::AbstractCosmology, z::Real, definition::AbstractString)
    definition == "vir" && return _virial_overdensity(c, z) * _critical_density(c, z)
    m = match(r"^([1-9]\d*)([cm])$", definition)
    isnothing(m) && throw(
        ArgumentError("the definition must be \"vir\" or like \"200c\" or \"200m\", got $(repr(definition))"),
    )
    Δ = parse(Int, m[1]::AbstractString)
    return Δ * (m[2] == "c" ? _critical_density(c, z) : _mean_density(c, z))
end

# Converts the physical density `ρ` in M⊙/kpc³ at redshift `z`, and returns it in the floating-point type of `z`.
function _convert_density(ρ::Real, z::Real; units::Symbol=:physical, unitful::Bool=false)
    units in (:physical, :comoving) ||
        throw(ArgumentError("units must be :physical or :comoving, got :$units"))
    val = _with_precision_of(typeof(z), units === :comoving ? ρ / (1 + z)^3 : ρ)
    return unitful ? val * u"Msun/kpc^3" : val
end

"""
    critical_density(snapshot::AbstractSnapshot; units=:physical, unitful=false)
    critical_density(c::Cosmology.AbstractCosmology, z::Real; units=:physical, unitful=false)

Returns the critical density ``3H² / 8πG`` of the universe in M⊙/kpc³
at the redshift of the [snapshot](@extref CosmoReaderBase.AbstractSnapshot), or at `z` for the
[cosmology](@extref Cosmology.AbstractCosmology) `c`.

# Keyword arguments
- `units::Symbol=:physical`: `:physical`, or `:comoving` for the mass per comoving volume
- `unitful::Bool=false`: whether the density is returned with units

The density has the floating-point type of `z`.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(critical_density(c, 0); digits=2)
135.99

julia> round(u"Msun/kpc^3", critical_density(c, 0; unitful=true); digits=2)
135.99 M⊙ kpc^-3
```
"""
critical_density(c::AbstractCosmology, z::Real; kwargs...) =
    _convert_density(_critical_density(c, z), z; kwargs...)

"""
    mean_density(snapshot::AbstractSnapshot; units=:physical, unitful=false)
    mean_density(c::Cosmology.AbstractCosmology, z::Real; units=:physical, unitful=false)

Returns the mean matter density of the universe in M⊙/kpc³
at the redshift of the [snapshot](@extref CosmoReaderBase.AbstractSnapshot), or at `z` for the
[cosmology](@extref Cosmology.AbstractCosmology) `c`.

# Keyword arguments
- `units::Symbol=:physical`: `:physical`, or `:comoving` for the mass per comoving volume
- `unitful::Bool=false`: whether the density is returned with units

The density has the floating-point type of `z`.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(mean_density(c, 1); digits=2)
326.38

julia> mean_density(c, 1; units=:comoving) ≈ mean_density(c, 0)
true
```
"""
mean_density(c::AbstractCosmology, z::Real; kwargs...) = _convert_density(_mean_density(c, z), z; kwargs...)

"""
    virial_overdensity(snapshot::AbstractSnapshot)
    virial_overdensity(c::Cosmology.FlatLCDM, z::Real)

Returns the mean density of a virialized halo in units of the critical density from the spherical collapse model, with
the fit ``18π² + 82x - 39x²`` for ``x = Ω_m(z) - 1`` by
[Bryan & Norman (1998)](https://scixplorer.org/abs/1998ApJ...495...80B/abstract). The fit is only valid for a flat
universe with a cosmological constant, i.e., a [`FlatLCDM`](@extref Cosmology.FlatLCDM). Subfind
([Springel et al. 2001](https://scixplorer.org/abs/2001MNRAS.328..726S/abstract),
[Dolag et al. 2009](https://scixplorer.org/abs/2009MNRAS.399..497D/abstract)) uses it for the top-hat masses and radii of
halos. The result has the floating-point type of `z`.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(virial_overdensity(c, 0); digits=1)
101.1
```
"""
virial_overdensity(c::AbstractCosmology, z::Real) = _with_precision_of(typeof(z), _virial_overdensity(c, z))

function _virial_overdensity(c::FlatLCDM, z::Real)
    x = _mean_density(c, z) / _critical_density(c, z) - 1
    return 18π^2 + 82x - 39x^2
end

_virial_overdensity(c::AbstractCosmology, ::Real) = throw(
    ArgumentError(
        "the virial overdensity (\"vir\") is only available for a flat universe with a cosmological constant, got a $(nameof(typeof(c)))",
    ),
)

"""
    overdensity_threshold(snapshot::AbstractSnapshot, definition::AbstractString; kwargs...)
    overdensity_threshold(c::Cosmology.AbstractCosmology, z::Real, definition::AbstractString; kwargs...)

Returns the mean density in M⊙/kpc³ within the radius of a halo for the spherical overdensity `definition`:
- `"200c"`, `"500c"`, etc.: 200 or 500 times the [`critical_density`](@ref)
- `"200m"`, `"500m"`, etc.: 200 or 500 times the [`mean_density`](@ref)
- `"vir"`: [`virial_overdensity`](@ref) times the [`critical_density`](@ref)

# Keyword arguments
- `units::Symbol=:physical`: `:physical`, or `:comoving` for the mass per comoving volume
- `unitful::Bool=false`: whether the density is returned with units

The density has the floating-point type of `z`.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> overdensity_threshold(c, 0, "200c") ≈ 200 * critical_density(c, 0)
true

julia> overdensity_threshold(c, 0, "vir") ≈ virial_overdensity(c, 0) * critical_density(c, 0)
true
```
"""
overdensity_threshold(c::AbstractCosmology, z::Real, definition::AbstractString; kwargs...) =
    _convert_density(_overdensity_threshold(c, z, definition), z; kwargs...)


"""
    spherical_overdensity(halo::AbstractHalo, definition::AbstractString; r0=nothing, posprop=:pos, massprop=:mass)
    spherical_overdensity(halo::AbstractHalo, ρ::Number; r0=nothing, posprop=:pos, massprop=:mass)
    spherical_overdensity(pc::AbstractSimulationParticleCollection, definition::AbstractString; r0, posprop=:pos, massprop=:mass)
    spherical_overdensity(pc::AbstractParticleCollection, ρ::Number; r0, posprop=:pos, massprop=:mass)
    spherical_overdensity(p::AbstractParticles, ρ::Number; r0=nothing, posprop=:pos, massprop=:mass)
    spherical_overdensity(pos::AbstractMatrix{<:Number}, mass, ρ::Number; r0=nothing)
    spherical_overdensity(r²::AbstractVector{<:Number}, mass, ρ::Number)

Returns the radius `r` and the mass `m` of the sphere with the mean density `ρ` as a `NamedTuple` `(; r, m)`.

For a [halo](@extref CosmoReaderBase.AbstractHalo) or
[other particles read from a snapshot](@extref CosmoReaderBase.AbstractSimulationParticleCollection), `ρ` can be given
as the `definition` of an [`overdensity_threshold`](@ref), e.g., `"200c"`, at the snapshot. Otherwise, `ρ` has to be in
the units of the particles, e.g., in M⊙/kpc³ for positions in kpc and masses in M⊙. All particle types that a halo or
collection holds contribute to the mass. The masses are a vector, or a number for equal masses. If there are several
such spheres, the largest one is returned. `r` has the floating-point type of the positions or `r²`, and `m` that of the
masses.

The particles have to
- include all types of particles, since the density is that of the total matter,
- include all matter within the radius and reach beyond it. The particles that belong to a halo are not enough, since
  other matter lies within the radius too: with them alone, the `"vir"` masses of the most massive halos of TNG50-4 are
  6–7% too low at ``z = 0`` and 10–13% at ``z = 1``. Read all particles within a larger sphere with `readall=true` (see
  [`read_particles!`](@extref CosmoReaderBase.read_particles!)), and
- not be split by the border of a periodic box. This only matters for particles without a snapshot: those read for a
  halo never are, and for others read from a snapshot, the distances are periodic if the box is. Their positions must
  therefore not be rotated or scaled.

# Keyword arguments
- `r0::Union{AbstractVector{<:Number},Nothing}=nothing`: center of the sphere, in the coordinates of the particles.
  `nothing` means the [center of the halo](@extref CosmoReaderBase.get_center), whether its particles were read with
  `shift_to_center=true` or not, and the origin for `AbstractParticles` and positions. For collections that are not
  halos, and after rotating the positions of a halo, `r0` has to be given.
- `posprop::Symbol=:pos` and `massprop::Symbol=:mass`: the properties with the positions and masses

# Examples
```jldoctest
julia> pos = [1.0 0.0 -2.0 0.0; 0.0 1.0 0.0 0.0; 0.0 0.0 0.0 9.0];

julia> mass = [4.0, 4.0, 4.0, 4.0];

julia> r, m = spherical_overdensity(pos, mass, 0.3);

julia> m
12.0

julia> m / (4π / 3 * r^3) ≈ 0.3
true
```
"""
function spherical_overdensity(r²::AbstractVector{<:Number}, mass::AbstractVector{<:Number}, ρ::Number)
    _check_same_particles("r²", r², "mass", mass)
    _check_same_unitful("r²", r², "mass", mass)
    _check_same_unitful("mass", mass, "ρ", ρ)
    isempty(r²) && throw(ArgumentError("no particles given"))
    any(isnan, r²) && throw(ArgumentError("the squared radii must not contain NaN"))
    ρ > zero(ρ) || throw(ArgumentError("the density must be positive, got $ρ"))

    # mass of a sphere of radius 1 in the unit of the radii, in the unit of the masses
    unit_r = sqrt(oneunit(eltype(r²)))
    unit_m = oneunit(eltype(mass))
    sphere = Float64(4π / 3 * ρ * unit_r^3 / unit_m)

    x = copyto!(Vector{Float64}(undef, length(r²)), ustrip.(r²))
    w = copyto!(Vector{Float64}(undef, length(mass)), ustrip.(mass))
    any(<(0), w) && throw(ArgumentError("the masses must not be negative"))
    total = sum(w)
    _check_total_mass(total)

    n = _keep_within_density!(x, w, length(x), total, sphere)[1]
    n == length(x) && throw(
        ArgumentError("the mean density within all particles is above $ρ; include particles at larger radii"),
    )
    m = _mass_of_largest_sphere!(x, w, n, sphere)
    isnan(m) && throw(ArgumentError("the mean density around the center is below $ρ at all radii"))
    r = _with_precision_of(eltype(r²), cbrt(m / sphere)) * unit_r
    return (; r, m=_with_precision_of(eltype(mass), m) * unit_m)
end

# Mass of the largest sphere with at least the mean density among the first n particles, which have the squared radii `x`
# and the masses `w`, or NaN if there is none. `sphere` is the mass of a sphere of radius 1 with this density.
#
# No sphere can be larger than the one that all particles would fill at this density. Removing the particles outside of it
# reduces the mass and thereby the radius of that sphere, until it contains all remaining particles. This needs few passes
# through ever fewer particles, except if the mean density is close to the threshold over a large range of radii. The
# remaining particles are then sorted.
function _mass_of_largest_sphere!(x, w, n, sphere)
    remaining_work = 8n
    while n > 0
        remaining_work < n && return _mass_of_largest_sphere_sorted(view(x, 1:n), view(w, 1:n), sphere)
        remaining_work -= n
        mass = sum(view(w, 1:n))
        n_kept, x_max = _keep_within_density!(x, w, n, mass, sphere)
        # particles exactly at the center are always dense, but do not define a sphere by themselves
        n_kept == n && return x_max > 0 ? mass : NaN
        n = n_kept
    end
    return NaN
end

# Moves the particles within the radius of a sphere with the given mass to the front, and returns their number and their
# largest squared radius.
function _keep_within_density!(x, w, n, mass, sphere)
    x_sphere = cbrt(mass / sphere)^2
    k = 0
    x_max = 0.0
    for i in 1:n
        x[i] ≤ x_sphere || continue
        k += 1
        x[k], w[k] = x[i], w[i]
        x_max = max(x_max, x[k])
    end
    return k, x_max
end

function _mass_of_largest_sphere_sorted(x, w, sphere)
    enclosed = 0.0
    m = NaN
    for i in sortperm(x)
        enclosed += w[i]
        x[i] > 0 && x[i] ≤ cbrt(enclosed / sphere)^2 && (m = enclosed)
    end
    return m
end

spherical_overdensity(r²::AbstractVector{<:Number}, mass::Number, ρ::Number) =
    spherical_overdensity(r², Fill(mass, axes(r²)), ρ)

function spherical_overdensity(
    pos::AbstractMatrix{<:Number},
    mass::Union{Number,AbstractVector{<:Number}},
    ρ::Number;
    r0::Union{AbstractVector{<:Number},Nothing}=nothing,
)
    _check_three_dimensions(pos)
    r² = isnothing(r0) ? colnorm2(pos) : colnorm2(pos, r0)
    return spherical_overdensity(r², mass, ρ)
end

function spherical_overdensity(
    p::AbstractParticles,
    ρ::Number;
    posprop::Symbol=:pos,
    massprop::Symbol=:mass,
    kwargs...,
)
    return spherical_overdensity(_get_property(p, posprop), _get_property(p, massprop), ρ; kwargs...)
end

spherical_overdensity(
    pc::AbstractParticleCollection,
    ρ::Number;
    r0::AbstractVector{<:Number},
    posprop::Symbol=:pos,
    massprop::Symbol=:mass,
) = spherical_overdensity(pc.all, ρ; r0, posprop, massprop)

_check_three_dimensions(pos) =
    size(pos, 1) == 3 ||
    throw(DimensionMismatch("the positions must have three dimensions, got $(size(pos, 1))"))

# Squared distances of the particles to the closest periodic image of `r0` in a box with the given lengths, in the
# floating-point type of the positions.
function _periodic_distances2(pos::AbstractMatrix{T}, r0, lengths) where {T<:Number}
    _check_three_dimensions(pos)
    length(r0) == 3 || throw(DimensionMismatch("r0 must have 3 elements, got $(length(r0))"))
    x0, y0, z0 = r0
    Lx, Ly, Lz = lengths
    closest(Δ, L) = Δ - L * round(Δ / L)
    return map(axes(pos, 2)) do i
        x, y, z = closest(pos[1, i] - x0, Lx), closest(pos[2, i] - y0, Ly), closest(pos[3, i] - z0, Lz)
        _with_precision_of(T, abs2(x) + abs2(y) + abs2(z))
    end
end
