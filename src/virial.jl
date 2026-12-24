# Gravitational constant in kpc (km/s)² / M⊙
const _G = ustrip(u"kpc*km^2/s^2/Msun", 1.0 * Unitful.G)

# Proton mass divided by twice the Boltzmann constant in K / (km/s)²
const _MP_OVER_2K = ustrip(u"K*s^2/km^2", Unitful.mp / (2 * Unitful.k))

# The mass in M⊙. Masses of 0 and NaN are valid, since group catalogs contain them for halos without a mass.
function _solar_masses(m::Number)
    m < zero(m) && throw(ArgumentError("the mass must not be negative, got $m"))
    return m isa Real ? m : ustrip(u"Msun", m)
end

# `val` in the floating-point type of the mass `m`, and with the unit `u` if the mass has units
_like_mass(m::Real, val, u) = _with_precision_of(typeof(m), val)
_like_mass(m::Number, val, u) = _with_precision_of(typeof(m), val) * u

# Radius of a sphere with the mass m and the mean density ρ, and the circular velocity at this radius, which is
# sqrt(G m / r) with m = 4π/3 ρ r³ inserted, so that it is also valid for a mass of 0.
_sphere_radius(m::Real, ρ) = cbrt(3 * m / (4π * ρ))
_sphere_velocity(m::Real, ρ) = sqrt(4π / 3 * _G * ρ) * _sphere_radius(m, ρ)

_virial_radius(m::Real, c, z, definition) = _sphere_radius(m, _overdensity_threshold(c, z, definition))
_virial_velocity(m::Real, c, z, definition) = _sphere_velocity(m, _overdensity_threshold(c, z, definition))

"""
    virial_radius(m::Number, snapshot::AbstractSnapshot, definition::AbstractString)
    virial_radius(m::Number, c::Cosmology.AbstractCosmology, z::Real, definition::AbstractString)

Returns the physical radius in kpc of a halo with the mass `m` for a spherical overdensity `definition`, e.g., `"200c"`
or `"vir"` (see [`overdensity_threshold`](@ref)).

The mass is in M⊙, unless it has units, in which case the radius has units too. The radius has the
floating-point type of the mass. Group catalogs contain masses of 0 or `NaN` for some halos, for which the
radius is 0 or `NaN`, respectively.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(virial_radius(1e12, c, 0, "200c"); digits=1)
206.3

julia> round(u"kpc", virial_radius(1e12u"Msun", c, 0, "200c"); digits=1)
206.3 kpc
```
"""
virial_radius(m::Number, c::AbstractCosmology, z::Real, definition::AbstractString) =
    _like_mass(m, _virial_radius(_solar_masses(m), c, z, definition), u"kpc")

"""
    virial_velocity(m::Number, snapshot::AbstractSnapshot, definition::AbstractString)
    virial_velocity(m::Number, c::Cosmology.AbstractCosmology, z::Real, definition::AbstractString)

Returns the circular velocity ``\\sqrt{Gm/r}`` in km/s at the [`virial_radius`](@ref) ``r`` of a halo with the mass `m`
for a spherical overdensity `definition`, e.g., `"200c"` or `"vir"` (see [`overdensity_threshold`](@ref)).

The mass is in M⊙, unless it has units, in which case the velocity has units too. The velocity has the
floating-point type of the mass. Group catalogs contain masses of 0 or `NaN` for some halos, for which the
velocity is 0 or `NaN`, respectively.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(virial_velocity(1e12, c, 0, "200c"); digits=1)
144.4
```
"""
virial_velocity(m::Number, c::AbstractCosmology, z::Real, definition::AbstractString) =
    _like_mass(m, _virial_velocity(_solar_masses(m), c, z, definition), u"km/s")

"""
    virial_temperature(m::Number, snapshot::AbstractSnapshot, definition::AbstractString; mu=0.59)
    virial_temperature(m::Number, c::Cosmology.AbstractCosmology, z::Real, definition::AbstractString; mu=0.59)

Returns the virial temperature ``μ m_p v² / 2k`` in K of a halo with the mass `m`, where ``v`` is its
[`virial_velocity`](@ref) for a spherical overdensity `definition`, e.g., `"200c"` or `"vir"` (see
[`overdensity_threshold`](@ref)). This is the definition of
[Barkana & Loeb (2001)](https://scixplorer.org/abs/2001PhR...349..125B/abstract).

The mass is in M⊙, unless it has units, in which case the temperature has units too. The temperature has the
floating-point type of the mass. Group catalogs contain masses of 0 or `NaN` for some halos, for which the
temperature is 0 or `NaN`, respectively.

# Keyword arguments
- `mu::Real=0.59`: mean molecular weight ``μ`` of the gas in units of the proton mass; the default is that of fully
  ionized primordial gas, while neutral primordial gas has 1.22
- `μ::Real`: alternative name of `mu`

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round(virial_temperature(1e12, c, 0, "200c"); sigdigits=3)
745000.0
```
"""
function virial_temperature(
    m::Number,
    c::AbstractCosmology,
    z::Real,
    definition::AbstractString;
    mu::Union{Real,Nothing}=nothing,
    μ::Union{Real,Nothing}=nothing,
)
    isnothing(mu) ||
        isnothing(μ) ||
        throw(ArgumentError("mu and μ are the same argument, so only one can be given"))
    weight = something(mu, μ, 0.59)
    weight > 0 || throw(ArgumentError("the mean molecular weight must be positive, got $weight"))
    v = _virial_velocity(_solar_masses(m), c, z, definition)
    return _like_mass(m, weight * _MP_OVER_2K * v^2, u"K")
end
