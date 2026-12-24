# Largest amount by which formation scale factors may exceed that of the snapshot with `future=:error`, relative to it.
# They are often stored as `Float32`, while the scale factor of the snapshot is a `Float64`.
const _SCALE_FACTOR_RTOL = 1e-6

# Largest step in the logarithm of the scale factor between the tabulated lookback times for the relative tolerance `rtol`.
# The relative error of the ages is about 2 step⁴ or less, so it is a few times smaller than `rtol`.
_log_scale_factor_step(rtol) = (rtol / 10)^(1 / 4)

"""
    stellar_ages(a_form::AbstractArray{<:Real}, snapshot::AbstractSnapshot; kwargs...)
    stellar_ages(a_form::AbstractArray{<:Real}, c::Cosmology.AbstractCosmology, z::Real; kwargs...)

Returns the ages in Gyr at the snapshot, or at redshift `z` for the
[cosmology](@extref Cosmology.AbstractCosmology) `c`, of stars that formed at the scale factors `a_form`.

Simulation outputs can hold stars with formation scale factors larger than that of the snapshot. Their ages are negative
by default, see `future`. The scale factors have to be positive, so the wind particles of IllustrisTNG have to be
removed first. The ages are interpolated in a table of lookback times and have the floating-point type of `a_form`.

See [`add_stellar_ages!`](@ref) for adding the ages to the particles of a halo.

# Keyword arguments
- `unitful::Bool=false`: whether the ages are returned with the unit Gyr
- `future::Symbol=:negative`: how stars that form after the snapshot are treated:
  - `:negative`: their ages are negative, the time from their formation back to the snapshot
  - `:zero`: their ages are 0
  - `:error`: an error is thrown, except for differences within the rounding of the stored scale factors, for which the
    ages are 0
- `rtol::Real=1e-7`: relative tolerance of the ages, at least 1e-10. Smaller values need a larger table, which only
  matters for few stars. The precision of `a_form` also limits that of the ages, to about 1e-7 for `Float32`, and less
  for stars that formed shortly before the snapshot.

# Examples
```jldoctest
julia> c = cosmology(; h=0.7, OmegaM=0.3);

julia> round.(u"Gyr", stellar_ages([0.25, 0.5], c, 1.0; unitful=true); digits=2)
2-element Vector{Quantity{Float64, 𝐓, Unitful.FreeUnits{(Gyr,), 𝐓, nothing}}}:
 3.64 Gyr
 0.0 Gyr

julia> round.(stellar_ages([0.25, 0.6], c, 1.0); digits=2)
2-element Vector{Float64}:
  3.64
 -1.6

julia> snapshot = get_last_snapshot(sim);

julia> stellar_ages([0.25, 0.5], snapshot) == stellar_ages([0.25, 0.5], cosmology(sim), redshift(snapshot))
true
```
"""
function stellar_ages(
    a_form::AbstractArray{<:Real},
    c::AbstractCosmology,
    z::Real;
    unitful::Bool=false,
    future::Symbol=:negative,
    rtol::Real=1e-7,
)
    1e-10 <= rtol < 1 || throw(ArgumentError("rtol must be at least 1e-10 and below 1, got $rtol"))
    future in (:negative, :zero, :error) ||
        throw(ArgumentError("future must be :negative, :zero, or :error, got :$future"))
    _check_redshift(z)
    a_obs = Float64(Cosmology.scale_factor(z))
    T = float(eltype(a_form))
    isempty(a_form) && return _with_unit(similar(a_form, T), Val(unitful))

    a_min, a_max = Float64.(extrema(a_form))
    # the comparison is false for NaN
    a_min > 0 ||
        throw(ArgumentError("the formation scale factors must be positive, but the smallest is $a_min"))
    isfinite(a_max) || throw(ArgumentError("the formation scale factors must be finite"))
    future === :error &&
        a_max > a_obs * (1 + _SCALE_FACTOR_RTOL) &&
        throw(
            ArgumentError(
                "the formation scale factor $a_max is larger than the scale factor $a_obs of the snapshot",
            ),
        )

    step = _log_scale_factor_step(Float64(rtol))
    past = LookbackTable(c, a_obs, min(a_min, a_obs), step)
    if future === :negative && a_max > a_obs
        after = LookbackTable(c, a_obs, a_max, step)
        ages = map(a -> T(a > a_obs ? after(a) : past(a)), a_form)
    else
        ages = map(a -> T(a > a_obs ? 0.0 : past(a)), a_form)
    end
    return _with_unit(ages, Val(unitful))
end

_with_unit(ages, ::Val{false}) = ages
_with_unit(ages, ::Val{true}) = ages * u"Gyr"

# Lookback times in Gyr from the scale factor `a_obs` to scale factors between `a_obs` and `a_end`, tabulated at equal
# steps `dx`, which are at most `step`, in `x = log(a_obs / a)`, together with their derivatives by `x`, which are the Hubble times. The steps and
# the lookback times are negative for `a_end > a_obs`.
struct LookbackTable
    a_obs::Float64
    dx::Float64
    times::Vector{Float64}
    hubble_times::Vector{Float64}
end

function LookbackTable(c::AbstractCosmology, a_obs::Float64, a_end::Float64, step::Float64)
    x_end = log(a_obs / a_end)
    n = max(1, ceil(Int, abs(x_end) / step))
    dx = iszero(x_end) ? step : x_end / n
    hubble(x) = Float64(ustrip(u"Gyr", hubble_time(c, exp(x) / a_obs - 1)))

    hubble_times = [hubble(i * dx) for i in 0:n]
    times = zeros(n + 1)
    for i in 1:n
        # Simpson's rule
        integral = dx / 6 * (hubble_times[i] + 4 * hubble((i - 0.5) * dx) + hubble_times[i + 1])
        times[i + 1] = times[i] + integral
    end
    return LookbackTable(a_obs, dx, times, hubble_times)
end

# Cubic Hermite interpolation
function (table::LookbackTable)(a::Real)
    x = log(table.a_obs / a) / table.dx
    i = clamp(floor(Int, x) + 1, 1, length(table.times) - 1)
    s = x - (i - 1)
    t1, t2 = table.times[i], table.times[i + 1]
    d1, d2 = table.dx * table.hubble_times[i], table.dx * table.hubble_times[i + 1]
    return t1 + s * (d1 + s * (3 * (t2 - t1) - 2 * d1 - d2 + s * (2 * (t1 - t2) + d1 + d2)))
end

"""
    add_stellar_ages!(pc::AbstractSimulationParticleCollection; kwargs...) -> pc

Adds the ages of the stars at the snapshot of the particles as the property `ageprop`, computed with
[`stellar_ages`](@ref) from their formation scale factors `aprop`.

The particles `pc` can be those of a [halo or subhalo](@extref CosmoReaderBase.AbstractHalo), or any
[other particles](@extref CosmoReaderBase.AbstractSimulationParticleCollection) read from a snapshot of a cosmological
simulation. The ages are in Gyr, with units if the particles were read with units. Particles without stars are left
unchanged. This method is available when CosmoReaderBase is loaded, as it is by the readers built on it.

# Keyword arguments
- `ptype::Symbol=:stars`: the particle type of the stars
- `aprop::Symbol=:a_form`: the property with the formation scale factors
- `ageprop::Symbol=:age`: the property that the ages are stored as
- `future::Symbol=:negative`: how stars that form after the snapshot are treated, see [`stellar_ages`](@ref)
- `rtol::Real=1e-7`: relative tolerance of the ages, see [`stellar_ages`](@ref)

# Examples
```jldoctest
julia> snapshot = get_last_snapshot(sim);

julia> halo = Halo(snapshot, 1);

julia> halo.stars = Particles(:stars, :a_form => [0.25, 0.5]);

julia> add_stellar_ages!(halo);

julia> halo.stars.age == stellar_ages([0.25, 0.5], snapshot)
true
```
"""
function add_stellar_ages! end
