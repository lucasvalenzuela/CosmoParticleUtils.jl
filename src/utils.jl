# Whether the numbers have units. Values with and without units cannot be combined, since the units of the values
# without units would be ambiguous.
_isunitful(::Type{T}) where {T<:Number} = !(T <: Real)

function _check_same_unitful(name1, x1, name2, x2)
    _isunitful(eltype(x1)) == _isunitful(eltype(x2)) ||
        throw(ArgumentError("either both or none of $name1 and $name2 must have units"))
    return nothing
end

# `x` in the floating-point type that belongs to numbers of type `T`, with the unit of `x`. Results are computed in at least
# `Float64` precision and then converted to the type of the input with this function.
_with_precision_of(::Type{T}, x::Real) where {T<:Number} = convert(float(typeof(one(T))), x)
_with_precision_of(::Type{T}, x::Number) where {T<:Number} = _with_precision_of(T, ustrip(x)) * unit(x)

# Particles are the columns of matrices and the elements of vectors. A single value for all particles or `nothing` fits
# any particles.
_particle_axis(x::AbstractMatrix) = axes(x, 2)
_particle_axis(x::AbstractVector) = axes(x, 1)

function _check_same_particles(name1, x1, name2, x2)
    _particle_axis(x1) == _particle_axis(x2) || throw(
        DimensionMismatch(
            "$name1 and $name2 must have the same particle indices, got $(_particle_axis(x1)) and $(_particle_axis(x2))",
        ),
    )
    return nothing
end
_check_same_particles(_, _, _, ::Union{Number,Nothing}) = nothing

_check_no_nan(r²) = any(isnan, r²) && throw(ArgumentError("the squared radii must not contain NaN"))

# The property `prop` of the particles. The properties of all particles of a collection are missing for the particle types
# that do not have them.
function _get_property(p::AbstractParticles, prop::Symbol)
    val = p[prop]
    Missing <: eltype(val) &&
        throw(ArgumentError("some of the particle types do not have the property :$prop"))
    return val
end

_check_redshift(z) = z > -1 || throw(ArgumentError("the redshift must be larger than -1, got $z"))

function _check_radius(name, r)
    # the comparison is false for NaN
    r >= zero(r) || throw(ArgumentError("$name must not be negative or NaN, got $r"))
    return nothing
end
_check_radius(_, ::Nothing) = nothing

_check_total_mass(total) =
    total > zero(total) && isfinite(total) ||
    throw(ArgumentError("the total mass must be positive and finite, got $total"))

# Equal masses are given by a single value, and `nothing` stands for any valid mass. Other masses are checked by their sum.
_check_equal_mass(mass::Number) = _check_total_mass(mass)
_check_equal_mass(mass::AbstractFillVector) = _check_total_mass(FillArrays.getindex_value(mass))
_check_equal_mass(::Union{AbstractVector,Nothing}) = nothing

_throw_no_particles(::Nothing) = throw(ArgumentError("no particles given"))
_throw_no_particles(rmax) = throw(ArgumentError("no particles within rmax = $rmax"))
