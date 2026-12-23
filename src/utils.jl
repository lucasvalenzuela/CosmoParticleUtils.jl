# Whether the numbers have units. Values with and without units cannot be combined, since the units of the values
# without units would be ambiguous.
_isunitful(::Type{T}) where {T<:Number} = !(T <: Real)

function _check_same_unitful(name1, x1, name2, x2)
    _isunitful(eltype(x1)) == _isunitful(eltype(x2)) ||
        throw(ArgumentError("either both or none of $name1 and $name2 must have units"))
    return nothing
end

_check_same_axes(name1, x1, name2, x2) =
    axes(x1) == axes(x2) ||
    throw(DimensionMismatch("$name1 and $name2 must have the same indices, got $(axes(x1)) and $(axes(x2))"))
