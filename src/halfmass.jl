"""
    half_mass_radius(pos::AbstractMatrix{<:Number}, mass=nothing; kwargs...)
    half_mass_radius(r²::AbstractVector{<:Number}, mass=nothing; kwargs...)
    half_mass_radius(p::AbstractParticles; posprop=:pos, massprop=:mass, r2prop=nothing, kwargs...)

Returns the half-mass radius of the particles around `r0` within radius `rmax`, or of all
particles if `rmax` is `nothing`.

The particles are given by their positions `pos`, a ``d × N`` matrix for any dimension ``d``, by
their squared radii `r²`, or as [`AbstractParticles`](@extref CosmoParticles.AbstractParticles)
with the properties `posprop` and `massprop`, or `r2prop` for squared radii. The masses are a
vector, or a number, a [`Fill`](@extref FillArrays.Fill) vector or `nothing` for equal masses.
Throws an error if there are no particles, if a radius is `NaN`, or if the total mass is not
positive and finite.

# Keyword arguments
- `r0::Union{AbstractVector{<:Number},Nothing}=nothing`: center from which the radii are measured;
  `nothing` means it uses the origin. Only for positions, not for `r²` or `r2prop`.
- `rmax::Union{Number,Nothing}=nothing`: radius within which the particles are considered
- `sortalg=nothing`: sorting algorithm passed to
  [`usortperm`](@extref FastUnitfulOperations.usortperm) as `alg` to sort the particles by
  radius, e.g. [`QuickSort`](@extref Base.Sort.QuickSort) or a multithreaded algorithm. With
  `nothing`, the particles around half the mass are selected without sorting all particles, which
  is 1.5–4 times faster than single-threaded sorting for 10⁴–10⁷ particles.
- `sorted=false`: whether `r²` is sorted in increasing order, which skips the sorting

# Examples
```jldoctest
julia> using CosmoParticles, FillArrays

julia> pos = [1.0 0.0 -2.0 0.0; 0.0 3.0 0.0 -4.0];

julia> mass = [4.0, 1.0, 1.0, 1.0];

julia> half_mass_radius(pos, mass)
1.6

julia> half_mass_radius(pos, Fill(1.0, 4))
2.5

julia> half_mass_radius(pos, mass; rmax=2.5)
1.2

julia> r0 = [1.0, 2.0];

julia> half_mass_radius(pos .+ r0, mass; r0)
1.6

julia> r² = colnorm2(pos);

julia> half_mass_radius(r², mass)
1.6

julia> p = Particles(:dm, :pos => pos, :mass => mass);

julia> half_mass_radius(p)
1.6
```
"""
function half_mass_radius(pos::AbstractMatrix{<:Number}, mass=nothing; r0=nothing, kwargs...)
    r² = isnothing(r0) ? colnorm2(pos) : colnorm2(pos, r0)
    return half_mass_radius(r², mass; kwargs...)
end

function half_mass_radius(
    r²::AbstractVector{<:Number},
    mass::AbstractVector{<:Number};
    rmax::Union{Number,Nothing}=nothing,
    sortalg=nothing,
    sorted=false,
)
    _check_same_particles("r²", r², "mass", mass)
    _check_no_nan(r²)
    _check_radius("rmax", rmax)

    if !isnothing(rmax)
        if sorted
            lastind = searchsortedlast(r², rmax^2)
            r² = @view r²[begin:lastind]
            mass = @view mass[begin:lastind]
        else
            mask = r² .≤ rmax^2
            r² = r²[mask]
            mass = mass[mask]
        end
    end
    isempty(r²) && _throw_no_particles(rmax)

    m = CosmoParticles.ustrip_lazy(mass)
    sorted && return _half_mass_radius_sorted(r², m, eachindex(r²))
    isnothing(sortalg) && return _half_mass_radius_select(r², m)
    return _half_mass_radius_sorted(r², m, usortperm(r²; alg=sortalg))
end

# `perm` lists the indices of `r²` and `m` in order of increasing radius. Only the mass ratios
# matter, so `m` has no units; the masses are summed in at least Float64 precision.
function _half_mass_radius_sorted(r², m, perm)
    S = promote_type(eltype(m), Float64)
    total = sum(S, m)
    _check_total_mass(total)
    half = total / 2

    # find the first particle whose middle cumulative mass exceeds half the total mass, and
    # interpolate between it and the previous particle
    cumul = zero(S) # mass of all particles before the current one
    c_prev = zero(S)
    j_prev = first(perm)
    for j in perm
        c = cumul + m[j] / 2
        if c > half
            j == first(perm) && return sqrt(r²[j])
            return _interpolate_radius(r²[j_prev], r²[j], c_prev, c, half)
        end
        cumul += m[j]
        c_prev = c
        j_prev = j
    end

    # half the total mass is at the middle of the outermost particle
    return sqrt(r²[j_prev])
end

# Radius between the particles with squared radii r²_prev and r², linearly interpolated at `half`
# between their cumulative masses c_prev and c.
function _interpolate_radius(r²_prev, r², c_prev, c, half)
    r_prev = sqrt(r²_prev)
    r = sqrt(r²)
    t = oftype(one(r), (half - c_prev) / (c - c_prev)) # dimensionless, in the precision of r
    return r_prev + t * (r - r_prev)
end

# Same result as `_half_mass_radius_sorted` without sorting all particles: a weighted quickselect
# finds the particle k at which the cumulative mass exceeds half the total mass. Partitioning the
# particles around a pivot radius moves those closer than the pivot to the front; only the part
# that contains k is partitioned further. Particles with equal radii are ordered by index, as in a
# stable sort.
function _half_mass_radius_select(r², m)
    n = length(r²)
    S = promote_type(eltype(m), Float64)
    v = copyto!(Vector{eltype(r²)}(undef, n), r²)
    w = copyto!(Vector{S}(undef, n), m)
    id = collect(1:n) # original positions, which order particles with equal radii
    total = sum(w)
    _check_total_mass(total)
    half = total / 2

    # v[lo:hi] contains k; all particles in v[1:lo-1] come before it in sorted order and all in
    # v[hi+1:end] after it. `before` is the mass of v[1:lo-1]. Short ranges are sorted directly.
    lo, hi = 1, n
    before = zero(S)
    while hi - lo ≥ 32
        p = _median_of_three(v[lo], v[(lo + hi) ÷ 2], v[hi])
        lt, gt, mass_less, mass_equal = _partition3!(v, w, id, lo, hi, p)
        if before + mass_less > half
            # k is closer than the pivot
            hi = lt - 1
        elseif before + mass_less + mass_equal > half
            # k has the pivot radius: v[lt:gt] only needs to be ordered by index
            before += mass_less
            lo, hi = lt, gt
            break
        else
            # k is farther than the pivot
            before += mass_less + mass_equal
            lo = gt + 1
        end
    end

    # order the remaining range by radius and index, and find k in it
    perm = sortperm(collect(zip(view(v, lo:hi), view(id, lo:hi))))
    v[lo:hi] = v[lo:hi][perm]
    w[lo:hi] = w[lo:hi][perm]
    id[lo:hi] = id[lo:hi][perm]
    # k is the first particle whose cumulative mass including itself exceeds half the total mass,
    # or the last one in the range; `before` becomes the mass of all particles before k
    k = lo
    while k < hi && before + w[k] ≤ half
        before += w[k]
        k += 1
    end

    # interpolate between the middles of k and its predecessor, or of k and its successor; these
    # can lie outside v[lo:hi] and are then the closest particles outside of it in sorted order
    c = before + w[k] / 2
    if c > half
        prev = k > lo ? k - 1 : _argmax_before(v, id, lo)
        isnothing(prev) && return sqrt(v[k])
        return _interpolate_radius(v[prev], v[k], before - w[prev] / 2, c, half)
    else
        next = k < hi ? k + 1 : _argmin_after(v, id, hi)
        isnothing(next) && return sqrt(v[k])
        return _interpolate_radius(v[k], v[next], c, before + w[k] + w[next] / 2, half)
    end
end

_median_of_three(a, b, c) = a < b ? (b < c ? b : max(a, c)) : (a < c ? a : max(b, c))

# Partitions v[lo:hi] (with w and id) into values less than, equal to, and greater than p. Returns
# the range lt:gt of the values equal to p and the masses of the values less than and equal to p.
function _partition3!(v, w, id, lo, hi, p)
    lt, i, gt = lo, lo, hi
    mass_less = zero(eltype(w))
    mass_equal = zero(eltype(w))
    while i ≤ gt
        if v[i] < p
            mass_less += w[i]
            _swap!(v, w, id, i, lt)
            lt += 1
            i += 1
        elseif v[i] > p
            _swap!(v, w, id, i, gt)
            gt -= 1
        else
            mass_equal += w[i]
            i += 1
        end
    end
    return lt, gt, mass_less, mass_equal
end

function _swap!(v, w, id, i, j)
    v[i], v[j] = v[j], v[i]
    w[i], w[j] = w[j], w[i]
    id[i], id[j] = id[j], id[i]
    return nothing
end

# position of the last particle in sorted order among v[1:lo-1], or nothing if there is none
function _argmax_before(v, id, lo)
    lo > 1 || return nothing
    best = 1
    for i in 2:(lo - 1)
        (v[i], id[i]) > (v[best], id[best]) && (best = i)
    end
    return best
end

# position of the first particle in sorted order among v[hi+1:end], or nothing if there is none
function _argmin_after(v, id, hi)
    hi < length(v) || return nothing
    best = hi + 1
    for i in (hi + 2):lastindex(v)
        (v[i], id[i]) < (v[best], id[best]) && (best = i)
    end
    return best
end

function half_mass_radius(
    r²::AbstractVector{<:Number},
    mass::Union{Number,Nothing,AbstractFillVector}=nothing;
    rmax::Union{Number,Nothing}=nothing,
    sortalg=nothing, # unused (partialsort), accepted so that all methods take the same keywords
    sorted=false,
)
    _check_same_particles("r²", r², "mass", mass)
    _check_no_nan(r²)
    _check_radius("rmax", rmax)

    if !isnothing(rmax)
        if sorted
            lastind = searchsortedlast(r², rmax^2)
            r² = @view r²[begin:lastind]
        else
            mask = r² .≤ rmax^2
            r² = r²[mask]
        end
    end

    n = length(r²)
    n > 0 || _throw_no_particles(rmax)
    _check_equal_mass(mass)

    # median radius: the middle element for odd n, the mean of the two middle elements for even n
    k = (n + 1) ÷ 2
    if sorted
        r1 = r²[firstindex(r²) + k - 1]
        r2 = r²[lastindex(r²) - k + 1]
    else
        # partialsort selects by index in the sorted vector, which has the axes of r²
        i = firstindex(r²) + k - 1
        r1, r2 = iseven(n) ? partialsort(r², i:(i + 1)) : (r=partialsort(r², i); (r, r))
    end

    return 1 // 2 * (sqrt(r1) + sqrt(r2))
end

function half_mass_radius(p::AbstractParticles; posprop=:pos, massprop=:mass, r2prop=nothing, kwargs...)
    if !isnothing(r2prop)
        haskey(kwargs, :r0) && throw(ArgumentError("r0 cannot be combined with r2prop"))
        return half_mass_radius(_get_property(p, r2prop), _get_property(p, massprop); kwargs...)
    else
        return half_mass_radius(_get_property(p, posprop), _get_property(p, massprop); kwargs...)
    end
end
