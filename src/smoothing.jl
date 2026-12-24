"""
    smoothing_lengths(pos::AbstractMatrix, k::Integer; kwargs...)
    smoothing_lengths(p::AbstractParticles, k::Integer; posprop=:pos, kwargs...)

Returns the distance of each particle to its `k`th-nearest neighbor, not counting the particle
itself, where `k` is at least 1.

The particles are given by their positions `pos`, a ``d × N`` matrix for any dimension ``d``, or
as [`AbstractParticles`](@extref CosmoParticles.AbstractParticles) with the property `posprop`.
The distances are determined with [NearestNeighbors.jl](https://github.com/KristofferC/NearestNeighbors.jl)
using a `KDTree`, which is wrapped in a `PeriodicTree` for periodic boundaries. The particles are
distributed over all available threads.

For periodic boundaries, either `boxlengths` or `boxcorners` has to be given. With `boxlengths`,
the positions are wrapped into the box from zero to `boxlengths`, which needs a copy of the
positions. With `boxcorners`, no copy is made, and all positions have to lie within the box. The
box values are ignored if `periodic` is `false`.

# Keyword arguments
- `periodic=false`: whether to take the periodic boundaries of the simulation box into account
- `boxlengths=nothing`: vector of the box length in each direction
- `boxcorners=nothing`: tuple `(lowerleft, upperright)` of the vectors of the lower and upper box
  bounds in each direction

# Examples
```jldoctest
julia> pos = [0.0 1.0 3.0 6.0; 0.0 0.0 0.0 0.0];

julia> smoothing_lengths(pos, 2)
4-element Vector{Float64}:
 3.0
 2.0
 3.0
 5.0

julia> boxlengths = [8.0, 8.0];

julia> smoothing_lengths(pos, 2; periodic=true, boxlengths)
4-element Vector{Float64}:
 2.0
 2.0
 3.0
 3.0

julia> smoothing_lengths(pos, 2; periodic=true, boxcorners=(zero(boxlengths), boxlengths))
4-element Vector{Float64}:
 2.0
 2.0
 3.0
 3.0
```
"""
function smoothing_lengths(
    pos::AbstractMatrix,
    k::Integer;
    periodic=false,
    boxlengths=nothing,
    boxcorners=nothing,
)
    # NearestNeighbors indexes the particles from 1
    Base.require_one_based_indexing(pos)
    k > 0 || throw(ArgumentError("k must be positive, got $k"))
    n = size(pos, 2)
    k < n ||
        throw(ArgumentError("k must be smaller than the number of particles, got k = $k for $n particles"))
    if periodic
        if !isnothing(boxlengths)
            isnothing(boxcorners) || throw(ArgumentError("give either boxlengths or boxcorners, not both"))
            # periodic distances do not change when positions are shifted by box lengths
            pos = mod.(pos, boxlengths)
            boxmin, boxmax = zero.(boxlengths), boxlengths
        elseif !isnothing(boxcorners)
            length(boxcorners) == 2 || throw(
                ArgumentError("boxcorners must contain the lower and upper box bounds, got $boxcorners"),
            )
            boxmin, boxmax = boxcorners
        else
            throw(ArgumentError("boxlengths or boxcorners must be given when periodic is true"))
        end
        tree = PeriodicTree(KDTree(pos), boxmin, boxmax)
    else
        tree = KDTree(pos)
    end

    return _kth_neighbor_distances(tree, pos, Int(k))
end

# Distance of each particle to its kth-nearest neighbor. The particles are processed in parallel
# chunks with their own buffers, so that only one distance per particle is stored.
function _kth_neighbor_distances(tree, pos, k)
    h = Vector{float(eltype(pos))}(undef, size(pos, 2))
    chunks = Iterators.partition(eachindex(h), cld(length(h), 4 * Threads.nthreads()))
    tasks = map(chunks) do chunk
        Threads.@spawn begin
            idxs = Vector{Int}(undef, k + 1)
            dists = similar(h, k + 1)
            for i in chunk
                # the k + 1 nearest particles include the particle itself
                knn!(idxs, dists, tree, view(pos, :, i), k + 1)
                h[i] = maximum(dists)
            end
        end
    end
    foreach(wait, tasks)
    return h
end

smoothing_lengths(p::AbstractParticles, k::Integer; posprop=:pos, kwargs...) =
    smoothing_lengths(_get_property(p, posprop), k; kwargs...)
