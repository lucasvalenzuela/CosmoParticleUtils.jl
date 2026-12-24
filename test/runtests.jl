using CosmoParticleUtils
using Aqua
using ExplicitImports
using JET
using Test

using CosmoParticles
using CosmoReaderBase
using Cosmology
using FillArrays
using OffsetArrays
using Random
using StaticArrays
using Statistics
using Unitful
using UnitfulAstro

# mock simulation of the test suite of CosmoReaderBase
include(joinpath(pkgdir(CosmoReaderBase), "test", "mocksims.jl"))
using .MockSims: mocksim

const COSMO = cosmology(; h=0.7, OmegaM=0.3)

# interpolation at half the total mass between the middles of the particles' masses
function reference_half_mass_radius(r², mass)
    ind = sortperm(r²)
    r = sqrt.(r²[ind])
    m = mass[ind]
    c = cumsum(m) .- m ./ 2
    half = sum(m) / 2
    j = searchsortedlast(c, half)
    j == 0 && return r[1]
    j == length(c) && return r[end]
    return r[j] + (half - c[j]) / (c[j + 1] - c[j]) * (r[j + 1] - r[j])
end

# Cases (r², mass) for which the half-mass radius from the selection (without sortalg) differs
# from that of the stable sorting path.
function selection_mismatches(cases; rtol=1e-12)
    return filter(cases) do (r², m)
        selected = half_mass_radius(r², m)
        sorted = half_mass_radius(r², m; sortalg=MergeSort)
        return !isapprox(selected, sorted; rtol) || typeof(selected) != typeof(sorted)
    end
end

# shrinking sphere method that selects the particles from scratch in every step
function reference_center_of_mass(
    pos,
    mass,
    r;
    r0=zeros(size(pos, 1)),
    shrinking_factor=0.025,
    limit_fraction=0.01,
    limit_number=1000,
    limit_radius=0,
)
    within(center, r) = findall(x -> sqrt(sum(abs2, x - center)) ≤ r, eachcol(pos))
    center, radius, n, iterations = r0, r, 0, 0
    ind = within(center, r)
    nlimit = max(1, min(limit_number, limit_fraction * length(ind)))
    while length(ind) ≥ nlimit && r ≥ limit_radius
        center = pos[:, ind] * mass[ind] / sum(mass[ind])
        radius, n = r, length(ind)
        iterations += 1
        n == 1 && break
        r *= 1 - shrinking_factor
        ind = within(center, r)
    end
    return (; center, radius, n, iterations)
end

# mean velocity of the fraction p of the particles within rmax around r0 that deviate least from the median velocity
function reference_center_of_velocity(pos, vel, mass; rmax=Inf, r0=zeros(size(pos, 1)), p=0.9)
    ind = findall(x -> sqrt(sum(abs2, x - r0)) ≤ rmax, eachcol(pos))
    v, m = vel[:, ind], mass[ind]
    deviation = [sum(abs2, x - median.(eachrow(v))) for x in eachcol(v)]
    keep = deviation .≤ quantile(deviation, p)
    return v[:, keep] * m[keep] / sum(m[keep])
end

@testset "CosmoParticleUtils.jl" begin
    @testset "Code quality" begin
        Aqua.test_all(CosmoParticleUtils)
        @test check_no_stale_explicit_imports(CosmoParticleUtils) === nothing
        @test check_no_self_qualified_accesses(CosmoParticleUtils) === nothing
        ext = Base.get_extension(CosmoParticleUtils, :CosmoParticleUtilsCosmoReaderBaseExt)
        @test check_no_stale_explicit_imports(ext) === nothing
        @test check_no_self_qualified_accesses(ext) === nothing
        if JET.JET_AVAILABLE
            JET.test_package(CosmoParticleUtils; target_modules=(CosmoParticleUtils,))
            # the package analysis does not include the extensions
            JET.test_package(ext; target_modules=(ext,))

            # no calls in the package are resolved at run time
            pos = rand(3, 100)
            vel = rand(3, 100)
            mass = rand(100)
            r² = rand(100)
            for (x, v, m, r) in (
                (pos, vel, mass, 0.5),
                (Float32.(pos), Float32.(vel), Float32.(mass), 0.5f0),
                (pos * u"m", vel * u"m/s", mass * u"kg", 0.5u"m"),
            )
                JET.@test_opt target_modules = (CosmoParticleUtils,) half_mass_radius(x, m)
                JET.@test_opt target_modules = (CosmoParticleUtils,) half_mass_radius(x, nothing; rmax=r)
                JET.@test_opt target_modules = (CosmoParticleUtils,) center_of_mass_iterative_info(x, m, r)
                JET.@test_opt target_modules = (CosmoParticleUtils,) center_of_velocity(x, v, m; rmax=r)
                JET.@test_opt target_modules = (CosmoParticleUtils,) center_of_velocity(v, m)
            end
            JET.@test_opt target_modules = (CosmoParticleUtils,) half_mass_radius(r², mass; sortalg=MergeSort)
            JET.@test_opt target_modules = (CosmoParticleUtils,) half_mass_radius(sort(r²), mass; sorted=true)
            JET.@test_opt target_modules = (CosmoParticleUtils,) half_mass_radius(
                r²,
                Fill(1.0, 100);
                rmax=0.5,
            )
        end
    end

    # create regular grid in d dimensions from -val to val with n points along each dimension
    creategrid(d, n, val) =
        reduce(hcat, collect.(Iterators.product((LinRange(-val, val, n) for _ in 1:d)...)))

    f(x) = 1 / x

    # create particles
    pos2 = f.(creategrid(2, 50, 3))
    pos3 = f.(creategrid(3, 50, 3))
    mass2 = LinRange(0.01, 1, size(pos2, 2)) # masses between 0 and 1
    mass3 = LinRange(0.01, 1, size(pos3, 2)) # masses between 0 and 1

    p2 = Particles(:dm, :pos => pos2, :mass => mass2)
    p3 = Particles(:dm, :pos => pos3, :mass => mass3)

    # squared distance from center
    p2.r2 = colnorm2(p2.pos)
    p3.r2 = colnorm2(p3.pos)

    @testset "Half-mass radius" begin
        @test half_mass_radius(p2.r2, nothing) ≈ half_mass_radius(p2.r2, ones(length(p2.r2)))
        @test half_mass_radius(p3.r2, nothing) ≈ half_mass_radius(p3.r2, ones(length(p3.r2)))
        @test half_mass_radius(p2.r2, nothing) * u"m" ≈ half_mass_radius(p2.r2 * u"m^2", nothing)
        @test half_mass_radius(p3.r2, nothing) * u"m" ≈ half_mass_radius(p3.r2 * u"m^2", nothing)
        @test half_mass_radius(p2.r2, nothing; rmax=1) ≈ median(sqrt.(filter(≤(1), p2.r2)))
        @test half_mass_radius(p3.r2, nothing; rmax=1) ≈ median(sqrt.(filter(≤(1), p3.r2)))

        # sorting algorithms
        @test half_mass_radius(p3.r2, nothing; sortalg=QuickSort) ==
              half_mass_radius(p3.r2, nothing; sortalg=MergeSort)

        # pre-sorted radii
        @test half_mass_radius(sort(p2.r2), nothing; sorted=true) ≈ half_mass_radius(p2.r2, nothing)
        @test half_mass_radius(sort(p2.r2), nothing; rmax=1, sorted=true) ≈
              half_mass_radius(p2.r2, nothing; rmax=1)

        # odd number of particles
        @test half_mass_radius(p2.r2[2:end], nothing) ≈
              half_mass_radius(p2.r2[2:end], ones(length(p2.r2) - 1))
        @test half_mass_radius(p3.r2[2:end], nothing) ≈
              half_mass_radius(p3.r2[2:end], ones(length(p3.r2) - 1))

        rhalf2 = half_mass_radius(p2.r2, p2.mass)
        rhalf3 = half_mass_radius(p3.r2, p3.mass)


        @test rhalf2 ≈ reference_half_mass_radius(p2.r2, p2.mass)
        @test rhalf3 ≈ reference_half_mass_radius(p3.r2, p3.mass)
        @test half_mass_radius(p2.pos, p2.mass) == rhalf2
        @test half_mass_radius(p3.pos, p3.mass) == rhalf3
        @test half_mass_radius(p2.pos, p2.mass; sortalg=MergeSort) == rhalf2
        @test half_mass_radius(p2.pos * u"m", p2.mass * u"kg"; sortalg=MergeSort) == rhalf2 * u"m"

        # Particles
        @test half_mass_radius(p2) == rhalf2
        @test half_mass_radius(p3) == rhalf3
        @test half_mass_radius(p2; r2prop=:r2, sortalg=MergeSort) == rhalf2

        # equal masses, stored as a Fill vector in Particles
        pfill = Particles(:dm, :pos => pos3, :mass => 2.0)
        @test half_mass_radius(pfill) == half_mass_radius(pos3, nothing)
        @test half_mass_radius(pfill) == half_mass_radius(pos3, 2.0)

        rng = Xoshiro(1)
        for n in (1, 2, 9, 10, 1001)
            r² = rand(rng, n)
            m = rand(rng, n)
            @test half_mass_radius(r², m) ≈ reference_half_mass_radius(r², m)
            @test half_mass_radius(sort(r²), m[sortperm(r²)]; sorted=true) ≈ half_mass_radius(r², m)
            @test half_mass_radius(r², fill(3.0, n)) ≈ median(sqrt.(r²))
            @test half_mass_radius(r², nothing) ≈ median(sqrt.(r²))
            @test half_mass_radius(sort(r²), nothing; sorted=true) ≈ median(sqrt.(r²))
        end

        @test half_mass_radius([1.0, 4.0], [1.0, 1.0]) ≈ 1.5
        @test half_mass_radius([1.0, 4.0], [1.0, 1.5]) ≈ 1.6
        @test half_mass_radius([1.0, 4.0], [1.0, 3.0]) ≈ 1.75
        @test half_mass_radius([4.0], [1.0]) == 2.0
        @test half_mass_radius([4.0], nothing) == 2.0
        @test half_mass_radius([4.0, 1.0], [1.0, 0.0]) == 2.0
        @test half_mass_radius([1.0, 4.0, 9.0], [1.0, 1.0, 1.0] * u"kg") ≈ 2.0
        @test half_mass_radius(Float32[1, 4, 9], Float32[1, 1, 1]) isa Float32

        r² = rand(rng, 100)
        m = rand(rng, 100)
        @test half_mass_radius(sort(r²), m[sortperm(r²)]; rmax=0.5, sorted=true) ≈
              half_mass_radius(r², m; rmax=0.5)
        @test half_mass_radius(r², m; rmax=0.5) ≈ reference_half_mass_radius(r²[r² .≤ 0.25], m[r² .≤ 0.25])

        @test_throws "no particles within rmax" half_mass_radius([4.0, 9.0], [1.0, 1.0]; rmax=1)
        @test_throws "no particles within rmax" half_mass_radius([4.0, 9.0], [1.0, 1.0]; rmax=1, sorted=true)
        @test_throws "no particles within rmax" half_mass_radius([4.0, 9.0], nothing; rmax=1)
        @test_throws "rmax must not be negative" half_mass_radius([4.0, 9.0], [1.0, 1.0]; rmax=-3)
        @test_throws "rmax must not be negative" half_mass_radius([4.0, 9.0], nothing; rmax=-3)
        @test_throws "no particles given" half_mass_radius(Float64[], nothing)
        @test_throws "no particles given" half_mass_radius(Float64[], Float64[])
        @test_throws "the total mass must be positive and finite" half_mass_radius([1.0, 4.0], [0.0, 0.0])
        @test_throws "the total mass must be positive and finite" half_mass_radius([1.0, 4.0], [1.0, NaN])
        for kwargs in ((;), (; sortalg=MergeSort), (; sorted=true), (; rmax=1.5), (; rmax=1.5, sorted=true))
            @test_throws "the squared radii must not contain NaN" half_mass_radius(
                [1.0, NaN, 4.0],
                [1.0, 1.0, 1.0];
                kwargs...,
            )
            @test_throws "the squared radii must not contain NaN" half_mass_radius([1.0, NaN, 4.0]; kwargs...)
        end
        @test_throws "the squared radii must not contain NaN" half_mass_radius([1.0 NaN; 0.0 0.0])
        @test_throws DimensionMismatch half_mass_radius([1.0, 4.0], [1.0, 1.0, 1.0])
        @test_throws DimensionMismatch half_mass_radius([1.0, 4.0], Fill(1.0, 3))

        # without sortalg, the particles around half the mass are selected without sorting all
        for (r², m) in (
            (rand(rng, 1000), rand(rng, 1000)),
            (Float64.(rand(rng, 1:20, 1000)), rand(rng, 1000)),                  # equal radii
            (rand(rng, 1000), Float64.(rand(rng, 0:2, 1000))),                   # zero masses
            (Float64.(rand(rng, 1:5, 1000)), Float64.(rand(rng, 0:1, 1000))),
        )
            @test half_mass_radius(r², m) ≈ half_mass_radius(r², m; sortalg=MergeSort)
            @test half_mass_radius(r², m) ≈ reference_half_mass_radius(r², m)
        end

        @testset "Selection against sorting" begin
            srng = Xoshiro(42)

            # random radii and masses for sizes around the switch to sorting at 32 particles
            cases = [(rand(srng, n), rand(srng, n)) for n in [1:100; 127:129; 1000; 4097] for _ in 1:20]
            @test isempty(selection_mismatches(cases))

            # few distinct radii, so that many radii equal the pivot
            cases = [
                (Float64.(rand(srng, 1:d, n)), rand(srng, n)) for d in (1, 2, 3, 10) for
                n in (2, 33, 100, 1000, 5000) for _ in 1:10
            ]
            @test isempty(selection_mismatches(cases))

            # orders that are unfavorable for the choice of the pivot
            orders = [
                n -> collect(1.0:n),
                n -> collect(n:-1.0:1),
                n -> Float64[i ≤ n ÷ 2 ? i : n - i for i in 1:n],          # organ pipe
                n -> Float64[i % 7 for i in 1:n],                          # sawtooth
                n -> Float64[isodd(i) ? i : n - i for i in 1:n],           # alternating
                n -> fill(1.0, n),
            ]
            cases =
                [(order(n), rand(srng, n)) for order in orders for n in (1, 2, 31, 32, 33, 64, 1000, 10_000)]
            @test isempty(selection_mismatches(cases))

            # zero masses, a single nonzero mass, and a dominant mass at random positions
            cases = []
            for n in (2, 5, 33, 100, 1000), _ in 1:20
                x² = rand(srng, n)
                push!(cases, (x², Float64.(rand(srng, n) .< 0.5)))
                push!(cases, (x², Float64.(rand(srng, n) .< 0.1)))
                single = zeros(n)
                single[rand(srng, 1:n)] = 1.0
                push!(cases, (x², single))
                dominant = rand(srng, n)
                dominant[rand(srng, 1:n)] = 1e6
                push!(cases, (x², dominant))
                push!(cases, (x², 10.0 .^ rand(srng, -10:10, n)))
            end
            cases = filter(((r², m),) -> sum(m) > 0, cases)
            @test isempty(selection_mismatches(cases))

            # integer masses: half the mass often lies exactly between two particles, so that the
            # predecessor or successor of the particle at half the mass is outside the last range
            cases =
                [(rand(srng, n), Float64.(rand(srng, 1:2, n))) for n in [2:40; 100; 1000; 1001] for _ in 1:20]
            append!(cases, [(rand(srng, n), ones(n)) for n in 1:200])
            append!(cases, [(Float64.(rand(srng, 1:5, n)), Float64.(rand(srng, 0:2, n))) for n in 2:200])
            cases = filter(((r², m),) -> sum(m) > 0, cases)
            @test isempty(selection_mismatches(cases))
            # equal masses give the median radius
            for n in [1:200; 1000; 1001]
                x² = rand(srng, n)
                @test half_mass_radius(x², fill(2.0, n)) ≈ median(sqrt.(x²))
            end

            # other number types
            x² = rand(srng, 1000)
            w = rand(srng, 1000)
            @test isempty(selection_mismatches([(Float32.(x²), Float32.(w))]; rtol=1e-5))
            @test isempty(selection_mismatches([(x² * u"m^2", w * u"kg")]))
            @test isempty(selection_mismatches([(x², rand(srng, 1:10, 1000))]))
            @test isempty(selection_mismatches([(big.(x²), big.(w))]))
            @test half_mass_radius(x² * u"m^2", w * u"kg") ≈ half_mass_radius(x², w) * u"m"

            # indices other than 1:n, views, and rmax
            @test half_mass_radius(OffsetArray(x², -500), OffsetArray(w, -500)) ≈ half_mass_radius(x², w)
            @test half_mass_radius(view(x², 2:2:1000), view(w, 2:2:1000)) ≈
                  half_mass_radius(x²[2:2:1000], w[2:2:1000]; sortalg=MergeSort)
            for rmax in (0.1, 0.5, 0.9)
                @test half_mass_radius(x², w; rmax) ≈ half_mass_radius(x², w; rmax, sortalg=MergeSort)
            end
        end

        # radii measured from r0
        c = [1.0, 2.0, 3.0]
        @test half_mass_radius(pos3 .+ c, mass3; r0=c) ≈ rhalf3
        @test half_mass_radius(pos3 .+ c, mass3; r0=SVector(1.0, 2.0, 3.0)) ≈ rhalf3
        @test half_mass_radius(Particles(:dm, :pos => pos3 .+ c, :mass => mass3); r0=c) ≈ rhalf3
        @test_throws "r0 cannot be combined with r2prop" half_mass_radius(p3; r2prop=:r2, r0=c)

        # indices other than 1:n and views
        or² = OffsetArray(r², -50)
        om = OffsetArray(m, -50)
        perm = sortperm(r²)
        @test half_mass_radius(or², om) ≈ half_mass_radius(r², m)
        @test half_mass_radius(OffsetArray(r²[perm], 7), OffsetArray(m[perm], 7); rmax=0.5, sorted=true) ≈
              half_mass_radius(r², m; rmax=0.5)
        @test half_mass_radius(or², nothing) ≈ half_mass_radius(r², nothing)
        @test half_mass_radius(or²[begin:(end - 1)], nothing) ≈ half_mass_radius(r²[1:(end - 1)], nothing)
        @test half_mass_radius(OffsetArray(sort(r²), 7), nothing; rmax=0.5, sorted=true) ≈
              half_mass_radius(r², nothing; rmax=0.5)
        @test half_mass_radius(view(vcat(r², r²), 101:200), view(vcat(m, m), 101:200)) ≈
              half_mass_radius(r², m)
        @test half_mass_radius(view(hcat(pos3, pos3), :, axes(pos3, 2)), mass3) ≈ rhalf3
        @test_throws "offset arrays are not supported" half_mass_radius(OffsetArray(pos3, 0, -5), mass3)

        # type stability
        @inferred half_mass_radius(pos3, mass3)
        @inferred half_mass_radius(pos3)
        @inferred half_mass_radius(pos3, Fill(2.0, size(pos3, 2)))
        @inferred half_mass_radius(pos3, mass3; r0=SVector(0.1, 0.2, 0.3))
        @inferred half_mass_radius(r², m; rmax=0.5)
        @inferred half_mass_radius(r², m; sortalg=MergeSort)
        @inferred half_mass_radius(sort(r²), m; sorted=true)
        @inferred half_mass_radius(r²; rmax=0.5)
        @inferred half_mass_radius(Float32.(r²), Float32.(m))
        @inferred half_mass_radius(r² * u"m^2", m * u"kg")
    end

    @testset "Center of Mass" begin
        @test isapprox.(center_of_mass_iterative(pos2, ones(length(mass2)), 1), 0; atol=1e-15) |> all
        @test isapprox.(center_of_mass_iterative(pos3, ones(length(mass3)), 1), 0; atol=1e-15) |> all

        @test isapprox.(
            center_of_mass_iterative(pos2 * u"m", ones(length(mass2)) * u"kg", 1u"m"),
            0u"m";
            atol=1e-16u"m",
        ) |> all
        @test isapprox.(
            center_of_mass_iterative(pos3 * u"m", ones(length(mass3)) * u"kg", 1u"m"),
            0u"m";
            atol=1e-16u"m",
        ) |> all

        # test specific centers
        c2 = [0.356, 0.35]
        c3 = [0.374, 0.374, 0.373]
        @test isapprox.(center_of_mass_iterative(pos2, mass2, 1), c2; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos3, mass3, 1), c3; rtol=0.1) |> all

        @test isapprox.(center_of_mass_iterative(pos2, mass2, 1; shrinking_factor=0.1), c2; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos3, mass3, 1; shrinking_factor=0.1), c3; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos2, mass2, 1; limit_fraction=0.2), 0.45; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos3, mass3, 1; limit_fraction=0.2), 0.4; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos2, mass2, 1; limit_number=4000), c2; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos3, mass3, 1; limit_number=4000), c3; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos2, mass2, 1; limit_radius=0.2), 0.45; rtol=0.1) |> all
        @test isapprox.(center_of_mass_iterative(pos3, mass3, 1; limit_radius=0.2), 0.4; rtol=0.1) |> all

        # an off-center clump in a background, with masses that depend on the position
        @testset "Reference, d=$d" for d in (2, 3)
            rng = Xoshiro(d)
            pos = hcat(0.3 .* randn(rng, d, 3000) .+ (1:d) ./ 2, 4 .* randn(rng, d, 2000))
            mass = rand(rng, 5000) .* exp.(pos[1, :] ./ 2)
            for kwargs in (
                (;),
                (; r0=fill(0.5, d)),
                (; shrinking_factor=0.2),
                (; limit_fraction=0.3),
                (; limit_number=20),
                (; limit_fraction=0, r0=fill(1.0, d)),
                (; limit_radius=0.7),
            )
                info = center_of_mass_iterative_info(pos, mass, 6.0; kwargs...)
                expected = reference_center_of_mass(pos, mass, 6.0; kwargs...)
                @test info.center ≈ expected.center
                @test info.radius ≈ expected.radius
                @test (info.n, info.iterations) == (expected.n, expected.iterations)
            end
        end

        @test center_of_mass_iterative(pos2, mass2, 1) == center_of_mass_iterative(p2, 1)
        @test center_of_mass_iterative(pos3, mass3, 1) == center_of_mass_iterative(p3, 1)

        # equal masses, stored as a Fill vector in Particles
        pfill = Particles(:dm, :pos => pos3, :mass => 2.0)
        com = center_of_mass_iterative(pos3, ones(length(mass3)), 1)
        @test center_of_mass_iterative(pfill, 1) ≈ com
        @test center_of_mass_iterative(pos3, 2.0, 1) ≈ com
        @test center_of_mass_iterative(pos3, nothing, 1) ≈ com

        @test_throws "no particles within r_start" center_of_mass_iterative(pos3 .+ 10, mass3, 1)
        @test_throws "shrinking_factor must be between 0 and 1" center_of_mass_iterative(
            pos3,
            mass3,
            1;
            shrinking_factor=0,
        )
        @test center_of_mass_iterative(pos3, mass3, 1; limit_fraction=0) isa Vector{Float64}
        for limit_fraction in (-0.1, 1.1, NaN)
            @test_throws "limit_fraction must be between 0 and 1" center_of_mass_iterative(
                pos3,
                mass3,
                1;
                limit_fraction,
            )
        end

        # few particles: the iteration ends when the sphere contains a single particle
        fewpos = [4.0 4.2 3.8 4.0 4.0 -6.0 0.0 7.0; 3.0 3.0 3.0 3.2 2.8 0.0 -5.0 -6.0]
        @test center_of_mass_iterative(fewpos, Fill(1.0, 8), 10.0) == [4.0, 3.0]
        @test center_of_mass_iterative(fewpos .+ [0.05, 0.0], Fill(1.0, 8), 10.0) ≈ [4.05, 3.0]
        @test center_of_mass_iterative([1.0 5.0; 0.0 0.0], [1.0, 1.0], 2.0) == [1.0, 0.0]

        # information on the iteration
        info = center_of_mass_iterative_info(pos3, mass3, 1)
        @test info.center == center_of_mass_iterative(pos3, mass3, 1)
        @test center_of_mass_iterative_info(p3, 1) == info
        @test info.reason == :limit_number
        @test info.iterations > 0
        info = center_of_mass_iterative_info(pos3, mass3, 1; limit_radius=0.2)
        @test info.reason == :limit_radius
        @test info.radius ≥ 0.2
        info = center_of_mass_iterative_info([1.0 5.0; 0.0 0.0], [1.0, 1.0], 2.0)
        @test info == (; center=[1.0, 0.0], radius=2.0, n=1, iterations=1, reason=:single_particle)
        info = center_of_mass_iterative_info(fewpos, Fill(1.0, 8), 10.0; limit_radius=20.0, r0=[1.0, 1.0])
        @test info == (; center=[1.0, 1.0], radius=10.0, n=8, iterations=0, reason=:limit_radius)

        # the last sphere has a radius of at least limit_radius
        info = center_of_mass_iterative_info(fewpos, nothing, 10.0; limit_radius=10.0, limit_fraction=0.5)
        @test (info.iterations, info.radius, info.reason) == (1, 10.0, :limit_radius)
        @test info.center ≈ vec(mean(fewpos; dims=2))
        info = center_of_mass_iterative_info(fewpos, nothing, 10.0; limit_radius=9.7)
        @test info.iterations == 2
        @test info.radius ≈ 9.75

        # particles at the same position
        samepos = [1.0 1.0 1.2 0.7 3.0; 0.0 0.0 0.0 0.0 0.0]
        info = center_of_mass_iterative_info(samepos, ones(5), 5.0)
        @test (info.center, info.n, info.reason) == ([1.0, 0.0], 2, :same_position)
        @test center_of_mass_iterative(fill(0.1, 3, 7), nothing, 1.0) ≈ fill(0.1, 3)

        # lazy masses of all particles of a collection
        for u in (1.0, 1.0u"Msun")
            pc = ParticleCollection(
                Particles(:gas, :pos => pos3, :mass => mass3 * u),
                Particles(:dm, :pos => pos3 .+ 0.1, :mass => Fill(0.5u, length(mass3))),
            )
            @test center_of_mass_iterative(pc.all, 1) ==
                  center_of_mass_iterative(hcat(pos3, pos3 .+ 0.1), [mass3; fill(0.5, length(mass3))], 1)
        end

        @test_throws "pos and mass must have the same particle indices" center_of_mass_iterative(
            pos3,
            [mass3; mass3],
            1,
        )
        @test_throws "pos and mass must have the same particle indices" center_of_mass_iterative(
            pos3,
            Fill(1.0, 3),
            1,
        )
        @test_throws "r_start must not be negative" center_of_mass_iterative(pos3, mass3, -1)
        @test_throws "r_start must not be negative or NaN" center_of_mass_iterative(pos3, mass3, NaN)
        @test_throws "limit_radius must not be negative" center_of_mass_iterative(
            pos3,
            mass3,
            1;
            limit_radius=-1,
        )
        @test_throws "total mass must be positive and finite" center_of_mass_iterative(pos3, zero(mass3), 1)
        @test_throws "total mass must be positive and finite" center_of_mass_iterative(pos3, NaN .* mass3, 1)
        @test_throws "must not contain NaN" center_of_mass_iterative([0.1 NaN; 0.0 0.0], [1.0, 1.0], 1)

        # starting sphere around r0
        c = [1.0, 2.0, 3.0]
        com = center_of_mass_iterative(pos3, mass3, 1)
        @test center_of_mass_iterative(pos3 .+ c, mass3, 1; r0=c) ≈ com .+ c
        @test center_of_mass_iterative(pos3 .+ c, mass3, 1; r0=SVector(1.0, 2.0, 3.0)) ≈ com .+ c
        @test center_of_mass_iterative(p3, 1; r0=zeros(3)) == com
        @test c == [1.0, 2.0, 3.0]
        @test_throws DimensionMismatch center_of_mass_iterative(pos3, mass3, 1; r0=[0.0, 0.0])

        # integer positions give a floating-point center
        @test center_of_mass_iterative(round.(Int, 10 .* pos3), mass3, 10) isa Vector{Float64}

        @test center_of_mass_iterative(
            view(hcat(pos3, pos3), :, axes(pos3, 2)),
            view(vcat(mass3, mass3), axes(mass3, 1)),
            1,
        ) ≈ com
        @test_throws "offset arrays are not supported" center_of_mass_iterative(
            OffsetArray(pos3, 0, -5),
            mass3,
            1,
        )

        # type stability
        @inferred center_of_mass_iterative(pos3, mass3, 1.0)
        @inferred center_of_mass_iterative(pos3, nothing, 1.0)
        @inferred center_of_mass_iterative(Float32.(pos3), Float32.(mass3), 1.0f0)
        @inferred center_of_mass_iterative(pos3 * u"m", mass3 * u"kg", 1.0u"m")
        @inferred center_of_mass_iterative_info(pos3, mass3, 1.0)
    end

    @testset "Center of Velocity" begin
        # symmetric particles; with p=1, since rounding decides which of the particles with equal deviations are excluded
        @test isapprox.(center_of_velocity(pos2, ones(length(mass2)); p=1), 0; atol=1e-14) |> all
        @test isapprox.(center_of_velocity(pos3, ones(length(mass3)); p=1), 0; atol=1e-14) |> all
        @test isapprox.(center_of_velocity(pos2, pos2, ones(length(mass2)); rmax=0.8, p=1), 0; atol=1e-14) |>
              all
        @test isapprox.(center_of_velocity(pos3, pos3, ones(length(mass3)); rmax=0.8, p=1), 0; atol=1e-14) |>
              all

        @test isapprox.(
            center_of_velocity(pos2 * u"m/s", ones(length(mass2)) * u"kg"; p=1),
            0u"m/s";
            atol=1e-14u"m/s",
        ) |> all
        @test isapprox.(
            center_of_velocity(pos2 * u"m", pos2 * u"m/s", ones(length(mass2)) * u"kg"; rmax=0.8u"m", p=1),
            0u"m/s";
            atol=1e-14u"m/s",
        ) |> all

        # velocities and masses that depend on the position
        @testset "Reference, d=$d" for d in (2, 3)
            rng = Xoshiro(d)
            pos = randn(rng, d, 1000)
            vel = exp.(randn(rng, d, 1000)) .+ pos
            mass = rand(rng, 1000) .+ (vel[1, :] .> 2)
            for kwargs in (
                (;),
                (; p=0.5),
                (; p=1.0),
                (; rmax=1.5),
                (; rmax=1.5, r0=fill(0.6, d)),
                (; rmax=1.5, r0=fill(0.6, d), p=0.3),
            )
                @test center_of_velocity(pos, vel, mass; kwargs...) ≈
                      reference_center_of_velocity(pos, vel, mass; kwargs...)
                @test center_of_velocity(pos, vel, nothing; kwargs...) ≈
                      reference_center_of_velocity(pos, vel, ones(1000); kwargs...)
            end
            @test center_of_velocity(vel, mass; p=0.5) ≈ reference_center_of_velocity(pos, vel, mass; p=0.5)
        end

        @test center_of_velocity(pos2, mass2) == center_of_velocity(p2; velprop=:pos)
        @test center_of_velocity(pos3, mass3) == center_of_velocity(p3; velprop=:pos)

        @test center_of_velocity(pos3, pos3, mass3; rmax=10) == center_of_velocity(p3; rmax=10, velprop=:pos)

        @test center_of_velocity(pos3, mass3) isa Vector{Float64}
        @test center_of_velocity(pos3, pos3, mass3; rmax=0.8) isa Vector{Float64}
        @test center_of_velocity(pos3, 2.0) isa Vector{Float64}

        # the default center is the origin
        cov = center_of_velocity(pos3, pos3, mass3; rmax=0.8)
        @test center_of_velocity(pos3, pos3, mass3; rmax=0.8, r0=nothing) == cov
        @test center_of_velocity(pos3, pos3, mass3; rmax=0.8, r0=zeros(3)) == cov
        @test center_of_velocity(pos3, pos3, mass3; rmax=0.8, r0=SVector(0.0, 0.0, 0.0)) == cov

        # equal masses, stored as a Fill vector in Particles
        pfill = Particles(:dm, :pos => pos3, :vel => pos3, :mass => 2.0)
        @test center_of_velocity(pfill) == center_of_velocity(pos3, nothing)
        @test center_of_velocity(pfill; rmax=0.8) == center_of_velocity(pos3, pos3, nothing; rmax=0.8)

        vpos3 = view(hcat(pos3, pos3), :, axes(pos3, 2))
        vmass3 = view(vcat(mass3, mass3), axes(mass3, 1))
        @test center_of_velocity(vpos3, vmass3) ≈ center_of_velocity(pos3, mass3)
        @test center_of_velocity(vpos3, vpos3, vmass3; rmax=0.8) ≈
              center_of_velocity(pos3, pos3, mass3; rmax=0.8)
        @test_throws "offset arrays are not supported" center_of_velocity(
            OffsetArray(pos3, 0, -5),
            OffsetArray(mass3, -5),
        )
        @test center_of_velocity(pos2 * u"m/s", mass2 * u"kg") isa Vector{<:Unitful.Velocity}
        @test center_of_velocity(pos3 * u"m/s", mass3 * u"kg") ≈ center_of_velocity(pos3, mass3) * u"m/s"

        # rmax=nothing uses all particles, and r0 only with rmax
        @test center_of_velocity(pos3, pos3, mass3) == center_of_velocity(pos3, mass3)
        @test center_of_velocity(pos3, pos3, mass3; r0=fill(0.1, 3)) == center_of_velocity(pos3, mass3)
        @test center_of_velocity(pos3, pos3, mass3; rmax=Inf) == center_of_velocity(pos3, mass3)
        pvel = Particles(:dm, :vel => pos3, :mass => mass3) # no positions
        @test center_of_velocity(pvel) == center_of_velocity(pos3, mass3)
        @test center_of_velocity(p3; r0=fill(0.1, 3), velprop=:pos) == center_of_velocity(pos3, mass3)

        @test_throws "no particles within rmax = 0.5" center_of_velocity(pos3 .+ 5, pos3, mass3; rmax=0.5)
        @test_throws "rmax must not be negative" center_of_velocity(pos3, pos3, mass3; rmax=-1)
        @test_throws "must not contain NaN" center_of_velocity([0.1 NaN], [1.0 2.0], nothing; rmax=1)
        @test_throws "total mass must be positive and finite" center_of_velocity(pos3, zero(mass3))
        @test_throws "no particles given" center_of_velocity(zeros(3, 0), Float64[])
        @test_throws "no particles given" center_of_velocity(zeros(3, 0), zeros(3, 0), nothing)
        @test_throws "pos and vel must have the same particle indices" center_of_velocity(
            pos3,
            pos3[:, 2:end],
            nothing;
            rmax=0.8,
        )
        @test_throws "vel and mass must have the same particle indices" center_of_velocity(pos3, mass3[2:end])
        @test_throws "vel and mass must have the same particle indices" center_of_velocity(
            pos3,
            pos3,
            Fill(1.0, 3);
            rmax=0.8,
        )
        @test_throws "vel and mass must have the same particle indices" center_of_velocity(
            pos3,
            pos3,
            mass3[2:end],
        )

        # type stability
        @inferred center_of_velocity(pos3, pos3, mass3; rmax=0.8)
        @inferred center_of_velocity(pos3, mass3)
        @inferred center_of_velocity(pos3, nothing)
        @inferred center_of_velocity(pos3 * u"m", pos3 * u"m/s", mass3 * u"kg"; rmax=0.8u"m")
    end

    @testset "Smoothing lengths" begin
        pos = [0.1 0.3 0.6 0.95 0.5; 0.2 0.2 0.7 0.9 0.15]
        boxlengths = [1.0, 1.0]

        # distance to the kth-nearest other particle by comparing all pairs
        function kth_distance(pos, k, dist)
            map(axes(pos, 2)) do i
                d = sort([dist(pos[:, i], pos[:, j]) for j in axes(pos, 2) if j != i])
                d[k]
            end
        end
        euclid(a, b) = sqrt(sum(abs2, a - b))
        periodic(a, b) = (d=mod.(a - b, boxlengths); sqrt(sum(abs2, min.(d, boxlengths .- d))))
        periodic3(a, b) = (d=mod.(a - b, [1.0, 2.0, 3.0]); sqrt(sum(abs2, min.(d, [1.0, 2.0, 3.0] .- d))))

        # more particles than in a leaf of the tree and in a chunk, in a box with different side lengths
        manypos = rand(Xoshiro(3), 3, 500) .* [1.0, 2.0, 3.0]
        for k in (1, 32)
            @test smoothing_lengths(manypos, k) ≈ kth_distance(manypos, k, euclid)
            @test smoothing_lengths(manypos, k; periodic=true, boxlengths=[1.0, 2.0, 3.0]) ≈
                  kth_distance(manypos, k, periodic3)
        end

        for k in 1:3
            @test smoothing_lengths(pos, k) ≈ kth_distance(pos, k, euclid)
            @test smoothing_lengths(pos, k; periodic=true, boxlengths) ≈ kth_distance(pos, k, periodic)
        end
        @test smoothing_lengths(pos, 1; periodic=true, boxlengths) != smoothing_lengths(pos, 1)

        # positions outside the box are wrapped into it when only boxlengths are given
        shifted = pos .+ [3.0, -2.0] .* (axes(pos, 2)' .% 2)
        @test smoothing_lengths(shifted, 2; periodic=true, boxlengths) ≈ kth_distance(pos, 2, periodic)
        @test smoothing_lengths(shifted, 2; periodic=true, boxlengths=SVector(1.0, 1.0)) ≈
              kth_distance(pos, 2, periodic)

        # box bounds are used without wrapping
        @test smoothing_lengths(pos, 2; periodic=true, boxcorners=([0.0, 0.0], [1.0, 1.0])) ≈
              kth_distance(pos, 2, periodic)
        @test smoothing_lengths(pos .- 0.5, 2; periodic=true, boxcorners=([-0.5, -0.5], [0.5, 0.5])) ≈
              kth_distance(pos, 2, periodic)
        @test smoothing_lengths(pos, 2; periodic=true, boxcorners=(SVector(0.0, 0.0), SVector(1.0, 1.0))) ≈
              kth_distance(pos, 2, periodic)
        corners = CosmoParticles.geometry_enclosing_corners(CosmoSquare([0.5, 0.5], 0.5))
        @test smoothing_lengths(pos, 2; periodic=true, boxcorners=corners) ≈ kth_distance(pos, 2, periodic)
        @test_throws "outside the periodic box bounds" smoothing_lengths(
            shifted,
            2;
            periodic=true,
            boxcorners=([0.0, 0.0], [1.0, 1.0]),
        )

        @test smoothing_lengths(pos * u"m", 2; periodic=true, boxlengths=boxlengths * u"m") ≈
              kth_distance(pos, 2, periodic) * u"m"

        p = Particles(:gas, :pos => pos)
        @test smoothing_lengths(p, 2) == smoothing_lengths(pos, 2)
        @test smoothing_lengths(p, 2; periodic=true, boxlengths) ==
              smoothing_lengths(pos, 2; periodic=true, boxlengths)

        @test_throws "boxlengths or boxcorners must be given" smoothing_lengths(pos, 2; periodic=true)
        @test_throws "boxcorners must contain the lower and upper box bounds" smoothing_lengths(
            pos,
            2;
            periodic=true,
            boxcorners=([0.0, 0.0],),
        )
        @test_throws "give either boxlengths or boxcorners" smoothing_lengths(
            pos,
            2;
            periodic=true,
            boxlengths,
            boxcorners=([0.0, 0.0], [1.0, 1.0]),
        )
        @test smoothing_lengths(pos, 2; boxlengths) == smoothing_lengths(pos, 2)

        @test smoothing_lengths(view(hcat(pos, pos), :, 6:10), 2) ≈ smoothing_lengths(pos, 2)
        @test smoothing_lengths(pos, Int32(2)) == smoothing_lengths(pos, 2)
        @test smoothing_lengths(Float32.(pos), 2) ≈ smoothing_lengths(pos, 2)
        @test smoothing_lengths(Float32.(pos), 2) isa Vector{Float32}
        @test smoothing_lengths(round.(Int, 10 .* pos), 1) isa Vector{Float64}
        @test_throws "k must be positive, got 0" smoothing_lengths(pos, 0)
        @test_throws "k must be positive, got -1" smoothing_lengths(pos, -1)
        @test_throws "k must be smaller than the number of particles" smoothing_lengths(pos, 5)
        @test_throws "offset arrays are not supported" smoothing_lengths(OffsetArray(pos, 0, -2), 2)

        # type stability
        @inferred smoothing_lengths(pos, 2)
        @inferred smoothing_lengths(Float32.(pos), 2)
        @inferred smoothing_lengths(pos, 2; periodic=true, boxlengths)
        @inferred smoothing_lengths(pos, 2; periodic=true, boxcorners=([0.0, 0.0], [1.0, 1.0]))
    end

    @testset "Stellar ages" begin
        # the direct integrals of Cosmology.jl
        direct(c, a, z) = ustrip(u"Gyr", lookback_time(c, 1 / a - 1) - lookback_time(c, z))
        a = collect(range(0.02, 0.5; length=200))
        @testset "$(nameof(typeof(c)))" for c in (
            COSMO,
            cosmology(; h=0.5, OmegaM=1.0, OmegaR=0),
            cosmology(; h=0.7, OmegaM=0.3, OmegaK=0.1),
            cosmology(; h=0.7, OmegaM=0.3, w0=-0.9, wa=0.1),
        )
            @test stellar_ages(a, c, 1.0) ≈ direct.((c,), a, 1.0) rtol = 1e-7
            @test all(isapprox.(stellar_ages(a, c, 1.0), direct.((c,), a, 1.0); rtol=1e-7, atol=1e-8))
        end

        # analytic age in a universe with only matter
        eds = cosmology(; h=0.7, OmegaM=1.0, OmegaR=0)
        t0 = 2 / 3 * ustrip(u"Gyr", hubble_time(eds, 0))
        @testset "rtol=$rtol" for rtol in (1e-10, 1e-8, 1e-7, 1e-4, 1e-2, 0.9)
            for a in ([0.01, 0.0333, 0.1, 0.77, 0.95, 0.99, 1.05, 1.4], [0.97, 1.0], [0.999, 1.02])
                expected = t0 .* (1 .- a .^ 1.5)
                @test all(isapprox.(stellar_ages(a, eds, 0; rtol), expected; rtol))
            end
        end
        a = [0.1, 0.3, 0.7]
        @test stellar_ages(a, COSMO, 0) == stellar_ages(a, COSMO, 0; rtol=1e-7)
        @test stellar_ages(a, COSMO, 0) != stellar_ages(a, COSMO, 0; rtol=1e-4)
        for rtol in (0, 1e-11, 1, NaN)
            @test_throws "rtol must be at least 1e-10 and below 1" stellar_ages(a, COSMO, 0; rtol)
        end
        @test stellar_ages([0.25, 1.0], eds, 0) ≈ [t0 * (1 - 0.25^1.5), 0] rtol = 1e-7

        # stars that formed at the snapshot, including rounding of the stored scale factor
        @test iszero(stellar_ages([0.5, 0.5], COSMO, 1))
        a_obs = 1 / (1 + 0.7)
        @test iszero(stellar_ages([nextfloat(Float32(a_obs))], COSMO, 0.7; future=:error))
        # stars that form after the snapshot
        @test stellar_ages([0.3, 0.51, 0.9], COSMO, 1; future=:zero) ==
              [only(stellar_ages([0.3], COSMO, 1)), 0, 0]
        @test stellar_ages([0.51], COSMO, 1; future=:zero) == [0]
        a = [0.3, 0.5, 0.5001, 0.6, 1.0, 1.3]
        ages = stellar_ages(a, COSMO, 1)
        @test all(isapprox.(ages, direct.((COSMO,), a, 1); rtol=1e-7, atol=1e-9))
        @test iszero(ages[2]) && all(<(0), ages[3:end])
        @test stellar_ages([0.3, 0.4], COSMO, 1; future=:zero) == stellar_ages([0.3, 0.4], COSMO, 1)
        @test_throws "future must be :negative, :zero, or :error, got :none" stellar_ages(
            [0.3],
            COSMO,
            1;
            future=:none,
        )
        @test_throws "formation scale factor 0.51 is larger than the scale factor 0.5" stellar_ages(
            [0.3, 0.51],
            COSMO,
            1;
            future=:error,
        )
        @test_throws "must be finite" stellar_ages([0.3, Inf], COSMO, 0)
        @test_throws "must be positive, but the smallest is -0.4" stellar_ages([0.3, -0.4], COSMO, 0)
        @test_throws "must be positive" stellar_ages([0.0], COSMO, 0)
        @test_throws "must be positive" stellar_ages([0.3, NaN], COSMO, 0)

        ages = stellar_ages(Float32[0.2, 0.4], COSMO, 0)
        @test ages isa Vector{Float32}
        @test ages ≈ stellar_ages([0.2, 0.4], COSMO, 0)
        @test stellar_ages([0.2, 0.4], COSMO, 0; unitful=true) == stellar_ages([0.2, 0.4], COSMO, 0) * u"Gyr"
        @test stellar_ages(Float32[], COSMO, 0) isa Vector{Float32}
        @test stellar_ages(Float32[], COSMO, 0; unitful=true) == Float32[] * u"Gyr"
        @test stellar_ages(OffsetArray([0.2, 0.4], -2), COSMO, 0) ==
              OffsetArray(stellar_ages([0.2, 0.4], COSMO, 0), -2)
        @test stellar_ages(@view([0.2, 0.3, 0.4][1:2:3]), COSMO, 0) == stellar_ages([0.2, 0.4], COSMO, 0)

        snapshot = get_snapshot(mocksim(), 2)
        c, z = cosmology(get_simulation(snapshot)), redshift(snapshot)
        a_obs = 1 / (1 + z)
        @test stellar_ages([0.4, 0.8] * a_obs, snapshot) == stellar_ages([0.4, 0.8] * a_obs, c, z)
        @test_throws "larger than the scale factor $a_obs" stellar_ages([1.2a_obs], snapshot; future=:error)
        @test_throws "not cosmological" stellar_ages([0.2], get_last_snapshot(mocksim(; cosmological=false)))
    end

    @testset "Ages of the stars of a halo" begin
        snapshot = get_snapshot(mocksim(), 2)
        a = [0.4, 0.8, 1.2] ./ (1 + redshift(snapshot))
        stars() = Particles(:stars, :a_form => a)
        halo = Halo(snapshot, 1)
        halo.stars = stars()
        @test add_stellar_ages!(halo) === halo
        @test halo.stars.age == stellar_ages(a, snapshot)
        add_stellar_ages!(halo; future=:zero, ageprop=:t)
        @test halo.stars.t == stellar_ages(a, snapshot; future=:zero)
        add_stellar_ages!(halo; rtol=1e-3, ageprop=:t)
        @test halo.stars.t == stellar_ages(a, snapshot; rtol=1e-3) != halo.stars.age
        @test_throws "larger than the scale factor" add_stellar_ages!(halo; future=:error)

        pc = SimulationParticleCollection(snapshot)
        pc.new = Particles(:new, :a => a)
        CosmoReaderBase.record_units!(pc, :physical, true)
        add_stellar_ages!(pc; ptype=:new, aprop=:a)
        @test pc.new.age == stellar_ages(a, snapshot; unitful=true)

        # no stars
        halo = Halo(snapshot, 1)
        @test isempty(add_stellar_ages!(halo; ptype=:gas))
        halo.stars = Particles(:stars)
        @test isempty(add_stellar_ages!(halo).stars)
        halo.stars = Particles(:stars, :a_form => Float32[])
        @test add_stellar_ages!(halo).stars.age == Float32[]

        halo.stars = Particles(:stars, :mass => [1.0])
        @test_throws "particles of type :stars do not have the property :a_form" add_stellar_ages!(halo)
        @test_throws "no particle type :star, only" add_stellar_ages!(halo; ptype=:star)
        halo = Halo(get_last_snapshot(mocksim(; cosmological=false)), 1)
        halo.stars = stars()
        @test_throws "not cosmological" add_stellar_ages!(halo)
    end

    @testset "Star formation" begin
        t = [0.0, 1.0, 2.5, 0.5, 3.0, 4.0]
        m = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0] * 1e9
        # lower edges belong to a bin, upper edges only to the last bin
        @test (@inferred star_formation_history(t, m, [0, 1, 3])) ≈ [9.0, 11.0]
        @test star_formation_history(t, m, 0.5:0.5:1.5) ≈ [16.0, 4.0]
        @test star_formation_history(t, m, [5, 6]) == [0.0]
        @test star_formation_history(Float64[], Float64[], [0, 1]) == [0.0]
        # the rates times the widths of the bins add up to the mass of all stars
        edges = [0, 0.3, 2, 4]
        @test sum(star_formation_history(t, m, edges) .* diff(edges)) * 1e9 ≈ sum(m)
        rates = star_formation_history(t * u"Gyr", m * u"Msun", [0, 1000, 3000] * u"Myr")
        @test rates ≈ [9.0, 11.0] * u"Msun/yr"
        @test unit(eltype(rates)) == u"Msun/yr"
        @test star_formation_history(OffsetArray(t, 3), OffsetArray(m, 3), OffsetArray([0, 1, 3], -5)) ≈
              [9.0, 11.0]

        @test star_formation_rate(t, m, 1) ≈ 11.0
        @test star_formation_rate(t, m, 0.1) ≈ 10.0
        # stars given as particles
        p = Particles(:stars, :age => t, :iM => m, :t => 2 .* t, :mass => 3 .* m)
        @test star_formation_rate(p, 1) == star_formation_rate(t, m, 1)
        @test star_formation_rate(p, 1; ageprop=:t, massprop=:mass) == star_formation_rate(2 .* t, 3 .* m, 1)
        @test star_formation_history(p, 0:0.5:2) == star_formation_history(t, m, 0:0.5:2)
        @test star_formation_history(p, 0:0.5:2; ageprop=:t, massprop=:mass) ==
              star_formation_history(2 .* t, 3 .* m, 0:0.5:2)
        # stars that form after the snapshot
        @test star_formation_rate([-0.2, 0.05, 2.0], [1.0, 2.0, 4.0] * 1e9, 1) ≈ 2.0
        @test star_formation_rate([-0.2, 0.05] * u"Gyr", [1.0, 2.0] * 1e9u"Msun", 1u"Gyr") ≈ 2.0u"Msun/yr"
        @test star_formation_rate(t * u"Gyr", m * u"Msun", 100u"Myr") ≈ 10.0u"Msun/yr"

        @test_throws "strictly increasing" star_formation_history(t, m, [0, 1, 1])
        @test_throws "strictly increasing" star_formation_history(t, m, [0, NaN])
        @test_throws "at least two edges" star_formation_history(t, m, [0])
        @test_throws "must not contain NaN" star_formation_history([NaN], [1.0], [0, 1])
        @test_throws "same particle indices" star_formation_history(t, m[1:2], [0, 1])
        @test_throws "either both or none of t and mass_init" star_formation_history(t * u"Gyr", m, [0, 1])
        @test_throws "either both or none of t and edges" star_formation_history(
            t * u"Gyr",
            m * u"Msun",
            [0, 1],
        )
        @test_throws "Δt must be positive" star_formation_rate(t, m, 0)
        @test_throws "ages and mass_init must have the same particle indices" star_formation_rate(
            t,
            m[1:2],
            1,
        )
        @test_throws "either both or none of ages and mass_init" star_formation_rate(t * u"Gyr", m, 1u"Gyr")
        @test_throws "either both or none of ages and Δt" star_formation_rate(t * u"Gyr", m * u"Msun", 1)
    end

    @testset "Particle types without a property" begin
        x = rand(3, 10)
        pc = ParticleCollection(
            Particles(:dm, :pos => x, :vel => x, :mass => ones(10)),
            Particles(:gas, :pos => x, :age => ones(10)),
        )
        msg(prop) = "some of the particle types do not have the property :$prop"
        @test_throws msg(:mass) half_mass_radius(pc.all)
        @test_throws msg(:age) half_mass_radius(pc.all; r2prop=:age)
        @test_throws msg(:mass) center_of_mass_iterative(pc.all, 1)
        @test_throws msg(:mass) center_of_mass_iterative_info(pc.all, 1)
        @test_throws msg(:vel) center_of_velocity(pc.all)
        @test_throws msg(:mass) center_of_velocity(pc.all; velprop=:pos)
        @test_throws msg(:vel) smoothing_lengths(pc.all, 2; posprop=:vel)
        @test_throws msg(:age) star_formation_rate(pc.all, 1)
    end

    @testset "Densities" begin
        # 2.7754e11 h² M⊙/Mpc³
        @test critical_density(COSMO, 0) ≈ 277.54 * 0.7^2 rtol = 1e-4
        @test critical_density(COSMO, 0; unitful=true) ≈ critical_density(COSMO, 0) * u"Msun/kpc^3"
        @test mean_density(COSMO, 0) ≈ 0.3 * critical_density(COSMO, 0)
        z = 2
        # proportional to H², up to the radiation
        @test critical_density(COSMO, z) ≈ critical_density(COSMO, 0) * (0.3 * (1 + z)^3 + 0.7) rtol = 1e-3
        @test critical_density(COSMO, z; units=:comoving) ≈ critical_density(COSMO, z) / (1 + z)^3
        @test mean_density(COSMO, z) ≈ mean_density(COSMO, 0) * (1 + z)^3
        @test mean_density(COSMO, z; units=:comoving) ≈ mean_density(COSMO, 0)
        @test_throws "units must be :physical or :comoving, got :sim" critical_density(COSMO, 0; units=:sim)

        # 18π² in a universe with only matter
        @test virial_overdensity(cosmology(; h=0.7, OmegaM=1.0, OmegaR=0), 0) ≈ 18π^2
        @test virial_overdensity(COSMO, 0) ≈ 101 rtol = 0.01
        @test_throws "only available for a flat universe with a cosmological constant, got a OpenLCDM" virial_overdensity(
            cosmology(; h=0.7, OmegaM=0.3, OmegaK=0.1),
            0,
        )
        @test_throws "got a FlatWCDM" overdensity_threshold(cosmology(; h=0.7, OmegaM=0.3, w0=-0.9), 0, "vir")

        for Δ in (200, 500, 2500)
            @test overdensity_threshold(COSMO, z, "$(Δ)c") ≈ Δ * critical_density(COSMO, z)
            @test overdensity_threshold(COSMO, z, "$(Δ)m") ≈ Δ * mean_density(COSMO, z)
        end
        @test overdensity_threshold(COSMO, z, "vir"; units=:comoving, unitful=true) ≈
              virial_overdensity(COSMO, z) * critical_density(COSMO, z) / (1 + z)^3 * u"Msun/kpc^3"
        for definition in ("200", "c", "0c", "200C", "virial", "200c ", "")
            @test_throws "must be \"vir\" or like \"200c\"" overdensity_threshold(COSMO, 0, definition)
        end

        snapshot = get_snapshot(mocksim(), 2)
        c, z = cosmology(get_simulation(snapshot)), redshift(snapshot)
        @test critical_density(snapshot) == critical_density(c, z)
        @test mean_density(snapshot; units=:comoving) == mean_density(c, z; units=:comoving)
        @test virial_overdensity(snapshot) == virial_overdensity(c, z)
        @test overdensity_threshold(snapshot, "200m"; unitful=true) ==
              overdensity_threshold(c, z, "200m"; unitful=true)
        @test_throws "not cosmological" critical_density(get_last_snapshot(mocksim(; cosmological=false)))
    end

    @testset "Equal masses" begin
        pos = [1.0 0.0 -2.0 0.0; 0.0 3.0 0.0 -4.0]
        for value in (0.0, -1.0, NaN, Inf, 0.0u"Msun"), mass in (value, Fill(value, 4))
            msg = "total mass must be positive and finite"
            @test_throws msg half_mass_radius(pos, mass)
            @test_throws msg center_of_mass_iterative(pos, mass, 10.0)
            @test_throws msg center_of_mass_iterative_info(pos, mass, 10.0)
            @test_throws msg center_of_velocity(pos, mass)
            @test_throws msg center_of_velocity(pos, pos, mass; rmax=10.0)
        end
        for mass in (2.0, 2.0u"Msun", Fill(2.0, 4), nothing)
            @test half_mass_radius(pos, mass) == 2.5
            @test center_of_velocity(pos, mass; p=1) == [-0.25, -0.25]
        end
        @test_throws "no particles" half_mass_radius(zeros(2, 0), Fill(0.0, 0))
    end

    @testset "Velocities of a collection" begin
        rng = Xoshiro(2)
        vel, mass = randn(rng, 3, 101), rand(rng, 101)
        pc = ParticleCollection(
            Particles(:dm, :vel => vel[:, 1:40], :mass => mass[1:40]),
            Particles(:gas, :vel => vel[:, 41:101], :mass => mass[41:101]),
        )
        @test center_of_velocity(pc.all) == center_of_velocity(vel, mass)
        @test center_of_velocity(view(vel, :, :), mass) == center_of_velocity(vel, mass)
    end

    @testset "Floating-point types" begin
        rng = Xoshiro(4)
        n = 1_000_000
        pos = 20 .* randn(rng, Float32, 3, n)
        vel = 300 .+ 100 .* randn(rng, Float32, 3, n)
        mass = 1.0f6 .* rand(rng, Float32, n)
        ages = 10 .* rand(rng, Float32, n)
        to64(x::AbstractArray) = Float64.(x)
        to64(x) = x
        float_types(x::NamedTuple) = typeof.(Tuple(x))
        float_types(x) = (eltype(x),)
        # the types follow the particles and not the other arguments, and sums are as accurate as for Float64
        for (f, args) in (
            (half_mass_radius, (pos, mass)),
            ((p, m) -> center_of_mass_iterative(p, m, 50.0; limit_radius=45.0), (pos, mass)),
            ((p, m) -> center_of_mass_iterative_info(p, m, 50.0; limit_radius=45.0).radius, (pos, mass)),
            (center_of_velocity, (vel, mass)),
            (center_of_velocity, (vel, nothing)),
            ((p, v, m) -> center_of_velocity(p, v, m; rmax=50.0), (pos, vel, mass)),
            ((t, m) -> star_formation_rate(t, m, 1.0), (ages, mass)),
            ((t, m) -> star_formation_history(t, m, 0.0:2.0:10.0), (ages, mass)),
            ((p, m) -> spherical_overdensity(p, m, 1e6), (pos, mass)),
        )
            single, double = f(args...), f(to64.(args)...)
            @test all(==(Float32), float_types(single))
            @test all(==(Float64), float_types(double))
            # the centers are close to the origin
            @test all(isapprox.(Tuple(single), Tuple(double); rtol=2e-6, atol=1e-5))
        end

        # the cosmology is always Float64 and does not affect the types
        for f in
            (critical_density, mean_density, virial_overdensity, (c, z) -> overdensity_threshold(c, z, "vir"))
            @test f(COSMO, 1.0f0) isa Float32
            @test f(COSMO, 1.0f0) ≈ f(COSMO, 1.0)
            @test f(COSMO, 1) === f(COSMO, 1.0)
        end
        for f in (virial_radius, virial_velocity, virial_temperature), z in (1, 1.0f0, 1.0)
            @test f(1.0f12, COSMO, z, "200c") isa Float32
            @test f(1.0f12u"Msun", COSMO, z, "200c") isa Quantity{Float32}
            @test f(1.0f12, COSMO, z, "200c") ≈ f(1e12, COSMO, z, "200c")
            @test f(10^12, COSMO, z, "200c") isa Float64
        end
        snapshot = get_snapshot(mocksim(; periodic=true), 2)
        L = boxlengths(snapshot)
        # a halo with a size of 5% of the box across its border, whose mean density exceeds the threshold at the center
        density = overdensity_threshold(snapshot, "200c")
        x = pos .* Float32(L[1] / 400)
        w = mass .* Float32(0.02 * density * L[1]^3 / sum(mass))
        pc = SimulationParticleCollection(snapshot, Particles(:dm, :pos => Float32.(mod.(x, L)), :mass => w))
        CosmoReaderBase.record_units!(pc, :physical, false)
        so = spherical_overdensity(pc, "200c"; r0=zeros(3))
        @test so isa @NamedTuple{r::Float32, m::Float32}
        expected = spherical_overdensity(to64(x), to64(w), density)
        @test so.r ≈ expected.r rtol = 1e-5
        @test so.m ≈ expected.m rtol = 1e-5
    end

    @testset "Spherical overdensity" begin
        # an isothermal sphere: the mass within r is proportional to r, so the mean density is m / (4π/3 n r²)
        n = 10_000
        r = (1:n) ./ 100
        pos = stack(((i, r),) -> circshift([r, 0, 0], i), pairs(r))
        m = fill(2.0, n)
        m_per_r = 200.0
        ρ = 0.05
        so = @inferred spherical_overdensity(pos, m, ρ)
        @test so.r ≈ sqrt(m_per_r / (4π / 3 * ρ)) rtol = 1e-3
        @test so.m ≈ m_per_r * so.r rtol = 1e-3
        @test so.m / (4π / 3 * so.r^3) ≈ ρ
        @test so.m == 2 * count(<(so.r), r)

        # independent of the order, the center, the array types, and the units
        perm = reverse(1:n)
        @test spherical_overdensity(pos[:, perm], m, ρ) == so
        r0 = [1.0, 2.0, 3.0]
        @test all(values(spherical_overdensity(pos .+ r0, m, ρ; r0)) .≈ values(so))
        @test spherical_overdensity(OffsetArray(r .^ 2, 2), OffsetArray(m, 2), ρ).m == so.m
        @test spherical_overdensity(Float32.(pos), Float32.(m), ρ).r ≈ so.r rtol = 1e-3
        withunits = spherical_overdensity(pos * u"kpc", m * u"Msun", ρ * u"Msun/kpc^3")
        @test withunits.r ≈ so.r * u"kpc" && withunits.m ≈ so.m * u"Msun"
        withunits = spherical_overdensity(pos * u"kpc", m * u"Msun", uconvert(u"g/cm^3", ρ * u"Msun/kpc^3"))
        @test withunits.r ≈ so.r * u"kpc"
        p = Particles(:dm, :x => pos, :m => m)
        @test spherical_overdensity(p, ρ; posprop=:x, massprop=:m) == so

        # the same sphere as from the cumulative mass of the sorted particles, if there is one
        function sorted_sphere(r², m, ρ)
            perm = sortperm(r²)
            enclosed = cumsum(m[perm])
            k = findlast(i -> r²[perm[i]] > 0 && enclosed[i] ≥ 4π / 3 * ρ * r²[perm[i]]^1.5, eachindex(perm))
            return isnothing(k) ? NaN : enclosed[k]
        end
        rng = Xoshiro(1)
        n_spheres = 0
        for _ in 1:200
            x = [0.0; 100 .* rand(rng, 50) .^ 3; 1e6]
            w = rand(rng, 52)
            density = 10.0^(9 * rand(rng) - 4)
            expected = sorted_sphere(x, w, density)
            if isnan(expected)
                @test_throws "at all radii" spherical_overdensity(x, w, density)
            else
                @test spherical_overdensity(x, w, density).m ≈ expected
                n_spheres += 1
            end
        end
        @test 0 < n_spheres < 200 # both cases occur
        # a density close to the threshold over a large range of radii
        x = (1000 .* cbrt.(rand(rng, 20_000))) .^ 2
        x[1:200] .*= 1e-4
        w = ones(20_000)
        for factor in (1.0001, 1.005, 1.05)
            density = factor * 20_000 / (4π / 3 * 1000.0^3)
            @test spherical_overdensity(x, w, density).m == sorted_sphere(x, w, density)
        end
        @test_throws "masses must not be negative" spherical_overdensity([1.0, 4.0], [2.0, -1.0], 1.0)

        # the largest of several spheres
        shells = spherical_overdensity([1.0, 100.0, 1e6], [10.0, 5000.0, 1.0], 1.0)
        @test shells.m == 5010

        @test_throws "is below 1.0e10 at all radii" spherical_overdensity(pos, m, 1e10)
        @test_throws "include particles at larger radii" spherical_overdensity(pos, m, 1e-10)
        # equal masses
        for (x, M, ρ) in ((pos, 2.0, 0.01), (pos * u"kpc", 2.0u"Msun", 0.01u"Msun/kpc^3"))
            n = size(x, 2)
            @test spherical_overdensity(x, M, ρ) == spherical_overdensity(x, fill(M, n), ρ)
            @test spherical_overdensity(colnorm2(x), M, ρ) == spherical_overdensity(x, Fill(M, n), ρ)
        end

        # particles exactly at the center contribute mass, but do not define a sphere by themselves
        @test_throws "is below 1.0 at all radii" spherical_overdensity(
            [0.0, 1.0, 100.0],
            [0.0, 1e-3, 1e-3],
            1.0,
        )
        @test_throws "is below 1.0 at all radii" spherical_overdensity(
            [0.0, 1.0, 100.0],
            [1e-9, 1e-3, 1e-3],
            1.0,
        )
        @test spherical_overdensity([0.0, 1.0, 100.0], [3.0, 2.0, 1.0], 1.0).m == 5.0
        @test_throws "include particles at larger radii" spherical_overdensity([0.0], [1.0], 1.0)
        @test_throws "total mass must be positive and finite" spherical_overdensity(
            [1.0, 9.0],
            [5.0, NaN],
            1.0,
        )
        @test_throws "no particles" spherical_overdensity(Float64[], Float64[], 1.0)
        @test_throws "must not contain NaN" spherical_overdensity([NaN], [1.0], 1.0)
        @test_throws "density must be positive" spherical_overdensity(pos, m, 0)
        @test_throws "must have three dimensions, got 2" spherical_overdensity(pos[1:2, :], m, ρ)
        @test_throws "same particle indices" spherical_overdensity(pos, m[1:2], 1.0)
        @test_throws "either both or none of r² and mass" spherical_overdensity(pos * u"kpc", m, 1.0)
        @test_throws "either both or none of mass and ρ" spherical_overdensity(pos, m, 1.0u"Msun/kpc^3")

        # particles of several types of a halo in each kind of units
        snapshot = get_snapshot(mocksim(), 2)
        @testset "units=$units, unitful=$unitful, shift_to_center=$shift_to_center" for units in (
                :physical,
                :comoving,
            ),
            unitful in (false, true),
            shift_to_center in (false, true)

            halo = Halo(snapshot, 1)
            read_particles!(halo, [:dm => [:pos]]; units, unitful, shift_to_center)
            density = overdensity_threshold(snapshot, "200c"; units, unitful)
            len, mass = unitful ? (u"kpc", u"Msun") : (1, 1)
            center = shift_to_center ? zeros(3) * len : read_prop(halo, :pos; units, unitful)
            x = pos * len .+ center
            halo.dm = Particles(:dm, :pos => x[:, 1:2:end], :mass => m[1:2:end] * 1e6 * mass)
            halo.gas = Particles(:gas, :pos => x[:, 2:2:end], :mass => m[2:2:end] * 1e6 * mass)
            expected = spherical_overdensity(pos * len, m * 1e6 * mass, density)
            for res in (spherical_overdensity(halo, "200c"), spherical_overdensity(halo, "200c"; r0=center))
                @test res.r ≈ expected.r
                @test res.m ≈ expected.m
            end

            # the center is unknown after rotating the positions
            CosmoParticles.rotate!(halo, [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0], [:pos])
            @test_throws "center of the halo cannot be determined" spherical_overdensity(halo, "200c")
            shift_to_center && @test spherical_overdensity(halo, "200c"; r0=center).m ≈ expected.m
        end
        halo = Halo(snapshot, 1)
        halo.dm = Particles(:dm, :pos => pos, :mass => m)
        @test_throws "units of the particles are not recorded" spherical_overdensity(halo, "200c")
        # a density for a halo
        CosmoReaderBase.record_units!(halo, :physical, false)
        @test spherical_overdensity(halo, ρ; r0=zeros(3)) == so
        halo = Halo(snapshot, 1)
        CosmoReaderBase.record_units!(halo, :sim, false)
        @test_throws "have to be read with units=:physical or units=:comoving, but were read with units=:sim" spherical_overdensity(
            halo,
            "200c",
        )
        # particle collections that are not halos
        pc = ParticleCollection(
            Particles(:dm, :pos => pos[:, 1:2:end], :mass => m[1:2:end]),
            Particles(:gas, :pos => pos[:, 2:2:end], :mass => m[2:2:end]),
        )
        res = spherical_overdensity(pc, ρ; r0=zeros(3))
        @test res.r ≈ so.r
        @test res.m ≈ so.m
        @test_throws UndefKeywordError spherical_overdensity(pc, ρ)
        @testset "collection, periodic=$periodic, units=$units, unitful=$unitful" for periodic in
                                                                                      (true, false),
            units in (:physical, :comoving),
            unitful in (false, true)

            snap = get_snapshot(mocksim(; periodic), 2)
            pc = read_particles(snap, [:dm => [:pos, :mass], :gas => [:pos, :mass]]; units, unitful)
            density = overdensity_threshold(snap, "200c"; units, unitful)
            L = boxlengths(snap; units, unitful)
            # the sphere around the center with half the radius of the particles has the density of the definition; the
            # factor places its border between two particles, so that rounding does not matter
            x = pos .* (L[1] / 1000)
            A = 1.0001 * density * 4π / 3 * (L[1] / 20)^2
            w = fill(A * L[1] / 10 / n, n)
            # close to the border, which the particles only cross in a periodic box
            center = 0.99 .* L
            y = periodic ? mod.(x .+ center, L) : x .+ center
            pc.dm = Particles(:dm, :pos => y[:, 1:2:end], :mass => w[1:2:end])
            pc.gas = Particles(:gas, :pos => y[:, 2:2:end], :mass => w[2:2:end])
            expected = spherical_overdensity(x, w, density)
            @test expected.r ≈ L[1] / 20 rtol = 1e-3
            shifted = translate(pc, -center)
            for res in (
                spherical_overdensity(pc, "200c"; r0=center),
                spherical_overdensity(pc, density; r0=center),
                spherical_overdensity(shifted, "200c"; r0=zero(center)),
            )
                @test res.r ≈ expected.r
                @test res.m ≈ expected.m
            end
            # a particle on the opposite side of the box is only close to the center in a periodic box
            pc.dm = Particles(:dm, :pos => [y[:, 1:2:end];; 0.01 .* L], :mass => [w[1:2:end]; 1000w[1]])
            with_opposite = spherical_overdensity(pc, "200c"; r0=center)
            @test periodic ? with_opposite.m > 1.05 * expected.m : with_opposite.m ≈ expected.m
            @test_throws UndefKeywordError spherical_overdensity(pc, "200c")
            periodic && @test_throws "r0 must have 3 elements, got 2" spherical_overdensity(
                pc,
                "200c";
                r0=center[1:2],
            )
        end
        pc = SimulationParticleCollection(snapshot, Particles(:dm, :pos => pos, :mass => m))
        @test_throws "units of the particles are not recorded" spherical_overdensity(pc, "200c"; r0=zeros(3))

        # a type without masses
        halo = Halo(snapshot, 1)
        halo.dm = Particles(:dm, :pos => pos, :mass => m)
        halo.gas = Particles(:gas, :pos => pos)
        CosmoReaderBase.record_units!(halo, :physical, false)
        @test_throws "some of the particle types do not have the property :mass" spherical_overdensity(
            halo,
            "200c",
        )
    end

    @testset "Redshift" begin
        for z in (-1, -2, NaN)
            msg = "the redshift must be larger than -1"
            @test_throws msg stellar_ages([0.2], COSMO, z)
            @test_throws msg critical_density(COSMO, z)
            @test_throws msg mean_density(COSMO, z)
            @test_throws msg virial_overdensity(COSMO, z)
            @test_throws msg overdensity_threshold(COSMO, z, "200m")
            @test_throws msg virial_radius(1e12, COSMO, z, "200c")
        end
        @test critical_density(COSMO, -0.5) > 0
    end

    @testset "Virial quantities" begin
        m = 1e12
        r = @inferred virial_radius(m, COSMO, 1, "200c")
        @test m / (4π / 3 * r^3) ≈ 200 * critical_density(COSMO, 1)
        for definition in ("200m", "500c", "500m", "2500c", "2500m", "vir")
            density = m / (4π / 3 * virial_radius(m, COSMO, 1, definition)^3)
            @test density ≈ overdensity_threshold(COSMO, 1, definition)
        end
        v = @inferred virial_velocity(m, COSMO, 1, "200c")
        @test v ≈ sqrt(4.30092e-6 * m / r) rtol = 1e-4
        # v = 10 H r for 200 times the critical density
        @test v ≈ 10 * ustrip(u"km/s/kpc", Cosmology.H(COSMO, 1)) * r
        T = @inferred virial_temperature(m, COSMO, 1, "200c")
        # μ m_p v² / 2k = 35.73 K (μ / 0.59) (v / km/s)²
        @test T ≈ 35.73 * v^2 rtol = 1e-3
        @test virial_temperature(m, COSMO, 1, "200c"; μ=1.18) ≈ 2T
        @test virial_temperature(m, COSMO, 1, "200c"; mu=1.18) ≈ 2T
        @test_throws "only one can be given" virial_temperature(m, COSMO, 1, "200c"; mu=1.18, μ=1.18)
        @test virial_radius(m * u"Msun", COSMO, 1, "200c") ≈ r * u"kpc"
        @test virial_velocity(m * u"Msun", COSMO, 1, "200c") ≈ v * u"km/s"
        @test virial_temperature(m * u"Msun", COSMO, 1, "200c") ≈ T * u"K"
        @test unit(virial_radius(m * u"Msun", COSMO, 1, "200c")) == u"kpc"

        snapshot = get_snapshot(mocksim(), 2)
        c, z = cosmology(get_simulation(snapshot)), redshift(snapshot)
        for f in (virial_radius, virial_velocity, virial_temperature)
            @test f(m, snapshot, "vir") == f(m, c, z, "vir")
            @test_throws "mass must not be negative" f(-1e12, COSMO, 0, "vir")
            @test iszero(f(0, COSMO, 0, "vir"))
            @test iszero(f(0.0u"Msun", COSMO, 0, "vir"))
            @test unit(f(0.0u"Msun", COSMO, 0, "vir")) == unit(f(1e12u"Msun", COSMO, 0, "vir"))
            @test isnan(f(NaN, COSMO, 0, "vir"))
            @test isequal(
                f.([1e12, NaN] * u"Msun", snapshot, "200c"),
                [f(1e12u"Msun", snapshot, "200c"), f(NaN * u"Msun", snapshot, "200c")],
            )
        end
        @test_throws "molecular weight must be positive" virial_temperature(m, COSMO, 0, "vir"; μ=0)
    end
end
