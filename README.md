# CosmoParticleUtils

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://lucasvalenzuela.github.io/CosmoParticleUtils.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://lucasvalenzuela.github.io/CosmoParticleUtils.jl/dev)
[![Build Status](https://github.com/lucasvalenzuela/CosmoParticleUtils.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/lucasvalenzuela/CosmoParticleUtils.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/lucasvalenzuela/CosmoParticleUtils.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/lucasvalenzuela/CosmoParticleUtils.jl)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

CosmoParticleUtils is a Julia package that provides typical functions needed for particles in
cosmological simulations: half-mass radii, centers of mass and of velocity, smoothing lengths,
stellar ages, star formation rates, spherical overdensities, and virial quantities.

## Installation

This package is available through the public registry
[CosmoAnalysisRegistry](https://github.com/lucasvalenzuela/CosmoAnalysisRegistry). Add the registry
once per Julia installation, together with the General registry, which provides the dependencies:
```julia
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(url="https://github.com/lucasvalenzuela/CosmoAnalysisRegistry")
```

The package requires Julia 1.12 or newer and can then be installed with:
```julia
Pkg.add("CosmoParticleUtils")
```

## Usage

```julia
using CosmoParticleUtils, CosmoParticles

# positions and velocities as 3×N matrices
n = 10_000
pos = 100 .* rand(3, n)
vel = 200 .* randn(3, n)
p = Particles(:dm, :pos => pos, :vel => vel, :mass => rand(n))

com = center_of_mass_iterative(p, 50.0)         # shrinking sphere starting at the origin
cov = center_of_velocity(p; rmax=20.0, r0=com)  # mean velocity within 20 around the center
rhalf = half_mass_radius(p; r0=com, rmax=30.0)  # half-mass radius within 30 around the center

# distance of each particle to its 32nd-nearest neighbor in the periodic box from 0 to 100
boxcorners = ([0.0, 0.0, 0.0], [100.0, 100.0, 100.0])
hsml = smoothing_lengths(p, 32; periodic=true, boxcorners)
```

With the snapshots and halos of a reader built on
[CosmoReaderBase](https://github.com/lucasvalenzuela/CosmoReaderBase.jl), the functions that need a cosmology and a
redshift take them from the snapshot:

```julia
using CosmoParticleUtils, GadgetReader

sim = GadgetSimulation("path/to/simulation")
snapshot = get_last_snapshot(sim)
halo = Halo(snapshot, 0)

# all matter around the center of the halo, beyond the radius that is searched for; without
# `readall=true`, matter that does not belong to the halo would be missing
rvir = read_prop(halo, :rvir)
typeprops = [
    :gas => [:pos, :mass],
    :dm => [:pos, :mass],
    :stars => [:pos, :mass, :a_form, :iM],
    :bh => [:pos, :mass],
]
read_particles!(halo, typeprops, CosmoSphere(3rvir); readall=true, shift_to_center=true)
r, m = spherical_overdensity(halo, "200c")  # radius in kpc and mass in M⊙

com = center_of_mass_iterative(halo.all, r)    # of all particle types
add_stellar_ages!(halo)                        # as halo.stars.age in Gyr

# the stars of the central galaxy, without those of other galaxies in the sphere
stars = filter(halo.stars, CosmoSphere(com, 0.1r))
rhalf = half_mass_radius(stars; r0=com)
sfr = star_formation_rate(stars, 0.1)          # over the last 100 Myr in M⊙/yr
sfh = star_formation_history(stars, 0:0.5:14)  # in M⊙/yr in bins of 500 Myr

virial_temperature(m, snapshot, "200c")        # in K
```
