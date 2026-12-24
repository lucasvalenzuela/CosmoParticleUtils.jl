# Setup of the doctests, included by docs/make.jl and by the doctests in CI, so that both run with the same setup.
# The doctests use the mock simulation of the test suite of CosmoReaderBase.
using Documenter: DocMeta
using CosmoParticleUtils

DocMeta.setdocmeta!(
    CosmoParticleUtils,
    :DocTestSetup,
    quote
        using CosmoParticleUtils, CosmoParticles, CosmoReaderBase, Cosmology, Unitful, UnitfulAstro
        Base.include(@__MODULE__, joinpath(pkgdir(CosmoReaderBase), "test", "mocksims.jl"))
        using .MockSims: mocksim
        sim = mocksim()
    end;
    recursive=true,
)
