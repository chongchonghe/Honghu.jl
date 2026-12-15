# Package-level checks that no physics test can see.
#
# Aqua looks for method ambiguities, type piracy, unbound type parameters, stale
# dependencies, missing `[compat]` entries and undefined exports: the faults that a
# new dependency or a widened method brings in, and that a user meets before the
# suite does. ExplicitImports holds the rule of CLAUDE.md, "import selectively":
# no `using Pkg` that brings in every export of a package, no import that nothing
# uses, no name imported from a module that does not own it.

using Aqua
using ExplicitImports

@testset "Aqua" begin
    # `persistent_tasks` precompiles the package again in a subprocess, which is
    # slow, and Honghu starts no task when it loads.
    Aqua.test_all(Honghu; persistent_tasks=false)
end

@testset "ExplicitImports" begin
    test_explicit_imports(Honghu;
        # Two internal names, used on purpose: `Core.Intrinsics.sqrt_llvm`, the
        # branch-free square root of `staticvec.jl`, and `Base.setindex` on a tuple
        # (`magnetic_field.jl`).
        all_qualified_accesses_are_public=(; ignore=(:Intrinsics, :setindex)),
        # The JAFF-generated network `src/networks/hydrogen_dtype.jl` is included into
        # `Honghu` itself and qualifies these names with the module; it is never
        # edited by hand, so the exception is here.
        no_self_qualified_accesses=(; ignore=(:species_names, :network_reactions,
                                               :band_edges)))
end
