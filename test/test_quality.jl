# Package-level checks that no physics test can see.
#
# Aqua looks for method ambiguities, type piracy, unbound type parameters, stale
# dependencies, missing `[compat]` entries and undefined exports: the faults that a
# new dependency or a widened method brings in, and that a user meets before the
# suite does. ExplicitImports holds the rule of .claude/rules/dependencies.md, "import by name":
# no `using Pkg` that brings in every export of a package, no import that nothing
# uses, no name imported from a module that does not own it.

using Aqua
using ExplicitImports
# ExplicitImports checks the extensions that are loaded, so load the ones the suite
# can always load, and the result does not depend on which files ran before. Plots
# is not in the test environment, so `HonghuPlotsExt` is not checked.
using KernelAbstractions: KernelAbstractions
using HDF5: HDF5

@testset "Aqua" begin
    # `persistent_tasks` precompiles the package again in a subprocess, which is
    # slow, and Honghu starts no task when it loads. On Julia 1.10, `unbound_args`
    # reports the constructor Julia writes for `SVec`, `SVec(data::NTuple{N,T})`,
    # whose `T` is unbound only for `N = 0`; later versions do not report it.
    Aqua.test_all(Honghu; persistent_tasks=false, unbound_args=VERSION >= v"1.11")
end

@testset "ExplicitImports" begin
    test_explicit_imports(Honghu;
        # Off: the extension adds methods to Honghu's internal functions
        # (`Honghu.launch!`), which is what an extension is for, and the package uses
        # two internal names of Base and Core on purpose (`Core.Intrinsics.sqrt_llvm`,
        # the branch-free square root of `staticvec.jl`, and `Base.setindex` on a tuple).
        all_explicit_imports_are_public=false,
        all_qualified_accesses_are_public=false,
        # The extension reaches Adapt, `unsafe_free!` and Atomix's `@atomic` and
        # `@atomicreplace` through KernelAbstractions, so that Honghu does not depend on
        # Adapt, KernelInterface or Atomix itself.
        all_qualified_accesses_via_owners=(; ignore=(:Adapt, :unsafe_free!, Symbol("@atomic"),
                                                     Symbol("@atomicreplace"))),
        # The JAFF-generated network `src/networks/hydrogen_dtype.jl` is included into
        # `Honghu` itself and qualifies these names with the module; it is never
        # edited by hand, so the exception is here.
        no_self_qualified_accesses=(; ignore=(:species_names, :network_reactions,
                                               :band_edges)))
end
