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

# The methods of `mods` and of their submodules whose lowered code makes a `Core.Box`.
function boxing_methods(mods...)
    hits = String[]
    Base.visit(Core.methodtable) do m
        Base.moduleroot(m.module) in mods && isdefined(m, :source) || return
        code = Base.uncompressed_ast(m).code
        any(_makes_box, code) && push!(hits, "$(m.name) at $(m.file):$(m.line)")
    end
    return sort!(unique!(hits))
end
_makes_box(x) = x === Core.Box || x isa GlobalRef && x.mod === Core && x.name === :Box ||
                x isa Expr && any(_makes_box, x.args)

module BoxControl
boxes(x) = (s = x; s += 1; ntuple(d -> d * s, 3))
clean(x) = (s = x + 1; ntuple(d -> d * s, 3))
end

# A local that a closure captures and that is assigned more than once lives in a heap
# `Core.Box`: it allocates and loses its type, and in a spawn loop the tasks share it and
# race (traps 1 and 3 of "Performance rules" in src/CLAUDE.md). Give the closure a name of
# its own, or move the assignments into a function that returns the value. Lowering makes
# the boxes, the same way on every version, so the newest one is enough: the single method
# table this walks, `Core.methodtable`, does not exist on Julia 1.10.
if isdefined(Core, :methodtable)
    @testset "no closure boxes a variable" begin
        control = filter(contains("test_quality.jl"), boxing_methods(Base.moduleroot(BoxControl)))
        @test length(control) == 1 && startswith(only(control), "boxes ")
        exts = (Base.get_extension(Honghu, :HonghuKernelAbstractionsExt),
                Base.get_extension(Honghu, :HonghuHDF5Ext))
        @test !any(isnothing, exts)
        @test boxing_methods(Honghu, exts...) == String[]
    end
end
