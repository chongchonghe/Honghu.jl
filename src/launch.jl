# One launch point for the cell kernels.
#
# A kernel is a function of one cell, `f(i, j, k, args...)`, and `launch!` calls
# it for every cell of a box. Which hardware runs the calls is the backend's
# business, not the kernel's. It is the pattern of AMReX's `ParallelFor`, chosen
# here on its own merits: one kernel serves the whole-grid, tiled and GPU paths,
# so they run the same code, and a kernel of one cell is short to read and test.
#
# The arguments are passed to `launch!` explicitly rather than captured by a
# closure, for two reasons. A GPU backend has to convert every array argument to
# its device form, which it can do to an argument list but not to the inside of
# a closure. And a closure built inside a spawn loop can box what it captures
# (src/CLAUDE.md, performance rule 3); a kernel that captures nothing cannot.

"""
    AbstractBackend

Where [`launch!`](@ref) runs a cell kernel. [`CPUThreads`](@ref) and
[`CPUSerial`](@ref) are built in; [`KABackend`](@ref) runs on any device
KernelAbstractions supports, a GPU included, once that package is loaded.
"""
abstract type AbstractBackend end

"""
    CPUThreads()

The default backend: the rows `(j, k)` of a box are spread over
`Threads.nthreads()` threads, and each row is one inner loop over `i`. The inner
loop is what the compiler vectorises, so a row is the CPU's unit of work while
the cell stays the kernel's.
"""
struct CPUThreads <: AbstractBackend end

"""
    CPUSerial()

The whole box on the calling task, `k` outermost and `i` innermost. For work
that is already one task of a parallel loop, such as one tile of the tiled hydro
sweep.
"""
struct CPUSerial <: AbstractBackend end

"""
    KABackend(backend; workgroupsize = nothing, sweep_workgroupsize = nothing)

Runs a cell kernel as a KernelAbstractions kernel on `backend`, one work-item
per cell: `KABackend(ROCBackend())` on an AMD GPU, with the arrays given as
`ROCArray`s, `KABackend(CUDABackend())` on an NVIDIA GPU, with `CuArray`s, or
`KABackend(KernelAbstractions.CPU())` on the CPU, which is how the test suite
checks the device path without a device. Its `launch!` lives in the extension
`HonghuKernelAbstractionsExt`, loaded with KernelAbstractions.

`workgroupsize`, a tuple of three, is the box of cells one workgroup takes;
`nothing` leaves it to KernelAbstractions, which takes a row along `i`. A box
along all three directions keeps the neighbours a stencil reads along `j` and `k`
in cache. `sweep_workgroupsize`, three such tuples, gives the Riemann kernel of the
sweep along `D` a box of its own, longer along `D`, where its reconstruction
stencil lies. The step is the same to the bit whatever the boxes; only its speed
changes. [`MI250X_WORKGROUPS`](@ref) holds the boxes measured on an AMD MI250X and
[`BLACKWELL_WORKGROUPS`](@ref) one for single precision on an NVIDIA RTX PRO 6000 Blackwell.
"""
struct KABackend{B,W<:Union{Nothing,NTuple{3,Int}},S<:Union{Nothing,NTuple{3,NTuple{3,Int}}}} <: AbstractBackend
    backend::B
    workgroupsize::W
    sweep_workgroupsize::S
end
KABackend(backend; workgroupsize::Union{Nothing,NTuple{3,Int}}=nothing,
          sweep_workgroupsize::Union{Nothing,NTuple{3,NTuple{3,Int}}}=nothing) =
    KABackend(backend, workgroupsize, sweep_workgroupsize)

"""
    MI250X_WORKGROUPS

The workgroup boxes of [`KABackend`](@ref) measured best for a hydrodynamic step on
one GCD of an AMD MI250X, as keywords: `KABackend(ROCBackend(); MI250X_WORKGROUPS...)`.
`(32, 2, 4)` for every kernel, and for the Riemann kernels of the sweeps along `x`,
`y` and `z` `(64, 4, 1)`, `(16, 8, 2)` and `(16, 2, 8)`. On a 256^3 Sedov blast with
PLM they made a step 1.33 times faster than KernelAbstractions' own rows along `i`,
there and on an MI210, a card with one die of the same architecture
(`test/amdgpu/README.md`).
"""
const MI250X_WORKGROUPS = (workgroupsize=(32, 2, 4),
                           sweep_workgroupsize=((64, 4, 1), (16, 8, 2), (16, 2, 8)))

"""
    BLACKWELL_WORKGROUPS

A workgroup box of [`KABackend`](@ref) for hydrodynamics with PPM in single or mixed precision on an
NVIDIA RTX PRO 6000 Blackwell, as a keyword: `KABackend(CUDABackend(); BLACKWELL_WORKGROUPS...)`. On
`256^3` cells of a sound wave with HLLC a step in single precision runs 1.28 times as fast with it as
with the box that KernelAbstractions chooses, and one in mixed precision 1.06 times. With PLM and LLF it
changes the speed by 1% there, and on `512 x 256 x 256` cells single precision is 1.06 times as fast. Leave it out in `Float64`, where hydrodynamics with PPM is 4% slower with it
and MHD 8%.
"""
const BLACKWELL_WORKGROUPS = (workgroupsize=(32, 4, 4),)

# The backend that launches the Riemann kernel of the sweep along `D`: the backend
# itself, or a `KABackend` with the box `sweep_workgroupsize` gives that sweep.
@inline _sweep_backend(b::AbstractBackend, ::Val) = b
@inline _sweep_backend(b::KABackend{<:Any,<:Any,Nothing}, ::Val) = b
@inline _sweep_backend(b::KABackend{B,W,NTuple{3,NTuple{3,Int}}}, ::Val{D}) where {B,W,D} =
    KABackend(b.backend, b.sweep_workgroupsize[D], nothing)

"""
    launch!(backend, box, f, args...)

Call `f(i, j, k, args...)` once for every cell `(i, j, k)` of
`box = (irange, jrange, krange)`, on `backend`. The calls may run in any order
and concurrently, so `f` must write only to cell `(i, j, k)`'s own entries (or
to entries no other cell of the box writes).

Within one call, `f` must not load an entry it has already stored: it reads what
it needs, computes in registers, and stores each entry once. On the CPU the loop
over `i` is vectorised, and with AVX-512 LLVM's vectoriser has merged a load made
after a store into a wide load placed before it, so the load read the old value
(the Boris stage update, `test/test_boris.jl`).
"""
function launch!(::CPUThreads, box::NTuple{3,UnitRange{Int}}, f::F,
                 args::Vararg{Any,N}) where {F,N}
    isempty(box[1]) && return nothing
    _launch_threads!(box, f, _static_rows(args)...)
    return nothing
end

# Past the function barrier the arrays carry their row count in their type.
function _launch_threads!(box::NTuple{3,UnitRange{Int}}, f::F, args::Vararg{Any,N}) where {F,N}
    ir = box[1]
    # `ivdep`: the calls are independent, which is this function's contract, but
    # LLVM cannot see it through the kernel's array arguments, which may alias, and
    # without it leaves the loop scalar. With it a straight-line kernel runs over
    # eight cells at a time (AVX-512). For a kernel that keeps the rule of the
    # docstring above (no load of an entry it has stored), each lane does the same
    # IEEE arithmetic as the scalar loop, so the answer is the same to the bit. One
    # that breaks it can read a stale value on AVX-512, with or without `ivdep`
    # (`readbacks` in `test/test_boris.jl` checks the kernels for it).
    threaded_jk(box[2], box[3]) do j, k
        @simd ivdep for i in ir
            f(i, j, k, args...)
        end
    end
    return nothing
end

# The arguments go to the kernel as they are: `CPUSerial` runs one small box of a
# task, many times over, and a dynamic dispatch per launch would allocate per box. Its
# caller, the tiled sweep, hands it `StaticRows` it built type-stably instead.
function launch!(::CPUSerial, box::NTuple{3,UnitRange{Int}}, f::F,
                 args::Vararg{Any,N}) where {F,N}
    for k in box[3], j in box[2]
        @simd ivdep for i in box[1]        # see `_launch_threads!`
            f(i, j, k, args...)
        end
    end
    return nothing
end

"""
    launch_groups!(backend, box, f, Val(NG), args...)

Run `f(gr, i, j, k, args...)` for each of the `NG` radiation groups of every cell of `box`,
for a kernel that treats the groups independently. The contract is [`launch!`](@ref)'s.

The CPU runs the groups of a cell one after the other. A device gives each group a
work-item of its own, the groups of a cell side by side: work-items load their values one
at a time, so 64 of them that each want the 16 values of four groups fetch the same cache
lines over and over, and the cost of a pass grows with the square of `NG`. This way it grows
with `NG`: the transport of four groups at 128^3 on an MI210 takes 9 ms and not 48.
"""
launch_groups!(backend::AbstractBackend, box::NTuple{3,UnitRange{Int}}, f::F, v::Val,
               args::Vararg{Any,N}) where {F,N} = launch!(backend, box, _every_group!, f, v, args...)

function launch_groups!(backend::KABackend, box::NTuple{3,UnitRange{Int}}, f::F, v::Val{NG},
                        args::Vararg{Any,N}) where {F,NG,N}
    ir = (NG*(first(box[1])-1)+1):(NG*last(box[1]))
    return launch!(backend, (ir, box[2], box[3]), _one_group!, f, v, args...)
end

@inline function _every_group!(i, j, k, f::F, ::Val{NG}, args::Vararg{Any,N}) where {F,NG,N}
    for gr in 1:NG
        f(gr, i, j, k, args...)
    end
    return nothing
end

@inline function _one_group!(q, j, k, f::F, ::Val{NG}, args::Vararg{Any,N}) where {F,NG,N}
    i, gr = divrem(q - 1, NG)
    f(gr + 1, i + 1, j, k, args...)
    return nothing
end

# The rows of one group of `A`, `A[off+n, i, j, k]` read and written as `[n, i, j, k]`: made
# inside a kernel, to call a kernel of a few rows on one group.
struct GroupRows{A}
    a::A
    off::Int
end
Base.@propagate_inbounds Base.getindex(r::GroupRows, n::Int, i::Int, j::Int, k::Int) =
    r.a[n+r.off, i, j, k]
Base.@propagate_inbounds Base.setindex!(r::GroupRows, v, n::Int, i::Int, j::Int, k::Int) =
    (r.a[n+r.off, i, j, k] = v)

# The number of variables a kernel loops over, given as an `Int` or as `Val(n)`. The
# launch sites pass `Val(nvar)`: a constant trip count lets LLVM unroll the loop over
# variables, which leaves the loop over `i` innermost, the one it vectorises.
@inline _count(n::Integer) = n
@inline _count(::Val{N}) where {N} = N
@inline _val(n::Integer) = Val(n)
@inline _val(v::Val) = v

# The rows `1:N` of cell `(i, j, k)` of a `(n, i, j, k)` array as a tuple, and a tuple
# stored back: what a cell kernel uses to load every row it needs before it stores any
# (see `launch!`). For any array a kernel is handed, `TileArray` included, which is not
# an `AbstractArray`.
@inline _load_rows(A, ::Val{N}, i, j, k) where {N} = ntuple(n -> @inbounds(A[n, i, j, k]), Val(N))
@inline function _store_rows!(A, v::NTuple{N,Any}, i, j, k) where {N}
    @inbounds for n in 1:N
        A[n, i, j, k] = v[n]
    end
    return nothing
end

"""
    StaticRows{R}(data, dims, offset)

A four-index array `(n, i, j, k)` whose row count `R = dims[1]` is part of its
type: what [`launch!`](@ref) hands a cell kernel on the CPU in place of an
`Array{T,4}` or a [`TileArray`](@ref), at the same memory. An `Array`'s stride
along `i` is `size(A, 1)`, a run-time number, so a vectorised loop over `i` has
to gather every element it reads from a separate address; with the stride a
constant, LLVM loads a face array (`R = 1`) contiguously and a state array
(`R = 5`) with wide loads and shuffles. The kernels index it as they index the
array, and the addresses are the same, so the answer is the same to the bit.
"""
struct StaticRows{R,T,A<:AbstractArray{T}} <: AbstractArray{T,4}
    data::A
    dims::NTuple{4,Int}
    offset::NTuple{3,Int}
end

Base.size(A::StaticRows) = A.dims
Base.axes(A::StaticRows) = (Base.OneTo(A.dims[1]), (A.offset[d-1] .+ (1:A.dims[d]) for d in 2:4)...)

@inline function _rows_index(A::StaticRows{R}, n::Int, i::Int, j::Int, k::Int) where {R}
    d, o = A.dims, A.offset
    return n + R * ((i - o[1] - 1) + d[2] * ((j - o[2] - 1) + d[3] * (k - o[3] - 1)))
end
Base.@propagate_inbounds Base.getindex(A::StaticRows, n::Int, i::Int, j::Int, k::Int) =
    A.data[_rows_index(A, n, i, j, k)]
Base.@propagate_inbounds Base.setindex!(A::StaticRows, v, n::Int, i::Int, j::Int, k::Int) =
    (A.data[_rows_index(A, n, i, j, k)] = v)

# Whether the CPU launches hand their kernels `StaticRows`: not on ARM. There it buys
# no vector loop (NEON is two doubles wide, and LLVM vectorises none of the flux
# loops), and with the strides constant LLVM's SLP vectoriser packs the straight-line
# HLLC kernel into two-wide operations that run 1.5-1.8 times slower along y and z,
# which made a hydro step on an Apple M5 Max 22% slower (Julia 1.13). A property of
# the CPU backend, decided here and never in a kernel, so that a GPU, which does not
# come through here, runs the same kernel source whatever its host.
const STATIC_ROWS = Sys.ARCH !== :aarch64

# The arguments of a launch with every array of a few rows given its row count as a
# type, and tuples (a Runge-Kutta `update`) walked into. One dynamic dispatch per
# launch, which the barrier `_launch_threads!` / `_launch_serial!` absorbs.
_static_rows(args::Tuple) = map(_static_row, args)
_static_row(x) = x
_static_row(t::Tuple) = map(_static_row, t)
function _static_row(A::Array{T,4}) where {T}
    STATIC_ROWS || return A
    R = size(A, 1)
    1 <= R <= 16 || return A
    return StaticRows{R,T,Array{T,4}}(A, size(A), (0, 0, 0))
end

# The same, type-stably, for a caller that knows the row count `R` of every array it
# passes: each wrapped, anything else passed through. Returning the bare array on a
# mismatch would make the result a `Union` and allocate, so a mismatch is an error.
_static_row(x, ::Val) = x
_static_row(t::Tuple, r::Val) = map(a -> _static_row(a, r), t)
function _static_row(A::Array{T,4}, ::Val{R}) where {T,R}
    STATIC_ROWS || return A
    size(A, 1) == R || throw(DimensionMismatch("expected $R rows, got $(size(A, 1))"))
    return StaticRows{R,T,Array{T,4}}(A, size(A), (0, 0, 0))
end

# --- reductions -------------------------------------------------------------------

"""
    launch_reduce(op, init, backend, box, f, args...)

The `op`-reduction, from `init`, of `f(i, j, k, args...)` over every cell of
`box = (irange, jrange, krange)`, on `backend`: AMReX's `ParallelReduce`, as
[`launch!`](@ref) is its `ParallelFor`. A device combines the values in an order
of its own, so `op` must be exactly associative and commutative, such as `max` of
floats or `+` of integers, for the answer not to depend on where it ran. `f` may
also write its own cell, as [`launch!`](@ref)'s kernels do (the floors count the
cells they repair this way), but not under the vectorised loop: the CPU runs the
loop over `i` in order, one cell at a time.
"""
function launch_reduce(op::O, init::V, ::CPUThreads, box::NTuple{3,UnitRange{Int}}, f::F,
                       args::Vararg{Any,N}) where {O,V,F,N}
    any(isempty, box) && return init
    return _reduce_threads(op, init, box, f, _static_rows(args)...)
end

# One partial result per task, each over a fixed run of rows (`_chunk`), written to
# its own slot (never keyed by `threadid()`, src/CLAUDE.md performance rule 2) and combined
# in order: the allocation is one slot per thread, whatever the grid.
function _reduce_threads(op::O, init::V, box::NTuple{3,UnitRange{Int}}, f::F,
                         args::Vararg{Any,N}) where {O,V,F,N}
    nrow = length(box[2]) * length(box[3])
    nch = min(Threads.nthreads(), nrow)
    nch <= 1 && return _reduce_rows(op, init, box, 1:nrow, f, args...)
    parts = Vector{V}(undef, nch)
    ftz = get_zero_subnormals()
    @sync for c in 1:nch
        Threads.@spawn _reduce_part!(parts, c, nch, ftz, op, init, box, f, args...)
    end
    return reduce(op, parts; init)
end

function _reduce_part!(parts, c::Int, nch::Int, ftz::Bool, op::O, init, box, f::F,
                       args::Vararg{Any,N}) where {O,F,N}
    nrow = length(box[2]) * length(box[3])
    @inbounds parts[c] = _with_ftz(_reduce_rows, ftz, op, init, box, _chunk(nrow, nch, c), f,
                                   args...)
    return nothing
end

# The reduction over the rows `rows` of `box`, numbered `j` fastest from 1.
function _reduce_rows(op::O, init::V, box::NTuple{3,UnitRange{Int}}, rows::UnitRange{Int},
                      f::F, args::Vararg{Any,N}) where {O,V,F,N}
    ir, jr, kr = box
    nj = length(jr)
    m = init
    for r in rows
        j = first(jr) + (r - 1) % nj
        k = first(kr) + (r - 1) ÷ nj
        for i in ir
            m = op(m, f(i, j, k, args...))
        end
    end
    return m
end

function launch_reduce(op::O, init::V, ::CPUSerial, box::NTuple{3,UnitRange{Int}}, f::F,
                       args::Vararg{Any,N}) where {O,V,F,N}
    m = init
    for k in box[3], j in box[2], i in box[1]
        m = op(m, f(i, j, k, args...))
    end
    return m
end

# The `op`-reduction, from `init`, of `g(f(i, j, k, args...))` over every cell of `box`,
# where `f` returns an `R` per cell. On the CPU it is `launch_reduce` of the composition;
# a device stores one `R` per cell and reduces `g` of them with its own `mapreduce`, so a
# compact `R` (one integer packing several counts) keeps that buffer, and the memory
# traffic of the reduction, small. `op` must be exactly associative and commutative, as
# for `launch_reduce`.
launch_mapreduce(g::G, op::O, init, ::Type{R}, b::AbstractBackend, box::NTuple{3,UnitRange{Int}},
                 f::F, args::Vararg{Any,N}) where {G,O,R,F,N} =
    launch_reduce(op, init, b, box, _Composed(g, f), args...)

struct _Composed{G,F}
    g::G
    f::F
end
# For a type as `g`, such as `Int`: the default constructor would keep it as a `DataType`,
# and the call for every cell would be dispatched at run time.
_Composed(::Type{G}, f::F) where {G,F} = _Composed{Type{G},F}(G, f)
@inline (c::_Composed)(i, j, k, args::Vararg{Any,N}) where {N} = c.g(c.f(i, j, k, args...))

function launch_reduce(op, init, b::KABackend, box::NTuple{3,UnitRange{Int}}, f, args...)
    error("KABackend($(b.backend)) needs KernelAbstractions: `using KernelAbstractions` " *
          "(and the package of the device, such as AMDGPU) loads the extension that runs it")
end

# --- arrays on a backend ------------------------------------------------------------

"""
    to_backend(backend, A)

`A` as an array that `backend` launches kernels on: a host `Array` for
[`CPUThreads`](@ref) and [`CPUSerial`](@ref), and for a [`KABackend`](@ref) an
array of that device (a `ROCArray` with `ROCBackend()`), allocated by
KernelAbstractions and filled from `A`. It is how [`on_backend`](@ref) moves a
simulation's arrays.
"""
to_backend(::Union{CPUThreads,CPUSerial}, A::AbstractArray) = Array(A)
to_backend(b::KABackend, A::AbstractArray) =
    error("KABackend($(b.backend)) needs KernelAbstractions: `using KernelAbstractions` " *
          "(and the package of the device, such as AMDGPU) loads the extension that runs it")

# `copyto!(dst, src)` on `backend`: spread over the threads on the CPU, the device's
# own copy elsewhere (in order with the kernels launched before and after it).
_copyto!(::CPUThreads, dst::Array, src::Array) = threaded_copyto!(dst, src)
_copyto!(::AbstractBackend, dst::AbstractArray, src::AbstractArray) = copyto!(dst, src)

# `A` as a host `Array`: itself on the host, a copy from a device. What a diagnostic or
# the output reads, which must not index a device array element by element.
_host_array(A::Array) = A
_host_array(A::AbstractArray) = Array(A)

# --- particle kernels ------------------------------------------------------------

"""
    launch!(backend, range::UnitRange{Int}, f, args...)

Call `f(p, args...)` once for every particle index `p` in `range`, on `backend`:
the particle form of the cell launch, as AMReX's `ParallelFor(np, ...)` is of its
box form. The calls may run in any order and concurrently, so `f` must write only
to particle `p`'s own entries.
"""
function launch!(::CPUThreads, r::UnitRange{Int}, f::F, args::Vararg{Any,N}) where {F,N}
    n = length(r)
    nchunk = cld(n, PARTICLE_CHUNK)
    if nchunk <= 1 || Threads.nthreads() == 1
        _launch_particles!(r, f, args...)
    else
        ftz = get_zero_subnormals()
        Threads.@threads for c in 1:nchunk
            lo = first(r) + (c - 1) * PARTICLE_CHUNK
            _with_ftz(_launch_particles!, ftz, lo:min(lo + PARTICLE_CHUNK - 1, last(r)), f, args...)
        end
    end
    return nothing
end

launch!(::CPUSerial, r::UnitRange{Int}, f::F, args::Vararg{Any,N}) where {F,N} =
    _launch_particles!(r, f, args...)

function _launch_particles!(r::UnitRange{Int}, f::F, args::Vararg{Any,N}) where {F,N}
    for p in r
        f(p, args...)
    end
    return nothing
end

"""
    launch_reduce(op, init, backend, range::UnitRange{Int}, f, args...)

The particle form of [`launch_reduce`](@ref): the `op`-reduction of `f(p, args...)`
over the particles `p` of `range`. On the CPU one loop in particle order (the
reductions over particles are short); on a device one work-item per particle.
"""
function launch_reduce(op::O, init::V, ::Union{CPUThreads,CPUSerial}, r::UnitRange{Int}, f::F,
                       args::Vararg{Any,N}) where {O,V,F,N}
    m = init
    for p in r
        m = op(m, f(p, args...))
    end
    return m
end

# Particles per task of a threaded particle launch: below two chunks the launch runs
# on the calling thread, where a task would cost more than the work.
const PARTICLE_CHUNK = 1024

function launch!(b::KABackend, box::NTuple{3,UnitRange{Int}}, f, args...)
    error("KABackend($(b.backend)) needs KernelAbstractions: `using KernelAbstractions` " *
          "(and the package of the device, such as CUDA) loads the extension that runs it")
end
