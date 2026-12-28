# Minimal stack-allocated fixed-size vector.
#
# These ~50 lines are all Honghu needs of StaticArrays, so it carries them instead of
# the dependency. It exists so that the Riemann solvers can be
# written in vector form (the way the papers write them) without allocating.

"""
    SVec{N,T}

Immutable, stack-allocated vector of `N` elements of type `T`.

Supports the arithmetic used by the Riemann solvers: `+`, `-`, scalar `*` and
`/`, indexing, and iteration. Deliberately *not* an `AbstractArray`, so that a
stray broadcast cannot silently allocate a heap array in a hot loop.

```jldoctest
julia> Honghu.SVec(1.0, 2.0) + Honghu.SVec(3.0, 4.0)
SVec{2, Float64}(4.0, 6.0)
```
"""
struct SVec{N,T}
    data::NTuple{N,T}
end

# `f` of the entries of one, two or three tuples of the same length, entry by entry. Not
# `map`, which past 31 entries builds its answer in an array: an allocation per cell on the
# CPU, and no kernel at all on a device. `ntuple` needs its length as a `Val` for the same
# reason, past 10.
@inline _map_rows(f::F, a::NTuple{N,Any}) where {F,N} = ntuple(n -> f(a[n]), Val(N))
@inline _map_rows(f::F, a::NTuple{N,Any}, b::NTuple{N,Any}) where {F,N} =
    ntuple(n -> f(a[n], b[n]), Val(N))
@inline _map_rows(f::F, a::NTuple{N,Any}, b::NTuple{N,Any}, c::NTuple{N,Any}) where {F,N} =
    ntuple(n -> f(a[n], b[n], c[n]), Val(N))

@inline SVec(xs::Vararg{Number,N}) where {N} = SVec(promote(xs...))
@inline SVec{N,T}(xs::Vararg{Number,N}) where {N,T} = SVec{N,T}(convert(NTuple{N,T}, xs))

@inline Base.length(::SVec{N}) where {N} = N
@inline Base.eltype(::Type{SVec{N,T}}) where {N,T} = T
@inline Base.getindex(v::SVec, i::Int) = v.data[i]
@inline Base.iterate(v::SVec, s::Int=1) = s > length(v) ? nothing : (v.data[s], s + 1)
@inline Base.Tuple(v::SVec) = v.data
@inline Base.zero(::Type{SVec{N,T}}) where {N,T} = SVec(ntuple(_ -> zero(T), Val(N)))

@inline Base.:+(a::SVec{N}, b::SVec{N}) where {N} = SVec(_map_rows(+, a.data, b.data))
@inline Base.:-(a::SVec{N}, b::SVec{N}) where {N} = SVec(_map_rows(-, a.data, b.data))
@inline Base.:-(a::SVec) = SVec(_map_rows(-, a.data))
@inline Base.:*(s::Number, a::SVec) = SVec(_map_rows(x -> s * x, a.data))
@inline Base.:*(a::SVec, s::Number) = s * a
@inline Base.:/(a::SVec, s::Number) = SVec(_map_rows(x -> x / s, a.data))
@inline Base.:+(a::SVec, s::Number) = SVec(_map_rows(x -> x + s, a.data))
@inline Base.:+(s::Number, a::SVec) = a + s
@inline Base.:-(a::SVec, s::Number) = SVec(_map_rows(x -> x - s, a.data))
# ... and the other way round, so that `I - dt * J` can be written as it reads
# when `J` is the diagonal block of a Jacobian.
@inline Base.:-(s::Number, a::SVec) = SVec(_map_rows(x -> s - x, a.data))

# Elementwise products and quotients between two group vectors. Multigroup
# coupling is full of them -- `kappaP .* fourPiB`, `Erad ./ kappaPoverE` -- and
# spelling them with `map` here keeps the call sites readable without pulling in
# broadcasting, which `SVec` deliberately does not support (a stray broadcast on
# a state vector is exactly the allocation this type exists to prevent).
@inline mul(a::SVec{N}, b::SVec{N}) where {N} = SVec(_map_rows(*, a.data, b.data))
@inline divide(a::SVec{N}, b::SVec{N}) where {N} = SVec(_map_rows(/, a.data, b.data))

"""
    sumvec(a::SVec)

Sum of the components. Named to avoid extending `Base.sum`, which would invite
the generic iterator machinery into a hot loop.
"""
@inline sumvec(a::SVec) = sum(a.data)

"""
    maxabs(a::SVec)

Largest absolute component, for convergence tests on a group vector.
"""
@inline maxabs(a::SVec) = maximum(_map_rows(abs, a.data))

"""
    dot(a::SVec, b::SVec)

Euclidean inner product. (Local to Honghu; not `LinearAlgebra.dot`.)
"""
@inline dot(a::SVec{N}, b::SVec{N}) where {N} = sum(_map_rows(*, a.data, b.data))

"""
    norm(a::SVec)

Euclidean 2-norm.
"""
@inline norm(a::SVec) = sqrt(dot(a, a))

function Base.show(io::IO, v::SVec{N,T}) where {N,T}
    print(io, "SVec{", N, ", ", T, "}", v.data)
end

# The IEEE square root without Julia's domain check, as C's `std::sqrt`: a negative
# argument gives NaN rather than a branch to `throw(DomainError)`. A cell kernel with
# such a branch in it is not straight-line code, and LLVM will not vectorise its loop
# over cells; the branches cost the scalar code too. For the sound and fast speeds
# and the Riemann solvers, whose arguments are non-negative by construction.
@inline _sqrt(x::Union{Float32,Float64}) = Core.Intrinsics.sqrt_llvm(x)
@inline _sqrt(x) = sqrt(x)

"""
    MVec{N,T}()

A vector of `N` entries, uninitialised, that can be assigned: the
scratch of a solve inside a device kernel, which cannot allocate an `Array`. It is a
mutable struct that never leaves the kernel, so the compiler keeps it on the stack; for
that, every function it is passed to must be inlined (`@inline` at the call where the
function does not say so itself). The CPU's rows of cells use `Vector`s and `Matrix`es
through the same code (`chem_workspace`).
"""
mutable struct MVec{N,T} <: AbstractVector{T}
    data::NTuple{N,T}
    MVec{N,T}() where {N,T} = new{N,T}()
end

"""
    MMat{N,T}()

The `N x N` matrix that goes with [`MVec`](@ref), column by column in one.
"""
struct MMat{N,T,V<:MVec} <: AbstractMatrix{T}
    v::V
end
@inline MMat{N,T}() where {N,T} = (v = MVec{N * N,T}(); MMat{N,T,typeof(v)}(v))

Base.size(::MVec{N}) where {N} = (N,)
Base.size(::MMat{N}) where {N} = (N, N)
Base.IndexStyle(::Type{<:MVec}) = IndexLinear()

# The check throws an error that does not hold the vector: one that did would make it
# escape, and the kernel would allocate it.
@inline function Base.getindex(v::MVec{N,T}, i::Int) where {N,T}
    @boundscheck 1 <= i <= N || throw(BoundsError())
    return GC.@preserve v unsafe_load(Base.unsafe_convert(Ptr{T}, pointer_from_objref(v)), i)
end
@inline function Base.setindex!(v::MVec{N,T}, x, i::Int) where {N,T}
    @boundscheck 1 <= i <= N || throw(BoundsError())
    GC.@preserve v unsafe_store!(Base.unsafe_convert(Ptr{T}, pointer_from_objref(v)), convert(T, x), i)
    return v
end
@inline function Base.getindex(m::MMat{N}, i::Int, j::Int) where {N}
    @boundscheck (1 <= i <= N && 1 <= j <= N) || throw(BoundsError())
    return @inbounds m.v[i+N*(j-1)]
end
@inline function Base.setindex!(m::MMat{N}, x, i::Int, j::Int) where {N}
    @boundscheck (1 <= i <= N && 1 <= j <= N) || throw(BoundsError())
    @inbounds m.v[i+N*(j-1)] = x
    return m
end
@inline function Base.fill!(v::MVec{N,T}, x) where {N,T}
    for i in 1:N
        @inbounds v[i] = x
    end
    return v
end
@inline Base.fill!(m::MMat, x) = (fill!(m.v, x); m)
@inline function Base.copyto!(a::MVec{N}, b::MVec{N}) where {N}
    for i in 1:N
        @inbounds a[i] = b[i]
    end
    return a
end
