# The device path of `launch!`: a cell kernel run as a KernelAbstractions
# kernel, one work-item per cell. Loaded with KernelAbstractions; with the arrays
# on a GPU (a `ROCArray` and `ROCBackend()`, or a `CuArray` and `CUDABackend()`)
# the same cell kernels the CPU runs run there.

module HonghuKernelAbstractionsExt

using Honghu: Honghu, KABackend
using KernelAbstractions: KernelAbstractions, @kernel, @index

const KA = KernelAbstractions
# KernelAbstractions' own Adapt, which converts a kernel's arguments to their device
# form; reached through it so that Honghu does not depend on Adapt itself.
const Adapt = KA.Adapt

# A `FaceStates` holds the primitive array it reconstructs from, and the coefficients of
# shock flattening (or `nothing`), which go to the device as the kernel's other arrays do.
Adapt.adapt_structure(to, F::Honghu.FaceStates{S,Q,R,D}) where {S,Q,R,D} =
    Honghu.FaceStates{S}(Adapt.adapt(to, F.q), F.recon, Val(D), Adapt.adapt(to, F.chi))

Adapt.adapt_structure(to, P::Honghu.PrimitiveView) =
    Honghu.PrimitiveView(Adapt.adapt(to, P.U), Adapt.adapt(to, P.eos), P.floors, P.eint_min)

# The face-centred field of MHD goes to the device as its three arrays.
Adapt.adapt_structure(to, B::Honghu.MagneticField) =
    Honghu.MagneticField(map(A -> Adapt.adapt(to, A), B.b), B.o)

# An equation of state or a cooling law goes to the device in its kernel form, with the
# arrays of its tables as device arrays (`_kernel_form`, `_map_tables`, `src/tables.jl`);
# one with no table is itself. So do a boundary whose function reads a table and the
# radiation physics, whose opacity law may.
Adapt.adapt_structure(to, x::Union{Honghu.AbstractEOS,Honghu.AbstractCoolingFunction,Honghu.Cooling,
                                   Honghu.FunctionBC,Honghu.RadiationPhysics}) =
    Honghu._map_tables(A -> Adapt.adapt(to, A), Honghu._kernel_form(x))

# The work-item `I` of an `ndrange` the size of the box is the cell
# `I .+ offset`, with `offset = first.(box) .- 1`.
@kernel function _cell_kernel!(f, offset, args)
    I = @index(Global, NTuple)
    f(I[1] + offset[1], I[2] + offset[2], I[3] + offset[3], args...)
end

function Honghu.launch!(b::KABackend{<:KA.Backend},
                        box::NTuple{3,UnitRange{Int}}, f::F, args::Vararg{Any,N}) where {F,N}
    any(isempty, box) && return nothing
    offset = (first(box[1]) - 1, first(box[2]) - 1, first(box[3]) - 1)
    kernel! = _kernel(_cell_kernel!, b)
    kernel!(f, offset, args; ndrange=(length(box[1]), length(box[2]), length(box[3])))
    _wait(b.backend)
    return nothing
end

# The particle form of the launch: `f(p, args...)` for every particle `p` of `r`, one
# work-item each.
@kernel function _particle_kernel!(f, offset, args)
    p = @index(Global, Linear)
    f(p + offset, args...)
end

function Honghu.launch!(b::KABackend{<:KA.Backend}, r::UnitRange{Int}, f::F,
                        args::Vararg{Any,N}) where {F,N}
    isempty(r) && return nothing
    _particle_kernel!(b.backend, PARTICLE_WORKGROUP)(f, first(r) - 1, args; ndrange=length(r))
    _wait(b.backend)
    return nothing
end

# The particle form of the reduction: every work-item writes its particle's value, and
# the device's own `reduce` combines them.
@kernel function _particle_reduce_kernel!(out, f, offset, args)
    p = @index(Global, Linear)
    @inbounds out[p] = f(p + offset, args...)
end

function Honghu.launch_reduce(op::O, init::V, b::KABackend{<:KA.Backend}, r::UnitRange{Int},
                              f::F, args::Vararg{Any,N}) where {O,V,F,N}
    isempty(r) && return init
    out = KA.allocate(b.backend, V, length(r))
    _particle_reduce_kernel!(b.backend, PARTICLE_WORKGROUP)(out, f, first(r) - 1, args;
                                                           ndrange=length(r))
    m = reduce(op, out; init)
    KA.unsafe_free!(out)
    return m
end

# Work-items per workgroup of a particle launch: a wavefront on AMD (64) and two warps
# on NVIDIA. A launch over 1e5 particles then has about 1600 workgroups, enough to fill a
# GPU; 1D launches gain nothing from larger groups.
const PARTICLE_WORKGROUP = 64

# A scatter from particles into the grid on a device adds atomically: particles that
# share a cell run concurrently. Atomix's `@atomic`, which KernelAbstractions re-exports,
# is what makes this portable (CUDA, ROCm and the CPU backend all have methods for it);
# the order of the adds is the device's, so the sum agrees with the host's serial one
# to round-off, not to the bit.
struct AtomicAdd end
Honghu._scatter_adder(::KABackend{<:KA.Backend}) = AtomicAdd()
@inline function Honghu._scatter_add!(::AtomicAdd, A, i, j, k, v)
    KA.@atomic A[i, j, k] += v
    return nothing
end

# A sink takes a cell's gas once (`Honghu._claim!`): the first work-item to turn the
# cell's positive zone count negative, by a compare-and-swap. A count only ever goes
# from `c` to `-c`, so a failed swap means another work-item has taken the cell.
@inline function Honghu._claim!(::AtomicAdd, count, i, j, k)
    c = KA.@atomic count[i, j, k]
    c > 0 || return false
    return (KA.@atomicreplace count[i, j, k] c => -c).success
end

# A GPU runs the kernels of one stream in the order they were launched, so a launch
# returns at once and the next waits its turn on the device; the host waits only to
# read a result (a reduction, a copy to the host), and those wait by themselves.
# Waiting after every launch, as this did at first, made a 256^3 step on an MI250X
# twice as long as its kernels: the wait polls, and returns late. KernelAbstractions'
# own CPU backend is waited for, so that its launches finish as `CPUThreads`' do.
_wait(backend::KA.CPU) = KA.synchronize(backend)
_wait(::KA.Backend) = nothing

# The kernel on the backend, with the workgroup the backend asks for.
_kernel(k, b::KABackend{<:Any,Nothing}) = k(b.backend)
_kernel(k, b::KABackend{<:Any,NTuple{3,Int}}) = k(b.backend, b.workgroupsize)

# A reduction in two passes: every work-item writes its cell's value into a buffer
# the shape of the box, and the device's own `reduce` combines the buffer.
@kernel function _reduce_kernel!(out, f, offset, args)
    I = @index(Global, NTuple)
    @inbounds out[I[1], I[2], I[3]] = f(I[1] + offset[1], I[2] + offset[2],
                                        I[3] + offset[3], args...)
end

function Honghu.launch_reduce(op::O, init::V, b::KABackend{<:KA.Backend},
                              box::NTuple{3,UnitRange{Int}}, f::F,
                              args::Vararg{Any,N}) where {O,V,F,N}
    any(isempty, box) && return init
    nd = (length(box[1]), length(box[2]), length(box[3]))
    offset = (first(box[1]) - 1, first(box[2]) - 1, first(box[3]) - 1)
    out = KA.allocate(b.backend, V, nd)
    _kernel(_reduce_kernel!, b)(out, f, offset, args; ndrange=nd)
    r = reduce(op, out; init)
    KA.unsafe_free!(out)
    return r
end

# The same with a buffer of the kernel's own compact type `R`, reduced through `g`.
function Honghu.launch_mapreduce(g::G, op::O, init, ::Type{R}, b::KABackend{<:KA.Backend},
                                 box::NTuple{3,UnitRange{Int}}, f::F,
                                 args::Vararg{Any,N}) where {G,O,R,F,N}
    any(isempty, box) && return init
    nd = (length(box[1]), length(box[2]), length(box[3]))
    offset = (first(box[1]) - 1, first(box[2]) - 1, first(box[3]) - 1)
    out = KA.allocate(b.backend, R, nd)
    _kernel(_reduce_kernel!, b)(out, f, offset, args; ndrange=nd)
    r = mapreduce(g, op, out; init)
    KA.unsafe_free!(out)
    return r
end

function Honghu.to_backend(b::KABackend{<:KA.Backend}, A::AbstractArray)
    B = KA.allocate(b.backend, eltype(A), size(A))
    copyto!(B, A)
    KA.synchronize(b.backend)
    return B
end

end
