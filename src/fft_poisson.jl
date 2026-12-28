# The Poisson equation `L phi = b` solved directly, by fast Fourier transform.
#
# `L` is the (2D+1)-point Laplacian of `src/poisson.jl`, whose eigenvectors on a uniform
# grid are the Fourier modes, so one transform each way solves it to round-off, with
# no iteration and no tolerance. The three kinds of boundary are one convolution on a
# periodic grid:
#
#   periodic    the grid itself, each mode divided by its eigenvalue
#   phi = 0     the grid doubled, the source continued oddly across the face, which is
#               the sine transform (DST-II) written with complex exponentials; its
#               ghost is `-phi_1`, the multigrid's with `maxorder = 2`
#   isolated    the grid doubled, the source padded with zeros (Hockney & Eastwood 1988,
#               section 6-5-4), each mode multiplied by the transform of the free-space
#               Green's function of `L`
#
# For the last, Hockney & Eastwood sample the continuum's `-1/(4 pi r)`. The Green's
# function here is the lattice's own (`_lattice_green`), so the answer solves the same
# difference equations as the multigrid of James's method (`src/openbc.jl`) and a run
# depends on which solver it uses only by the multigrid's tolerance and, isolated in 2D or 3D,
# by what James's method approximates in its boundary values (about 1e-5 of the potential).
#
# The transforms are those of AbstractFFTs, whose methods come with the package of the
# arrays: AMDGPU (rocFFT), CUDA (cuFFT), or on the CPU FFTW, which the user loads. The
# extension `HonghuAbstractFFTsExt` makes the plans; everything else is a cell kernel.
# FFTW's plans take the number of threads it is set to when they are made, one by default.

"""
    FFTPoisson(n, dx; periodic)

A direct solver for `L phi = rhs`, `L` the (2D+1)-point Laplacian over the active
directions, by fast Fourier transform. With no direction in `periodic` the potential is
the isolated one, of `rhs` alone; otherwise it is periodic along those and zero on the
faces of the others. It solves the difference equations of [`MultigridPoisson`](@ref)
and [`OpenBoundaryPoisson`](@ref) to round-off (with `phi = 0` faces, those of
`maxorder = 2`), for any size `n`.

Fill the interior of `rhs` (`poisson_rhs(solver)`) and call [`poisson_solve!`](@ref);
the answer is `solver.phi`, interior and one ghost layer. The transforms need a package
that supplies them: `using FFTW` on the CPU (with `FFTW.set_num_threads(Threads.nthreads())`
before the first solve, or the transforms run on one thread), and on a device the device's
own package.
The plans and the work arrays, on a grid doubled along every direction that is not
periodic, are made by the first solve.
"""
mutable struct FFTPoisson{T<:AbstractFloat,A<:AbstractArray{T,3},B<:AbstractBackend}
    const n::NTuple{3,Int}
    const dx::NTuple{3,T}
    const active::NTuple{3,Bool}
    const mode::NTuple{3,Int}       # how the source continues: FFT_WRAP, FFT_ODD or FFT_ZERO
    const phi::A
    const rhs::A
    const rowbuf::Vector{T}         # one slot per (j, k) row, for the reductions on the CPU
    const backend::B
    work::Any                       # an `FFTWork`, or `nothing` before the first solve
end

const FFT_WRAP, FFT_ODD, FFT_ZERO = 0, 1, 2

function FFTPoisson(n, dx; periodic)
    nn = _tuple3(n)
    T = float(eltype(dx))
    active = ntuple(d -> nn[d] > 1, 3)
    any(active) || throw(ArgumentError("a Poisson problem needs at least one direction with n > 1"))
    per = ntuple(d -> active[d] && Bool(periodic[d]), 3)
    other = any(per) ? FFT_ODD : FFT_ZERO
    mode = ntuple(d -> !active[d] || per[d] ? FFT_WRAP : other, 3)
    g = _ghosts(nn)
    FFTPoisson(nn, ntuple(d -> T(dx[d]), 3), active, mode, _ghosted_zeros(T, nn, g),
               _ghosted_zeros(T, nn, g), zeros(T, nn[2] * nn[3]), CPUThreads(), nothing)
end

# The work of a solve: the padded grid `W`, its transform `C`, the real factor `M` each
# mode is multiplied by, and the plans, which act on `Wd` and `Cd`, the same memory without
# the inactive directions (a transform along a direction of one cell is refused by some
# libraries).
#
# Isolated in 2D and 3D, half of the padded grid along its last direction `d` holds nothing
# before the solve and nothing wanted after it, so `W` and `C` keep only the interior and
# ghost planes along `d`, their plans leave `d` out, and the modes along it are taken in `B`,
# in place. At 256^3 on an MI210 a solve then takes less than half the time of one with the
# whole grid transformed. Elsewhere `B`, `Bd` and their plans are `nothing` and `d` is 0.
struct FFTWork{W3,C3,B3,M3,WD,CD,BD,PF,PB,QF,QB}
    W::W3
    C::C3
    B::B3
    M::M3
    Wd::WD
    Cd::CD
    Bd::BD
    forward::PF
    backward::PB
    forward_last::QF
    backward_last::QB
    d::Int
end

_backend(fp::FFTPoisson) = fp.backend
poisson_rhs(fp::FFTPoisson) = fp.rhs
interior_ranges(fp::FFTPoisson) = _interior_box(fp.n, _ghosts(fp.n))

# A copy makes its own plans, by its first solve: `deepcopy` would copy a plan's pointer into
# the FFT library, which the original's finalizer frees.
function Base.deepcopy_internal(fp::FFTPoisson, seen::IdDict)
    haskey(seen, fp) && return seen[fp]::typeof(fp)
    copied(A) = Base.deepcopy_internal(A, seen)
    return seen[fp] = FFTPoisson(fp.n, fp.dx, fp.active, fp.mode, copied(fp.phi), copied(fp.rhs),
                                 copied(fp.rowbuf), fp.backend, nothing)
end

# The solver where `backend` runs; its plans are made anew there, by the first solve.
_poisson_to(backend::AbstractBackend, fp::FFTPoisson) =
    FFTPoisson(fp.n, fp.dx, fp.active, fp.mode, to_backend(backend, fp.phi),
               to_backend(backend, fp.rhs), copy(fp.rowbuf), backend, nothing)

"""
    _fft_plans(W, C, dims) -> (forward, backward)
    _fft_plans(B, dims) -> (forward, backward)

The plans of the real transform of `W` over the directions `dims` into `C`, or of the
complex one of `B` in place, and of the unnormalised inverses; that into `W` may overwrite
`C`. `HonghuAbstractFFTsExt` has the methods; these say what to load.
"""
_fft_plans(W, C, dims) = _no_fft(W)
_fft_plans(B, dims) = _no_fft(B)
_no_fft(A) =
    throw(ArgumentError("no loaded package supplies the FFT of an array of type $(nameof(typeof(A))): load one, " *
                        "`using FFTW` on the CPU or the device's own package (AMDGPU, CUDA) on a " *
                        "device, or choose SelfGravity(solver = :multigrid)"))

# The Green's function of an isolated solve is an argument so that `docs/make_figures.jl
# gravity_solvers` can compare the lattice's with the continuum's.
function _fft_work(fp::FFTPoisson{T}, green=nothing) where {T}
    n, be, active = fp.n, fp.backend, fp.active
    D = count(active)
    N = ntuple(d -> fp.mode[d] == FFT_WRAP ? n[d] : 2n[d], 3)
    halved = findfirst(active)              # the direction of the real transform
    H = ntuple(d -> d == halved ? N[d] ÷ 2 + 1 : N[d], 3)
    isolated = any(==(FFT_ZERO), fp.mode)
    last_dir = isolated && D > 1 ? findlast(active) : 0
    planes(m) = ntuple(d -> d == last_dir ? n[d] + 2 : m[d], 3)
    squeezed(m) = Tuple(m[d] for d in 1:3 if active[d])
    Wd = similar(fp.phi, T, squeezed(planes(N)))
    Cd = similar(fp.phi, Complex{T}, squeezed(planes(H)))
    W, C, M = reshape(Wd, planes(N)), reshape(Cd, planes(H)), similar(fp.phi, T, H)
    forward, backward = _fft_plans(Wd, Cd, ntuple(identity, last_dir == 0 ? D : D - 1))
    Bd = last_dir == 0 ? nothing : similar(fp.phi, Complex{T}, squeezed(H))
    B = Bd === nothing ? nothing : reshape(Bd, H)
    forward_last, backward_last = Bd === nothing ? (nothing, nothing) : _fft_plans(Bd, (D,))
    scale = inv(T(prod(N)))                 # the inverse transform is unnormalised
    box = map(m -> 1:m, H)
    if isolated
        # the transform of the Green's function, by the solve's own plans: it is even, so
        # its planes at separations 0 to n give the rest
        G = to_backend(be, T.(green === nothing ? _lattice_green(n, Float64.(fp.dx)) : green))
        launch!(be, map(m -> 1:m, size(W)), _wrap_green_cell!, W, G, N)
        mul!(Cd, forward, Wd)
        if B !== nothing
            launch!(be, box, _mirror_planes_cell!, B, C, last_dir, N[last_dir])
            forward_last * Bd                    # in place
        end
        launch!(be, box, _green_factor_cell!, M, B === nothing ? C : B, scale)
    else
        # -4 sin^2(pi m / N) / dx^2, which keeps the digits that 2 cos - 2 loses at small m
        lam = ntuple(3) do d
            to_backend(be, T[active[d] ? -4 * sinpi(m / N[d])^2 / Float64(fp.dx[d])^2 : 0.0
                             for m in 0:(H[d]-1)])
        end
        launch!(be, box, _laplacian_factor_cell!, M, lam..., scale)
    end
    return FFTWork(W, C, B, M, Wd, Cd, Bd, forward, backward, forward_last, backward_last, last_dir)
end

# --- cell kernels --------------------------------------------------------------

# Where cell `i` of the padded grid reads the source along one direction: the interior
# cell, and the sign it enters with, 0 outside a source padded with zeros.
@inline function _padded_index(i::Int, n::Int, mode::Int)
    1 <= i <= n && return i, 1
    return mode == FFT_ODD ? (2n + 1 - i, -1) : (1, 0)
end

# `s` is 1 along the direction whose planes begin at the low ghost, and 0 along the others.
@inline function _pad_cell!(i, j, k, W::AbstractArray{T,3}, rhs, n, g, mode, s) where {T}
    a, sa = _padded_index(i - s[1], n[1], mode[1])
    b, sb = _padded_index(j - s[2], n[2], mode[2])
    c, sc = _padded_index(k - s[3], n[3], mode[3])
    sign = sa * sb * sc
    @inbounds W[i, j, k] = sign == 0 ? zero(T) : sign * rhs[a+g[1], b+g[2], c+g[3]]
    return nothing
end

# The potential and its ghost layer, which the padded grid holds already: the cell
# before the first is the last of a periodic grid, and one cell past the interior of a
# doubled one is the odd image, or the isolated potential there.
@inline function _unpad_cell!(i, j, k, phi, W, N, g, s)
    @inbounds phi[i, j, k] = W[mod(i - 1 - g[1] + s[1], N[1])+1, mod(j - 1 - g[2] + s[2], N[2])+1,
                               mod(k - 1 - g[3] + s[3], N[3])+1]
    return nothing
end

@inline function _wrap_green_cell!(i, j, k, W, G, N)
    @inbounds W[i, j, k] = G[min(i - 1, N[1] + 1 - i)+1, min(j - 1, N[2] + 1 - j)+1,
                             min(k - 1, N[3] + 1 - k)+1]
    return nothing
end

# (i, j, k) with its index along `d` replaced by `m`.
@inline _with_index(i, j, k, d, m) = (d == 1 ? m : i, d == 2 ? m : j, d == 3 ? m : k)

# Plane q of `B` from the plane of `C` at the separation q stands for, of `N` around.
@inline function _mirror_planes_cell!(i, j, k, B, C, d, N)
    q = (i, j, k)[d]
    @inbounds B[i, j, k] = C[_with_index(i, j, k, d, min(q - 1, N + 1 - q) + 1)...]
    return nothing
end

# The `n` interior planes of `C` into the first of `B`, zeros in the rest; and the
# interior and ghost planes back, the low ghost from the last plane.
@inline function _spread_planes_cell!(i, j, k, B::AbstractArray{T,3}, C, d, n) where {T}
    q = (i, j, k)[d]
    @inbounds B[i, j, k] = q <= n ? C[_with_index(i, j, k, d, q + 1)...] : zero(T)
    return nothing
end
@inline function _gather_planes_cell!(i, j, k, C, B, d, N)
    p = (i, j, k)[d]
    @inbounds C[i, j, k] = B[_with_index(i, j, k, d, mod(p - 2, N) + 1)...]
    return nothing
end

@inline function _green_factor_cell!(i, j, k, M, C, scale)    # G is even, so C is real
    @inbounds M[i, j, k] = real(C[i, j, k]) * scale
    return nothing
end

# The mean has eigenvalue zero: a periodic potential is the one with zero mean.
@inline function _laplacian_factor_cell!(i, j, k, M::AbstractArray{T,3}, lx, ly, lz, scale) where {T}
    @inbounds l = lx[i] + ly[j] + lz[k]
    @inbounds M[i, j, k] = l == 0 ? zero(T) : scale / l
    return nothing
end

@inline function _scale_mode_cell!(i, j, k, C, M)
    @inbounds C[i, j, k] *= M[i, j, k]
    return nothing
end

# --- the solve -------------------------------------------------------------------

function poisson_solve!(fp::FFTPoisson{T}; reltol::Real=1e-5, abstol::Real=0) where {T}
    be, box = fp.backend, interior_ranges(fp)
    all(==(FFT_WRAP), fp.mode) && _remove_mean!(be, fp.rhs, box, fp.rowbuf, true)
    # The transforms take no tolerance. The target is what a later density may depart from
    # this one by before `solver = :auto` solves again.
    fnorm = _maxabs(be, fp.rhs, box, fp.rowbuf, true)
    isfinite(fnorm) || throw(ErrorException("poisson_solve!: the right-hand side has a norm of $fnorm"))
    fp.work === nothing && (fp.work = _fft_work(fp))
    _fft_solve!(fp, fp.work)
    return PoissonStats{T}(0, fnorm, T(NaN), max(T(abstol), T(reltol) * fnorm), 0)
end

function _fft_solve!(fp::FFTPoisson, w::FFTWork)
    be, g, d = fp.backend, _ghosts(fp.n), w.d
    s = ntuple(e -> Int(e == d), 3)
    cells(A) = map(m -> 1:m, size(A))
    launch!(be, cells(w.W), _pad_cell!, w.W, fp.rhs, fp.n, g, fp.mode, s)
    mul!(w.Cd, w.forward, w.Wd)
    if w.B === nothing
        launch!(be, cells(w.C), _scale_mode_cell!, w.C, w.M)
    else
        launch!(be, cells(w.B), _spread_planes_cell!, w.B, w.C, d, fp.n[d])
        w.forward_last * w.Bd                   # in place
        launch!(be, cells(w.B), _scale_mode_cell!, w.B, w.M)
        w.backward_last * w.Bd
        launch!(be, cells(w.C), _gather_planes_cell!, w.C, w.B, d, size(w.B, d))
    end
    mul!(w.Wd, w.backward, w.Cd)
    launch!(be, cells(fp.phi), _unpad_cell!, fp.phi, w.W, size(w.W), g, s)
    return nothing
end

# --- the free-space Green's function of the lattice ----------------------------------

"""
    _lattice_green(n, dx; h = 0.015) -> Array{Float64,3}

The free-space Green's function of the (2D+1)-point Laplacian over the active directions,
`L G = 1` in one cell and 0 elsewhere, at separations of `0:n[d]` cells (one entry along an
inactive direction). Far away it is the cell volume times the continuum's `-1/(4 pi r)`,
`ln(r)/(2 pi)` or `|x|/2`, whose constants it shares.

In 1D it is `dx |x| / 2` exactly. Otherwise it is an integral over time of the lattice's
heat kernel, which is a product over the directions,

    G(m) = - int_0^inf prod_d exp(-z_d) I_{m_d}(z_d) dt,    z_d = 2 t / dx_d^2,

`I` the modified Bessel function. In 2D the integral diverges by a constant, and

    -V int_0^inf exp(-s / 4t) / (4 pi t) dt = V ln(r) / (2 pi) at r = sqrt(s),

in the same sense (`V` the cell area), is taken off and its value added. The substitution
`t = s exp(pi/2 sinh u)`, `s = min(dx)^2`, makes the trapezoidal rule converge
exponentially in its step `h`. The error is largest far from the source, where the step in
`ln t` is long, and `L G`, a second difference, hardly shows it there. Against half the
step, `h = 0.015` is right to 1e-13 for 2048 cubic cells and for 256 cells 100 times flatter
along one direction (`docs/make_figures.jl gravity_solvers`), and twice the step is wrong by
5e-9 on the flat ones (`test/test_gravity.jl`). `G(0)` on cubic cells is Watson's integral
to 1e-13, the cut-offs of `u` included.
"""
function _lattice_green(n::NTuple{3,Int}, dx::NTuple{3,Float64}; h::Float64=0.015)
    active = ntuple(d -> n[d] > 1, 3)
    D = count(active)
    m = ntuple(d -> active[d] ? n[d] : 0, 3)
    if D == 1
        d = findfirst(active)
        return [dx[d]^2 * (i + j + k) / 2 for i in 0:m[1], j in 0:m[2], k in 0:m[3]]
    end
    s = minimum(dx[d] for d in 1:3 if active[d])^2
    V = prod(dx[d] for d in 1:3 if active[d])
    us = -3.7:h:4.6
    t = [s * exp(pi / 2 * sinh(u)) for u in us]
    w = [h * pi / 2 * cosh(u) for u in us] .* t
    K = ntuple(d -> reduce(hcat, [_lattice_heat(m[d], active[d] ? 2q / dx[d]^2 : 0.0) for q in t]), 3)
    c = D == 2 ? V * log(s) / (4pi) + V * sum(w .* exp.(-s ./ 4t) ./ (4pi .* t)) : 0.0
    G = fill(c, m .+ 1)
    Threads.@threads for k in 1:(m[3]+1)
        _add_heat_plane!(G, K, w, k)
    end
    return G
end

function _add_heat_plane!(G, K, w, k)
    for j in axes(G, 2), q in eachindex(w)
        a = w[q] * K[2][j, q] * K[3][k, q]
        @inbounds @simd for i in axes(G, 1)
            G[i, j, k] -= a * K[1][i, q]
        end
    end
    return nothing
end

# exp(-z) I_m(z) for m = 0:M, by Miller's downward recurrence, normalised by
# I_0 + 2 sum I_m = exp(z); for z >> M^2 by Hankel's expansion (Abramowitz & Stegun
# 9.7.1), where the recurrence would need too many terms.
function _lattice_heat(M::Int, z::Float64)
    z == 0 && return [m == 0 ? 1.0 : 0.0 for m in 0:M]
    out = zeros(M + 1)
    if z > 100 * max(M, 1000)^2
        for m in 0:M
            term = total = 1.0
            for k in 1:12
                term *= -(4.0m^2 - (2k - 1)^2) / (8k * z)
                total += term
            end
            out[m+1] = total / sqrt(2pi * z)
        end
        return out
    end
    above, here, total = 0.0, 1e-300, 0.0
    for m in (M+20+ceil(Int, 9sqrt(z))):-1:1        # here = I_m, above = I_{m+1}, unnormalised
        m <= M && (out[m+1] = here)
        total += 2here
        above, here = here, above + 2m / z * here
        if here > 1e250
            above *= 1e-250
            here *= 1e-250
            total *= 1e-250
            out .*= 1e-250
        end
    end
    out[1] = here
    return out ./ (total + here)
end
