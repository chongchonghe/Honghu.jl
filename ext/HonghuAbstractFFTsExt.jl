# The transforms of `FFTPoisson`, through the interface that FFTW, AMDGPU and CUDA all
# implement. Loading any of them loads AbstractFFTs, and with it this extension.

module HonghuAbstractFFTsExt

using Honghu: Honghu
using AbstractFFTs: AbstractFFTs, plan_rfft, plan_brfft, plan_fft!, plan_bfft!

# AbstractFFTs' own methods only convert the array and call themselves, without end, when
# no loaded package transforms this one (AMDGPU loaded, FFTW not, and a host array).
_supplied(plan, A, dims) = parentmodule(which(plan, Tuple{typeof(A),typeof(dims)})) !== AbstractFFTs

function Honghu._fft_plans(W::AbstractArray{T}, C::AbstractArray{Complex{T}}, dims::Dims) where {T<:Real}
    _supplied(plan_rfft, W, dims) || Honghu._no_fft(W)
    return plan_rfft(W, dims), plan_brfft(C, size(W, 1), dims)
end

function Honghu._fft_plans(B::AbstractArray{<:Complex}, dims::Dims)
    _supplied(plan_fft!, B, dims) || Honghu._no_fft(B)
    return plan_fft!(B, dims), plan_bfft!(B, dims)
end

end # module
