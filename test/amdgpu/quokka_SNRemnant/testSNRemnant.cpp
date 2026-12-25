/// \file testSNRemnant.cpp
/// \brief One supernova in a uniform medium with radiative cooling: the setup of
/// Honghu's `sn_remnant` (He et al. 2026, Sec. 4.4, after Kim & Ostriker 2017), for a
/// side-by-side benchmark. Hydrodynamics only (no magnetic field, no passive scalars),
/// the resampled cooling table with the tabulated EOS, a periodic box, one star of
/// 20 M_sun at rest at the centre of the cell just above the box's centre, exploding in
/// the first step. After every step the radial momentum of the gas about the star is
/// reduced on the device and its running maximum kept; the run prints it at the end.
///
/// Built from `src/problems/SN/testSN.cpp`.

#include <cmath>
#include <fstream>

#include "AMReX.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_MultiFab.H"
#include "AMReX_ParReduce.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "math/interpolate.hpp"

#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "particles/particle_types.hpp"
#include "util/fundamental_constants.hpp"

struct SNRemnantProblem {
};

constexpr double mu = 1.0 * C::m_u;
constexpr double gamma_ = 5. / 3.;
const double cloudy_H_mass_fraction = 1.0 / (1.0 + 0.1 * 3.971);

static double n_amb = 1.0;			// NOLINT: n_H, cm^-3
static std::string star_file = "snr_star.txt"; // NOLINT
static amrex::GpuArray<amrex::Real, 3> star_pos{}; // NOLINT
static double pr_max = 0.0;			// NOLINT
static double pr_last = 0.0;			// NOLINT

template <> struct Particle_Traits<SNRemnantProblem> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::Test;
};

template <> struct quokka::EOS_Traits<SNRemnantProblem> {
	static constexpr double gamma = gamma_;
	static constexpr double mean_molecular_weight = mu;
	using EOSBackend = quokka::EOSTabulated<SNRemnantProblem>;
};

template <> struct HydroSystem_Traits<SNRemnantProblem> {
	static constexpr bool reconstruct_eint = true;
};

template <> struct Physics_Traits<SNRemnantProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numMassScalars = 0;
	static constexpr int numPassiveScalars = numMassScalars;
	static constexpr bool is_mhd_enabled = false;
};

template <> void QuokkaSimulation<SNRemnantProblem>::createInitialTestParticles()
{
	const int nreal_extra = 7; // mass vx vy vz birth_time death_time lum
	TestParticles->SetVerbose(0);
	TestParticles->InitFromAsciiFile(star_file, nreal_extra, nullptr);
	for (int lev = 0; lev <= TestParticles->finestLevel(); ++lev) {
		for (auto &kv : TestParticles->GetParticles(lev)) {
			auto &particle_array = kv.second.GetArrayOfStructs();
			const int np = particle_array.numParticles();
			auto *pdata = particle_array().data();
			amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE(int i) {
				pdata[i].idata(0) = static_cast<int>(quokka::StellarEvolutionStage::SNProgenitor); // NOLINT
			});
		}
	}
	amrex::Gpu::streamSynchronize();
}

template <> void QuokkaSimulation<SNRemnantProblem>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	// testSN.cpp's ambient temperature, the equilibrium of the cooling table
	std::vector<double> const n_amb_list = {0.1,	     0.12589254, 0.15848932,  0.19952623,  0.25118864,	0.31622777,  0.39810717,  0.50118723,
						0.63095734,  0.79432823, 1.,	      1.25892541,  1.58489319,	1.99526231,  2.51188643,  3.16227766,
						3.98107171,  5.01187234, 6.30957344,  7.94328235,  10.,		12.58925412, 15.84893192, 19.95262315,
						25.11886432, 31.6227766, 39.81071706, 50.11872336, 63.09573445, 79.43282347, 100.};
	std::vector<double> const T_amb_list = {5802.24013246, 5654.93628944, 5453.30579455, 5213.67068722, 4869.63642975, 4149.54099069, 3907.79953306,
						3583.30375005, 3075.83243575, 1040.16133059, 718.24569694,  664.12747722,  609.83449913,  549.88018839,
						476.83284222,  377.69995731,  359.34890804,  340.22591449,  318.36683039,  289.56818245,  245.82521174,
						236.69671661,  227.20779715,  215.57381444,  200.14862878,  174.5847715,   168.91080447,  162.96050543,
						155.58880555,  144.9653022,   128.3144137};
	double T_amb = NAN;
	if (n_amb <= n_amb_list.front()) {
		T_amb = T_amb_list.front();
	} else if (n_amb >= n_amb_list.back()) {
		T_amb = T_amb_list.back();
	} else {
		T_amb = interpolate_value(n_amb, n_amb_list.data(), T_amb_list.data(), static_cast<int>(n_amb_list.size()));
	}
	const double rho = n_amb * C::m_u / cloudy_H_mass_fraction;
	// P = rho k_B T / m_u, as Honghu's sn_remnant sets it; the internal energy is P/(gamma-1)
	const double rho_e = rho * C::k_B * T_amb / mu / (gamma_ - 1.);
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::x1Momentum_index) = 0.;
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::x2Momentum_index) = 0.;
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::x3Momentum_index) = 0.;
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::energy_index) = rho_e;
		state_cc(i, j, k, HydroSystem<SNRemnantProblem>::internalEnergy_index) = rho_e;
	});
}

// The radial momentum of the gas about the star, int rho v . r_hat dV, reduced on the device.
template <> void QuokkaSimulation<SNRemnantProblem>::computeAfterTimestep()
{
	auto const &mf = state_new_cc_[0];
	auto const ma = mf.const_arrays();
	const auto dx = geom[0].CellSizeArray();
	const auto plo = geom[0].ProbLoArray();
	const auto xs = star_pos;
	const amrex::Real vol = dx[0] * dx[1] * dx[2];
	amrex::Real pr = amrex::ParReduce(
	    amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{}, mf, amrex::IntVect(0),
	    [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real> {
		    const amrex::Real x = plo[0] + (i + 0.5) * dx[0] - xs[0];
		    const amrex::Real y = plo[1] + (j + 0.5) * dx[1] - xs[1];
		    const amrex::Real z = plo[2] + (k + 0.5) * dx[2] - xs[2];
		    const amrex::Real r = std::sqrt(x * x + y * y + z * z);
		    if (r == 0.) {
			    return {0.};
		    }
		    auto const &a = ma[bx];
		    return {(a(i, j, k, HydroSystem<SNRemnantProblem>::x1Momentum_index) * x + a(i, j, k, HydroSystem<SNRemnantProblem>::x2Momentum_index) * y +
			     a(i, j, k, HydroSystem<SNRemnantProblem>::x3Momentum_index) * z) /
			    r * vol};
	    });
	amrex::ParallelDescriptor::ReduceRealSum(pr);
	pr_last = pr;
	pr_max = std::max(pr_max, pr);
}

auto problem_main() -> int
{
	amrex::ParmParse const pp("problem");
	pp.query("n_amb", n_amb);

	// the star at the centre of the cell just above the box's centre (Honghu's sn_remnant)
	{
		amrex::ParmParse const gp("geometry");
		amrex::ParmParse const ap("amr");
		std::vector<amrex::Real> lo(3);
		std::vector<amrex::Real> hi(3);
		std::vector<int> nc(3);
		gp.getarr("prob_lo", lo);
		gp.getarr("prob_hi", hi);
		ap.getarr("n_cell", nc);
		for (int d = 0; d < 3; ++d) {
			const amrex::Real h = (hi[d] - lo[d]) / nc[d];
			star_pos[d] = lo[d] + (nc[d] / 2 + 0.5) * h;
		}
		if (amrex::ParallelDescriptor::IOProcessor()) {
			std::ofstream f(star_file);
			f.precision(17);
			// x y z mass vx vy vz birth_time death_time lum
			f << "1\n" << star_pos[0] << " " << star_pos[1] << " " << star_pos[2] << " " << 20.0 * C::M_solar << " 0 0 0 0 0 0\n";
		}
		amrex::ParallelDescriptor::Barrier();
	}

	QuokkaSimulation<SNRemnantProblem> sim;
	sim.setInitialConditions();
	sim.evolve();

	const double P_term = 2.8e5 * C::M_solar * 1.0e5 * std::pow(n_amb, -0.17);
	amrex::Print() << std::setprecision(10) << "SNRemnant: n_H = " << n_amb << ", steps = " << sim.istep[0] << ", t = " << sim.tNew_[0]
		       << " s, p_r(t) = " << pr_last << " g cm/s, max p_r = " << pr_max << " g cm/s = " << pr_max / P_term << " P_snr\n";
	return 0;
}
