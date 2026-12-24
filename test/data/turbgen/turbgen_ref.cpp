// Reference forcing patterns from TurbGen.h (Quokka's extern/turbulence), for
// Honghu's test/test_turbulence.jl.
// Usage: turbgen_ref ndim spect_form sol_weight k_min k_max seed n t [ampl_factor [vx vy vz]]
// prints ax ay az at every cell centre of an n^ndim unit box, x fastest. With a velocity
// dispersion (vx, vy, vz) the update at t adjusts the amplitude to it (ampl_auto_adjust).
#include "TurbGen.h"
#include <cstdio>
#include <map>
#include <string>
int main(int argc, char **argv) {
  int ndim = atoi(argv[1]);
  std::map<std::string, std::string> p;
  p["ndim"] = argv[1]; p["spect_form"] = argv[2]; p["sol_weight"] = argv[3];
  p["k_min"] = argv[4]; p["k_max"] = argv[5]; p["random_seed"] = argv[6];
  int n = atoi(argv[7]); double t = atof(argv[8]);
  bool adjust = argc > 12;
  p["length"] = "1.0"; p["target_vdisp"] = "0.2"; p["ampl_factor"] = argc > 9 ? argv[9] : "1.0";
  p["ampl_auto_adjust"] = adjust ? "1" : "0"; p["k_driv"] = "2.0"; p["power_law_exp"] = "-2.0";
  p["angles_exp"] = "1.0"; p["nsteps_per_t_turb"] = "10";
  TurbGen tg;
  tg.set_verbose(0);
  tg.init_driving(p);
  tg.check_for_update(0.0);
  if (adjust) {
    double vt[3] = {atof(argv[10]), atof(argv[11]), atof(argv[12])};
    tg.check_for_update(t, vt);
  } else if (t > 0) tg.check_for_update(t);
  int nz = ndim > 2 ? n : 1, ny = ndim > 1 ? n : 1;
  for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < n; i++) {
    double pos[3] = {(i + 0.5) / n, (j + 0.5) / n, (k + 0.5) / n}, v[3] = {0, 0, 0};
    tg.get_turb_vector(pos, v);
    printf("%.17e %.17e %.17e\n", v[0], ndim > 1 ? v[1] : 0.0, ndim > 2 ? v[2] : 0.0);
  }
}
