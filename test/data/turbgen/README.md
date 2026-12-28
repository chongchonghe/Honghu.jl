# TurbGen reference patterns

The forcing patterns that `test/test_turbulence.jl` checks `TurbulentDriving` against, made
by TurbGen itself: `TurbGen.h` as Quokka ships it (`extern/turbulence/TurbGen.h`, Quokka
commit d7d21f6cc), compiled on its own with `turbgen_ref.cpp`:

```bash
g++ -O2 -std=c++17 -I<quokka>/extern/turbulence turbgen_ref.cpp -o turbgen_ref
./turbgen_ref 3 1 0.5 1 3 140281 8 0.77 > A   # ndim spect_form sol_weight k_min k_max seed n t
./turbgen_ref 2 0 1.0 1 3 42 16 0.6 > B
./turbgen_ref 3 2 0.0 1 4 7 8 0.3 > C
./turbgen_ref 1 0 0.5 1 4 99 32 0 > D
./turbgen_ref 3 0 0.5 1 3 140281 8 0.77 0.2 0.1 0.15 0.05 | grep -v TurbGen > E   # ... ampl_factor vx vy vz
./turbgen_ref 2 0 1.0 1 3 42 16 0.6 0.3 > F                                        # ... ampl_factor
./turbgen_ref 2 2 0.3 2.5 4.5 5 16 0.3 > G
./turbgen_ref 2 2 0.3 1.5 4.5 5 16 0.3 > H
```

G has half-integer wavenumbers, whose shells the power law rounds away from zero, as C++'s
`round` does and Julia's does not; in H TurbGen's margin on `k_min`, 2.2e-16, still counts
and 1.5 rounds down. Every case has a unit box, a target dispersion of 0.2, `k_driv = 2`, 10 patterns per
turnover, and for the power law an exponent of -2 and an angles exponent of 1. The
amplitude factor is 1 without adjustment in A to D, G and H, 0.3 without adjustment in F, and in E
0.2, adjusted (`ampl_auto_adjust`) in the update at `t` to the velocity dispersion given
(TurbGen logs that to the standard output, which `grep` drops). E and F, made later, use the
band spectrum: the paraboloid is zero at the shell's edges, so the modes there have the
square root of a round-off for an amplitude, which depends on the compiler (a build with
GCC on x86 differs from A by 3e-9 of the field, and from B by round-off). The program prints the field at every cell centre of
an `n^ndim` box, `x` fastest, after the pattern update at `t = 0` and the one at `t`;
each file here keeps every 7th line, numbered from 1 as in that order (`awk '(NR-1)%7==0
{print NR, $0}'`).
