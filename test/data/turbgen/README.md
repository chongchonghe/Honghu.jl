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
```

Every case has a unit box, a target dispersion of 0.2, `k_driv = 2`, 10 patterns per
turnover, an amplitude factor of 1 without adjustment, and for the power law an exponent
of -2 and an angles exponent of 1. The program prints the field at every cell centre of
an `n^ndim` box, `x` fastest, after the pattern update at `t = 0` and the one at `t`;
each file here keeps every 7th line, numbered from 1 as in that order (`awk '(NR-1)%7==0
{print NR, $0}'`).
