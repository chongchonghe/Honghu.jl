# Quokka's side of the supernova-remnant benchmark

`testSNRemnant.cpp` is Honghu's `sn_remnant` written as a Quokka problem, for the
benchmark "A supernova remnant against Quokka" in `docs/performance.md`: one supernova
of $10^{51}$ erg at $n_{\rm H} = 1$ cm$^{-3}$ in a periodic box of 256 pc, cooled by the
resampled table with the tabulated EOS, hydrodynamics only, PPM with shock flattening,
HLLC, SSP-RK2, Courant number 0.3. It is Quokka's `src/problems/SN/testSN.cpp` without
the magnetic field, the passive scalar, the second star and the boosted second run, with
one star of 20 $M_\odot$ at the centre of the cell just above the box's centre, as
`sn_remnant` places it. After every step it reduces the radial momentum of the gas about
the star on the device, and at the end prints its largest value over the terminal
momentum.

The numbers of `docs/performance.md` were measured on a workstation node with an MI210,
from a checkout of Quokka `ee7e2ed80` with its submodules. ROCm 10.2 comes complete with
AMDGPU.jl, as an artifact in `~/.julia/artifacts` (the folder with `bin/hipcc`), and Quokka's `<format>`
needs the C++ library of GCC 13 or later, given here by the folder of its `crtbegin.o`
and that of its `libstdc++.so`:

```bash
cp -r test/amdgpu/quokka_SNRemnant $QUOKKA/src/problems/SNRemnant   # CMakeLists of problems globs it
rm $QUOKKA/src/problems/SNRemnant/{README.md,SNRemnant.toml}
cp test/amdgpu/quokka_SNRemnant/SNRemnant.toml $QUOKKA/inputs/
export ROCM_PATH=<ROCm> HIP_PATH=<ROCm> PATH=<ROCm>/bin:<MPI>/bin:$PATH
cd $QUOKKA && mkdir -p build/hip && cd build/hip
cmake -S ../.. -B . -DCMAKE_BUILD_TYPE=Release -DQUOKKA_PYTHON=OFF -DAMReX_GPU_BACKEND=HIP \
      -DAMReX_AMD_ARCH=gfx90a -DAMReX_SPACEDIM=3 -DCMAKE_PREFIX_PATH=$ROCM_PATH \
      -DCMAKE_C_COMPILER=$ROCM_PATH/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/hipcc \
      -DCMAKE_C_FLAGS=--gcc-install-dir=<GCC 13> -DCMAKE_CXX_FLAGS=--gcc-install-dir=<GCC 13> \
      -DCMAKE_EXE_LINKER_FLAGS="-L<GCC 13 libstdc++> -Wl,-rpath,<GCC 13 libstdc++>" -G Ninja
ninja SNRemnant
export LD_LIBRARY_PATH=$ROCM_PATH/lib:<MPI>/lib:$LD_LIBRARY_PATH    # for the run
```

There, `mpirun -n 1` takes the place of `srun -n1` below. On Setonix (ROCm 6.4.1), build it
in a CPU job:

```bash
cp -r test/amdgpu/quokka_SNRemnant $QUOKKA/src/problems/SNRemnant   # CMakeLists of problems globs it
rm $QUOKKA/src/problems/SNRemnant/{README.md,SNRemnant.toml}
cp test/amdgpu/quokka_SNRemnant/SNRemnant.toml $QUOKKA/inputs/
source ~/rc/qk.rc                                                    # PrgEnv-cray, rocm/6.4.1, hdf5
cd $QUOKKA && mkdir -p build/hip && cd build/hip
cmake -S ../.. -B . -DCMAKE_BUILD_TYPE=Release -DQUOKKA_PYTHON=OFF -DAMReX_GPU_BACKEND=HIP \
      -DAMReX_AMD_ARCH=gfx90a -DAMReX_SPACEDIM=3 -DHDF5_ROOT="$PAWSEY_HDF5_HOME" -G Ninja
ninja SNRemnant
```

and run it on one GCD from a directory one level below the checkout, where the input's
`../extern/cooling/...` resolves:

```bash
cd $QUOKKA/tests
srun -n1 ../build/hip/src/problems/SNRemnant/SNRemnant ../inputs/SNRemnant.toml      # 64^3 to 5 t_sf
# the throughput at n^3: 20 and 220 steps, and the 200 steps between them. The input's
# stop_time would end the smaller grids first (64^3 after 70 steps), so it is lifted.
for N in 20 220; do
  srun -n1 ../build/hip/src/problems/SNRemnant/SNRemnant ../inputs/SNRemnant.toml \
       amr.n_cell="256 256 256" amr.max_grid_size=128 max_timesteps=$N stop_time=1e30 | grep -E "SNRemnant:|elapsed"
done
```

Each run prints `elapsed time`, the wall time of `evolve()`, and a line `SNRemnant:` with
the steps, the final time and the largest radial momentum. Check that the throughput
runs print 20 and 220 steps.
