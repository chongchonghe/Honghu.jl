# Honghu on an NVIDIA A100 and H200: where the time went

Measured on NCI Gadi on 2026-12-30 (one A100-SXM4 80 GB of `dgxa100`, one H200 of `gpuhopper`; driver
580.196, CUDA 12.9, CUDA.jl 6.6.0, Julia 1.13.6), from kernel profiles (`CUDA.@profile`) and
`test/amdgpu/physics_cost.jl`. `hpc_profiles/gadi.profile` sets up the runs.

**The multigroup coupling was nearly all of the step.** With 4 groups at $128^3$ one call of its kernel
took 61.8 ms on the H200, over 90% of the device's time. The kernel after each change, in ms per call:

| version | H200, 4 groups | H200, grey | A100, 4 groups | A100, grey |
|:---|---:|---:|---:|---:|
| before | 61.8 | 2.56 | 105.9 | 6.49 |
| the Planck integral as sums of fixed length | 15.4 | 2.56 | 26.2 | 6.49 |
| ... and a power law evaluated once per temperature | 14.8 | 1.44 | 27.9 | 2.76 |
| ... and no evaluation of the balance repeated | 12.5 | 1.44 | | |

**Workgroups.** The scan is in `docs/performance.md`, "On a GPU"; `notes/performance-experiments/nvidia_workgroups.jl`
makes it. On the H200 most boxes left one direction of the MHD Riemann kernel at 6.2 ms and the other two at
3.6; `(64, 4, 1)` and `(32, 8, 1)` bring all three to 3.5 to 3.9. The reason was not looked into.

**Where the time goes now.** Of a hydrodynamic step (PPM, HLLC, $256^3$, `(32, 8, 1)`) the three Riemann
kernels take 14.5 of 18.2 ms on the H200; of an MHD step (PLM, LLFMHD) they take 10.7 of 23.8 ms and the EMF 6.0.

**Wall times on the A100 node** varied by up to 40% between runs in one of two jobs, and by 1% in
the other, while the device's own times agreed: compare device times there, or repeat the run.
