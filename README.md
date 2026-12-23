# Documentation

## General Desciption
This code currently estimates the ground state energy (zero temperature) for the one-dimensional Bose-Hubbard model in the canonical ensemble given system parameters (L, N, n_max, U, t). The ground state energy is estimated via Monte Carlo simulations for integration and Gradient Descent with Stochastic Reconfiguration for parameter optimization. Currently, there is an option to run the code with either the Gutzwiller or Jastrow trial wavefunction.

For multiple interaction runs, please see "gutzwiller_run_benchmark.jl" and "jastrow_run_benchmark.jl" under "Examples".

## Installation

Installing this package requires Julia 1.11.7 or later. Clone this repository
and run the following from the repository root to install the Julia
dependencies declared in `VMCBoseHubbard/Project.toml`:

```bash
julia --project=VMCBoseHubbard -e 'using Pkg; Pkg.instantiate()'
```

If an existing checkout has an outdated local `Manifest.toml`, synchronize it
before instantiating:

```bash
julia --project=VMCBoseHubbard -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

For the optional Python visualization and analysis notebook, install Python
and its `venv` module, then run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Select the `.venv` Python interpreter as the notebook kernel in your editor.

## Usage

In order to get a quick idea of the options, which the code accepts:
```bash
julia --project=VMCBoseHubbard VMCBoseHubbard/main.jl --help
```

For Julia callers, Jastrow `MC_integration` optionally accepts
`initial_configurations`, an integer matrix with sites as rows and walkers as
columns. Each column must have the system's particle number and respect
`n_max`; by default every walker starts from the near-uniform configuration.
The optional `block_diagnostics` IO receives a tab-separated header and one row
per complete measurement block: energy, hole density (`n = 0`) and doublon
density (`n = 2`), averaged over sites and samples. These are counts of
specific occupations, not all particle excesses above unit filling.
Both options are specific to the Jastrow `MC_integration` method; they do not
change the optimizer's default walker initialization.

For per-walker diagnostics, pass `walker_diagnostics` as an IO and optionally
set `walker_block_steps` (default 1000). Each tab-separated row reports one
walker's step range, mean local energy, hole and doublon densities, and
accepted fraction. The run must use zero equilibration steps and a positive
length divisible by the block length, so the file includes the initial transient.
Non-finite energies cause an error rather than silently shortening a block.

### Command Lines Options
```bash
  -L, --length L:                                       Size of 1D lattice (type: Int64)

  -N, --particle-number N:                              Total number of particles (type: Int64)

  -U, --interaction U:                                  Interaction strength (type: Float64)

  -t, --t T:                                            Hopping parameter (type: Float64, default: 1.0)

  --trial-state TRIAL-STATE:                            Trial state type (gutzwiller, jastrow)

  --kappa KAPPA:                                        Initial Gutzwiller parameter (type: Float64, default: 1.0)

  --jastrow-potentials VR_INIT:                         Initial Jastrow parameters (default: "")

  --n-max N_MAX:                                        Maximum site occupancy (type: Int64, default: -1)

  --eta ETA:                                            SR learning rate (type: Float64, default: 0.01)

  --max-iters MAX_ITERS:                                Optimization iteration safety cap (type: Int64, default: 100)

  --seed SEED:                                          Random number generator seed (type: Int64, default: 1234)

  --no-optimization:                                    If set true, no optimization takes place

  --opt-num-walkers OPT_NUM_WALKERS:                    Optimization walkers (type: Int64, default:100)

  --opt-num-MC-steps OPT_NUM_MC_STEPS:                  Optimization MC steps (type: Int64, default: 5000)

  --opt-num-equil-steps OPT_NUM_EQUIL_STEPS:            Optimization equilibration steps (type: Int64, default: 1000)

  --opt-block-size OPT_BLOCK_SIZE:                      Completed samples per optimization block (type: Int64, default: 5000)

  --final-num-walkers FINAL_NUM_WALKERS:                Final MC walkers (type: Int64, default: 100)

  --final-num-MC-steps FINAL_NUM_MC_STEPS:              Final MC steps (type: Int64, default: 5000)

  --final-num-equil-steps FINAL_NUM_EQUIL_STEPS:        Final MC equilibration steps (type: Int64, default: 1000)

  --final-block-size FINAL_BLOCK_SIZE:                  Final MC block size (type: Int64, default: 500)

  --output-dir OUTPUT-DIR:                              Base output directory (default: "data/VMC")

  --save-history:                                       Save SR optimization history

  --save-walk-history:                                  Save walker 1's final-run configuration history

  --skip-timing:                                        Disable timing output
  
  -h, --help                                            show this help message and exit
```
  
  ### Optimization convergence

  SR optimization uses Monte Carlo-aware stopping conditions. A run stops only
  after at least 20 iterations when at least four of the latest five iterations
  have no more than the allowed number of gradient components with an SNR above
  3, and the recent five energies form a plateau within their combined SEM.
  The applied RMS parameter step is recorded as a diagnostic, not used as a
  stopping condition. The allowed gradient count is the 5% threshold rounded
  down, with a minimum of one for multi-parameter states; the one-parameter
  Gutzwiller state still requires its gradient to be unresolved. This status
  indicates a statistically unresolved plateau, not proof of a global minimum.
  If the hard iteration cap is reached first, the optimizer reports which
  convergence checks failed. These defaults replace the old
  all-components-at-1-sigma test, whose probability of passing decreases
  rapidly with the number of Jastrow parameters.

  After optimization, the CLI prints and saves the latest convergence
  diagnostics in `optimization_summary.dat` beside the VMC outputs. This
  package does not launch Pigsfli_Will.jl; use the reported status and saved
  parameters to decide whether to run the separate QMC workflow or continue
  VMC optimization. The optimized Jastrow parameters are in `vr.dat` and can
  be supplied to a later run with `--jastrow-potentials`. The final
  high-statistics measurement performed by this CLI is still a VMC measurement.

  Optimization blocks should span multiple correlated Monte Carlo sweeps. The
  CLI default is 5000 completed samples, which is 50 sweeps with the default 100
  walkers. Increase `--opt-block-size` for larger systems if successive blocks
  remain strongly correlated. Jastrow parameters are gauge-fixed by subtracting
  the final shell potential after each update.

  The library optionally supports the isolated doublon-holon factor of
  [Capello et al.](https://arxiv.org/abs/cond-mat/0611306):
  `JastrowWavefunction(vr, g)` adds `g` times the number of isolated holes and
  doublons to the log wavefunction, with `g` optimized alongside `vr`.
  `JastrowWavefunction(vr)` retains the original two-body ansatz. This option is
  currently available through the Julia API, not the standalone VMC CLI.

### Automatic CPU threading and reproducibility

`MC_integration` automatically distributes independent walkers across Julia's
available compute threads, for both Gutzwiller and Jastrow wavefunctions.
This applies to optimization sampling and final measurements. SR iterations,
parameter updates, and convergence checks remain sequential.

For example, start Julia with eight compute threads:

```bash
OPENBLAS_NUM_THREADS=1 julia --project=VMCBoseHubbard --threads=8 VMCBoseHubbard/main.jl --help
```

The existing `--seed` option still works. Library callers can instead supply
an explicit RNG to either `MC_integration` or `optimize_SR`:

```julia
using Random, VMCBoseHubbard

lattice = Lattice1D(16)
sys = System(1.0, 3.0, 16, lattice)
wf = JastrowWavefunction(zeros(9))
optimized, history = optimize_SR(sys, wf, 3; rng = Xoshiro(1234))
```

Each MC call seeds walker-owned random streams from the caller's RNG in a
fixed order. With the same seed, inputs, Julia version, platform, and numerical
environment (including BLAS settings), results and SR histories are identical
across Julia thread counts. The new streams do **not** reproduce trajectories
from the previous serial sampler, and bitwise agreement across different Julia
versions or hardware is not guaranteed. Do not share one mutable RNG between
concurrent independent calls.

Threading does not increase the sampling budget or shorten equilibration.
`num_MC_steps` still counts attempted moves per walker, and `block_size` still
counts valid measurements in step-then-walker order. Block boundaries and
error estimates do not depend on thread count. Sampling uses bounded temporary
batches; returned block energies and optional optimization history still grow
with the number of blocks/iterations. Walker-1 configuration output remains
in step order.

For a future single-node Slurm allocation on Isaac, request one process and
multiple CPUs per task, then match Julia's compute threads to that allocation:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export JULIA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
julia --project=VMCBoseHubbard VMCBoseHubbard/main.jl --help
```

Replace `--help` with the run arguments. Single-threaded BLAS is recommended
when benchmarking this sampling-heavy workload to avoid oversubscription;
the library does not change global BLAS settings. Measure fixed-work wall time
at several thread counts rather than assuming linear scaling, especially for
small systems or few walkers.

Pigsfli integration is separate: its pinned VMC dependency must be updated to
use this implementation, and launchers that force `JULIA_NUM_THREADS=1` must
be adjusted for a multithreaded priming job. Neither those launchers nor
Pigsfli's cache/production-seed orchestration are changed here.

### Visualizing a random walk

Pass `--save-walk-history` to save walker 1's configuration, beginning with its
initial state and then once per final MC step (including equilibration), as
`walk_history.csv` beside the other run outputs. Saving is disabled by default.
The file starts with system-parameter metadata comments, then has a `step`
column followed by one occupation column per site. This metadata is also shown
as a title above the animation.

After installing the optional Python dependencies, create the occupation plot
GIF in the same directory:

```bash
.venv/bin/python VMCBoseHubbard/visualize_walk.py path/to/walk_history.csv
```

The script reads `parameters.dat` from the same directory to determine whether
to display a 1D or 2D lattice. Use `--style bosons` to show each boson as a
circle hopping between lattice sites; that mode saves
`walk_history_bosons.gif` by default. Choose a different destination with
`--output`.