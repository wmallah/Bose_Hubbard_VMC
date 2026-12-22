# MC_integration.jl

"""
Purpose:
    - Stores all the results we need from the Monte Carlo loop

Fields:
    - mean_energy: The average energy of the system.
    - sem_energy: The standard error of the mean energy.
    - mean_kinetic: The average kinetic energy.
    - sem_kinetic: The standard error of the mean kinetic energy.
    - mean_potential: The average potential energy.
    - sem_potential: The standard error of the mean potential energy.
    - mean_density_density_corr: The average density-density correlation.
    - sem_density_density_corr: The standard error of the mean density-density correlation.
    - gradient: The gradient of the energy.
    - gradient_standard_error: The standard error of the gradient.
    - metric: The SR metric.
    - num_samples: The number of samples.
    - acceptance_ratio: The acceptance ratio.
    - energies: The per-block energies.
    - num_failed_moves: The number of failed moves.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct VMCResults
    mean_energy                 ::Float64
    sem_energy                  ::Float64
    mean_kinetic                ::Float64
    sem_kinetic                 ::Float64
    mean_potential              ::Float64
    sem_potential               ::Float64
    mean_density_density_corr   ::Vector{Float64}
    sem_density_density_corr    ::Vector{Float64}
    gradient                    ::Vector{Float64}
    gradient_standard_error     ::Vector{Float64}
    metric                      ::Matrix{Float64}
    num_samples                 ::Int64
    acceptance_ratio            ::Float64
    energies                    ::Vector{Float64}
    num_failed_moves            ::Int
end


# ── Walker validation ──────────────────────────────────────────────────────────
"""
Purpose:
    - Validates a walker configuration.

Input:
    - n: The occupation numbers of the walker.
    - n_max: The maximum allowed occupation per site.

Output:
    - Returns true if the walker is valid, false otherwise.
    - Issues warnings if the walker contains NaN, Inf, or out-of-bounds occupations.


Author: Will Mallah
Last Modified: 12/17/2026
"""
function check_and_warn_walker(n::Vector{Int}, n_max::Int)
    any(isnan, n)                    && (@warn "Walker contains NaN: $n";                   return false)
    any(isinf, n)                    && (@warn "Walker contains Inf: $n";                   return false)
    any(x -> x < 0 || x > n_max, n) && (@warn "Walker has out-of-bounds occupation: $n";   return false)
    return true
end


# ── Walker struct and initialization ──────────────────────────────────────

"""
Purpose:
    - Represents a walker in the Monte Carlo simulation.

Fields:
    - n: The occupation numbers of the walker.

Author: Will Mallah
Last Modified: 12/17/2026
"""
mutable struct Walker
    n      ::Vector{Int}
end


"""
Purpose:
    - Initialize a walker with a given occupation vector.

Input:
    - n: The occupation numbers of the walker.

Output:
    - Returns a Walker object with its occupation vector set to a copy of n.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function initialize_walker(n::Vector{Int})
    return Walker(copy(n))
end


# ── Helper functions ──────────────────────────────────────────────────────────────
"""
Purpose:
    - Generate a near-uniform ground state configuration for N particles on M sites.

Input:
    - N: Total number of particles.
    - M: Total number of sites.
    - n_max: Maximum allowed occupation per site.

Output:
    - Returns a vector of length M representing the occupation numbers of each site.
    - Distributes particles as evenly as possible, placing any remainder on the first sites.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function ground_state_configuration(N::Int, M::Int, n_max::Int)
    N > M * n_max && error("Impossible: N > M * n_max")
    n = fill(div(N, M), M)
    for i in 1:(N % M)
        n[i] += 1
    end
    return n
end


"""
Purpose:
    - Write the header for a configuration history file.

Input:
    - io: An IO object to write to.
    - num_sites: Total number of sites.
    - metadata: A dictionary of metadata key-value pairs.

Output:
    - Writes the header lines to the IO object, including metadata and column names.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function write_configuration_history_header(
    io::IO,
    num_sites::Int,
    metadata::AbstractDict{String,String}
)
    for (key, value) in sort!(collect(metadata); by = first)
        println(io, "# ", key, "=", value)
    end
    println(io, join(["step"; ["site_$i" for i in 1:num_sites]], ","))
end


"""
Purpose:
    - Write a snapshot of the current configuration to the history file.

Input:
    - io: An IO object to write to.
    - step: The current Monte Carlo step.
    - n: The occupation vector of the walker.

Output:
    - Writes a line to the IO object with the step number and occupation numbers.

Author: Will Mallah
Last Modified: 12/17/2026
"""


function write_configuration_snapshot(io::IO, step::Int, n::AbstractVector{Int})
    println(io, step, ",", join(n, ","))
end


"""
Purpose:
    - Validate Monte Carlo integration sampling and blocking parameters.

Input:
    - num_walkers: Number of independent walkers.
    - num_MC_steps: Number of Monte Carlo steps.
    - num_equil_steps: Number of equilibration steps.
    - block_size: Number of valid measurements in each complete block.

Output:
    - Throws `ArgumentError` if a parameter is outside its valid range.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function _validate_mc_parameters(num_walkers::Int, num_MC_steps::Int,
                                 num_equil_steps::Int, block_size::Int)
    num_walkers >= 1 ||
        throw(ArgumentError("num_walkers must be positive"))
    num_MC_steps >= 0 ||
        throw(ArgumentError("num_MC_steps must be non-negative"))
    num_equil_steps >= 0 ||
        throw(ArgumentError("num_equil_steps must be non-negative"))
    block_size >= 1 ||
        throw(ArgumentError("block_size must be positive"))
    return nothing
end


"""
Purpose:
    - Create a measurement buffer for storing Monte Carlo simulation data.

Input:
    - num_walkers: Number of walkers in the simulation.
    - num_MC_steps: Total number of Monte Carlo steps.
    - num_equil_steps: Number of equilibration steps.
    - block_size: Size of the measurement block.
    - num_params: Number of variational parameters.
    - num_corr: Number of correlation functions.
    - num_sites: Number of lattice sites.
    - save_history: Boolean indicating whether to save configuration history.

Output:
    - Returns a named tuple containing preallocated arrays for energy, derivatives,
      correlations, accepted moves, and history.

Author: GPT-6.1 Sol
Last Modified: 12/17/2026

Description:
    Preallocate reusable arrays for one batch of walker measurements rather than
    storing the entire run or synchronizing shared statistical sums after every
    measurement. Each walker writes to its own assigned slots while sampling in
    parallel. After the batch finishes, the calling task accumulates measurements
    in a fixed step-then-walker order before reusing the arrays for the next batch.
    This avoids locks around shared sums and keeps accumulation order independent
    of thread scheduling.

    The batch contains at most 64 steps per walker, targeting at most 8192 sample
    slots unless the walker count itself exceeds 8192. Temporary buffer capacity
    depends on walker count and measurement dimensions, not total run length or
    thread count. A computational batch is separate from a statistical block;
    block_size still counts valid measurements and blocks may span batches.

    Batching trades temporary memory and a serial accumulation phase for less
    synchronization overhead. It is not guaranteed to outperform every parallel
    reduction scheme. In particular, Jastrow metric accumulation costs O(P^2)
    per sample for P parameters and can limit scaling. If profiling identifies
    this bottleneck, fixed logical blocks could be accumulated in parallel and
    merged deterministically without making block definitions depend on threads.
"""
function _measurement_buffer(num_walkers, num_MC_steps, num_equil_steps, block_size,
                             num_params, num_corr, num_sites, save_history, save_defects=false,
                             step_alignment=0)

    # Bound temporary storage independently of run length and thread count.
    steps = min(64, max(1, fld(8192, num_walkers)))
    # Keep batch boundaries aligned with per-walker diagnostic blocks.
    step_alignment > 0 && (steps = gcd(steps, step_alignment))
    samples = steps * num_walkers
    return (;
        steps,
        energy = Matrix{Float64}(undef, 3, samples),
        derivatives = Matrix{Float64}(undef, num_params, samples),
        correlations = zeros(num_corr, samples),
        defects = Matrix{Int}(undef, save_defects ? 2 : 0, samples),
        accepted = zeros(Int, num_walkers),
        history = Matrix{Int}(undef, save_history ? num_sites : 0, steps),
    )
end


"""
Purpose:
    - Compute the log acceptance ratio for a proposed move of a particle between sites.

Input:
    - n: Current occupation numbers.
    - from: Source site index.
    - to: Destination site index.
    - wf: Wavefunction object (Gutzwiller or Jastrow).
    - shells: Shell information for Jastrow wavefunction (ignored for Gutzwiller).

Output:
    - Returns the logarithm of the acceptance ratio for the proposed move.

Author: GPT-6.1 Sol
Last Modified: 12/17/2026
"""
_move_ratio(n, from, to, wf::GutzwillerWavefunction, shells, neighbors) =
    log_acceptance_ratio_gutzwiller(n, from, to, wf)
_move_ratio(n, from, to, wf::JastrowWavefunction, shells, neighbors) =
    log_acceptance_ratio_jastrow(n, from, to, wf, shells, neighbors)


"""
Purpose:
    - Measure a single sample for the given walker and store it in the buffer.

Input:
    - buffer: Measurement buffer.
    - slot: Slot index in the buffer.
    - n: Current occupation numbers.
    - wf: Wavefunction object (Gutzwiller or Jastrow).
    - sys: System object.
    - n_max: Maximum occupation number.
    - shells: Shell information for Jastrow wavefunction (ignored for Gutzwiller).

Output:
    - Updates the measurement buffer with the computed energy and derivatives.

Author: GPT-6.1 Sol
Last Modified: 12/17/2026
"""

function _measure_sample!(buffer, slot, n, wf::GutzwillerWavefunction, sys, n_max, shells)
    E, T, V = local_energy_gutzwiller(n, wf, sys, n_max)
    buffer.energy[:, slot] .= (E, T, V)
    if isfinite(E)
        buffer.derivatives[1, slot] = logpsi_derivative_gutzwiller(n)
    end
end

function _measure_sample!(buffer, slot, n, wf::JastrowWavefunction, sys, n_max, shells)
    E, T, V = local_energy_jastrow(n, sys, n_max, wf, shells)
    buffer.energy[:, slot] .= (E, T, V)
    if isfinite(E)
        if size(buffer.defects, 1) != 0
            buffer.defects[1, slot] = count(==(0), n)
            buffer.defects[2, slot] = count(==(2), n)
        end
        derivatives = _logpsi_derivatives_jastrow(n, shells)
        buffer.derivatives[1:length(derivatives), slot] .= derivatives
        if wf.dh_binding !== nothing
            buffer.derivatives[end, slot] = doublon_holon_count(n, sys.lattice.neighbors)
        end
    end
end


"""
Purpose:
    - Sample a single walker over a batch of Monte Carlo steps.

Input:
    - buffer: Measurement buffer.
    - i: Walker index.
    - walkers: Array of walker objects.
    - rngs: Array of random number generators.
    - sys: System object.
    - wf: Wavefunction object (Gutzwiller or Jastrow).
    - n_max: Maximum occupation number.
    - shells: Shell information for Jastrow wavefunction (ignored for Gutzwiller).
    - pair_counts: Pair counts for correlation measurements.
    - first_step: First Monte Carlo step.
    - last_step: Last Monte Carlo step.
    - equil_steps: Number of equilibration steps.

Output:
    - Updates the measurement buffer with the sampled data.

Author: GPT-6.1 Sol
Last Modified: 12/17/2026
"""
function _sample_walker_batch!(buffer, i, walkers, rngs, sys, wf, n_max,
                              shells, pair_counts, first_step, last_step, equil_steps)
    n = walkers[i].n
    rng = rngs[i]
    num_walkers = length(walkers)
    accepted = 0
    for step in first_step:last_step
        from = rand(rng, eachindex(n))
        to = rand(rng, sys.lattice.neighbors[from])
        if n[from] > 0 && n[to] < n_max && from != to
            log_ratio = _move_ratio(n, from, to, wf, shells, sys.lattice.neighbors)
            if isfinite(log_ratio) && log(rand(rng)) < log_ratio
                n[from] -= 1
                n[to] += 1
                accepted += 1
            end
        end
        offset = step - first_step + 1
        if i == 1 && size(buffer.history, 1) > 0
            buffer.history[:, offset] .= n
        end
        if step > equil_steps
            slot = (offset - 1) * num_walkers + i
            _measure_sample!(buffer, slot, n, wf, sys, n_max, shells)
            if size(buffer.correlations, 1) > 0 && isfinite(buffer.energy[1, slot])
                buffer.correlations[:, slot] .=
                    _local_density_density_correlation(n, shells, pair_counts)
            end
        end
    end
    buffer.accepted[i] = accepted
    return nothing
end


"""
Purpose:
    - Samples all walkers in the batch over the specified Monte Carlo steps.
    - Supports both single-threaded and multi-threaded execution.
    - Updates the measurement buffer with the sampled data.

Input:
    - buffer: Measurement buffer to store sampled data.
    - walkers: Array of walker configurations.
    - rngs: Array of random number generators for each walker.
    - sys: System object containing lattice and particle information.
    - wf: Wavefunction object (GutzwillerWavefunction).
    - n_max: Maximum occupation number per site.
    - shells: Lattice shell indices for Jastrow calculations.
    - pair_counts: Precomputed pair counts for correlation measurements.
    - first_step: First Monte Carlo step to sample.
    - last_step: Last Monte Carlo step to sample.
    - equil_steps: Number of equilibration steps before measurements begin.

Output:
    - Updates the measurement buffer with sampled energies, correlations, and other observables.
    - Returns nothing.

Author: GPT-6.1 Sol
Last Modified: 12/17/2026
"""
function _sample_batch!(buffer, walkers, rngs, sys, wf, n_max, shells, pair_counts,
                       first_step, last_step, equil_steps)
    if Threads.nthreads(:default) == 1 || length(walkers) == 1
        for i in eachindex(walkers)
            _sample_walker_batch!(buffer, i, walkers, rngs, sys, wf, n_max,
                                 shells, pair_counts, first_step, last_step, equil_steps)
        end
    else
        Threads.@threads :dynamic for i in eachindex(walkers)
            _sample_walker_batch!(buffer, i, walkers, rngs, sys, wf, n_max,
                                 shells, pair_counts, first_step, last_step, equil_steps)
        end
    end
    return nothing
end


# ── MC integration: Gutzwiller ─────────────────────────────────────────────────
"""
Purpose:
    - Performs canonical-ensemble Monte Carlo integration for a Gutzwiller wavefunction.
    - Supports multi-threaded execution with independent walker streams.
    - Measures energies, correlations, and other observables after equilibration.
    - Uses blocking to compute standard errors of the mean (SEM) accounting for autocorrelation.

Input:
    - sys: System object containing lattice and particle information.
    - wf: Gutzwiller wavefunction object.
    - n_max: Maximum occupation number per site.
    - final_run: Boolean indicating if this is the final run (affects correlation measurements).
    - num_walkers: Number of walkers to simulate.
    - num_MC_steps: Total number of Monte Carlo steps.
    - num_equil_steps: Number of equilibration steps before measurements begin.
    - block_size: Number of valid samples per block for SEM calculation.
    - configuration_history: IO object to store configuration history (optional).
    - configuration_metadata: Metadata for configuration history (optional).
    - rng: Random number generator for seeding walker streams.

Output:
    - Returns a result object containing energies, correlations, and other observables.
    - Updates the configuration history if provided.

Author: Will Mallah & GPT-6.1 Sol
Last Modified: 12/17/2026

Description:
    Walkers automatically use available Julia compute threads. `rng` seeds independent
    walker streams; seeded results are identical across thread counts in the same
    Julia/numerical environment, but differ from the legacy serial random stream.
    `block_size` counts valid samples in step-then-walker order, not steps per thread.
    The caller's RNG advances deterministically and must not be shared concurrently.
"""
function MC_integration(sys::System,
                        wf::GutzwillerWavefunction,
                        n_max::Int;
                        final_run       ::Bool = false,
                        num_walkers     ::Int = 200,
                        num_MC_steps    ::Int = 30000,
                        num_equil_steps ::Int = 5000,
                        block_size      ::Int = 200,
                        configuration_history::Union{Nothing,IO} = nothing,
                        configuration_metadata::AbstractDict{String,String} = Dict{String,String}(),
                        rng::AbstractRNG = Random.default_rng())

    _validate_mc_parameters(num_walkers, num_MC_steps, num_equil_steps, block_size)

    M = length(sys.lattice.neighbors)
    N = sys.N
    shell_indices = lattice_shell_indices(sys.lattice)
    shell_pair_counts = _nonzero_shell_pair_counts(shell_indices)
    correlation_shell_count = length(shell_pair_counts)
    buffer = _measurement_buffer(num_walkers, num_MC_steps, num_equil_steps, block_size,
                                 1, final_run ? correlation_shell_count : 0,
                                 M, configuration_history !== nothing)
    rngs = [Xoshiro(rand(rng, UInt64)) for _ in 1:num_walkers]

    configuration_history !== nothing && num_walkers < 1 &&
        throw(ArgumentError("Configuration history requires at least one walker"))
    walkers = [initialize_walker(ground_state_configuration(N, M, n_max))
               for _ in 1:num_walkers]
    if configuration_history !== nothing
        write_configuration_history_header(
            configuration_history, M, configuration_metadata
        )
        write_configuration_snapshot(configuration_history, 0, walkers[1].n)
    end

    # ── Block accumulators ────────────────────────────────────────────────────
    block_sum_E  = 0.0
    block_sum_T  = 0.0
    block_sum_V  = 0.0
    block_sum_O  = 0.0
    block_sum_EO = 0.0

    block_sum_density_density_corr = zeros(Float64, correlation_shell_count)

    block_count = 0

    block_means_E  = Float64[]
    block_means_T  = Float64[]
    block_means_V  = Float64[]

    block_gradients = Float64[]
    block_means_density_density_corr = Vector{Vector{Float64}}()

    # Global sums for the SR metric (computed over all post-equilibration samples)
    sum_O = 0.0;  sum_OO = 0.0;  sum_EO = 0.0
    num_samples = 0;  num_accepted_moves = 0;  num_failed_moves = 0

    # ── Monte Carlo loop ──────────────────────────────────────────────────────
    @showprogress enabled=true desc="Running Gutzwiller VMC..." for first_step in 1:buffer.steps:num_MC_steps
        last_step = min(first_step + buffer.steps - 1, num_MC_steps)
        _sample_batch!(buffer, walkers, rngs, sys, wf, n_max, shell_indices,
                      shell_pair_counts, first_step, last_step, num_equil_steps)
        accepted = sum(buffer.accepted)
        num_accepted_moves += accepted
        num_failed_moves += (last_step - first_step + 1) * num_walkers - accepted
        for step in first_step:last_step, i in 1:num_walkers
            offset = step - first_step + 1
            if configuration_history !== nothing && i == 1
                write_configuration_snapshot(configuration_history, step, @view buffer.history[:, offset])
            end
            slot = (offset - 1) * num_walkers + i
            # ── Measurements ─────────────────────────────────────────────────
            if step > num_equil_steps
                E, T, V = @view buffer.energy[:, slot]
                if isfinite(E)
                    block_sum_E += E;  block_sum_T += T;  block_sum_V += V
                    if final_run
                        block_sum_density_density_corr .+= @view buffer.correlations[:, slot]
                    end
                    block_count += 1

                    O = buffer.derivatives[1, slot]

                    block_sum_O  += O
                    block_sum_EO += E * O

                    sum_O  += O
                    sum_OO += O * O
                    sum_EO += E * O

                    if block_count == block_size
                        E_block  = block_sum_E  / block_size
                        O_block  = block_sum_O  / block_size
                        EO_block = block_sum_EO / block_size

                        g_block = 2.0 * (EO_block - E_block * O_block)

                        push!(block_means_E, E_block)
                        push!(block_means_T, block_sum_T / block_size)
                        push!(block_means_V, block_sum_V / block_size)

                        push!(block_gradients, g_block)

                        if final_run
                            push!(
                                block_means_density_density_corr,
                                block_sum_density_density_corr / block_size
                            )
                        end

                        block_sum_E  = 0.0
                        block_sum_T  = 0.0
                        block_sum_V  = 0.0
                        block_sum_O  = 0.0
                        block_sum_EO = 0.0

                        block_sum_density_density_corr .= 0.0

                        block_count = 0
                    end
                    num_samples += 1
                end
            end
        end
    end

    # ── Final statistics ──────────────────────────────────────────────────────
    acceptance_ratio = num_accepted_moves / (num_accepted_moves + num_failed_moves)

    if isempty(block_means_E)
        @warn "No valid energy samples collected!"
        return VMCResults(Inf, Inf, Inf, Inf, Inf, Inf, Float64[], Float64[],
                          Float64[], Float64[], zeros(1, 1),
                          0, acceptance_ratio, Float64[], num_failed_moves)
    end

    n_blocks = length(block_means_E)
    E_mean   = mean(block_means_E)
    E_error  = std(block_means_E) / sqrt(n_blocks)

    O_mean  = sum_O  / num_samples
    OO_mean = sum_OO / num_samples
    EO_mean = sum_EO / num_samples

    g = [2.0 * (EO_mean - E_mean * O_mean)]
    S = [OO_mean - O_mean^2;;]

    SE_g = [std(block_gradients) / sqrt(n_blocks)]

    if final_run
        corr_blocks = reduce(hcat, block_means_density_density_corr)

        density_density_corr_mean = vec(mean(corr_blocks, dims=2))
        density_density_corr_error = vec(std(corr_blocks, dims=2)) ./ sqrt(n_blocks)
    else
        density_density_corr_mean = Float64[]
        density_density_corr_error = Float64[]
    end

    return VMCResults(
        E_mean, E_error,
        mean(block_means_T), std(block_means_T) / sqrt(n_blocks),
        mean(block_means_V), std(block_means_V) / sqrt(n_blocks),
        density_density_corr_mean, density_density_corr_error,
        g, SE_g, S,
        num_samples, acceptance_ratio, block_means_E, num_failed_moves
    )
end


# ── MC integration: Jastrow ────────────────────────────────────────────────────
"""
Purpose:
    - Performs canonical-ensemble MC for a real-space Jastrow wavefunction.
    - Computes energy, gradient, and correlation function estimates.
    - Supports automatic walker threading and explicit RNG streams for reproducibility.
    - Supports blocking of measurements for error estimation.

Input:
    - sys: The system object containing lattice and particle information.
    - wf: The Jastrow wavefunction object.
    - n_max: Maximum occupation number per site.
    - final_run: Boolean flag indicating if this is the final run (default: false).
    - num_walkers: Number of Monte Carlo walkers (default: 200).
    - num_MC_steps: Number of Monte Carlo steps per walker (default: 30000).
    - num_equil_steps: Number of equilibration steps (default: 5000).
    - block_size: Size of measurement blocks for error estimation (default: 200).
    - configuration_history: IO object for writing configuration history (default: nothing).
    - configuration_metadata: Metadata dictionary for configuration history (default: empty Dict).
    - initial_configurations: Optional site-by-walker occupation matrix.
    - block_diagnostics: Optional IO for per-block energy and hole/doublon densities.
    - walker_diagnostics: Optional IO for per-walker energy, defect and acceptance blocks.
    - walker_block_steps: Steps per walker diagnostic block (default: 1000).
    - rng: Random number generator (default: Random.default_rng()).

Output:
    - Returns a `VMCResults` object containing energy, gradient, correlation function estimates, and related statistics.
    - Updates the configuration history if `configuration_history` is provided.

Author: Will Mallah & GPT-6.1 Sol
Last Modified: 12/17/2026

Description:
    Walkers automatically use available Julia compute threads. `rng` seeds independent
    walker streams; seeded results are identical across thread counts in the same
    Julia/numerical environment, but differ from the legacy serial random stream.
    `block_size` counts valid samples in step-then-walker order, not steps per thread.
    Walker diagnostics require zero equilibration steps and a positive run length
    divisible by `walker_block_steps`; they include the initial transient.
    The caller's RNG advances deterministically and must not be shared concurrently.
"""
function MC_integration(sys::System,
                        wf::JastrowWavefunction,
                        n_max::Int;
                        final_run::Bool = false,
                        num_walkers     ::Int = 200,
                        num_MC_steps    ::Int = 30000,
                        num_equil_steps ::Int = 5000,
                        block_size      ::Int = 200,
                        configuration_history::Union{Nothing,IO} = nothing,
                        configuration_metadata::AbstractDict{String,String} = Dict{String,String}(),
                        initial_configurations::Union{Nothing,AbstractMatrix{<:Integer}} = nothing,
                        block_diagnostics::Union{Nothing,IO} = nothing,
                        walker_diagnostics::Union{Nothing,IO} = nothing,
                        walker_block_steps::Int = 1000,
                        rng::AbstractRNG = Random.default_rng())

    _validate_mc_parameters(num_walkers, num_MC_steps, num_equil_steps, block_size)
    if walker_diagnostics !== nothing
        walker_block_steps > 0 && num_MC_steps > 0 &&
            num_equil_steps == 0 && num_MC_steps % walker_block_steps == 0 ||
            throw(ArgumentError("walker diagnostics require zero equilibration and a positive run length divisible by walker_block_steps"))
    end

    M  = length(sys.lattice.neighbors)
    N  = sys.N
    shell_indices = lattice_shell_indices(sys.lattice)
    shell_pair_counts = _nonzero_shell_pair_counts(shell_indices)
    correlation_shell_count = length(shell_pair_counts)
    Nv = length(wf.vr) + (wf.dh_binding === nothing ? 0 : 1)
    shell_count = maximum(shell_indices)
    length(wf.vr) == shell_count ||
        throw(DimensionMismatch("Jastrow parameter count must match the lattice distance-shell count"))
    if initial_configurations !== nothing
        size(initial_configurations) == (M, num_walkers) ||
            throw(DimensionMismatch("initial configurations must have one column per walker and one row per site"))
        all(n -> 0 <= n <= n_max, initial_configurations) ||
            throw(ArgumentError("initial occupations must be between zero and n_max"))
        all(i -> sum(@view initial_configurations[:, i]) == N, 1:num_walkers) ||
            throw(ArgumentError("each initial configuration must contain N particles"))
    end
    buffer = _measurement_buffer(num_walkers, num_MC_steps, num_equil_steps, block_size,
                                 Nv, final_run ? correlation_shell_count : 0,
                                 M, configuration_history !== nothing,
                                 block_diagnostics !== nothing || walker_diagnostics !== nothing,
                                 walker_diagnostics === nothing ? 0 : walker_block_steps)
    rngs = [Xoshiro(rand(rng, UInt64)) for _ in 1:num_walkers]

    configuration_history !== nothing && num_walkers < 1 &&
        throw(ArgumentError("Configuration history requires at least one walker"))
    walkers = initial_configurations === nothing ?
              [initialize_walker(ground_state_configuration(N, M, n_max)) for _ in 1:num_walkers] :
              [initialize_walker(Int.(@view initial_configurations[:, i])) for i in 1:num_walkers]
    block_diagnostics !== nothing && println(block_diagnostics, "block\tenergy\thole_density\tdoublon_density")
    walker_diagnostics !== nothing &&
        println(walker_diagnostics, "walker\tfirst_step\tlast_step\tenergy\thole_density\tdoublon_density\tacceptance_ratio")
    if configuration_history !== nothing
        write_configuration_history_header(
            configuration_history, M, configuration_metadata
        )
        write_configuration_snapshot(configuration_history, 0, walkers[1].n)
    end

    # ── Block accumulators ────────────────────────────────────────────────────
    block_sum_E  = 0.0;  block_sum_T  = 0.0;  block_sum_V  = 0.0
    block_sum_holes = 0; block_sum_doublons = 0
    block_sum_density_density_corr = zeros(Float64, correlation_shell_count)
    block_sum_O  = zeros(Float64, Nv)
    block_sum_OO = zeros(Float64, Nv, Nv)
    block_sum_EO = zeros(Float64, Nv)
    block_count  = 0

    block_means_E  = Float64[];  block_means_T  = Float64[];  block_means_V  = Float64[]
    block_means_O  = Vector{Vector{Float64}}()
    block_means_EO = Vector{Vector{Float64}}()
    block_means_density_density_corr = Vector{Vector{Float64}}()

    # Running totals over completed blocks only (used for point estimates)
    used_sum_E  = 0.0;  used_sum_T  = 0.0;  used_sum_V  = 0.0
    used_sum_O  = zeros(Float64, Nv)
    used_sum_OO = zeros(Float64, Nv, Nv)
    used_sum_EO = zeros(Float64, Nv)
    used_sum_density_density_corr = zeros(Float64, correlation_shell_count)
    num_samples_used = 0;  num_accepted_moves = 0;  num_failed_moves = 0
    diagnostic_count = walker_diagnostics === nothing ? 0 : num_walkers
    walker_energy = zeros(diagnostic_count)
    walker_holes = zeros(Int, diagnostic_count)
    walker_doublons = zeros(Int, diagnostic_count)
    walker_accepted = zeros(Int, diagnostic_count)

    # ── Monte Carlo loop ──────────────────────────────────────────────────────
    @showprogress enabled=true desc="Running Jastrow VMC..." for first_step in 1:buffer.steps:num_MC_steps
        last_step = min(first_step + buffer.steps - 1, num_MC_steps)
        _sample_batch!(buffer, walkers, rngs, sys, wf, n_max, shell_indices,
                      shell_pair_counts, first_step, last_step, num_equil_steps)
        accepted = sum(buffer.accepted)
        num_accepted_moves += accepted
        num_failed_moves += (last_step - first_step + 1) * num_walkers - accepted
        walker_diagnostics !== nothing && (walker_accepted .+= buffer.accepted)
        for step in first_step:last_step, walker_index in 1:num_walkers
            offset = step - first_step + 1
            if configuration_history !== nothing && walker_index == 1
                write_configuration_snapshot(configuration_history, step, @view buffer.history[:, offset])
            end
            slot = (offset - 1) * num_walkers + walker_index
            # ── Measurements ─────────────────────────────────────────────────
            if step > num_equil_steps
                E, T, V = @view buffer.energy[:, slot]
                if walker_diagnostics !== nothing
                    isfinite(E) || error("Non-finite energy in walker diagnostics at step $step, walker $walker_index.")
                    walker_energy[walker_index] += E
                    walker_holes[walker_index] += buffer.defects[1, slot]
                    walker_doublons[walker_index] += buffer.defects[2, slot]
                end
                if isfinite(E)
                    O = @view buffer.derivatives[:, slot]

                    block_sum_E  += E;  block_sum_T  += T;  block_sum_V  += V
                    if block_diagnostics !== nothing
                        block_sum_holes += buffer.defects[1, slot]
                        block_sum_doublons += buffer.defects[2, slot]
                    end
                    if final_run
                        block_sum_density_density_corr .+= @view buffer.correlations[:, slot]
                    end
                    block_sum_O  .+= O
                    for j in 1:Nv, k in 1:Nv
                        block_sum_OO[k, j] += O[k] * O[j]
                    end
                    block_sum_EO .+= E .* O
                    block_count  += 1

                    if block_count == block_size
                        push!(block_means_E,  block_sum_E  / block_size)
                        if block_diagnostics !== nothing
                            println(block_diagnostics, length(block_means_E), '\t', block_sum_E / block_size,
                                    '\t', block_sum_holes / (block_size * M),
                                    '\t', block_sum_doublons / (block_size * M))
                        end
                        push!(block_means_T,  block_sum_T  / block_size)
                        push!(block_means_V,  block_sum_V  / block_size)
                        push!(block_means_density_density_corr,  block_sum_density_density_corr  / block_size)
                        push!(block_means_O,  copy(block_sum_O  ./ block_size))
                        push!(block_means_EO, copy(block_sum_EO ./ block_size))

                        used_sum_E   += block_sum_E;   used_sum_T   += block_sum_T
                        used_sum_V   += block_sum_V;   used_sum_O   .+= block_sum_O
                        used_sum_OO  .+= block_sum_OO; used_sum_EO  .+= block_sum_EO
                        used_sum_density_density_corr .+= block_sum_density_density_corr
                        num_samples_used += block_size

                        block_sum_E  = block_sum_T = block_sum_V = 0.0
                        block_sum_holes = block_sum_doublons = 0
                        block_sum_O .= 0.0;  block_sum_OO .= 0.0;  block_sum_EO .= 0.0
                        block_sum_density_density_corr .= 0.0
                        block_count  = 0
                    end
                end
            end
        end
        if walker_diagnostics !== nothing && last_step % walker_block_steps == 0
            for i in 1:num_walkers
                println(walker_diagnostics, i, '\t', last_step - walker_block_steps + 1, '\t',
                        last_step, '\t', walker_energy[i] / walker_block_steps, '\t',
                        walker_holes[i] / (walker_block_steps * M), '\t',
                        walker_doublons[i] / (walker_block_steps * M), '\t',
                        walker_accepted[i] / walker_block_steps)
            end
            fill!(walker_energy, 0); fill!(walker_holes, 0)
            fill!(walker_doublons, 0); fill!(walker_accepted, 0)
        end
    end

    # ── Final statistics ──────────────────────────────────────────────────────
    total_attempts   = num_accepted_moves + num_failed_moves
    acceptance_ratio = total_attempts > 0 ? num_accepted_moves / total_attempts : 0.0
    n_blocks         = length(block_means_E)

    if n_blocks == 0 || num_samples_used == 0
        @warn "No valid completed blocks collected!"
        return VMCResults(Inf, Inf, Inf, Inf, Inf, Inf, Float64[], Float64[],
                          Float64[], Float64[], zeros(Float64, 0, 0),
                          0, acceptance_ratio, Float64[], num_failed_moves)
    end

    block_count > 0 && @warn "Discarding incomplete final block of $block_count samples."
    n_blocks < 5    && @warn "Only $n_blocks completed blocks; gradient error bars may be unreliable."

    E_mean  = used_sum_E  / num_samples_used
    T_mean  = used_sum_T  / num_samples_used
    V_mean  = used_sum_V  / num_samples_used
    density_density_corr_mean = used_sum_density_density_corr / num_samples_used
    O_mean  = used_sum_O  / num_samples_used
    OO_mean = used_sum_OO / num_samples_used
    EO_mean = used_sum_EO / num_samples_used

    if n_blocks > 1
        E_error = std(block_means_E) / sqrt(n_blocks)
        T_error = std(block_means_T) / sqrt(n_blocks)
        V_error = std(block_means_V) / sqrt(n_blocks)
        density_density_corr_error = std(block_means_density_density_corr) / sqrt(n_blocks)
    else
        E_error = T_error = V_error = density_density_corr_error = Inf
    end

    g     = 2.0 .* (EO_mean .- E_mean .* O_mean)
    S_raw = OO_mean .- O_mean * O_mean'
    S     = 0.5 .* (S_raw + S_raw')        # enforce exact symmetry

    SE_g = if n_blocks > 1
        g_blocks = Matrix{Float64}(undef, n_blocks, Nv)
        for b in 1:n_blocks
            g_blocks[b, :] .= 2.0 .* (
                block_means_EO[b] .- E_mean .* block_means_O[b] .-
                block_means_E[b]  .* O_mean .+ E_mean .* O_mean
            )
        end
        vec(std(g_blocks, dims=1)) ./ sqrt(n_blocks)
    else
        fill(Inf, Nv)
    end

    return VMCResults(
        E_mean, E_error,
        T_mean, T_error,
        V_mean, V_error,
        density_density_corr_mean, density_density_corr_error,
        g, SE_g, S,
        num_samples_used, acceptance_ratio, block_means_E, num_failed_moves
    )
end