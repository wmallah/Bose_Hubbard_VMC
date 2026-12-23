# gradient_descent.jl

# ── Parameter helpers ──────────────────────────────────────────────────────────

"""
Purpose:
    Extract the variational parameters from a Gutzwiller wavefunction as a plain vector.

Input:
    - wf: The Gutzwiller wavefunction.

Output:
    - A vector containing the κ parameter.

Author: Will Mallah
Last Modified: 12/17/2026
"""
flatten_params(wf::GutzwillerWavefunction) = [wf.κ]

"""
Purpose:
    Extract a copy of the Jastrow variational parameters as a plain vector.

Input:
    - wf: The Jastrow wavefunction.

Output:
    - A copy of the real-space Jastrow parameter vector.

Author: Will Mallah
Last Modified: 12/17/2026
"""
flatten_params(wf::JastrowWavefunction) =
    wf.dh_binding === nothing ? copy(wf.vr) : [wf.vr; wf.dh_binding]


"""
Purpose:
    Reconstruct a wavefunction from an updated parameter vector, clamping as necessary for Gutzwiller.

Input:
    - v: The updated parameter vector.
    - ::GutzwillerWavefunction: The type of the original wavefunction.
    - n_max: Maximum occupation number per site (used for Gutzwiller).

Output:
    - A new wavefunction object with parameters taken from `v`.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function unflatten_params(v::Vector{<:Real}, ::GutzwillerWavefunction, n_max::Int)
    κ = clamp(v[1], 1e-12, 10.0)
    return GutzwillerWavefunction(κ, n_max)
end


"""
Purpose:
    Reconstruct a Jastrow wavefunction from an updated parameter vector.

Input:
    - v: The updated parameter vector.
    - ::JastrowWavefunction: The type of the original wavefunction.
    - ::Int: Placeholder for compatibility with Gutzwiller signature.

Output:
    - A new Jastrow wavefunction object with parameters taken from `v`.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function unflatten_params(v::Vector{<:Real}, wf::JastrowWavefunction, ::Int)
    return wf.dh_binding === nothing ? JastrowWavefunction(v) :
           JastrowWavefunction(v[1:end-1], v[end])
end


# ── SNR helper ─────────────────────────────────────────────────────────────────
"""
Purpose:
    Compute the signal-to-noise ratio for each gradient component.

Input:
    - g: The gradient vector.
    - SE_g: The standard error of each gradient component.
    - zero_tol: Threshold below which a component is considered effectively zero (default: 1e-16).

Output:
    - A vector containing the signal-to-noise ratio for each component.
      If SE_g[i] > zero_tol, snr[i] = |g[i]| / SE_g[i].
      If SE_g[i] <= zero_tol and |g[i]| <= zero_tol, snr[i] = 0.
      If SE_g[i] <= zero_tol and |g[i]| > zero_tol, snr[i] = Inf.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function snr_vector(g::Vector{Float64}, SE_g::Vector{Float64};
                    zero_tol::Float64 = 1e-16)
    snr = similar(g)
    for i in eachindex(g)
        if SE_g[i] > zero_tol
            snr[i] = abs(g[i]) / SE_g[i]
        elseif abs(g[i]) <= zero_tol
            snr[i] = 0.0
        else
            snr[i] = Inf
        end
    end
    return snr
end


"""
Purpose:
    Determine the maximum number of resolved gradient components allowed based on the total number of parameters and a specified fraction.

Input:
    - num_params: Total number of gradient components.
    - max_fraction: Maximum fraction of components that can be considered resolved.

Output:
    - The maximum number of resolved gradient components allowed.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function max_resolved_gradient_components(num_params::Int, max_fraction::Float64)
    num_params >= 1 || throw(ArgumentError("num_params must be positive"))
    0.0 <= max_fraction <= 1.0 ||
        throw(ArgumentError("max_fraction must be between 0 and 1"))

    allowed = floor(Int, max_fraction * num_params)
    return num_params > 1 && max_fraction > 0.0 ? max(1, allowed) : allowed
end

function convergence_criteria_met(iter::Int, min_iters::Int, energy_flat::Bool,
                                  gradient_unresolved_hits::Int, required_hits::Int)
    return iter >= min_iters && energy_flat &&
           gradient_unresolved_hits >= required_hits
end


"""
Purpose:
    Summarize the optimization process based on the history of iterations and the maximum allowed iterations.

Input:
    - history: A vector containing the history of optimization iterations.
    - max_iters: The maximum number of iterations allowed.
    - skipped: Boolean flag indicating if the optimization was skipped (default: false).

Output:
    - A named tuple containing the summary of the optimization process, including status, number of iterations, convergence information, energy metrics, and gradient resolution details.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function optimization_summary(history::AbstractVector, max_iters::Int; skipped::Bool = false)
    max_iters >= 1 || throw(ArgumentError("max_iters must be positive"))

    if skipped
        return (;
            status = "skipped",
            iterations = 0,
            max_iters,
            converged = false,
            energy = missing,
            sem_energy = missing,
            energy_span = missing,
            energy_resolution = missing,
            energy_flat = false,
            resolved_gradients = missing,
            allowed_resolved_gradients = missing,
            gradient_unresolved = false,
            step_small = false,
            qualifying_iterations = 0,
            required_hits = missing,
        )
    elseif isempty(history)
        return (;
            status = "stopped_before_valid_iteration",
            iterations = 0,
            max_iters,
            converged = false,
            energy = missing,
            sem_energy = missing,
            energy_span = missing,
            energy_resolution = missing,
            energy_flat = false,
            resolved_gradients = missing,
            allowed_resolved_gradients = missing,
            gradient_unresolved = false,
            step_small = false,
            qualifying_iterations = 0,
            required_hits = missing,
        )
    end

    latest = last(history)
    status = latest.converged ? "converged" :
             length(history) >= max_iters ? "max_iterations_reached" :
             "stopped_early"
    return (;
        status,
        iterations = length(history),
        max_iters,
        converged = latest.converged,
        energy = latest.energy,
        sem_energy = latest.sem_energy,
        energy_span = latest.energy_span,
        energy_resolution = latest.energy_resolution,
        energy_flat = latest.energy_flat,
        resolved_gradients = latest.num_resolved,
        allowed_resolved_gradients = latest.max_resolved_components,
        gradient_unresolved = latest.gradient_unresolved,
        step_small = latest.step_small,
        qualifying_iterations = latest.qualifying_iterations,
        required_hits = latest.required_hits,
    )
end


# ── Stochastic Reconfiguration optimizer ──────────────────────────────────────

"""
Purpose:
    Optimize the wavefunction parameters using the stochastic reconfiguration (SR) method with gradient descent updates.

Input:
    - sys: The system being simulated.
    - wf: The wavefunction to be optimized.
    - n_max: Maximum number of particles or sites (depending on context).
    - η: Learning rate for gradient descent updates.
    - η_decay: Multiplicative learning-rate decay applied after each update.
    - λ: Diagonal regularization of the quantum geometric tensor S.
    - max_step: Hard clip on the Euclidean norm of the applied step.
    - num_walkers: Number of Monte Carlo walkers.
    - num_MC_steps: Number of Monte Carlo steps per iteration.
    - num_equil_steps: Number of equilibration steps before measurement.
    - block_size: Block size for Monte Carlo averaging.
    - z_grad: SNR threshold for a gradient component to be considered resolved.
    - max_resolved_fraction: Maximum allowed fraction of resolved gradient components.
    - z_energy: Multiplier for the combined SEM energy plateau threshold.
    - step_atol: Absolute RMS applied-step diagnostic tolerance.
    - step_rtol: Relative RMS applied-step diagnostic tolerance.
    - energy_window: Number of recent energies used for the plateau test.
    - required_hits: Iterations with statistically unresolved gradients required within the energy window.
    - min_iters: Minimum iterations before convergence is checked.
    - max_iters: Hard iteration cap.
    - rng: Random number generator for Monte Carlo sampling.

Output:
    - The optimized wavefunction and per-iteration history.

Author: Will Mallah & GPT-6.1 Sol
Last Modified: 12/17/2026

Description:
    This function performs optimization of the wavefunction parameters using the stochastic reconfiguration (SR) method combined with gradient descent updates. It iteratively updates the parameters based on Monte Carlo sampling, monitors convergence criteria, and applies regularization and step-size controls to ensure stable optimization. The function returns detailed histories of the optimization process along with the final convergence status and energy estimates.
"""
function optimize_SR(sys::System,
                     wf::Wavefunction,
                     n_max::Int;
                     η               ::Float64 = 0.05,
                     η_decay         ::Float64 = 0.998,
                     λ               ::Float64 = 1e-3,
                     max_step        ::Float64 = Inf,
                     num_walkers     ::Int     = 200,
                     num_MC_steps    ::Int     = 30000,
                     num_equil_steps ::Int     = 5000,
                     block_size      ::Int     = 200,
                     z_grad          ::Float64 = 3.0,
                     max_resolved_fraction ::Float64 = 0.05,
                     z_energy        ::Float64 = 1.0,
                     step_atol       ::Float64 = 1e-5,
                     step_rtol       ::Float64 = 1e-3,
                     energy_window   ::Int     = 5,
                     required_hits   ::Int     = 4,
                     min_iters       ::Int     = 20,
                     max_iters       ::Int     = 200,
                     rng             ::AbstractRNG = Random.default_rng())

    history = NamedTuple[]
    energy_history = Float64[]
    energy_error_history = Float64[]
    gradient_unresolved_history = Bool[]
    prev_E = nothing
    prev_err = nothing
    converged_now = false

    energy_window >= 1 || throw(ArgumentError("energy_window must be positive"))
    1 <= required_hits <= energy_window ||
        throw(ArgumentError("required_hits must be between 1 and energy_window"))
    max_iters >= 1 || throw(ArgumentError("max_iters must be positive"))
    min_iters >= 1 || throw(ArgumentError("min_iters must be positive"))
    0.0 <= max_resolved_fraction <= 1.0 ||
        throw(ArgumentError("max_resolved_fraction must be between 0 and 1"))
    0.0 < η_decay <= 1.0 ||
        throw(ArgumentError("η_decay must be greater than 0 and at most 1"))

    for iter in 1:max_iters

        # ── Monte Carlo ───────────────────────────────────────────────────────
        result = MC_integration(sys, wf, n_max;
                                num_walkers     = num_walkers,
                                num_MC_steps    = num_MC_steps,
                                num_equil_steps = num_equil_steps,
                                block_size      = block_size,
                                rng             = rng)

        E    = result.mean_energy
        err  = result.sem_energy
        g    = result.gradient
        SE_g = result.gradient_standard_error
        S    = result.metric

        if any(!isfinite, g) || any(!isfinite, SE_g) || any(!isfinite, S)
            @warn "Stopping at iteration $iter: non-finite gradient or metric."
            break
        end

        # ── Natural gradient step ─────────────────────────────────────────────
        direction = (S + λ * I) \ g
        params    = flatten_params(wf)
        Δv        = η .* direction

        # Optional hard clip on step size
        if isfinite(max_step) && norm(Δv) > max_step
            Δv .*= max_step / norm(Δv)
        end

        # ── Convergence diagnostics ───────────────────────────────────────────
        snr            = snr_vector(g, SE_g; zero_tol = 1e-16)
        num_resolved   = count(x -> x > z_grad, snr)
        resolved_fraction = num_resolved / length(g)
        max_resolved_components =
            max_resolved_gradient_components(length(g), max_resolved_fraction)
        predicted_drop = dot(g, Δv)
        rms_step       = norm(Δv) / sqrt(length(Δv))

        if predicted_drop < 0.0
            @warn "SR step is not a descent direction at iteration $iter." predicted_drop
            predicted_drop = 0.0
        end

        # ── Progress output ───────────────────────────────────────────────────
        println("── Iteration $iter ─────────────────────────────")
        println("  Energy           = $(round(E, digits=8)) ± $(round(err, digits=8))")
        println("  Gradient norm    = $(round(norm(g), digits=6))")
        println("  Max SNR          = $(round(maximum(snr), digits=4))")
        println("  Resolved comps   = $num_resolved / $(length(g))")
        println("  Allowed resolved = $max_resolved_components / $(length(g))")
        println("  Applied RMS step = $(round(rms_step, digits=8))")

        if prev_E !== nothing
            ΔE     = abs(E - prev_E)
            ΔE_err = sqrt(err^2 + prev_err^2)
            println("  |ΔE|             = $(round(ΔE, digits=8))")
            println("  σ(ΔE)           = $(round(ΔE_err, digits=8))")
        end

        # ── Convergence test ──────────────────────────────────────────────────
        push!(energy_history, E)
        push!(energy_error_history, err)
        first_window = max(1, length(energy_history) - energy_window + 1)
        recent_energies = @view energy_history[first_window:end]
        recent_errors = @view energy_error_history[first_window:end]
        energy_span = maximum(recent_energies) - minimum(recent_energies)
        energy_resolution = z_energy * sqrt(sum(recent_errors .^ 2))
        energy_flat = length(recent_energies) == energy_window &&
                      energy_span <= energy_resolution
        gradient_unresolved = num_resolved <= max_resolved_components
        step_small = rms_step <= step_atol + step_rtol *
                     max(norm(params) / sqrt(length(params)), 1.0)
        push!(gradient_unresolved_history, gradient_unresolved)
        recent_gradient_status = @view gradient_unresolved_history[first_window:end]
        qualifying_iterations = count(recent_gradient_status)
        converged_now = convergence_criteria_met(
            iter, min_iters, energy_flat, qualifying_iterations, required_hits
        )

        push!(history, (
            wavefunction   = params,
            learning_rate  = η,
            energy         = E,
            sem_energy     = err,
            acceptance_ratio = result.acceptance_ratio,
            gradient       = copy(g),
            snr            = copy(snr),
            predicted_drop = predicted_drop,
            rms_step       = rms_step,
            resolved_fraction = resolved_fraction,
            energy_span    = energy_span,
            energy_resolution = energy_resolution,
            energy_flat    = energy_flat,
            num_resolved   = num_resolved,
            max_resolved_components = max_resolved_components,
            gradient_unresolved = gradient_unresolved,
            step_small     = step_small,
            qualifying_iterations = qualifying_iterations,
            required_hits  = required_hits,
            converged      = converged_now,
        ))

        if converged_now
            println("Converged at iteration $iter.")
            println("  unresolved-gradient hits = ", qualifying_iterations)
            println("  energy_flat        = ", energy_flat)
            println("  step_small        = ", step_small)
            break
        end

        # ── Parameter update ──────────────────────────────────────────────────
        wf       = unflatten_params(flatten_params(wf) .- Δv, wf, n_max)
        prev_E   = E
        prev_err = err
        η       *= η_decay
    end

    if !converged_now && length(history) == max_iters
        diagnostics = optimization_summary(history, max_iters)
        @warn "Reached max_iters=$max_iters before satisfying the convergence criteria." diagnostics
    end

    return wf, history
end