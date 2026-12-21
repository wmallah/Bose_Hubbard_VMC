# moves.jl

"""
Purpose:
    Calculate the log acceptance probability for a particle hop in a Gutzwiller trial state.

Input:
    - n: System occupation configuration.
    - from_site: Hop source site.
    - to_site: Hop target site.
    - ψ: Gutzwiller wavefunction.

Output:
    - The logarithm of the acceptance ratio for the proposed hop.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function log_acceptance_ratio_gutzwiller(
    n::Vector{Int},
    from_site::Int,
    to_site::Int,
    ψ::GutzwillerWavefunction
)
    log_ratio =
        2 * (ψ.log_f[n[from_site]]     - ψ.log_f[n[from_site] + 1]) +
        2 * (ψ.log_f[n[to_site] + 2]   - ψ.log_f[n[to_site] + 1])
        

    return log_ratio
end

"""
Purpose:
    Calculate the log acceptance probability for a particle hop in a Jastrow trial state.

Input:
    - n: System occupation configuration.
    - from_site: Hop source site.
    - to_site: Hop target site.
    - ψ: Jastrow wavefunction.
    - shell_indices: Matrix of lattice distance-shell indices.

Output:
    - The logarithm of the acceptance ratio for the proposed hop.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function log_acceptance_ratio_jastrow(
    n::Vector{Int},
    from_site::Int,
    to_site::Int,
    ψ::JastrowWavefunction,
    shell_indices::Matrix{Int},
    neighbors::Union{Nothing,Vector{Vector{Int}}} = nothing,
)

    Δlogpsi = compute_delta_logpsi_jastrow(n, from_site, to_site, ψ, shell_indices, neighbors)
    log_ratio = 2.0 * Δlogpsi + log(n[from_site]) - log(n[to_site] + 1)

    return log_ratio
end