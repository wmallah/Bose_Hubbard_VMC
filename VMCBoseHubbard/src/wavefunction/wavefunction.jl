# wavefunction.jl

"""
Purpose:
    Define the common abstract interface for variational trial states.

Author: Will Mallah
Last Modified: 12/17/2026
"""
abstract type Wavefunction end

# ── Gutzwiller ────────────────────────────────────────────────────────────────

# Pre-generate list of factorial values
const LOGFACTORIAL_TABLE = [loggamma(m + 1) for m in 0:100]

"""
Purpose:
    Store a Gutzwiller variational parameter and normalized log coefficients.

Fields:
    - κ: Gutzwiller variational parameter.
    - log_f: Normalized logarithm of the Gutzwiller coefficients.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct GutzwillerWavefunction{T <: Real} <: Wavefunction
    κ::T
    log_f::Vector{T}
end

"""
Purpose:
    Construct normalized Gutzwiller coefficients from the variational parameter κ.

Input:
    - κ: Gutzwiller variational parameter.
    - n_max: Maximum allowed site occupancy.
    - logfact: Precomputed factorial logarithms.

Output:
    - A `GutzwillerWavefunction` object.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function GutzwillerWavefunction(κ::Real, n_max::Int; logfact = LOGFACTORIAL_TABLE)
    log_f = [-0.5 * κ * n^2 - 0.5 * logfact[n + 1] for n in 0:n_max]
    log_Z = logsumexp(2 .* log_f)
    log_f .-= 0.5 * log_Z
    return GutzwillerWavefunction(κ, log_f)
end

# ── Jastrow ───────────────────────────────────────────────────────────────────

"""
Purpose:
    Store one gauge-fixed real-space Jastrow potential per distance shell.

Fields:
    - vr: Gauge-fixed Jastrow potentials.
    - dh_binding: Optional coefficient of the isolated doublon-holon count.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct JastrowWavefunction{T <: Real} <: Wavefunction
    vr::Vector{T}
    dh_binding::Union{Nothing,T}
    
    """
    Purpose:
        Construct a Jastrow wavefunction and subtract the final potential to fix the gauge.

    Input:
        - vr: Vector of real-space Jastrow potentials.
        - dh_binding: Optional isolated doublon-holon coefficient.

    Output:
        - A `JastrowWavefunction` object with gauge-fixed potentials.

    Author: Will Mallah
    Last Modified: 12/17/2026
    """
    function JastrowWavefunction(vr::Vector{T}, dh_binding::Union{Nothing,T} = nothing) where {T <: Real}
        isempty(vr) && throw(ArgumentError("Jastrow potentials must not be empty."))
        dh_binding === nothing || isfinite(dh_binding) ||
            throw(ArgumentError("The doublon-holon coefficient must be finite."))
        vr_gauge_fixed = vr .- vr[end]
        return new{T}(copy(vr_gauge_fixed), dh_binding)
    end
end

"""
Purpose:
    Count empty sites without a neighboring doublon and doubly occupied sites
    without a neighboring hole, as in Capello et al., arXiv:cond-mat/0611306.

Input:
    - Occupations and symmetric, one-based nearest-neighbor lists

Output:
    - The number of isolated holes and doublons

Last Modified: 12/21/2026
"""
function doublon_holon_count(n::AbstractVector{<:Integer}, neighbors::Vector{Vector{Int}})
    length(n) == length(neighbors) || throw(DimensionMismatch("Occupations and neighbors differ in size."))
    return sum(_dh_site(n, neighbors, i, 0, 0, 0, 0) for i in eachindex(n))
end

@inline _dh_occupation(n, i, a, da, b, db) = n[i] + (i == a ? da : 0) + (i == b ? db : 0)

@inline function _dh_site(n, neighbors, i, a, da, b, db)
    occupation = _dh_occupation(n, i, a, da, b, db)
    if occupation == 0
        return !any(j -> _dh_occupation(n, j, a, da, b, db) == 2, neighbors[i])
    elseif occupation == 2
        return !any(j -> _dh_occupation(n, j, a, da, b, db) == 0, neighbors[i])
    end
    return false
end

"""
Purpose:
    Compute the change in isolated-hole/doublon count for one or two site updates.

Input:
    - Occupations, symmetric neighbor lists, first site/change and optional second site/change

Output:
    - The new count minus the old count without modifying the occupations

Last Modified: 12/21/2026
"""
function doublon_holon_delta(n::AbstractVector{<:Integer}, neighbors::Vector{Vector{Int}},
                            a::Int, da::Int, b::Int = 0, db::Int = 0)
    length(n) == length(neighbors) || throw(DimensionMismatch("Occupations and neighbors differ in size."))
    1 <= a <= length(n) && (b == 0 || 1 <= b <= length(n)) && a != b ||
        throw(ArgumentError("Invalid changed sites."))
    (b != 0 || db == 0) && n[a] + da >= 0 && (b == 0 || n[b] + db >= 0) ||
        throw(ArgumentError("Invalid occupation change."))
    change(i) = Int(_dh_site(n, neighbors, i, a, da, b, db)) -
                Int(_dh_site(n, neighbors, i, 0, 0, 0, 0))
    result = change(a) + (b == 0 ? 0 : change(b))
    for i in neighbors[a]
        i != a && i != b && (result += change(i))
    end
    if b != 0
        for i in neighbors[b]
            i != a && i != b && !(i in neighbors[a]) && (result += change(i))
        end
    end
    return result
end