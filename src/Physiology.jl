module Physiology
using LinearAlgebra, Roots
using ForwardDiff

using ..Parameters 
using UnPack # Used internally to simplify struct access

export t_lag, grate_from_allocation, allocation_from_grate, λopt, optimal_preallocation,
       λopt_analytic_two_resource, optimal_preallocation_analytic_two_resource,
       calculate_theoretical_threshold_boundary_delta, calculate_theoretical_threshold_analytic_raw,
       calculate_theoretical_threshold_analytic_code_like, calculate_theoretical_threshold

# === LAG TIME (τ) FUNCTIONS ===

const CLIP_LAG_AT_ZERO = Ref(true)

function __init__()
    CLIP_LAG_AT_ZERO[] = !(lowercase(strip(get(ENV, "EVO_CLIP_LAG_AT_ZERO", "1"))) in ("0", "false", "no", "off"))
end

"""
    t_lag(phi_f::Float64, p_phys::PhysioPars)

Calculates the lag time (τ) incurred by a strain when switching to a new resource.
This time is reduced by the fraction of proteome preallocated for the new resource (phi_f).
T_{a|b} = τ_0 G(phi[a|b] / phi[a|a])
By default the preparedness ratio is clipped at 1, so lag is non-negative.
Set `EVO_CLIP_LAG_AT_ZERO=0` only for diagnostic runs that intentionally allow
negative lag for overprepared phenotypes.

Arguments:
- phi_f: Fraction of proteome allocated to the target resource (phi[r_new, r_old]/phi[r_new, r_new]).
- p_phys: Physiological parameters (τ_0, lag_type).
"""
function t_lag(phi_f::Number, p_phys::PhysioPars)
    @unpack τ_0, lag_type = p_phys
    y = CLIP_LAG_AT_ZERO[] ? min(phi_f, 1.0) : phi_f # Equivalent to y = min( α * (λₛ / λ - 1) , 1 )
    
    if y == 0 || isnan(y)
        y = 1e-15 # Avoid log(0) or negative values, which would lead to infinite lag times
    end
    if y < 0
        error("The allocation is negative.")
    end
    
    if lag_type == "carbon" 
        τ = -τ_0 * log(y)
    elseif lag_type == "gluco"
        τ = τ_0 * (1 / y - 1)
    else
        error("Invalid lag type: $lag_type")
    end
    return τ
end

# === GROWTH RATE (λ) FUNCTIONS ===

"""
    grate_from_allocation(f::Number, p_phys::PhysioPars)

Calculates the effective growth rate (λ) based on the specific allocation fraction (f) 
to the growth machinery, considering trade-offs defined by λ_m and λ_s.
λ_a =  phi[a|a] * λ_s / (1 - (1 - phi[a|a]) * λ_s / λ_m)
"""
function grate_from_allocation(f::Number, p_phys::PhysioPars)
    @unpack λ_m, λ_s = p_phys
    λ = f * λ_s / (1 - (1 - f) * λ_s / λ_m)
    return λ
end

"""
    allocation_from_grate(λ::Number, p_phys::PhysioPars)

Calculates the required specific allocation fraction (f) to achieve a given growth rate (λ).
(Inverse of grate_from_allocation).
"""
function allocation_from_grate(λ::Number, p_phys::PhysioPars)
    @unpack λ_m, λ_s = p_phys
    f = λ * (λ_m - λ_s) / (λ_m - λ) / λ_s
    return f
end

# === OPTIMIZATION FUNCTIONS ===

"""
    λopt(p_phys::PhysioPars, p_env::EnvPars)

Calculates the theoretically optimal growth rate (λ_opt) a strain can achieve 
in steady-state for a specific set of environmental and physiological constraints.
"""
function λopt(p_phys::PhysioPars, p_env::EnvPars)
    @unpack τ_0, λ_m, λ_s, lag_type = p_phys
    @unpack R, D = p_env
    
    α = 1 / (R - 1) / (1 - λ_s / λ_m)
    
    if lag_type == "carbon"
        λ_opt = λ_s / (1 + τ_0 * λ_s / log(D))
    elseif lag_type == "gluco"
        λ_opt = λ_s / (1 + sqrt(τ_0 * λ_s / log(D) / α))
    else
        error("Invalid lag type in optimization: $lag_type")
    end
    
    if λ_opt > λ_m
        λ_opt = λ_m
    end
    return λ_opt
end

"""
    optimal_preallocation(p_phys::PhysioPars, p_env::EnvPars)

Calculates the theoretically optimal specific allocation fraction (f_opt) required 
to achieve the optimal growth rate (λ_opt).
"""
function optimal_preallocation(p_phys::PhysioPars, p_env::EnvPars)
    λ_opt_val = λopt(p_phys, p_env)
    f_opt = allocation_from_grate(λ_opt_val, p_phys)
    return max(f_opt, 1 / p_env.R)
end

"""
    λopt_analytic_two_resource(p_phys, p_env)

Closed-form `λ_opt` for the symmetric two-resource case `R = 2`, matching the
current code path for both lag types.

For `lag_type == "carbon"`:

    λ_opt = λ_s / (1 + τ_0 λ_s / log D)

For `lag_type == "gluco"` and `R = 2`:

    λ_opt = λ_s / (1 + sqrt(τ_0 λ_s (λ_m - λ_s) / (log D * λ_m)))
"""
function λopt_analytic_two_resource(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R != 2
        error("λopt_analytic_two_resource is defined only for the symmetric two-resource case R = 2.")
    end
    @unpack τ_0, λ_m, λ_s, lag_type = p_phys
    δ̄ = log(p_env.D)

    if lag_type == "carbon"
        return λ_s / (1 + τ_0 * λ_s / δ̄)
    elseif lag_type == "gluco"
        return λ_s / (1 + sqrt(τ_0 * λ_s * (λ_m - λ_s) / (δ̄ * λ_m)))
    else
        error("Invalid lag type in analytic λopt: $lag_type")
    end
end

"""
    optimal_preallocation_analytic_two_resource(p_phys, p_env)

Closed-form raw `f_opt` associated with [`λopt_analytic_two_resource`](@ref):

For `lag_type == "carbon"`:
    f_opt = δ̄ (λ_m - λ_s) / (δ̄ (λ_m - λ_s) + λ_m λ_s τ_0)

For `lag_type == "gluco"` and `R = 2`:

    f_opt = (λ_m - λ_s) / (λ_m - λ_s + sqrt(λ_m (λ_m - λ_s) λ_s τ_0 / δ̄))

This is the raw optimum before the `R = 2` lower-bound clipping at `1/2`.
"""
function optimal_preallocation_analytic_two_resource(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R != 2
        error("optimal_preallocation_analytic_two_resource is defined only for the symmetric two-resource case R = 2.")
    end
    λ_opt = λopt_analytic_two_resource(p_phys, p_env)
    return allocation_from_grate(λ_opt, p_phys)
end

"""
    calculate_theoretical_threshold_boundary_delta(p_phys)

Closed-form location of the `R = 2` boundary where the raw analytic optimum hits
`f = 1/2`:

    δ_boundary = λ_m λ_s τ_0 / (λ_m - λ_s)
"""
function calculate_theoretical_threshold_boundary_delta(p_phys::PhysioPars)
    @unpack λ_m, λ_s, τ_0 = p_phys
    return (λ_m * λ_s * τ_0) / (λ_m - λ_s)
end

"""
    calculate_theoretical_threshold_analytic_raw(p_phys, p_env)

Closed-form raw threshold from the symbolic Mathematica derivation for `R = 2`,
matching the current code path above the `f = 1/2` boundary.

For `lag_type == "carbon"`:

    σ² = 1/δ̄ + 1/(λ_s τ_0)

For `lag_type == "gluco"`:

    σ² = (2 / δ̄) * (1 + (δ̄ λ_m) / sqrt(δ̄ λ_m (λ_m - λ_s) λ_s τ_0))
"""
function calculate_theoretical_threshold_analytic_raw(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R != 2
        error("calculate_theoretical_threshold_analytic_raw is defined only for the symmetric two-resource case R = 2.")
    end

    @unpack λ_m, λ_s, τ_0, lag_type = p_phys
    δ̄ = log(p_env.D)

    if lag_type == "carbon"
        base = (1.0 / δ̄) + (1.0 / (λ_s * τ_0))
        return sqrt(base)
    elseif lag_type == "gluco"
        σ_sq = (2.0 / δ̄) * (1.0 + (δ̄ * λ_m) / sqrt(δ̄ * λ_m * (λ_m - λ_s) * λ_s * τ_0))
        return sqrt(σ_sq)
    else
        error("Invalid lag type in analytic threshold: $lag_type")
    end
end

"""
    calculate_theoretical_threshold_analytic_code_like(p_phys, p_env)

Piecewise analytic threshold corresponding to the symbolic raw result plus the
`R = 2` lower bound `f >= 1/2`. Below the raw-optimum boundary the code-like
threshold is set to zero.
"""
function calculate_theoretical_threshold_analytic_code_like(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R != 2
        error("calculate_theoretical_threshold_analytic_code_like is defined only for the symmetric two-resource case R = 2.")
    end

    f_opt_raw = optimal_preallocation_analytic_two_resource(p_phys, p_env)
    if f_opt_raw <= 1.0 / p_env.R
        return 0.0
    end
    return calculate_theoretical_threshold_analytic_raw(p_phys, p_env)
end

"""
    T_of_lambda(λ, p_phys)

Lag cost as a function of the current-environment growth rate `λ` for the
symmetric 2-resource competition setup. The lag depends on the ratio between
off-target and on-target allocations,

    phi[a|b] / phi[a|a] = (1 - f) / f,

with `f` reconstructed from `λ` through the physiological trade-off.
"""
function T_of_lambda(λ, p_phys)
    f = allocation_from_grate(λ, p_phys)
    ratio = (1.0 - f) / f
    return t_lag(ratio, p_phys)
end

"""
    calculate_theoretical_threshold(p_phys, p_env)

Calcola il valore critico di `sigma_D` oltre il quale emerge
l'eterogeneità fenotipica nel caso simmetrico a due risorse.
"""
function calculate_theoretical_threshold(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R != 2
        error("calculate_theoretical_threshold is currently defined only for the symmetric two-resource case R = 2.")
    end

    l_ess = λopt(p_phys, p_env) 
    
    T_prime = ForwardDiff.derivative(λ -> T_of_lambda(λ, p_phys), l_ess)
    T_double_prime = ForwardDiff.derivative(λ -> ForwardDiff.derivative(l -> T_of_lambda(l, p_phys), λ), l_ess)
    
    delta_bar = log(p_env.D)
    
    sigma_zeta_sq = (1.0 / delta_bar) * (2.0 + l_ess * (T_double_prime / T_prime))
    
    return sigma_zeta_sq > 0 ? sqrt(sigma_zeta_sq) : 0.0
end


end # module Physiology
