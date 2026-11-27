module Environment

using LinearAlgebra, Distributions, StatsBase, UnPack
using ..Parameters # Imports the parameter structures (EnvPars)

export generate_transition_matrix, draw_dilution, draw_concentration, random_newcondition, stat_totalbiomas, poisson_dilution

# === INITIALIZATION FUNCTIONS ===

"""
    generate_transition_matrix(p_env::EnvPars, alpha_param::Union{String, Float64})

Generates the R x R transition matrix based on the specified alpha_param.
The matrix determines the probability of switching from condition C_old to C_new.
"""
function generate_transition_matrix(p_env::EnvPars, alpha_param::Union{String, Float64})
    R = p_env.R
    
    if alpha_param == "constant"
        trans_mat = ones(R, R) ./ (R - 1)
        for i in 1:R
            trans_mat[i, i] = 0.0
        end
    elseif alpha_param == "cycle"
        trans_mat = zeros(R, R)
        for i in 1:R
            trans_mat[i, mod(i, R) + 1] = 1.0
        end
    elseif isa(alpha_param, Number) && alpha_param > 0
        trans_mat = zeros(R, R)
        for i in 1:R
            α_vec = alpha_param * ones(R - 1)
            row_probs = rand(Dirichlet(α_vec))
            k = 1
            for j in 1:R
                if i != j
                    trans_mat[i, j] = row_probs[k]
                    k += 1
                end
            end
        end
    else
        error("Invalid transition matrix parameter: $alpha_param")
    end
    return trans_mat
end

function generate_transition_matrix(p_env::EnvPars, trans_mat::AbstractMatrix{<:Real})
    R = p_env.R

    if size(trans_mat, 1) != R || size(trans_mat, 2) != R
        error("Explicit transition matrices must have size R x R.")
    end

    trans_mat_float = Matrix{Float64}(trans_mat)

    if any(trans_mat_float .< -1e-12)
        error("Transition probabilities must be non-negative.")
    end

    row_sums = vec(sum(trans_mat_float, dims = 2))
    if !all(isapprox.(row_sums, 1.0; atol = 1e-10))
        error("Each row of the transition matrix must sum to 1.")
    end

    return trans_mat_float
end


# === RUNTIME DRAWING FUNCTIONS ===

"""
    draw_dilution(p_env::EnvPars)

Draws a random dilution factor (Di) based on the specified distribution (distr_D) and variance (sigma_D).
Returns the actual dilution factor (exp(lD)).
"""
function draw_dilution(p_env::EnvPars)
    @unpack D, sigma_D, distr_D, mu_z, sigma_z = p_env
    lD = 0.0
    
    if distr_D == "lognormal"
        # If sigma_z is effectively zero, return deterministic D
        if sigma_z < 1e-9
            lD = log(D)
        else
            d_zeta = Truncated(Normal(mu_z, sigma_z), -1.0, Inf)
            zeta = rand(d_zeta)
            lD = log(D) * (1.0 + zeta)
        end
    elseif distr_D == "gamma_logD"
        if D <= 1.0
            error("gamma_logD requires D > 1 so that log(D) is positive.")
        end
        if sigma_D < 1e-9
            lD = log(D)
        else
            shape = 1.0 / (sigma_D^2)
            scale = log(D) * sigma_D^2
            lD = rand(Gamma(shape, scale))
        end
    elseif distr_D == "binary"
        p = 1 / (1 + sigma_D^2)
        lDm = log(D) / p
        dilute = (rand() < p)
        lD = dilute * lDm
    elseif distr_D == "loguniform"
        lD = abs( log(D) * ( 1 + sigma_D * ( rand() - 0.5) * sqrt(12) ) )
    else
        error("Invalid dilution distribution type: $distr_D")
    end
    return exp(lD)
end

"""
    draw_concentration(p_env::EnvPars)

Draws a random resource concentration (ci) based on the specified distribution and variance (sigma_c_0).
"""
function draw_concentration(p_env::EnvPars)
    @unpack c_0, sigma_c_0, distr_c_0 = p_env
    c = c_0
    
    if distr_c_0 == "constant"
        c = c_0
    elseif distr_c_0 == "lognormal" 
        slc = sqrt( log(1 + sigma_c_0^2) )
        c = c_0 * exp( - slc^2 / 2 + slc * rand(Normal(0,1)) )
    elseif distr_c_0 == "binary"
        if sigma_c_0 >= 1
            error("Invalid sigma_c_0 (>=1) value for binary c₀ distribution")
        end
        dc = sigma_c_0 * c_0
        up = (rand() < 0.5)
        c = c_0 + (2 * up - 1) * dc
    elseif distr_c_0 == "normal"
        c = abs(c_0 * ( 1 + sigma_c_0 * rand(Normal(0,1)) ))
    else
        error("Invalid concentration distribution type: $distr_c_0")
    end
    return c
end

"""
    random_newcondition(C_old::Int, p_env::EnvPars)

Draws a new condition (resource) C_new starting from C_old based on the transition matrix.
"""
function random_newcondition(C_old::Int, p_env::EnvPars)
    R = p_env.R
    trans_mat = p_env.trans_mat
    
    if size(trans_mat, 1) != R || size(trans_mat, 2) != R
        error("Transition matrix dimensions must be R x R")
    end

    C_new = sample(1:R, Weights(trans_mat[C_old, :]))
    return C_new
end


# === UTILITY FUNCTIONS ===

"""
    stat_totalbiomas(p_env::EnvPars)

Calculates the steady-state total biomass (c₀/(D-1)).
This calculation is only accurate for a constant, non-stochastic environment.
"""
function stat_totalbiomas(p_env::EnvPars)
    return p_env.c_0 / (p_env.D - 1)
end

"""
    poisson_dilution(biomass::Float64, D::Float64, cells_per_unit::Float64)

Performs stochastic dilution.
1. Converts biomass to expected number of cells (N_total).
2. Calculates expected survivors (lambda = N_total / D).
3. Draws actual survivors from Poisson(lambda).
4. Converts back to biomass units.
"""
function poisson_dilution(biomass::Float64, D::Float64, cells_per_unit::Float64)
    expected_cells = biomass * cells_per_unit
    lambda_survivors = expected_cells / D
    if lambda_survivors > 1e9
        n_survivors = round(lambda_survivors)
    else
        n_survivors = rand(Poisson(lambda_survivors))
    end
    return n_survivors / cells_per_unit
end

end # module Environment
