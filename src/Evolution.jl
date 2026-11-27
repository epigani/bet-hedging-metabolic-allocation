module Evolution

using LinearAlgebra, Random, Statistics, Distributions, StatsBase
using ..Parameters
using ..Physiology
using ..Environment
using UnPack

export allocation_initialcond, random_initialabd, traits_invader_genotype, expand_phenotypes, aggregate_strains, draw_who_mutate, remove_extinct, traits_invader

const _STD_NORMAL = Normal()
const _TRUNCNORM_PARAM_CACHE = Dict{Tuple{Float64, Float64}, Tuple{Float64, Float64}}()

# === REPRESENTATION UTILITIES ===

function shared_f(phi_mat::AbstractMatrix{<:Real}; atol::Float64 = 1e-10)
    diag_vals = [phi_mat[i, i] for i in axes(phi_mat, 1)]
    f = diag_vals[1]
    if !all(isapprox.(diag_vals, f; atol = atol, rtol = 0.0))
        error("The current model assumes a shared diagonal allocation f across environments, but the allocation matrix has unequal diagonal entries.")
    end
    return f
end

# === INITIALIZATION FUNCTIONS ===

"""
    allocation_initialcond(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars)

Generates the initial AllocationMatrix array for S_0 strains based on the 'init_alloc' type.
This defines the starting evolutionary state of the community.
"""
function allocation_initialcond(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars)
    @unpack R = p_env
    @unpack S_0, sigma_m_phi, init_alloc, sigma_pheno_init = p_evo

    genotypes = Genotype[]
    f_opt = optimal_preallocation(p_phys, p_env)

    if init_alloc == "competition"
        phi_res = zeros(R, R)
        for ro in 1:R, rn in 1:R
            phi_res[rn, ro] = (rn == ro) ? f_opt : (1 - f_opt) / (R - 1)
        end
        push!(genotypes, Genotype(1, AllocationMatrix(phi_res), 0.0, 0.0))

        push!(genotypes, Genotype(2, AllocationMatrix(phi_res), sigma_pheno_init, 0.0))

        return genotypes
    end

    for s in 1:S_0
        f = 0.0
        if init_alloc == "uniform_seeded" && s == 1
            f = f_opt
        elseif init_alloc == "nearopt"
            f = f_opt * (1.0 + 2.0 * (sigma_m_phi * (rand() - 0.5)))
        elseif isa(init_alloc, Number)
            f = init_alloc
        else
            f = rand()
        end

        f = clamp(f, 0.0, 1.0)
        φ_s = zeros(R, R)

        if init_alloc == "uniform_cf_fixedq" || isa(init_alloc, Number) || init_alloc == "nearopt" || init_alloc == "uniform_seeded"
            q_0 = ones(R - 1)
        elseif init_alloc == "uniform"
            q_0 = rand(R - 1)
        else
            q_0 = rand(R - 1)
        end

        q = q_0 ./ sum(q_0)

        for ro in 1:R
            rr = 1
            for rn in 1:R
                if rn == ro
                    φ_s[rn, ro] = f
                else
                    φ_s[rn, ro] = (1 - f) * q[rr]
                    rr += 1
                end
            end
        end

        if init_alloc == "specialists"
            φ_s = zeros(R, R)
            target_r = mod(s - 1, R) + 1
            for ro in 1:R
                φ_s[target_r, ro] = 1.0
            end
        end

        sigma_q_init = R > 2 ? sigma_pheno_init : 0.0
        projected_phi = project_mean_allocation_to_feasible_sigma(AllocationMatrix(φ_s), sigma_pheno_init, p_evo.pheno_dist)
        push!(genotypes, Genotype(s, projected_phi, sigma_pheno_init, sigma_q_init))
    end

    return genotypes
end

"""
    random_initialabd(p_env::EnvPars, S_0::Int; mode::String = "random", seed_biomass::Float64 = NaN)

Draws initial abundances (b) for S_0 strains, normalized to the steady-state total biomass.
Supported modes are `"random"`, `"equal"`, and `"resident_seeded_mutant"`.
"""
function random_initialabd(p_env::EnvPars, S_0::Int; mode::String = "random", seed_biomass::Float64 = NaN)
    b_total_ss = stat_totalbiomas(p_env)

    if mode == "random"
        x = rand(S_0)
        return b_total_ss .* x ./ sum(x)
    elseif mode == "equal"
        return fill(b_total_ss / S_0, S_0)
    elseif mode == "resident_seeded_mutant"
        if S_0 != 2
            error("init_biomass_mode=\"resident_seeded_mutant\" currently requires S_0 = 2.")
        end
        if !isfinite(seed_biomass) || seed_biomass <= 0.0
            error("A positive finite seed_biomass is required for init_biomass_mode=\"resident_seeded_mutant\".")
        end
        if seed_biomass >= b_total_ss
            error("seed_biomass must be smaller than the steady-state total biomass.")
        end
        return [b_total_ss - seed_biomass, seed_biomass]
    else
        error("Invalid init_biomass_mode: $mode. Use \"random\", \"equal\", or \"resident_seeded_mutant\".")
    end
end

# === PHENOTYPE SAMPLING HELPERS ===

function sample_dirichlet_custom(means::Vector{Float64}, sigma::Float64)
    if sigma <= 1e-9
        return means
    end
    precision = 1.0 / (sigma^2)
    alpha_vec = (means .* precision) .+ 1e-9
    return rand(Dirichlet(alpha_vec))
end

function truncnorm_moments(latent_mu::Float64, latent_sigma::Float64)
    if latent_sigma <= 0.0
        error("latent_sigma must be positive.")
    end

    α = -latent_mu / latent_sigma
    β = (1.0 - latent_mu) / latent_sigma
    Z = cdf(_STD_NORMAL, β) - cdf(_STD_NORMAL, α)

    if Z <= 0.0 || !isfinite(Z)
        error("Invalid truncated normal normalization.")
    end

    ϕα = pdf(_STD_NORMAL, α)
    ϕβ = pdf(_STD_NORMAL, β)
    correction = (ϕα - ϕβ) / Z

    mean_val = latent_mu + latent_sigma * correction
    variance_val = latent_sigma^2 * (1.0 + (α * ϕα - β * ϕβ) / Z - correction^2)

    return mean_val, max(variance_val, 0.0)
end

function fit_truncnorm_latent_params(target_mean::Float64, target_std::Float64;
                                     tol::Float64 = 1e-10,
                                     max_iter::Int = 40)
    if !(0.0 < target_mean < 1.0)
        error("The truncated-normal target mean must lie strictly between 0 and 1.")
    end
    if target_std < 0.0
        error("The target standard deviation must be non-negative.")
    end

    target_var = target_std^2
    max_var = target_mean * (1.0 - target_mean)
    if target_var >= max_var - 1e-12
        error("Requested truncated-normal moments are infeasible on [0, 1].")
    end
    if target_std <= 1e-9
        return target_mean, 1e-12
    end

    function residuals(x::Vector{Float64})
        latent_mu = x[1]
        latent_sigma = exp(x[2])
        mean_val, variance_val = truncnorm_moments(latent_mu, latent_sigma)
        return [mean_val - target_mean, variance_val - target_var]
    end

    x = [target_mean, log(target_std)]
    fx = residuals(x)

    for _ in 1:max_iter
        if norm(fx) < tol
            return x[1], exp(x[2])
        end

        J = zeros(2, 2)
        for j in 1:2
            h = 1e-6 * max(1.0, abs(x[j]))
            x_plus = copy(x)
            x_minus = copy(x)
            x_plus[j] += h
            x_minus[j] -= h
            J[:, j] = (residuals(x_plus) - residuals(x_minus)) ./ (2h)
        end

        Δx = J \ fx
        step_scale = 1.0
        accepted = false

        while step_scale > 1e-4
            x_new = x - step_scale .* Δx
            fx_new = residuals(x_new)
            if isfinite(norm(fx_new)) && norm(fx_new) < norm(fx)
                x = x_new
                fx = fx_new
                accepted = true
                break
            end
            step_scale *= 0.5
        end

        if !accepted
            break
        end
    end

    error("Could not match the requested truncated-normal moments.")
end

function get_truncnorm_latent_params(target_mean::Float64, target_std::Float64)
    key = (target_mean, target_std)
    return get!(_TRUNCNORM_PARAM_CACHE, key) do
        fit_truncnorm_latent_params(target_mean, target_std)
    end
end

"""
    sample_f_value(mu::Float64, sigma::Float64, dist_type::String)

Samples the specific allocation f using either a Beta or a Truncated Normal distribution.
For `truncnorm`, `mu` and `sigma` are interpreted as the realized mean and standard
deviation after truncation to [0, 1].
"""
function sample_f_value(mu::Float64, sigma::Float64, dist_type::String)
    if sigma <= 1e-9 || mu <= 1e-9 || mu >= 1.0 - 1e-9
        return mu
    end

    if dist_type == "beta"
        variance = sigma^2
        max_variance = mu * (1.0 - mu)

        if variance >= max_variance - 1e-9
            return rand() < mu ? 1.0 : 0.0
        else
            precision = (max_variance / variance) - 1.0

            alpha = mu * precision
            beta = (1.0 - mu) * precision

            return rand(Beta(alpha + 1e-9, beta + 1e-9))
        end

    elseif dist_type == "truncnorm"
        latent_mu, latent_sigma = get_truncnorm_latent_params(mu, sigma)
        return rand(Truncated(Normal(latent_mu, latent_sigma), 0.0, 1.0))

    else
        error("Invalid pheno_dist type: $dist_type")
    end
end

"""
    expand_phenotypes(b_genotypes, genotypes, p_evo)

Expand Genotypes into a population of Phenotypes using Dirichlet sampling.
Returns "flat" vectors ready for dynamics.
"""
function expand_phenotypes(b_genotypes::Vector{Float64}, genotypes::Vector{Genotype}, p_evo::EvoSimPars)
    @unpack n_pheno_per_strain = p_evo

    b_phenos = Float64[]
    phi_phenos = AllocationMatrix[]
    strain_indices = Int[]

    for i in 1:length(b_genotypes)
        if b_genotypes[i] <= 0
            continue
        end

        current_genotype = genotypes[i]
        mu_matrix = current_genotype.mean_phi.phi
        genotype_is_homogeneous = current_genotype.sigma_f <= 1e-12 && current_genotype.sigma_q <= 1e-12
        local_n_phenotypes = genotype_is_homogeneous ? 1 : n_pheno_per_strain

        # In the homogeneous limit the distribution must collapse exactly to the mean
        # allocation, independently of the Monte Carlo setting used for heterogeneous runs.
        biomass_per_pheno = b_genotypes[i] / local_n_phenotypes

        if genotype_is_homogeneous
            push!(b_phenos, biomass_per_pheno)
            push!(phi_phenos, current_genotype.mean_phi)
            push!(strain_indices, i)
            continue
        end

        R = size(mu_matrix, 1)

        for _ in 1:local_n_phenotypes
            pheno_phi_mat = zeros(R, R)
            f_mean = shared_f(mu_matrix)
            f_val = sample_f_value(f_mean, current_genotype.sigma_f, p_evo.pheno_dist)

            for col in 1:R
                if R > 1
                    q_indices = [row for row in 1:R if row != col]
                    q_means = [mu_matrix[row, col] for row in q_indices]
                    q_means_norm = q_means ./ sum(q_means)
                    q_vals = genotype_is_homogeneous ? q_means_norm : sample_dirichlet_custom(q_means_norm, current_genotype.sigma_q)
                    idx_q = 1
                    for row in 1:R
                        if row == col
                            pheno_phi_mat[row, col] = f_val
                        else
                            pheno_phi_mat[row, col] = (1 - f_val) * q_vals[idx_q]
                            idx_q += 1
                        end
                    end
                else
                    pheno_phi_mat[1, 1] = 1.0
                end
            end

            push!(b_phenos, biomass_per_pheno)
            push!(phi_phenos, AllocationMatrix(pheno_phi_mat))
            push!(strain_indices, i) # Mappa questo fenotipo al genotipo i-esimo
        end
    end

    return b_phenos, phi_phenos, strain_indices
end

"""
    aggregate_strains(b_phenos, strain_indices, N_genotypes)

Aggregate the biomass of the surviving phenotypes into their original Genotypes.
"""
function aggregate_strains(b_phenos::Vector{Float64}, strain_indices::Vector{Int}, N_genotypes::Int)
    b_genotypes_new = zeros(Float64, N_genotypes)
    for (biomass, original_idx) in zip(b_phenos, strain_indices)
        if original_idx > 0 && original_idx <= N_genotypes
            b_genotypes_new[original_idx] += biomass
        end
    end
    return b_genotypes_new
end

# === INVASION, MUTATION, AND FEASIBILITY ===

sigma_f_max(f::Float64) = sqrt(max(f * (1.0 - f), 0.0))

function logistic_scalar(x::Float64)
    if x >= 0.0
        exp_neg_x = exp(-x)
        return 1.0 / (1.0 + exp_neg_x)
    else
        exp_x = exp(x)
        return exp_x / (1.0 + exp_x)
    end
end

function f_to_latent_u(f::Float64; f_margin::Float64 = 1e-12)
    f_clamped = clamp(f, f_margin, 1.0 - f_margin)
    return log(f_clamped / (1.0 - f_clamped))
end

latent_u_to_f(u::Float64) = logistic_scalar(u)

function mutate_f_latent(f_old::Float64, sigma_m::Float64)
    threshold = 1e-12
    u_old = f_to_latent_u(f_old)
    if sigma_m <= threshold
        return latent_u_to_f(u_old)
    end
    return latent_u_to_f(u_old + sigma_m * randn())
end

"""
    sigma_f_to_latent_h(sigma_f, f)

Maps the bounded phenotypic spread to an unbounded latent amplitude `h >= 0` through

    sigma_f = sigma_f_max(f) * h / sqrt(1 + h^2)

so that the feasibility constraint is enforced by construction.
"""
function sigma_f_to_latent_h(sigma_f::Float64, f::Float64; eta_margin::Float64 = 1e-9)
    sigma_max = sigma_f_max(f)
    if sigma_max <= 1e-12 || sigma_f <= 1e-12
        return 0.0
    end

    eta = clamp(sigma_f / sigma_max, 0.0, 1.0 - eta_margin)
    denom = sqrt(max(1.0 - eta^2, 0.0))
    return denom <= 1e-12 ? 0.0 : eta / denom
end

function latent_h_to_sigma_f(h::Float64, f::Float64)
    sigma_max = sigma_f_max(f)
    if sigma_max <= 1e-12
        return 0.0
    end

    h_abs = abs(h)
    if h_abs <= 1e-12
        return 0.0
    end

    eta = h_abs / hypot(1.0, h_abs)
    return sigma_max * eta
end

"""
    mutate_sigma_f_latent(old_sigma_f, f_parent, sigma_m)

Mutates the latent bet-hedging amplitude `h` with an additive Gaussian step reflected at
zero. This uses the same rule at the boundary and in the interior, so `sigma_f = 0` is not
an absorbing state and does not need a special innovation kernel.
"""
function mutate_sigma_f_latent(old_sigma_f::Float64, f_parent::Float64, sigma_m::Float64)
    threshold = 1e-12
    h_old = sigma_f_to_latent_h(old_sigma_f, f_parent)

    if sigma_m <= threshold
        return h_old
    end

    h_new = abs(h_old + sigma_m * randn())
    if h_new <= threshold
        return 0.0
    end

    return h_new
end

"""
    mutate_sigma_q(old_sigma_q, sigma_m)

Mutates the q-dispersion parameter in log space without an explicit directional drift.
Small values are snapped back to zero; very large values are capped for numerical safety.
"""
function mutate_sigma_q(old_sigma_q::Float64, sigma_m::Float64)
    threshold = 1e-12
    sigma_floor = 1e-6
    sigma_cap = parse(Float64, get(ENV, "EVO_SIGMA_Q_CAP", "2.0"))  # default 2; raised only for the cap-sensitivity control

    if sigma_m <= threshold
        return old_sigma_q
    end

    sigma_seed = max(old_sigma_q, sigma_floor)
    sigma_new = exp(log(sigma_seed) + sigma_m * randn())

    if sigma_new < sigma_floor
        return 0.0
    end

    return min(sigma_new, sigma_cap)
end

function feasible_f_interval(sigma_f::Float64)
    if sigma_f <= 1e-12
        return 0.0, 1.0
    end

    discriminant = 1.0 - 4.0 * sigma_f^2
    if discriminant <= 0.0
        error("Requested phenotypic standard deviation is infeasible on [0, 1].")
    end

    root = sqrt(discriminant)
    return 0.5 * (1.0 - root), 0.5 * (1.0 + root)
end

function can_match_truncnorm_moments(target_mean::Float64, target_std::Float64)
    if !(0.0 < target_mean < 1.0)
        return false
    end
    if target_std <= 1e-9
        return true
    end

    try
        fit_truncnorm_latent_params(target_mean, target_std)
        return true
    catch
        return false
    end
end

function project_mean_to_truncnorm_feasible(target_mean::Float64, target_std::Float64)
    if can_match_truncnorm_moments(target_mean, target_std)
        return target_mean
    end

    center = 0.5
    if !can_match_truncnorm_moments(center, target_std)
        error("Requested truncated-normal moments are globally infeasible on [0, 1].")
    end

    low = 0.0
    high = 1.0
    direction = target_mean - center

    for _ in 1:50
        mid = 0.5 * (low + high)
        candidate = center + mid * direction
        if can_match_truncnorm_moments(candidate, target_std)
            low = mid
        else
            high = mid
        end
    end

    return center + low * direction
end

function project_mean_allocation_to_feasible_sigma(phi_alloc::AllocationMatrix, sigma_f::Float64, dist_type::String)
    if sigma_f <= 1e-9
        return phi_alloc
    end

    lower, upper = feasible_f_interval(sigma_f)
    margin = 1e-6
    f_old = shared_f(phi_alloc.phi)
    f_new = clamp(f_old, lower + margin, upper - margin)

    if dist_type == "truncnorm"
        f_new = project_mean_to_truncnorm_feasible(f_new, sigma_f)
    end

    if abs(f_new - f_old) <= 1e-12
        return phi_alloc
    end

    φ_s = phi_alloc.phi
    R = size(φ_s, 1)
    φ_n = zeros(Float64, R, R)

    for col in 1:R
        q_indices = [row for row in 1:R if row != col]
        offdiag_parent = [φ_s[row, col] for row in q_indices]
        q_parent = isempty(offdiag_parent) ? Float64[] :
            (sum(offdiag_parent) > 0 ? offdiag_parent ./ sum(offdiag_parent) : fill(1.0 / (R - 1), R - 1))

        idx_q = 1
        for row in 1:R
            if row == col
                φ_n[row, col] = f_new
            else
                φ_n[row, col] = (1.0 - f_new) * q_parent[idx_q]
                idx_q += 1
            end
        end
    end

    return AllocationMatrix(φ_n)
end

"""
    traits_invader(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars,
                   parent_phi::AllocationMatrix)

Generates the AllocationMatrix for a new invading strain (mutant).
"""
function traits_invader(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars,
                        parent_phi::AllocationMatrix)
    @unpack R = p_env
    @unpack sigma_m_phi, inv_type = p_evo

    φ_s = parent_phi.phi # R x R matrix from parent
    φ_n = zeros(R, R) # New R x R matrix for invader

    if inv_type == "uniform"
        f = rand()
        for ro in 1:R
            q_0 = rand(R - 1)
            q = q_0 ./ sum(q_0)
            rr = 1
            for rn in 1:R
                if rn == ro
                    φ_n[rn, ro] = f
                else
                    φ_n[rn, ro] = (1.0 - f) * q[rr]
                    rr += 1
                end
            end
        end
        return AllocationMatrix(φ_n)
    end

    f_parent = shared_f(φ_s)

    if inv_type == "mutation_both"
        f = mutate_f_latent(f_parent, sigma_m_phi)

        for ro in 1:R
            φ_n[ro, ro] = f

            q_indices = [rn for rn in 1:R if rn != ro]
            offdiag_parent = [φ_s[rn, ro] for rn in q_indices]
            q_parent = sum(offdiag_parent) > 0 ? offdiag_parent ./ sum(offdiag_parent) : fill(1.0 / (R - 1), R - 1)

            noise = exp.(sigma_m_phi .* randn(length(q_parent)))
            q_mut = q_parent .* noise
            q_mut ./= sum(q_mut)

            for (idx, rn) in enumerate(q_indices)
                φ_n[rn, ro] = (1.0 - f) * q_mut[idx]
            end
        end

        return AllocationMatrix(φ_n)

    elseif inv_type == "mutation_q_fixedf"
        for ro in 1:R
            φ_n[ro, ro] = f_parent

            q_indices = [rn for rn in 1:R if rn != ro]
            offdiag_parent = [φ_s[rn, ro] for rn in q_indices]
            q_parent = sum(offdiag_parent) > 0 ? offdiag_parent ./ sum(offdiag_parent) : fill(1.0 / (R - 1), R - 1)

            noise = exp.(sigma_m_phi .* randn(length(q_parent)))
            q_mut = q_parent .* noise
            q_mut ./= sum(q_mut)

            for (idx, rn) in enumerate(q_indices)
                φ_n[rn, ro] = (1.0 - f_parent) * q_mut[idx]
            end
        end

        return AllocationMatrix(φ_n)
    end

    f = f_parent

    if inv_type in ["uniform_cf_fixedq", "uniform_cf"]
        f = rand()
    elseif inv_type in ["mutation_cf_fixedq", "mutation_cf"]
        f = mutate_f_latent(f_parent, sigma_m_phi)
    elseif inv_type == "optimal"
        f = optimal_preallocation(p_phys, p_env)
    end

    f = clamp(f, 0.0, 1.0)

    if inv_type in ["uniform_cf_fixedq", "mutation_cf_fixedq", "optimal"]
        q_0 = ones(R - 1)
    elseif inv_type in ["uniform_cf", "mutation_cf"]
        q_0 = rand(R - 1)
    else
        error("Invalid inv_type: $inv_type")
    end

    q = q_0 ./ sum(q_0)

    for ro in 1:R
        rr = 1
        for rn in 1:R
            if rn == ro
                φ_n[rn, ro] = f
            else
                φ_n[rn, ro] = (1 - f) * q[rr]
                rr += 1
            end
        end
    end

    return AllocationMatrix(φ_n)
end

"""
    traits_invader_genotype(...)

Genera un NUOVO Genotipo (mutante) a partire da un genitore.
Chiama internamente `traits_invader` per la matrice e gestisce la sigma.
"""
function traits_invader_genotype(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars,
                                 parent_genotype::Genotype, new_id::Int)
    if p_evo.mutation_axis_mode == "one_axis"
        threshold = 1e-12
        can_mutate_f = p_evo.sigma_m_phi > threshold
        can_mutate_sigma_f = p_evo.sigma_m_sf > threshold

        mutate_f_axis = false
        if can_mutate_f && can_mutate_sigma_f
            mutate_f_axis = rand() < p_evo.mutation_axis_f_prob
        elseif can_mutate_f
            mutate_f_axis = true
        elseif !can_mutate_sigma_f
            mutate_f_axis = true
        end

        if mutate_f_axis
            new_mean_phi = traits_invader(p_phys, p_env, p_evo, parent_genotype.mean_phi)
            new_sigma_f = parent_genotype.sigma_f
        else
            new_mean_phi = AllocationMatrix(copy(parent_genotype.mean_phi.phi))
            f_parent = shared_f(parent_genotype.mean_phi.phi)
            h_f_new = mutate_sigma_f_latent(parent_genotype.sigma_f, f_parent, p_evo.sigma_m_sf)
            new_sigma_f = latent_h_to_sigma_f(h_f_new, f_parent)
        end

        new_sigma_q = mutate_sigma_q(parent_genotype.sigma_q, p_evo.sigma_m_sq)
        new_mean_phi = project_mean_allocation_to_feasible_sigma(new_mean_phi, new_sigma_f, p_evo.pheno_dist)
        return Genotype(new_id, new_mean_phi, new_sigma_f, new_sigma_q)
    elseif p_evo.mutation_axis_mode != "independent"
        error("Invalid mutation_axis_mode: $(p_evo.mutation_axis_mode). Use \"independent\" or \"one_axis\".")
    end

    new_mean_phi = traits_invader(p_phys, p_env, p_evo, parent_genotype.mean_phi)
    f_parent = shared_f(parent_genotype.mean_phi.phi)
    f_new = shared_f(new_mean_phi.phi)

    h_f_new = mutate_sigma_f_latent(parent_genotype.sigma_f, f_parent, p_evo.sigma_m_sf)
    new_sigma_f = latent_h_to_sigma_f(h_f_new, f_new)

    new_sigma_q = mutate_sigma_q(parent_genotype.sigma_q, p_evo.sigma_m_sq)
    new_mean_phi = project_mean_allocation_to_feasible_sigma(new_mean_phi, new_sigma_f, p_evo.pheno_dist)
    f_projected = shared_f(new_mean_phi.phi)
    new_sigma_f = latent_h_to_sigma_f(h_f_new, f_projected)
    new_mean_phi = project_mean_allocation_to_feasible_sigma(new_mean_phi, new_sigma_f, p_evo.pheno_dist)

    return Genotype(new_id, new_mean_phi, new_sigma_f, new_sigma_q)
end

# === EVOLUTIONARY BOOKKEEPING ===

"""
    draw_who_mutate(offspring_production)
    Seleziona l'indice dello strain che muta, pesato sulla prole prodotta.
"""
function draw_who_mutate(offspring_production::Vector{Float64})
    positive_offspring = max.(offspring_production, 0.0)
    if sum(positive_offspring) <= 0
        return nothing
    end
    return sample(1:length(offspring_production), Weights(positive_offspring))
end

"""
    remove_extinct(b, genotypes, ...)
    Remove the extinct genotypes (Updated to accept Vector{Genotype}).
"""
function remove_extinct(b::Vector{Float64}, genotypes::Vector{Genotype}, l_thr::Float64, n_cells_per_unit::Float64, extinction_mode::String)
    if n_cells_per_unit > 0.0
        keep = b .> 0.0
    else
        if sum(b) == 0
            return Float64[], Genotype[]
        end

        if extinction_mode == "none"
            keep = b .> 0.0
        elseif extinction_mode == "absolute"
            keep = b .> 10.0^l_thr
        elseif extinction_mode == "relative"
            keep = log10.(b ./ sum(b)) .> l_thr
        else
            error("Invalid extinction_mode: $extinction_mode. Use \"none\", \"absolute\" or \"relative\".")
        end
    end

    return b[keep], genotypes[keep]
end

end # module Evolution
