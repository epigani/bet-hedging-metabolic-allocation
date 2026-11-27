using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Statistics, Printf, Random

include("common.jl")

const FAST_MODE = get(ENV, "STAGE36_FAST", "0") == "1"
const OUTDIR_NAME = get(ENV, "STAGE36_OUTDIR", FAST_MODE ? "simulate_evolution_fast" : "simulate_evolution")
const OUTDIR = datadir("sims", OUTDIR_NAME)
mkpath(OUTDIR)
const RESUME_FROM_NAME = strip(get(ENV, "STAGE36_RESUME_FROM", ""))
const RESUME_MODE = !isempty(RESUME_FROM_NAME)

const RANDOM_SEED = parse_int_env("STAGE36_RANDOM_SEED", 20260418)
Random.seed!(RANDOM_SEED)

const PHYS_REF = PhysioPars(
    λ_m = parse_float_env("STAGE36_LAMBDA_M", 2.85),
    λ_s = parse_float_env("STAGE36_LAMBDA_S", 1.1),
    τ_0 = parse_float_env("STAGE36_TAU0", 1.0),
    lag_type = get(ENV, "STAGE36_LAG_TYPE", "carbon"),
)

const R_REF = parse_int_env("STAGE36_R", 2)
const TRANSITION_MODE = get(ENV, "STAGE36_TRANSITION_MODE", "constant")
const TRANSITION_RHO = parse_float_env("STAGE36_TRANSITION_RHO", 0.0)
const DIST_TYPE = get(ENV, "STAGE36_PHENO_DIST", "beta")
const LOGD_MEAN = parse_float_env("STAGE36_LOGD_MEAN", 3.0)
const D_VALUE = exp(LOGD_MEAN)
const SIGMA_ZETA_VALUES = parse_float_list_env(
    "STAGE36_SIGMA_ZETA_VALUES",
    [1.0, 1.1, 1.2, 1.3, 1.5],
)
function parse_env_pairs_env(name::String, default::Vector{Tuple{Float64, Float64}})
    if !haskey(ENV, name)
        return default
    end
    stripped = strip(ENV[name])
    isempty(stripped) && return default
    pairs = Tuple{Float64, Float64}[]
    for item in split(stripped, ";")
        item = strip(item)
        isempty(item) && continue
        bits = split(replace(item, ":" => ","), ",")
        length(bits) == 2 || error("Expected sigmaD,sigmaC pairs in $name; got $item")
        push!(pairs, (parse(Float64, strip(bits[1])), parse(Float64, strip(bits[2]))))
    end
    return pairs
end

function sigma_c_values_for_sigma_zeta()
    values = parse_float_list_env("STAGE36_SIGMA_C_VALUES", [0.0])
    if length(values) == 1
        return fill(values[1], length(SIGMA_ZETA_VALUES))
    end
    length(values) == length(SIGMA_ZETA_VALUES) ||
        error("STAGE36_SIGMA_C_VALUES must have length 1 or match STAGE36_SIGMA_ZETA_VALUES")
    return values
end

const ENV_PAIRS = parse_env_pairs_env(
    "STAGE36_ENV_PAIRS",
    collect(zip(SIGMA_ZETA_VALUES, sigma_c_values_for_sigma_zeta())),
)
const C0_REF = parse_float_env("STAGE36_C0_REF", 1.0e12)
const DISTR_C0 = get(ENV, "STAGE36_DISTR_C0", "lognormal")
const NCYCLES = parse_int_env("STAGE36_NCYCLES", FAST_MODE ? 1500 : 40000)
const PRINT_STEP = parse_int_env("STAGE36_PRINT_STEP", 1)
const STATUS_EVERY = parse_int_env("STAGE36_STATUS_EVERY", 0)
const INV_TIME = parse_float_env("STAGE36_INV_TIME", FAST_MODE ? 80.0 : 40.0)
const INV_TYPE = get(ENV, "STAGE36_INV_TYPE", "mutation_cf_fixedq")
const SIGMA_M_PHI = parse_float_env("STAGE36_SIGMA_M_PHI", 0.0)
const SIGMA_M_SF = parse_float_env("STAGE36_SIGMA_M_SF", 1.0)
const SIGMA_M_SQ = parse_float_env("STAGE36_SIGMA_M_SQ", 0.0)
const MUTATION_AXIS_MODE = get(ENV, "STAGE36_MUTATION_AXIS_MODE", "independent")
const MUTATION_AXIS_F_PROB = parse_float_env("STAGE36_MUTATION_AXIS_F_PROB", 0.5)
const INIT_F_OVERRIDE = parse_float_env("STAGE36_INIT_F", NaN)
const INIT_SIGMA_F = parse_float_env("STAGE36_INIT_SIGMA_F", 1.0e-3)
const INIT_SIGMA_Q = parse_float_env("STAGE36_INIT_SIGMA_Q", R_REF > 2 ? INIT_SIGMA_F : 0.0)
const NPHENO = parse_int_env("STAGE36_NPHENO", FAST_MODE ? 101 : 201)
const TAIL_START = parse_int_env("STAGE36_TAIL_START", FAST_MODE ? 750 : 20000)
const EXTINCTION_MODE = get(ENV, "STAGE36_EXTINCTION_MODE", "relative")
const L_THR = parse_float_env("STAGE36_L_THR", -20.0)
const MAX_LINEAGES = parse_int_env("STAGE36_MAX_LINEAGES", 0)
const SEED_LOG10 = parse_float_env("STAGE36_SEED_LOG10", 2.0)
const SEED_MODE = get(ENV, "STAGE36_SEED_MODE", "absolute")
const SEED_REL = parse_float_env("STAGE36_SEED_REL", NaN)
const BIOMASS_FLOOR = 1.0e-300
# Successional protocol (adaptive-dynamics regime): a new mutant is introduced only when the previous one is decided, i.e. when the biomass outside the dominant
# lineage is below SUCC_EPS of the total (previous mutant dead, or fixed and the old resident gone), or after SUCC_STALL cycles without a decision (near-neutral mutants).
# Introductions then follow the usual Bernoulli(1/inv_time) per cycle. Off by default.
const SUCCESSIONAL = parse_int_env("STAGE36_SUCCESSIONAL", 0) == 1
const SUCC_EPS = parse_float_env("STAGE36_SUCC_EPS", 1.0e-8)
const SUCC_STALL = parse_int_env("STAGE36_SUCC_STALL", 200000)
# K > 1: up to K undecided mutants are allowed at the same time (fixes the number of concurrent sweeps R ~ K whatever s); K = 1 is the strictly successional rule above.
const SUCC_K = parse_int_env("STAGE36_SUCC_K", 1)

if !(SEED_MODE in ("absolute", "relative"))
    error("Invalid STAGE36_SEED_MODE=$(SEED_MODE). Use \"absolute\" or \"relative\".")
end
if SEED_MODE == "relative" && (!isfinite(SEED_REL) || SEED_REL <= 0.0)
    error("STAGE36_SEED_REL must be positive and finite when STAGE36_SEED_MODE=\"relative\".")
end
if SEED_MODE == "relative" && EXTINCTION_MODE == "relative" && SEED_REL <= 10.0^L_THR
    error("Relative seed $(SEED_REL) is at or below pruning threshold 10^l_thr=$(10.0^L_THR).")
end
if !(MUTATION_AXIS_MODE in ("independent", "one_axis"))
    error("Invalid STAGE36_MUTATION_AXIS_MODE=$(MUTATION_AXIS_MODE). Use \"independent\" or \"one_axis\".")
end
if !(0.0 <= MUTATION_AXIS_F_PROB <= 1.0)
    error("STAGE36_MUTATION_AXIS_F_PROB must be in [0,1].")
end

safe_std(x) = length(x) > 1 ? std(x) : 0.0

mutable struct SegmentStats
    seed_biomasses::Vector{Float64}
    seed_rel_biomasses::Vector{Float64}
    mutants_introduced::Int
    mutant_lifetimes::Dict{Int, Int}
    cap_active_cycles::Int
    cycles_observed::Int
end

SegmentStats() = SegmentStats(Float64[], Float64[], 0, Dict{Int, Int}(), 0, 0)

function mutant_seed_biomass(b_genotypes_new::Vector{Float64}, p_evo::EvoSimPars)
    if SEED_MODE == "absolute"
        return 10.0^(p_evo.l_n0)
    end
    return SEED_REL * sum(b_genotypes_new)
end

function update_surviving_mutant_lifetimes!(stats::SegmentStats, genotypes::Vector{Genotype}, initial_max_id::Int)
    for genotype in genotypes
        if genotype.id > initial_max_id && haskey(stats.mutant_lifetimes, genotype.id)
            stats.mutant_lifetimes[genotype.id] += 1
        end
    end
end

function merge_segment_stats(stats_list::Vector{SegmentStats})
    merged = SegmentStats()
    for stats in stats_list
        append!(merged.seed_biomasses, stats.seed_biomasses)
        append!(merged.seed_rel_biomasses, stats.seed_rel_biomasses)
        merged.mutants_introduced += stats.mutants_introduced
        merged.cap_active_cycles += stats.cap_active_cycles
        merged.cycles_observed += stats.cycles_observed
        for (id, lifetime) in stats.mutant_lifetimes
            merged.mutant_lifetimes[id] = get(merged.mutant_lifetimes, id, 0) + lifetime
        end
    end
    return merged
end

function keep_top_lineages(
    b::Vector{Float64},
    genotypes::Vector{Genotype},
    max_lineages::Int,
)
    if max_lineages <= 0 || length(b) <= max_lineages
        return b, genotypes
    end

    keep_idx = sortperm(b; rev = true)[1:max_lineages]
    keep_idx = sort(keep_idx)
    return b[keep_idx], genotypes[keep_idx]
end

function resolve_resume_outdir(name::AbstractString)
    if isabspath(name)
        return name
    end
    return datadir("sims", name)
end

const RESUME_OUTDIR = RESUME_MODE ? resolve_resume_outdir(RESUME_FROM_NAME) : ""

function cycle_biased_transition_matrix(R::Int, rho::Float64)
    if R < 3
        error("cycle_bias transition mode requires R >= 3.")
    end
    if rho < -1e-12 || rho > 1.0 + 1e-12
        error("STAGE36_TRANSITION_RHO must lie in [0, 1].")
    end

    rho_clamped = clamp(rho, 0.0, 1.0)
    trans_mat = zeros(Float64, R, R)
    for old in 1:R
        preferred_new = mod(old, R) + 1
        for new in 1:R
            if new == old
                trans_mat[old, new] = 0.0
            else
                trans_mat[old, new] = (1.0 - rho_clamped) / (R - 1)
            end
        end
        trans_mat[old, preferred_new] += rho_clamped
    end
    return trans_mat
end

function transition_matrix_for_mode(p_env::EnvPars)
    if TRANSITION_MODE == "constant"
        return generate_transition_matrix(p_env, "constant")
    elseif TRANSITION_MODE == "cycle"
        return generate_transition_matrix(p_env, "cycle")
    elseif TRANSITION_MODE == "cycle_bias"
        return cycle_biased_transition_matrix(p_env.R, TRANSITION_RHO)
    else
        return generate_transition_matrix(p_env, TRANSITION_MODE)
    end
end

function make_env(sigma_zeta::Float64, sigma_c::Float64 = 0.0)
    distr_c = sigma_c > 0.0 ? DISTR_C0 : "constant"
    p_env = make_noise_env(
        R = R_REF,
        D = D_VALUE,
        sigma_zeta = sigma_zeta,
        c_0 = C0_REF,
        sigma_c_0 = sigma_c,
        distr_c_0 = distr_c,
        distr_D = "gamma_logD",
    )
    return EnvPars(
        p_env.R,
        p_env.D,
        p_env.sigma_D,
        p_env.distr_D,
        p_env.c_0,
        p_env.sigma_c_0,
        p_env.distr_c_0,
        transition_matrix_for_mode(p_env),
        p_env.mu_z,
        p_env.sigma_z,
    )
end

function make_sigma_only_evo(f_init::Float64)
    return EvoSimPars(
        Ncycles = NCYCLES,
        S_0 = 1,
        inv_time = INV_TIME,
        inv_type = INV_TYPE,
        sigma_m_phi = SIGMA_M_PHI,
        sigma_m_sf = SIGMA_M_SF,
        sigma_m_sq = SIGMA_M_SQ,
        l_n0 = SEED_LOG10,
        l_thr = L_THR,
        print_step = PRINT_STEP,
        print_only_final = false,
        fixed_time_invasion = false,
        init_alloc = f_init,
        init_biomass_mode = "equal",
        n_cells_per_unit = -1.0,
        sigma_pheno_init = INIT_SIGMA_F,
        n_pheno_per_strain = NPHENO,
        pheno_dist = DIST_TYPE,
        extinction_mode = EXTINCTION_MODE,
        mutation_axis_mode = MUTATION_AXIS_MODE,
        mutation_axis_f_prob = MUTATION_AXIS_F_PROB,
    )
end

function parse_phi_string(phi_string::AbstractString)
    values = parse.(Float64, split(phi_string, "_"))
    n = Int(round(sqrt(length(values))))
    return AllocationMatrix(reshape(values, n, n)')
end

function initial_state_from_evo(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars)
    genotypes = allocation_initialcond(p_phys, p_env, p_evo)
    if p_env.R > 2
        genotypes = [
            Genotype(g.id, g.mean_phi, g.sigma_f, INIT_SIGMA_Q)
            for g in genotypes
        ]
    end
    seed_biomass = 10.0^(p_evo.l_n0)
    b_genotypes = random_initialabd(
        p_env,
        length(genotypes);
        mode = p_evo.init_biomass_mode,
        seed_biomass = seed_biomass,
    )
    return genotypes, b_genotypes, 1
end

function load_last_cycle_rows_from_raw(raw_path::String)
    last_cycle = -1
    rows = NamedTuple[]
    for row in CSV.Rows(raw_path; reusebuffer = true)
        cycle = parse(Int, row.cycle)
        if cycle > last_cycle
            last_cycle = cycle
            empty!(rows)
        end
        if cycle == last_cycle
            push!(rows, (
                cycle = cycle,
                C_old = parse(Int, row.C_old),
                abundance = parse(Float64, row.abundance),
                sigma_f = parse(Float64, row.sigma_f),
                sigma_q = parse(Float64, row.sigma_q),
                phi = String(row.phi),
            ))
        end
    end
    return last_cycle, rows
end

function save_final_state(final_cycle::Int, C_old::Int, genotypes::Vector{Genotype}, b::Vector{Float64}, path::String)
    rows = DataFrame(
        cycle = Int[],
        C_old = Int[],
        abundance = Float64[],
        sigma_f = Float64[],
        sigma_q = Float64[],
        phi = String[],
    )

    for (biomass, genotype) in zip(b, genotypes)
        phi_string = join([join(row, "_") for row in eachrow(genotype.mean_phi.phi)], "_")
        push!(rows, (final_cycle, C_old, biomass, genotype.sigma_f, genotype.sigma_q, phi_string))
    end

    CSV.write(path, rows)
end

function print_stage36_state(
    d::Int,
    C_old::Int,
    genotypes::Vector{Genotype},
    b::Vector{Float64},
    D_i::Float64,
    c_i::Float64,
    t_s::Float64,
    mean_f_pop::Float64,
    std_f_pop::Float64,
    mean_lambda_pre_pheno::Float64,
    mean_lambda_post_pheno::Float64,
    alpha_emp_pre_std_pheno::Float64,
    alpha_emp_pre_q10_pheno::Float64,
    alpha_emp_pre_q50_pheno::Float64,
    alpha_emp_pre_q90_pheno::Float64,
    alpha_emp_post_std_pheno::Float64,
    alpha_emp_post_q10_pheno::Float64,
    alpha_emp_post_q50_pheno::Float64,
    alpha_emp_post_q90_pheno::Float64,
    mu_z::Float64,
    sigma_z::Float64,
    fout,
)
    alpha_emp_pre = mean_lambda_pre_pheno * PHYS_REF.τ_0
    alpha_emp_post = mean_lambda_post_pheno * PHYS_REF.τ_0

    for i in 1:length(b)
        genotype = genotypes[i]
        phi_string = join([join(row, "_") for row in eachrow(genotype.mean_phi.phi)], "_")
        line = join(
            [
                string(d),
                string(C_old),
                string(c_i),
                string(D_i),
                string(t_s),
                string(b[i]),
                string(genotype.sigma_f),
                string(genotype.sigma_q),
                string(mean_f_pop),
                string(std_f_pop),
                string(mean_lambda_pre_pheno),
                string(mean_lambda_post_pheno),
                string(alpha_emp_pre),
                string(alpha_emp_post),
                string(alpha_emp_pre_std_pheno),
                string(alpha_emp_pre_q10_pheno),
                string(alpha_emp_pre_q50_pheno),
                string(alpha_emp_pre_q90_pheno),
                string(alpha_emp_post_std_pheno),
                string(alpha_emp_post_q10_pheno),
                string(alpha_emp_post_q50_pheno),
                string(alpha_emp_post_q90_pheno),
                string(mu_z),
                string(sigma_z),
                phi_string,
            ],
            ",",
        )
        write(fout, "\n" * line)
    end
end

function load_final_state(state_path::String)
    if isfile(state_path)
        df = CSV.read(state_path, DataFrame)
        final_cycle = Int(df.cycle[1])
        C_old = Int(df.C_old[1])
        genotypes = Genotype[]
        biomasses = Float64[]
        for (idx, row) in enumerate(eachrow(df))
            push!(genotypes, Genotype(idx, parse_phi_string(row.phi), row.sigma_f, row.sigma_q))
            push!(biomasses, row.abundance)
        end
        return final_cycle, genotypes, biomasses, C_old
    end

    raw_path = replace(state_path, "final_state_" => "raw_")
    raw_path = replace(raw_path, ".csv" => ".csv")
    final_cycle, rows = load_last_cycle_rows_from_raw(raw_path)
    genotypes = Genotype[]
    biomasses = Float64[]
    C_old = isempty(rows) ? 1 : rows[1].C_old
    for (idx, row) in enumerate(rows)
        push!(genotypes, Genotype(idx, parse_phi_string(row.phi), row.sigma_f, row.sigma_q))
        push!(biomasses, row.abundance)
    end
    return final_cycle, genotypes, biomasses, C_old
end

function raw_sources_string(previous_sources::AbstractString, new_raw_path::String)
    if isempty(strip(previous_sources))
        return new_raw_path
    end
    return previous_sources * "|" * new_raw_path
end

function stage36_run_segment(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars, filename::String;
                             initial_genotypes::Union{Nothing, Vector{Genotype}} = nothing,
                             initial_biomass::Union{Nothing, Vector{Float64}} = nothing,
                             initial_C_old::Int = 1,
                             cycle_offset::Int = 0)
    validate_parameters(p_phys, p_env)

    new_trans_mat = transition_matrix_for_mode(p_env)
    p_env = EnvPars(
        p_env.R,
        p_env.D,
        p_env.sigma_D,
        p_env.distr_D,
        p_env.c_0,
        p_env.sigma_c_0,
        p_env.distr_c_0,
        new_trans_mat,
        p_env.mu_z,
        p_env.sigma_z,
    )

    if isnothing(initial_genotypes)
        genotypes, b_genotypes, C_old = initial_state_from_evo(p_phys, p_env, p_evo)
        write_initial = !p_evo.print_only_final
    else
        genotypes = deepcopy(initial_genotypes)
        b_genotypes = copy(initial_biomass)
        C_old = initial_C_old
        write_initial = false
    end
    initial_max_id = isempty(genotypes) ? 0 : maximum(g.id for g in genotypes)
    next_genotype_id = initial_max_id + 1
    segment_stats = SegmentStats()

    fout = open(filename, "w")
    write(fout, "cycle,C_old,c_i,D_i,t_s,abundance,sigma_f,sigma_q,mean_f_pop,std_f_pop,mean_lambda_pre_pheno,mean_lambda_post_pheno,alpha_emp_pre,alpha_emp_post,alpha_emp_pre_std_pheno,alpha_emp_pre_q10_pheno,alpha_emp_pre_q50_pheno,alpha_emp_pre_q90_pheno,alpha_emp_post_std_pheno,alpha_emp_post_q10_pheno,alpha_emp_post_q50_pheno,alpha_emp_post_q90_pheno,mu_z,sigma_z,phi")

    if write_initial
        print_stage36_state(cycle_offset, 0, genotypes, b_genotypes, 0.0, 0.0, 0.0, 0.0, 0.0, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, p_env.mu_z, p_env.sigma_z, fout)
    end

    final_cycle = cycle_offset
    last_intro_cycle = 0
    for d in 1:p_evo.Ncycles
        C_new = random_newcondition(C_old, p_env)
        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b_genotypes, genotypes, p_evo)
        λ_vec = [grate_from_allocation(p.phi[C_new, C_new], p_phys) for p in phi_phenos]
        T_vec = [t_lag(p.phi[C_new, C_old] / p.phi[C_new, C_new], p_phys) for p in phi_phenos]
        b_phenos_total = sum(b_phenos)
        mean_lambda_pre_pheno = b_phenos_total > 0.0 ? sum(b_phenos .* λ_vec) / b_phenos_total : NaN
        alpha_emp_pre_std_pheno, alpha_emp_pre_q10_pheno, alpha_emp_pre_q50_pheno, alpha_emp_pre_q90_pheno = weighted_alpha_stats(λ_vec, b_phenos)
        D_i = draw_dilution(p_env)
        c_i = draw_concentration(p_env)
        b_phenos_new, t_s = onecycle_dilution(λ_vec, T_vec, b_phenos, c_i, D_i, p_evo.n_cells_per_unit)
        b_phenos_new_total = sum(b_phenos_new)
        mean_lambda_post_pheno = b_phenos_new_total > 0.0 ? sum(b_phenos_new .* λ_vec) / b_phenos_new_total : NaN
        alpha_emp_post_std_pheno, alpha_emp_post_q10_pheno, alpha_emp_post_q50_pheno, alpha_emp_post_q90_pheno = weighted_alpha_stats(λ_vec, b_phenos_new)
        b_genotypes_new = aggregate_strains(b_phenos_new, strain_indices, length(genotypes))

        invadenow = (!p_evo.fixed_time_invasion && rand() < (1.0 / p_evo.inv_time)) ||
                    (p_evo.fixed_time_invasion && d == p_evo.inv_time)
        if SUCCESSIONAL && invadenow
            btot = sum(b_genotypes_new)
            if SUCC_K <= 1
                decided = btot > 0.0 && (btot - maximum(b_genotypes_new)) / btot < SUCC_EPS
            else
                idom = argmax(b_genotypes_new)
                n_inflight = count(i -> i != idom && b_genotypes_new[i] / btot > SUCC_EPS, eachindex(b_genotypes_new))
                decided = n_inflight < SUCC_K
            end
            invadenow = decided || (d - last_intro_cycle >= SUCC_STALL)
        end
        if invadenow
            offspring_production = (b_genotypes_new .* D_i) - b_genotypes
            j = draw_who_mutate(offspring_production)
            if j !== nothing
                new_id = next_genotype_id
                next_genotype_id += 1
                new_genotype = traits_invader_genotype(p_phys, p_env, p_evo, genotypes[j], new_id)
                seed_biomass = mutant_seed_biomass(b_genotypes_new, p_evo)
                push!(genotypes, new_genotype)
                append!(b_genotypes_new, seed_biomass)
                segment_stats.mutants_introduced += 1
                last_intro_cycle = d
                segment_stats.mutant_lifetimes[new_id] = 0
                push!(segment_stats.seed_biomasses, seed_biomass)
                push!(segment_stats.seed_rel_biomasses, seed_biomass / (sum(b_genotypes_new) + BIOMASS_FLOOR))
            end
        end

        C_old = C_new
        b_genotypes, genotypes = remove_extinct(
            b_genotypes_new,
            genotypes,
            p_evo.l_thr,
            p_evo.n_cells_per_unit,
            p_evo.extinction_mode,
        )
        if MAX_LINEAGES > 0 && length(b_genotypes) > MAX_LINEAGES
            segment_stats.cap_active_cycles += 1
        end
        b_genotypes, genotypes = keep_top_lineages(b_genotypes, genotypes, MAX_LINEAGES)
        segment_stats.cycles_observed += 1
        update_surviving_mutant_lifetimes!(segment_stats, genotypes, initial_max_id)

        cycle_now = cycle_offset + d
        printnow = (d % p_evo.print_step == 0 && !p_evo.print_only_final) ||
                   d == p_evo.Ncycles

        if printnow
            weights = b_genotypes ./ (sum(b_genotypes) + 1e-16)
            f_values = [g.mean_phi.phi[1, 1] for g in genotypes]
            m_f = sum(f_values .* weights)
            s_f = sqrt(sum(((f_values .- m_f).^2) .* weights))
            print_stage36_state(
                cycle_now,
                C_old,
                genotypes,
                b_genotypes,
                D_i,
                c_i,
                t_s,
                m_f,
                s_f,
                mean_lambda_pre_pheno,
                mean_lambda_post_pheno,
                alpha_emp_pre_std_pheno,
                alpha_emp_pre_q10_pheno,
                alpha_emp_pre_q50_pheno,
                alpha_emp_pre_q90_pheno,
                alpha_emp_post_std_pheno,
                alpha_emp_post_q10_pheno,
                alpha_emp_post_q50_pheno,
                alpha_emp_post_q90_pheno,
                p_env.mu_z,
                p_env.sigma_z,
                fout,
            )
            flush(fout)
        end

        final_cycle = cycle_now
        if isempty(b_genotypes)
            println("Total extinction at cycle $cycle_now")
            break
        end

        statusnow = STATUS_EVERY > 0 && (d % STATUS_EVERY == 0 || d == p_evo.Ncycles)
        if statusnow
            total_biomass = sum(b_genotypes)
            weights = b_genotypes ./ (total_biomass + 1e-16)
            f_values = [g.mean_phi.phi[1, 1] for g in genotypes]
            sigma_values = [g.sigma_f for g in genotypes]
            dominant_idx = argmax(b_genotypes)
            mean_f = sum(f_values .* weights)
            mean_sigma_f = sum(sigma_values .* weights)
            dominant_sigma_f = sigma_values[dominant_idx]
            @printf(
                "  cycle=%d ngenotypes=%d mean_f=%.6g mean_sigma_f=%.6g dominant_sigma_f=%.6g log10B=%.6g t_s=%.6g\n",
                cycle_now,
                length(genotypes),
                mean_f,
                mean_sigma_f,
                dominant_sigma_f,
                log10(total_biomass + BIOMASS_FLOOR),
                t_s,
            )
            flush(stdout)
        end
    end

    close(fout)
    return final_cycle, genotypes, b_genotypes, C_old, segment_stats
end

function weighted_quantile(values::Vector{Float64}, weights::Vector{Float64}, q::Float64)
    isempty(values) && return NaN
    q <= 0.0 && return minimum(values)
    q >= 1.0 && return maximum(values)

    order = sortperm(values)
    v = values[order]
    w = weights[order]
    wsum = sum(w)
    wsum <= 0.0 && return v[end]
    cdf = cumsum(w) ./ wsum
    idx = searchsortedfirst(cdf, q)
    return v[clamp(idx, 1, length(v))]
end

function weighted_alpha_stats(lambda_values::Vector{Float64}, weights::Vector{Float64})
    keep = isfinite.(lambda_values) .& isfinite.(weights) .& (weights .> 0.0)
    if !any(keep)
        return (NaN, NaN, NaN, NaN)
    end
    alpha_values = PHYS_REF.τ_0 .* lambda_values[keep]
    alpha_weights = weights[keep]
    total_weight = sum(alpha_weights)
    if total_weight <= 0.0
        return (NaN, NaN, NaN, NaN)
    end
    normalized_weights = alpha_weights ./ total_weight
    mean_alpha = sum(normalized_weights .* alpha_values)
    std_alpha = sqrt(sum(normalized_weights .* (alpha_values .- mean_alpha).^2))
    q10_alpha = weighted_quantile(collect(alpha_values), collect(alpha_weights), 0.10)
    q50_alpha = weighted_quantile(collect(alpha_values), collect(alpha_weights), 0.50)
    q90_alpha = weighted_quantile(collect(alpha_values), collect(alpha_weights), 0.90)
    return (std_alpha, q10_alpha, q50_alpha, q90_alpha)
end

function aggregate_trace(raw::DataFrame)
    rows = DataFrame(
        cycle = Int[],
        mean_f_pop = Float64[],
        std_f_pop = Float64[],
        mean_sigma_f = Float64[],
        q10_sigma_f = Float64[],
        q50_sigma_f = Float64[],
        q90_sigma_f = Float64[],
        max_sigma_f = Float64[],
        dominant_sigma_f = Float64[],
        dominant_rel_abundance = Float64[],
        mean_sigma_q = Float64[],
        mean_lambda_pre_pheno = Float64[],
        mean_lambda_post_pheno = Float64[],
        alpha_emp_pre = Float64[],
        alpha_emp_post = Float64[],
        alpha_emp_pre_std_pheno = Float64[],
        alpha_emp_pre_q10_pheno = Float64[],
        alpha_emp_pre_q50_pheno = Float64[],
        alpha_emp_pre_q90_pheno = Float64[],
        alpha_emp_post_std_pheno = Float64[],
        alpha_emp_post_q10_pheno = Float64[],
        alpha_emp_post_q50_pheno = Float64[],
        alpha_emp_post_q90_pheno = Float64[],
        t_s = Float64[],
        D_i = Float64[],
        logD_i = Float64[],
        zeta_i = Float64[],
        c_i = Float64[],
        total_biomass = Float64[],
        log10_total_biomass = Float64[],
        min_rel_biomass = Float64[],
        ngenotypes = Int[],
    )

    function genotype_weighted_lambda(sdf::SubDataFrame)
        total_biomass = sum(sdf.abundance)
        if total_biomass <= 0.0 || Int(sdf.C_old[1]) <= 0
            return NaN
        end
        resource = Int(sdf.C_old[1])
        weights = sdf.abundance ./ total_biomass
        lambda_values = [
            grate_from_allocation(parse_phi_string(String(phi_string)).phi[resource, resource], PHYS_REF)
            for phi_string in sdf.phi
        ]
        return sum(weights .* lambda_values)
    end

    function first_float_or_nan(sdf::SubDataFrame, col::Symbol)
        return col in propertynames(sdf) ? Float64(sdf[1, col]) : NaN
    end

    for sdf in groupby(raw, :cycle)
        total_biomass = sum(sdf.abundance)
        weights = total_biomass > 0.0 ? sdf.abundance ./ total_biomass : fill(0.0, nrow(sdf))
        mean_sigma_f = sum(weights .* sdf.sigma_f)
        mean_sigma_q = sum(weights .* sdf.sigma_q)
        fallback_lambda = NaN
        mean_lambda_pre = if :mean_lambda_pre_pheno in propertynames(sdf)
            Float64(sdf.mean_lambda_pre_pheno[1])
        else
            fallback_lambda = genotype_weighted_lambda(sdf)
            fallback_lambda
        end
        mean_lambda_post = if :mean_lambda_post_pheno in propertynames(sdf)
            Float64(sdf.mean_lambda_post_pheno[1])
        else
            isnan(fallback_lambda) ? genotype_weighted_lambda(sdf) : fallback_lambda
        end
        alpha_emp_pre = if :alpha_emp_pre in propertynames(sdf)
            Float64(sdf.alpha_emp_pre[1])
        else
            mean_lambda_pre * PHYS_REF.τ_0
        end
        alpha_emp_post = if :alpha_emp_post in propertynames(sdf)
            Float64(sdf.alpha_emp_post[1])
        else
            mean_lambda_post * PHYS_REF.τ_0
        end
        alpha_emp_pre_std_pheno = first_float_or_nan(sdf, :alpha_emp_pre_std_pheno)
        alpha_emp_pre_q10_pheno = first_float_or_nan(sdf, :alpha_emp_pre_q10_pheno)
        alpha_emp_pre_q50_pheno = first_float_or_nan(sdf, :alpha_emp_pre_q50_pheno)
        alpha_emp_pre_q90_pheno = first_float_or_nan(sdf, :alpha_emp_pre_q90_pheno)
        alpha_emp_post_std_pheno = first_float_or_nan(sdf, :alpha_emp_post_std_pheno)
        alpha_emp_post_q10_pheno = first_float_or_nan(sdf, :alpha_emp_post_q10_pheno)
        alpha_emp_post_q50_pheno = first_float_or_nan(sdf, :alpha_emp_post_q50_pheno)
        alpha_emp_post_q90_pheno = first_float_or_nan(sdf, :alpha_emp_post_q90_pheno)
        dominant_idx = argmax(sdf.abundance)
        D_i = sdf.D_i[1]
        logD_i = D_i > 0.0 ? log(D_i) : NaN
        zeta_i = D_i > 0.0 ? (logD_i / LOGD_MEAN) - 1.0 : NaN

        push!(rows, (
            Int(sdf.cycle[1]),
            sdf.mean_f_pop[1],
            sdf.std_f_pop[1],
            mean_sigma_f,
            weighted_quantile(collect(sdf.sigma_f), collect(sdf.abundance), 0.10),
            weighted_quantile(collect(sdf.sigma_f), collect(sdf.abundance), 0.50),
            weighted_quantile(collect(sdf.sigma_f), collect(sdf.abundance), 0.90),
            maximum(sdf.sigma_f),
            sdf.sigma_f[dominant_idx],
            total_biomass > 0.0 ? sdf.abundance[dominant_idx] / total_biomass : NaN,
            mean_sigma_q,
            mean_lambda_pre,
            mean_lambda_post,
            alpha_emp_pre,
            alpha_emp_post,
            alpha_emp_pre_std_pheno,
            alpha_emp_pre_q10_pheno,
            alpha_emp_pre_q50_pheno,
            alpha_emp_pre_q90_pheno,
            alpha_emp_post_std_pheno,
            alpha_emp_post_q10_pheno,
            alpha_emp_post_q50_pheno,
            alpha_emp_post_q90_pheno,
            sdf.t_s[1],
            D_i,
            logD_i,
            zeta_i,
            sdf.c_i[1],
            total_biomass,
            log10(total_biomass + BIOMASS_FLOOR),
            total_biomass > 0.0 ? minimum(sdf.abundance ./ total_biomass) : NaN,
            nrow(sdf),
        ))
    end

    sort!(rows, :cycle)
    return rows
end

function clean_raw_rows(raw::DataFrame, raw_path::String)
    required = [
        :cycle,
        :C_old,
        :c_i,
        :D_i,
        :t_s,
        :abundance,
        :sigma_f,
        :sigma_q,
        :mean_f_pop,
        :std_f_pop,
        :mu_z,
        :sigma_z,
        :phi,
    ]
    n_before = nrow(raw)
    dropmissing!(raw, required; disallowmissing = true)
    n_dropped = n_before - nrow(raw)
    if n_dropped > 0
        println("Dropped $n_dropped incomplete raw rows from $raw_path before aggregation.")
    end
    return raw
end

function summarize_trace(trace::DataFrame, sigma_zeta::Float64, sigma_c::Float64, initial_f::Float64, theory_f::Float64, sigma_crit::Float64, sigma_f_maximum::Float64, seed_share::Float64, raw_filename::String, trace_filename::String, raw_sources::String, final_state_filename::String, total_target_cycles::Int, segment_stats::SegmentStats)
    body = trace[trace.cycle .> 0, :]
    tail = body[body.cycle .>= TAIL_START, :]
    if nrow(tail) == 0
        tail = body
    end

    return (
        sigma_zeta = sigma_zeta,
        sigma_c = sigma_c,
        R = R_REF,
        initial_f = initial_f,
        initial_sigma_f = INIT_SIGMA_F,
        initial_sigma_q = INIT_SIGMA_Q,
        theory_f = theory_f,
        sigma_crit = sigma_crit,
        sigma_f_max = sigma_f_maximum,
        final_cycle = nrow(trace) > 0 ? trace.cycle[end] : 0,
        completion_fraction = nrow(trace) > 0 ? trace.cycle[end] / total_target_cycles : 0.0,
        final_mean_f = nrow(body) > 0 ? body.mean_f_pop[end] : NaN,
        final_mean_sigma_f = nrow(body) > 0 ? body.mean_sigma_f[end] : NaN,
        final_mean_sigma_q = nrow(body) > 0 ? body.mean_sigma_q[end] : NaN,
        final_q50_sigma_f = nrow(body) > 0 ? body.q50_sigma_f[end] : NaN,
        final_ngenotypes = nrow(body) > 0 ? body.ngenotypes[end] : 0,
        final_log10_total_biomass = nrow(body) > 0 ? body.log10_total_biomass[end] : NaN,
        tail_mean_f = nrow(tail) > 0 ? mean(tail.mean_f_pop) : NaN,
        tail_std_f = nrow(tail) > 1 ? std(tail.mean_f_pop) : 0.0,
        tail_mean_sigma_f = nrow(tail) > 0 ? mean(tail.mean_sigma_f) : NaN,
        tail_std_sigma_f = nrow(tail) > 1 ? std(tail.mean_sigma_f) : 0.0,
        tail_mean_sigma_q = nrow(tail) > 0 ? mean(tail.mean_sigma_q) : NaN,
        tail_std_sigma_q = nrow(tail) > 1 ? std(tail.mean_sigma_q) : 0.0,
        tail_mean_lambda_pre_pheno = nrow(tail) > 0 && hasproperty(tail, :mean_lambda_pre_pheno) ? mean(tail.mean_lambda_pre_pheno) : NaN,
        tail_mean_lambda_post_pheno = nrow(tail) > 0 && hasproperty(tail, :mean_lambda_post_pheno) ? mean(tail.mean_lambda_post_pheno) : NaN,
        tail_mean_alpha_emp_pre = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_pre) ? mean(tail.alpha_emp_pre) : NaN,
        tail_mean_alpha_emp_post = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_post) ? mean(tail.alpha_emp_post) : NaN,
        tail_mean_alpha_emp_pre_std_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_pre_std_pheno) ? mean(tail.alpha_emp_pre_std_pheno) : NaN,
        tail_mean_alpha_emp_pre_q10_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_pre_q10_pheno) ? mean(tail.alpha_emp_pre_q10_pheno) : NaN,
        tail_mean_alpha_emp_pre_q50_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_pre_q50_pheno) ? mean(tail.alpha_emp_pre_q50_pheno) : NaN,
        tail_mean_alpha_emp_pre_q90_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_pre_q90_pheno) ? mean(tail.alpha_emp_pre_q90_pheno) : NaN,
        tail_mean_alpha_emp_post_std_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_post_std_pheno) ? mean(tail.alpha_emp_post_std_pheno) : NaN,
        tail_mean_alpha_emp_post_q10_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_post_q10_pheno) ? mean(tail.alpha_emp_post_q10_pheno) : NaN,
        tail_mean_alpha_emp_post_q50_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_post_q50_pheno) ? mean(tail.alpha_emp_post_q50_pheno) : NaN,
        tail_mean_alpha_emp_post_q90_pheno = nrow(tail) > 0 && hasproperty(tail, :alpha_emp_post_q90_pheno) ? mean(tail.alpha_emp_post_q90_pheno) : NaN,
        tail_mean_q50_sigma_f = nrow(tail) > 0 ? mean(tail.q50_sigma_f) : NaN,
        tail_mean_ngenotypes = nrow(tail) > 0 ? mean(tail.ngenotypes) : NaN,
        tail_std_ngenotypes = nrow(tail) > 1 ? std(tail.ngenotypes) : 0.0,
        max_ngenotypes = nrow(body) > 0 ? maximum(body.ngenotypes) : 0,
        final_min_rel_biomass = nrow(body) > 0 && hasproperty(body, :min_rel_biomass) ? body.min_rel_biomass[end] : NaN,
        tail_mean_min_rel_biomass = nrow(tail) > 0 && hasproperty(tail, :min_rel_biomass) ? mean(tail.min_rel_biomass) : NaN,
        cap_active_fraction = segment_stats.cycles_observed > 0 ? segment_stats.cap_active_cycles / segment_stats.cycles_observed : NaN,
        mutants_introduced = segment_stats.mutants_introduced,
        mutants_kept_ge1_cycle = count(>=(1), values(segment_stats.mutant_lifetimes)),
        mutants_kept_ge100_cycles = count(>=(100), values(segment_stats.mutant_lifetimes)),
        seed_biomass_mean = isempty(segment_stats.seed_biomasses) ? NaN : mean(segment_stats.seed_biomasses),
        seed_biomass_min = isempty(segment_stats.seed_biomasses) ? NaN : minimum(segment_stats.seed_biomasses),
        seed_biomass_max = isempty(segment_stats.seed_biomasses) ? NaN : maximum(segment_stats.seed_biomasses),
        seed_rel_biomass_mean = isempty(segment_stats.seed_rel_biomasses) ? seed_share : mean(segment_stats.seed_rel_biomasses),
        seed_rel_biomass_min = isempty(segment_stats.seed_rel_biomasses) ? seed_share : minimum(segment_stats.seed_rel_biomasses),
        seed_rel_biomass_max = isempty(segment_stats.seed_rel_biomasses) ? seed_share : maximum(segment_stats.seed_rel_biomasses),
        min_log10_total_biomass = nrow(body) > 0 ? minimum(body.log10_total_biomass) : NaN,
        mean_tail_t_s = nrow(tail) > 0 ? mean(tail.t_s) : NaN,
        std_tail_t_s = nrow(tail) > 1 ? std(tail.t_s) : 0.0,
        empirical_sigma_zeta = nrow(body) > 1 ? std(skipmissing(body.zeta_i)) : 0.0,
        seed_rel_abundance = seed_share,
        raw_filename = raw_filename,
        trace_filename = trace_filename,
        raw_sources = raw_sources,
        final_state_filename = final_state_filename,
    )
end

function write_metadata(initial_f::Float64, theory_f::Float64, sigma_crit::Float64, sigma_f_maximum::Float64, seed_share::Float64)
    note = EXTINCTION_MODE == "relative" ?
        "Relative pruning is used by default to control strain proliferation. New mutants are seeded above the pruning floor, so pruning removes only biomass-negligible strains, not fresh invasions." :
        "Absolute pruning is active; compare carefully against the relative-threshold default because absolute pruning can reintroduce scale-dependent artifacts."

    rows = DataFrame(
        key = [
            "fast_mode",
            "outdir",
            "random_seed",
            "phys_lambda_m",
            "phys_lambda_s",
            "phys_tau0",
            "phys_lag_type",
            "R",
            "transition_mode",
            "transition_rho",
            "transition_matrix",
            "resume_mode",
            "resume_from",
            "dist_type",
            "logd_mean",
            "d_value",
            "sigma_zeta_values",
            "env_pairs_sigmaD_sigmaC",
            "c0_ref",
            "sigma_c_values",
            "distr_c0",
            "ncycles",
            "print_step",
            "status_every",
            "inv_time",
            "npheno",
            "inv_type",
            "sigma_m_phi",
            "sigma_m_sf",
            "sigma_m_sq",
            "mutation_axis_mode",
            "mutation_axis_f_prob",
            "init_f",
            "init_sigma_f",
            "init_sigma_q",
            "tail_start",
            "extinction_mode",
            "l_thr",
            "max_lineages",
            "seed_mode",
            "seed_rel",
            "seed_log10",
            "seed_rel_abundance",
            "theory_f",
            "sigma_crit",
            "sigma_f_max",
            "successional",
            "succ_eps",
            "succ_stall",
            "succ_k",
            "note",
        ],
        value = [
            string(FAST_MODE),
            OUTDIR_NAME,
            string(RANDOM_SEED),
            string(PHYS_REF.λ_m),
            string(PHYS_REF.λ_s),
            string(PHYS_REF.τ_0),
            PHYS_REF.lag_type,
            string(R_REF),
            TRANSITION_MODE,
            string(TRANSITION_RHO),
            join(vec(transpose(transition_matrix_for_mode(env_ref))), "_"),
            string(RESUME_MODE),
            RESUME_FROM_NAME,
            DIST_TYPE,
            string(LOGD_MEAN),
            string(D_VALUE),
            join(string.(SIGMA_ZETA_VALUES), ","),
            join(["$(p[1]):$(p[2])" for p in ENV_PAIRS], ";"),
            string(C0_REF),
            join(string.([p[2] for p in ENV_PAIRS]), ","),
            DISTR_C0,
            string(NCYCLES),
            string(PRINT_STEP),
            string(STATUS_EVERY),
            string(INV_TIME),
            string(NPHENO),
            INV_TYPE,
            string(SIGMA_M_PHI),
            string(SIGMA_M_SF),
            string(SIGMA_M_SQ),
            MUTATION_AXIS_MODE,
            string(MUTATION_AXIS_F_PROB),
            string(initial_f),
            string(INIT_SIGMA_F),
            string(INIT_SIGMA_Q),
            string(TAIL_START),
            EXTINCTION_MODE,
            string(L_THR),
            string(MAX_LINEAGES),
            SEED_MODE,
            string(SEED_REL),
            string(SEED_LOG10),
            string(seed_share),
            string(theory_f),
            string(sigma_crit),
            string(sigma_f_maximum),
            string(SUCCESSIONAL),
            string(SUCC_EPS),
            string(SUCC_STALL),
            string(SUCC_K),
            note,
        ],
    )
    CSV.write(joinpath(OUTDIR, "metadata.csv"), rows)
end

function write_manifest(initial_f::Float64, theory_f::Float64, sigma_crit::Float64, sigma_f_maximum::Float64, seed_share::Float64)
    rows = DataFrame(
        script = ["scripts/simulate_evolution.jl"],
        outdir = [OUTDIR_NAME],
        random_seed = [RANDOM_SEED],
        R = [R_REF],
        tau0 = [PHYS_REF.τ_0],
        lag_type = [PHYS_REF.lag_type],
        transition_mode = [TRANSITION_MODE],
        transition_rho = [TRANSITION_RHO],
        env_pairs_sigmaD_sigmaC = [join(["$(p[1]):$(p[2])" for p in ENV_PAIRS], ";")],
        ncycles = [NCYCLES],
        tail_start = [TAIL_START],
        npheno = [NPHENO],
        inv_type = [INV_TYPE],
        init_f = [initial_f],
        init_sigma_f = [INIT_SIGMA_F],
        init_sigma_q = [INIT_SIGMA_Q],
        sigma_m_phi = [SIGMA_M_PHI],
        sigma_m_sf = [SIGMA_M_SF],
        sigma_m_sq = [SIGMA_M_SQ],
        extinction_mode = [EXTINCTION_MODE],
        l_thr = [L_THR],
        max_lineages = [MAX_LINEAGES],
        seed_mode = [SEED_MODE],
        seed_rel = [SEED_REL],
        seed_log10 = [SEED_LOG10],
        seed_rel_abundance = [seed_share],
        theory_f = [theory_f],
        sigma_crit = [sigma_crit],
        sigma_f_max = [sigma_f_maximum],
        lambda_tau_coordinate = [
            "Use tail_mean_alpha_emp_post = tail_mean_lambda_post_pheno * phys_tau0; phenotype-level tail quantiles are tail_mean_alpha_emp_post_q10/q50/q90_pheno. Do not use theoretical lambda*tau0 for paper plots.",
        ],
    )
    CSV.write(joinpath(OUTDIR, "manifest.csv"), rows)
end

println("Running Stage 36 with R=$(R_REF), transition_mode=$(TRANSITION_MODE), transition_rho=$(TRANSITION_RHO), inv_type=$(INV_TYPE), logD=$(LOGD_MEAN), env_pairs=$(ENV_PAIRS), init_sigma_f=$(INIT_SIGMA_F), init_sigma_q=$(INIT_SIGMA_Q), sigma_m_phi=$(SIGMA_M_PHI), sigma_m_sf=$(SIGMA_M_SF), sigma_m_sq=$(SIGMA_M_SQ), mutation_axis_mode=$(MUTATION_AXIS_MODE), mutation_axis_f_prob=$(MUTATION_AXIS_F_PROB), extinction_mode=$(EXTINCTION_MODE), l_thr=$(L_THR), max_lineages=$(MAX_LINEAGES), seed_mode=$(SEED_MODE), seed_rel=$(SEED_REL), seed_log10=$(SEED_LOG10), random_seed=$(RANDOM_SEED), resume_mode=$(RESUME_MODE)")

env_ref = make_env(ENV_PAIRS[1][1], ENV_PAIRS[1][2])
theory_f = optimal_preallocation(PHYS_REF, env_ref)
initial_f = isfinite(INIT_F_OVERRIDE) ? INIT_F_OVERRIDE : theory_f
sigma_crit = R_REF == 2 ? calculate_theoretical_threshold_analytic_code_like(PHYS_REF, env_ref) : NaN
sigma_f_maximum = EvoPhenotypes.Evolution.sigma_f_max(theory_f)
seed_share = SEED_MODE == "relative" ? SEED_REL / (1.0 + SEED_REL) : 10.0^SEED_LOG10 / stat_totalbiomas(env_ref)

write_metadata(initial_f, theory_f, sigma_crit, sigma_f_maximum, seed_share)
write_manifest(initial_f, theory_f, sigma_crit, sigma_f_maximum, seed_share)

summary_rows = DataFrame(
    sigma_zeta = Float64[],
    sigma_c = Float64[],
    R = Int[],
    initial_f = Float64[],
    initial_sigma_f = Float64[],
    initial_sigma_q = Float64[],
    theory_f = Float64[],
    sigma_crit = Float64[],
    sigma_f_max = Float64[],
    final_cycle = Int[],
    completion_fraction = Float64[],
    final_mean_f = Float64[],
    final_mean_sigma_f = Float64[],
    final_mean_sigma_q = Float64[],
    final_q50_sigma_f = Float64[],
    final_ngenotypes = Int[],
    final_log10_total_biomass = Float64[],
    tail_mean_f = Float64[],
    tail_std_f = Float64[],
    tail_mean_sigma_f = Float64[],
    tail_std_sigma_f = Float64[],
    tail_mean_sigma_q = Float64[],
    tail_std_sigma_q = Float64[],
    tail_mean_lambda_pre_pheno = Float64[],
    tail_mean_lambda_post_pheno = Float64[],
    tail_mean_alpha_emp_pre = Float64[],
    tail_mean_alpha_emp_post = Float64[],
    tail_mean_alpha_emp_pre_std_pheno = Float64[],
    tail_mean_alpha_emp_pre_q10_pheno = Float64[],
    tail_mean_alpha_emp_pre_q50_pheno = Float64[],
    tail_mean_alpha_emp_pre_q90_pheno = Float64[],
    tail_mean_alpha_emp_post_std_pheno = Float64[],
    tail_mean_alpha_emp_post_q10_pheno = Float64[],
    tail_mean_alpha_emp_post_q50_pheno = Float64[],
    tail_mean_alpha_emp_post_q90_pheno = Float64[],
    tail_mean_q50_sigma_f = Float64[],
    tail_mean_ngenotypes = Float64[],
    tail_std_ngenotypes = Float64[],
    max_ngenotypes = Int[],
    final_min_rel_biomass = Float64[],
    tail_mean_min_rel_biomass = Float64[],
    cap_active_fraction = Float64[],
    mutants_introduced = Int[],
    mutants_kept_ge1_cycle = Int[],
    mutants_kept_ge100_cycles = Int[],
    seed_biomass_mean = Float64[],
    seed_biomass_min = Float64[],
    seed_biomass_max = Float64[],
    seed_rel_biomass_mean = Float64[],
    seed_rel_biomass_min = Float64[],
    seed_rel_biomass_max = Float64[],
    min_log10_total_biomass = Float64[],
    mean_tail_t_s = Float64[],
    std_tail_t_s = Float64[],
    empirical_sigma_zeta = Float64[],
    seed_rel_abundance = Float64[],
    raw_filename = String[],
    trace_filename = String[],
    raw_sources = String[],
    final_state_filename = String[],
)

function env_suffix(sigma_zeta::Float64, sigma_c::Float64)
    suffix = slug(sigma_zeta; digits = 3)
    if sigma_c > 0.0
        suffix *= "_sigmac_$(slug(sigma_c; digits = 3))"
    end
    return suffix
end

for (sigma_zeta, sigma_c) in ENV_PAIRS
    println("Stage 36: sigma_zeta=$(sigma_zeta), sigma_c=$(sigma_c)")
    p_env = make_env(sigma_zeta, sigma_c)
    p_evo = make_sigma_only_evo(initial_f)

    suffix = env_suffix(sigma_zeta, sigma_c)
    raw_filename = RESUME_MODE ? "resume_raw_sigmazeta_$(suffix).csv" : "raw_sigmazeta_$(suffix).csv"
    trace_filename = "trace_sigmazeta_$(suffix).csv"
    final_state_filename = "final_state_sigmazeta_$(suffix).csv"
    raw_path = joinpath(OUTDIR, raw_filename)
    trace_path = joinpath(OUTDIR, trace_filename)
    final_state_path = joinpath(OUTDIR, final_state_filename)

    cycle_offset = 0
    total_target_cycles = NCYCLES
    raw_sources = raw_path

    if RESUME_MODE
        previous_trace_path = joinpath(RESUME_OUTDIR, trace_filename)
        previous_summary = CSV.read(joinpath(RESUME_OUTDIR, "sigmaonly_dynamics_summary.csv"), DataFrame)
        if :sigma_c in propertynames(previous_summary)
            match_idx = findfirst(
                isapprox.(previous_summary.sigma_zeta, sigma_zeta; atol = 1e-10) .&
                isapprox.(previous_summary.sigma_c, sigma_c; atol = 1e-10),
            )
        else
            match_idx = findfirst(isapprox.(previous_summary.sigma_zeta, sigma_zeta; atol = 1e-10))
        end
        prev_row = previous_summary[match_idx, :]
        previous_final_state_path = joinpath(RESUME_OUTDIR, final_state_filename)
        cycle_offset, genotypes0, biomass0, C_old0 = load_final_state(previous_final_state_path)
        total_target_cycles = cycle_offset + NCYCLES
        previous_sources = hasproperty(prev_row, :raw_sources) ? String(prev_row.raw_sources) : joinpath(RESUME_OUTDIR, String(prev_row.raw_filename))
        raw_sources = raw_sources_string(previous_sources, raw_path)

        final_cycle, final_genotypes, final_biomass, final_C_old, segment_stats = stage36_run_segment(
            PHYS_REF,
            p_env,
            p_evo,
            raw_path;
            initial_genotypes = genotypes0,
            initial_biomass = biomass0,
            initial_C_old = C_old0,
            cycle_offset = cycle_offset,
        )
        save_final_state(final_cycle, final_C_old, final_genotypes, final_biomass, final_state_path)

        old_trace = CSV.read(previous_trace_path, DataFrame)
        new_raw = CSV.read(raw_path, DataFrame)
        new_raw = clean_raw_rows(new_raw, raw_path)
        new_trace = aggregate_trace(new_raw)
        trace = vcat(old_trace, new_trace; cols = :union)  # older traces lack newer diagnostic columns
        sort!(trace, :cycle)
        CSV.write(trace_path, trace)
    else
        final_cycle, final_genotypes, final_biomass, final_C_old, segment_stats = stage36_run_segment(PHYS_REF, p_env, p_evo, raw_path)
        save_final_state(final_cycle, final_C_old, final_genotypes, final_biomass, final_state_path)

        raw = CSV.read(raw_path, DataFrame)
        raw = clean_raw_rows(raw, raw_path)
        trace = aggregate_trace(raw)
        CSV.write(trace_path, trace)
    end

    push!(summary_rows, summarize_trace(trace, sigma_zeta, sigma_c, initial_f, theory_f, sigma_crit, sigma_f_maximum, seed_share, raw_filename, trace_filename, raw_sources, final_state_filename, total_target_cycles, segment_stats))
end

sort!(summary_rows, [:sigma_zeta, :sigma_c])
CSV.write(joinpath(OUTDIR, "sigmaonly_dynamics_summary.csv"), summary_rows)

println("Stage 36 outputs written to $(OUTDIR)")
