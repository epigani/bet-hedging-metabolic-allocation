using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Dates, Printf, Random, Statistics

include("common.jl")

const MODE = lowercase(strip(get(ENV, "MANYR_INV_MODE", "full")))
const SHARD_COUNT = parse_int_env("MANYR_INV_SHARD_COUNT", 1)
const SHARD_INDEX = parse_int_env("MANYR_INV_SHARD_INDEX", 1)
const SHARD_SUFFIX = SHARD_COUNT > 1 ? "_shard$(lpad(string(SHARD_INDEX), 2, '0'))of$(lpad(string(SHARD_COUNT), 2, '0'))" : ""
const OUTDIR_NAME = get(ENV, "MANYR_INV_OUTDIR", "manyR_symmetric_invasibility$(SHARD_SUFFIX)")
const OUTDIR = datadir("sims", OUTDIR_NAME)
mkpath(OUTDIR)

const RUNS_PATH = joinpath(OUTDIR, "invasibility_runs.csv")
const AGG_PATH = joinpath(OUTDIR, "invasibility_aggregated.csv")
const TRACE_PATH = joinpath(OUTDIR, "invasibility_trace_samples.csv")
const MANIFEST_PATH = joinpath(OUTDIR, "manifest.csv")
const METADATA_PATH = joinpath(OUTDIR, "metadata.csv")

const RESUME = get(ENV, "MANYR_INV_RESUME", "1") == "1"
const SAVE_TRACE = get(ENV, "MANYR_INV_SAVE_TRACE", MODE == "smoke" ? "1" : "0") == "1"
const MUTANT_AXIS = lowercase(strip(get(ENV, "MANYR_INV_MUTANT_AXIS", "sigma_f")))
MUTANT_AXIS in ("sigma_f", "sigma_q", "sigma_f_sigma_q", "both") ||
    error("MANYR_INV_MUTANT_AXIS must be sigma_f, sigma_q, sigma_f_sigma_q, or both.")

const LOGD_MEAN = parse_float_env("MANYR_INV_LOGD_MEAN", 1.9459101490553132)
const C0_REF = parse_float_env("MANYR_INV_C0_REF", 1.0e12)
const DIST_TYPE = get(ENV, "MANYR_INV_PHENO_DIST", "beta")
const BASE_SEED = parse_int_env("MANYR_INV_BASE_SEED", 20260518)
const PHYS_LAMBDA_M = parse_float_env("MANYR_INV_PHYS_LAMBDA_M", 2.85)
const PHYS_LAMBDA_S = parse_float_env("MANYR_INV_PHYS_LAMBDA_S", 1.1)
const PHYS_TAU0 = parse_float_env("MANYR_INV_PHYS_TAU0", 1.0)

function parse_int_list_env(name::String, default::Vector{Int})
    if !haskey(ENV, name)
        return default
    end
    stripped = strip(ENV[name])
    isempty(stripped) && return default
    return [parse(Int, strip(x)) for x in split(stripped, ",") if !isempty(strip(x))]
end

const R_VALUES = parse_int_list_env("MANYR_INV_R_VALUES", [3])
const LAG_TYPES = parse_string_list_env("MANYR_INV_LAG_TYPES", ["carbon"])
const SIGMA_ZETA_VALUES_ENV = strip(get(ENV, "MANYR_INV_SIGMA_ZETA_VALUES", ""))
const SIGMA_ZETA_OFFSETS = parse_float_list_env("MANYR_INV_SIGMA_ZETA_OFFSETS", [-0.25, -0.1, 0.0, 0.1, 0.25])
const SIGMA_F_MUTANT_VALUES = parse_float_list_env("MANYR_INV_SIGMA_F_MUTANT_VALUES", [0.004])
const SIGMA_Q_MUTANT_VALUES = parse_float_list_env("MANYR_INV_SIGMA_Q_MUTANT_VALUES", [0.03, 0.1])
const SIGMA_F_RESIDENT = parse_float_env("MANYR_INV_SIGMA_F_RESIDENT", 0.0)
const SIGMA_Q_RESIDENT = parse_float_env("MANYR_INV_SIGMA_Q_RESIDENT", 0.0)
const SIGMA_F_RESIDENT_VALUES = parse_float_list_env("MANYR_INV_SIGMA_F_RESIDENT_VALUES", [SIGMA_F_RESIDENT])
const SIGMA_Q_RESIDENT_VALUES = parse_float_list_env("MANYR_INV_SIGMA_Q_RESIDENT_VALUES", [SIGMA_Q_RESIDENT])
const MATCH_RESIDENT_SIGMA_F = get(ENV, "MANYR_INV_MATCH_RESIDENT_SIGMA_F", "0") == "1"
const MATCH_RESIDENT_SIGMA_Q = get(ENV, "MANYR_INV_MATCH_RESIDENT_SIGMA_Q", "0") == "1"
const SIGMA_F_MUTANT_FIXED = parse_float_env("MANYR_INV_SIGMA_F_MUTANT_FIXED", 0.0)
const SIGMA_Q_MUTANT_FIXED = parse_float_env("MANYR_INV_SIGMA_Q_MUTANT_FIXED", 0.0)

const N_REPS = parse_int_env("MANYR_INV_REPS", MODE == "smoke" ? 1 : 10)
const REP_START = parse_int_env("MANYR_INV_REP_START", 1)
const NPHENO = parse_int_env("MANYR_INV_NPHENO", MODE == "smoke" ? 9 : 101)
const INITIAL_MUTANT_FRACTION = parse_float_env("MANYR_INV_INITIAL_MUTANT_FRACTION", 1.0e-7)
const NCYCLES_MAX = parse_int_env("MANYR_INV_NCYCLES_MAX", MODE == "smoke" ? 20 : 60000)
const MIN_CYCLES = parse_int_env("MANYR_INV_MIN_CYCLES", MODE == "smoke" ? 5 : 5000)
const STOP_DELTA_LOGRATIO = parse_float_env("MANYR_INV_STOP_DELTA_LOGRATIO", 6.0)
const STOP_WINDOW = parse_int_env("MANYR_INV_STOP_WINDOW", MODE == "smoke" ? 5 : 750)
const STOP_CHECK_EVERY = parse_int_env("MANYR_INV_STOP_CHECK_EVERY", MODE == "smoke" ? 1 : 50)
const TAIL_WINDOW = parse_int_env("MANYR_INV_TAIL_WINDOW", MODE == "smoke" ? 5 : 2500)
const WEAK_WIN_DELTA = parse_float_env("MANYR_INV_WEAK_WIN_DELTA", 1.0)
const TRACE_STEP = parse_int_env("MANYR_INV_TRACE_STEP", MODE == "smoke" ? 1 : 1000)
const BIOMASS_FLOOR = 1.0e-300

safe_std(x) = length(x) > 1 ? std(x) : 0.0
key_float(x::Float64) = round(x; digits = 10)
run_key(R::Int, lag_type::AbstractString, sigma_zeta::Float64, sigma_f_resident::Float64, sigma_q_resident::Float64, sigma_f_mutant::Float64, sigma_q_mutant::Float64, rep::Int) =
    (R, String(lag_type), key_float(sigma_zeta), key_float(sigma_f_resident), key_float(sigma_q_resident), key_float(sigma_f_mutant), key_float(sigma_q_mutant), rep)
run_slug(R::Int, lag_type::AbstractString, sigma_zeta::Float64, sigma_f_resident::Float64, sigma_q_resident::Float64, sigma_f_mutant::Float64, sigma_q_mutant::Float64, rep::Int) =
    "M$(R)__$(lag_type)__sz_$(slug(sigma_zeta; digits = 3))__rsf_$(slug(sigma_f_resident; digits = 6))__rsq_$(slug(sigma_q_resident; digits = 6))__msf_$(slug(sigma_f_mutant; digits = 6))__msq_$(slug(sigma_q_mutant; digits = 6))__rep_$(rep)"

function phys(lag_type::AbstractString)
    return PhysioPars(λ_m = PHYS_LAMBDA_M, λ_s = PHYS_LAMBDA_S, τ_0 = PHYS_TAU0, lag_type = String(lag_type))
end

function sigma_crit_symmetric(p_phys::PhysioPars, R::Int, logD_mean::Float64)
    δ = logD_mean
    if p_phys.lag_type == "carbon"
        return sqrt(1.0 / δ + 1.0 / (p_phys.λ_s * p_phys.τ_0))
    elseif p_phys.lag_type == "gluco"
        denom = sqrt((R - 1) * (p_phys.λ_m - p_phys.λ_s) * p_phys.λ_s * p_phys.τ_0)
        return sqrt((2.0 / δ) * (1.0 + sqrt(δ * p_phys.λ_m) / denom))
    end
    error("Invalid lag_type=$(p_phys.lag_type)")
end

function make_env(R::Int, sigma_zeta::Float64)
    return make_noise_env(R = R, D = exp(LOGD_MEAN), sigma_zeta = sigma_zeta, c_0 = C0_REF, distr_D = "gamma_logD")
end

function build_phi(R::Int, f::Float64)
    φ = zeros(Float64, R, R)
    for col in 1:R, row in 1:R
        φ[row, col] = row == col ? f : (1.0 - f) / (R - 1)
    end
    return AllocationMatrix(φ)
end

function make_genotype(id::Int, R::Int, f::Float64, sigma_f::Float64, sigma_q::Float64)
    phi = EvoPhenotypes.Evolution.project_mean_allocation_to_feasible_sigma(build_phi(R, f), sigma_f, DIST_TYPE)
    return Genotype(id, phi, sigma_f, sigma_q)
end

function make_sampling_pars()
    return EvoSimPars(
        Ncycles = 1,
        S_0 = 2,
        inv_time = Inf,
        inv_type = "mutation_cf_fixedq",
        sigma_m_phi = 0.0,
        sigma_m_sf = 0.0,
        sigma_m_sq = 0.0,
        l_n0 = -5.0,
        l_thr = -300.0,
        print_step = 1,
        print_only_final = true,
        fixed_time_invasion = false,
        init_alloc = 0.5,
        init_biomass_mode = "equal",
        n_cells_per_unit = -1.0,
        sigma_pheno_init = 0.0,
        n_pheno_per_strain = NPHENO,
        pheno_dist = DIST_TYPE,
        extinction_mode = "none",
    )
end

function sigma_zeta_values_for(p_phys::PhysioPars, R::Int)
    if !isempty(SIGMA_ZETA_VALUES_ENV)
        return parse_float_list_env("MANYR_INV_SIGMA_ZETA_VALUES", Float64[])
    end
    crit = sigma_crit_symmetric(p_phys, R, LOGD_MEAN)
    return sort(unique(round.(filter(x -> x > 0.0, crit .+ SIGMA_ZETA_OFFSETS); digits = 6)))
end

function mutant_values()
    if MUTANT_AXIS == "sigma_f"
        return [(sf, SIGMA_Q_MUTANT_FIXED) for sf in SIGMA_F_MUTANT_VALUES]
    elseif MUTANT_AXIS in ("sigma_f_sigma_q", "both")
        return [(sf, sq) for sf in SIGMA_F_MUTANT_VALUES for sq in SIGMA_Q_MUTANT_VALUES]
    end
    return [(SIGMA_F_MUTANT_FIXED, sq) for sq in SIGMA_Q_MUTANT_VALUES]
end

function make_metadata()
    return DataFrame(
        key = [
            "mode", "outdir", "script", "resume", "save_trace", "mutant_axis",
            "R_values", "lag_types", "logd_mean", "d_value", "c0_ref", "dist_type",
            "phys_lambda_m", "phys_lambda_s", "phys_tau0",
            "sigma_zeta_values_env", "sigma_zeta_offsets", "sigma_f_resident", "sigma_q_resident", "sigma_f_resident_values", "sigma_q_resident_values", "match_resident_sigma_f", "match_resident_sigma_q",
            "sigma_f_mutant_values", "sigma_q_mutant_values", "sigma_f_mutant_fixed", "sigma_q_mutant_fixed",
            "n_reps", "rep_start", "npheno", "initial_mutant_fraction", "ncycles_max", "min_cycles",
            "stop_delta_logratio", "stop_window", "stop_check_every", "tail_window", "weak_win_delta",
            "trace_step", "base_seed", "shard_index", "shard_count", "note",
        ],
        value = [
            MODE, OUTDIR_NAME, "sim/manyR_symmetric_invasibility.jl", string(RESUME), string(SAVE_TRACE), MUTANT_AXIS,
            join(string.(R_VALUES), ","), join(LAG_TYPES, ","), string(LOGD_MEAN), string(exp(LOGD_MEAN)), string(C0_REF), DIST_TYPE,
            string(PHYS_LAMBDA_M), string(PHYS_LAMBDA_S), string(PHYS_TAU0),
            SIGMA_ZETA_VALUES_ENV, join(string.(SIGMA_ZETA_OFFSETS), ","), string(SIGMA_F_RESIDENT), string(SIGMA_Q_RESIDENT), join(string.(SIGMA_F_RESIDENT_VALUES), ","), join(string.(SIGMA_Q_RESIDENT_VALUES), ","), string(MATCH_RESIDENT_SIGMA_F), string(MATCH_RESIDENT_SIGMA_Q),
            join(string.(SIGMA_F_MUTANT_VALUES), ","), join(string.(SIGMA_Q_MUTANT_VALUES), ","), string(SIGMA_F_MUTANT_FIXED), string(SIGMA_Q_MUTANT_FIXED),
            string(N_REPS), string(REP_START), string(NPHENO), string(INITIAL_MUTANT_FRACTION), string(NCYCLES_MAX), string(MIN_CYCLES),
            string(STOP_DELTA_LOGRATIO), string(STOP_WINDOW), string(STOP_CHECK_EVERY), string(TAIL_WINDOW), string(WEAK_WIN_DELTA),
            string(TRACE_STEP), string(BASE_SEED), string(SHARD_INDEX), string(SHARD_COUNT),
            "Rare-mutant fixed-strategy invasibility in symmetric M-resource environments. If match_resident_sigma_f=true, each resident has the same sigma_f as the mutant in that grid cell. No mutation occurs during the assay.",
        ],
    )
end

function build_manifest()
    rows = DataFrame(
        run_id = String[], mode = String[], R = Int[], lag_type = String[],
        sigma_zeta = Float64[], sigma_zeta_crit_theory = Float64[],
        sigma_f_resident = Float64[], sigma_q_resident = Float64[],
        sigma_f_mutant = Float64[], sigma_q_mutant = Float64[],
        theory_f = Float64[], theory_growth = Float64[], alpha_ess = Float64[],
        phys_lambda_m = Float64[], phys_lambda_s = Float64[], phys_tau0 = Float64[],
        rep = Int[], global_index = Int[],
        run_seed = Int[], env_seed = Int[], pheno_seed = Int[],
        status = String[], started_at = String[], finished_at = String[],
        final_cycle = Int[], stopping_reason = String[],
    )

    global_index = 0
    for R in R_VALUES, lag_type in LAG_TYPES
        p_phys = phys(lag_type)
        p_env_det = make_env(R, 0.0)
        theory_f = optimal_preallocation(p_phys, p_env_det)
        theory_growth = grate_from_allocation(theory_f, p_phys)
        alpha_ess = theory_growth * p_phys.τ_0
        sigma_crit = sigma_crit_symmetric(p_phys, R, LOGD_MEAN)
        sigma_zeta_values = sigma_zeta_values_for(p_phys, R)
        for sigma_zeta in sigma_zeta_values, (sigma_f_mutant, sigma_q_mutant) in mutant_values()
            resident_sigma_f_values = MATCH_RESIDENT_SIGMA_F ? [sigma_f_mutant] : SIGMA_F_RESIDENT_VALUES
            resident_sigma_q_values = MATCH_RESIDENT_SIGMA_Q ? [sigma_q_mutant] : SIGMA_Q_RESIDENT_VALUES
            for sigma_f_resident in resident_sigma_f_values, sigma_q_resident in resident_sigma_q_values, rep in REP_START:(REP_START + N_REPS - 1)
            global_index += 1
            if mod(global_index - 1, SHARD_COUNT) != SHARD_INDEX - 1
                continue
            end
            lag_index = findfirst(==(lag_type), LAG_TYPES)
            r_index = findfirst(==(R), R_VALUES)
            sz_index = findfirst(x -> abs(x - sigma_zeta) <= 1e-8, sigma_zeta_values)
            mut_index = findfirst(==((sigma_f_mutant, sigma_q_mutant)), mutant_values())
            resf_index = findfirst(x -> abs(x - sigma_f_resident) <= 1e-8, resident_sigma_f_values)
            resq_index = findfirst(x -> abs(x - sigma_q_resident) <= 1e-8, resident_sigma_q_values)
            env_seed = BASE_SEED + 1_000_000 * r_index + 100_000 * lag_index + 1_000 * sz_index + rep
            pheno_seed = BASE_SEED + 5_000_000 + 1_000_000 * r_index + 100_000 * lag_index + 20_000 * resf_index + 2_000 * resq_index + 20 * mut_index + 10 * sz_index + rep
            push!(rows, (
                run_slug(R, lag_type, sigma_zeta, sigma_f_resident, sigma_q_resident, sigma_f_mutant, sigma_q_mutant, rep),
                MODE, R, lag_type, sigma_zeta, sigma_crit,
                sigma_f_resident, sigma_q_resident, sigma_f_mutant, sigma_q_mutant,
                theory_f, theory_growth, alpha_ess,
                p_phys.λ_m, p_phys.λ_s, p_phys.τ_0,
                rep, global_index, BASE_SEED + global_index, env_seed, pheno_seed,
                "planned", "", "", 0, "",
            ))
            end
        end
    end
    return rows
end

function completed_run_keys()
    if !(RESUME && isfile(RUNS_PATH))
        return Set{Tuple{Int, String, Float64, Float64, Float64, Int}}()
    end
    old = CSV.read(RUNS_PATH, DataFrame)
    return Set(
        run_key(
            Int(r.R), String(r.lag_type), Float64(r.sigma_zeta),
            Float64(r.sigma_f_resident), Float64(r.sigma_q_resident),
            Float64(r.sigma_f_mutant), Float64(r.sigma_q_mutant), Int(r.rep),
        )
        for r in eachrow(old)
    )
end

function append_csv(path::AbstractString, df::DataFrame)
    nrow(df) == 0 && return
    CSV.write(path, df; append = isfile(path), writeheader = !isfile(path))
end

function generate_environment_history(p_env::EnvPars, env_seed::Int)
    Random.seed!(env_seed)
    C_old = 1
    rows = DataFrame(cycle = Int[], C_old = Int[], C_new = Int[], D_i = Float64[], logD_i = Float64[], zeta_i = Float64[], c_i = Float64[])
    for d in 1:NCYCLES_MAX
        C_new = random_newcondition(C_old, p_env)
        D_i = draw_dilution(p_env)
        logD_i = log(D_i)
        push!(rows, (d, C_old, C_new, D_i, logD_i, logD_i / log(p_env.D) - 1.0, draw_concentration(p_env)))
        C_old = C_new
    end
    return rows
end

function should_stop(trace::DataFrame, cycle::Int)
    cycle < MIN_CYCLES && return ""
    cycle % STOP_CHECK_EVERY != 0 && return ""
    recent = trace[trace.cycle .>= max(1, cycle - STOP_WINDOW + 1), :]
    nrow(recent) < min(STOP_WINDOW, cycle) && return ""
    if minimum(recent.delta_logratio) > STOP_DELTA_LOGRATIO
        return "mutant_invasion_threshold"
    elseif maximum(recent.delta_logratio) < -STOP_DELTA_LOGRATIO
        return "resident_resistance_threshold"
    end
    return ""
end

function simulate_invasibility(p_phys::PhysioPars, p_env::EnvPars, resident::Genotype, mutant::Genotype, p_sample::EvoSimPars, env_history::DataFrame)
    biomass_total = stat_totalbiomas(p_env)
    b = [(1.0 - INITIAL_MUTANT_FRACTION) * biomass_total, INITIAL_MUTANT_FRACTION * biomass_total]
    genotypes = [resident, mutant]
    initial_logratio = log((b[2] + BIOMASS_FLOOR) / (b[1] + BIOMASS_FLOOR))
    stopping_reason = "max_cycles"
    rows = DataFrame(
        cycle = Int[], resident_b = Float64[], mutant_b = Float64[], total_b = Float64[],
        mutant_fraction = Float64[], logratio = Float64[], delta_logratio = Float64[],
        t_s = Float64[], D_i = Float64[], logD_i = Float64[], zeta_i = Float64[],
    )
    push!(rows, (0, b[1], b[2], sum(b), b[2] / sum(b), initial_logratio, 0.0, 0.0, NaN, NaN, NaN))

    for d in 1:NCYCLES_MAX
        env_row = env_history[d, :]
        C_old = Int(env_row.C_old)
        C_new = Int(env_row.C_new)
        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b, genotypes, p_sample)
        λ_vec = [grate_from_allocation(phi.phi[C_new, C_new], p_phys) for phi in phi_phenos]
        T_vec = [t_lag(phi.phi[C_new, C_old] / phi.phi[C_new, C_new], p_phys) for phi in phi_phenos]
        b_phenos_new, t_s = onecycle_dilution(λ_vec, T_vec, b_phenos, Float64(env_row.c_i), Float64(env_row.D_i), -1.0)
        b_next = aggregate_strains(b_phenos_new, strain_indices, length(genotypes))
        b_next, genotypes_next = remove_extinct(b_next, genotypes, p_sample.l_thr, p_sample.n_cells_per_unit, p_sample.extinction_mode)

        resident_b = 0.0
        mutant_b = 0.0
        for (biomass, genotype) in zip(b_next, genotypes_next)
            genotype.id == 1 && (resident_b = biomass)
            genotype.id == 2 && (mutant_b = biomass)
        end
        total_b = resident_b + mutant_b
        mutant_fraction = total_b > 0.0 ? mutant_b / total_b : NaN
        logratio = log((mutant_b + BIOMASS_FLOOR) / (resident_b + BIOMASS_FLOOR))
        push!(rows, (d, resident_b, mutant_b, total_b, mutant_fraction, logratio, logratio - initial_logratio, t_s, Float64(env_row.D_i), Float64(env_row.logD_i), Float64(env_row.zeta_i)))

        if !isfinite(total_b) || total_b <= 0.0
            stopping_reason = "numerical_failure"
            break
        end
        decision = should_stop(rows, d)
        if !isempty(decision)
            stopping_reason = decision
            break
        end
        b = b_next
        genotypes = genotypes_next
    end
    return rows, stopping_reason, initial_logratio
end

function classify_outcome(stopping_reason::String, tail::DataFrame)
    stopping_reason == "mutant_invasion_threshold" && return 1, "mutant"
    stopping_reason == "resident_resistance_threshold" && return -1, "resident"
    stopping_reason == "numerical_failure" && return 0, "numerical_failure"
    nrow(tail) == 0 && return 0, "unresolved"
    minimum(tail.delta_logratio) > WEAK_WIN_DELTA && return 1, "mutant_tail"
    maximum(tail.delta_logratio) < -WEAK_WIN_DELTA && return -1, "resident_tail"
    return 0, "unresolved"
end

function summarize_run(row, trace::DataFrame, stopping_reason::String, initial_logratio::Float64)
    body = trace[trace.cycle .> 0, :]
    final_cycle = maximum(trace.cycle)
    tail = body[body.cycle .>= max(1, final_cycle - TAIL_WINDOW + 1), :]
    winner_score, winner_label = classify_outcome(stopping_reason, tail)
    return (
        run_id = String(row.run_id), mode = MODE, R = Int(row.R), lag_type = String(row.lag_type),
        sigma_zeta = Float64(row.sigma_zeta), sigma_zeta_crit_theory = Float64(row.sigma_zeta_crit_theory),
        sigma_f_resident = Float64(row.sigma_f_resident), sigma_q_resident = Float64(row.sigma_q_resident),
        sigma_f_mutant = Float64(row.sigma_f_mutant), sigma_q_mutant = Float64(row.sigma_q_mutant),
        theory_f = Float64(row.theory_f), theory_growth = Float64(row.theory_growth), alpha_ess = Float64(row.alpha_ess),
        phys_lambda_m = Float64(row.phys_lambda_m), phys_lambda_s = Float64(row.phys_lambda_s),
        phys_tau0 = Float64(row.phys_tau0),
        rep = Int(row.rep), run_seed = Int(row.run_seed),
        env_seed = Int(row.env_seed), pheno_seed = Int(row.pheno_seed), npheno = NPHENO,
        initial_mutant_fraction = INITIAL_MUTANT_FRACTION, initial_logratio = initial_logratio,
        ncycles_max = NCYCLES_MAX, min_cycles = MIN_CYCLES, stop_delta_logratio = STOP_DELTA_LOGRATIO,
        stop_window = STOP_WINDOW, tail_window = TAIL_WINDOW, stopping_reason = stopping_reason,
        final_cycle = final_cycle, completion_fraction = final_cycle / NCYCLES_MAX,
        final_resident_b = trace.resident_b[end], final_mutant_b = trace.mutant_b[end],
        final_mutant_fraction = trace.mutant_fraction[end], final_delta_logratio = trace.delta_logratio[end],
        tail_mean_delta_logratio = nrow(tail) > 0 ? mean(tail.delta_logratio) : NaN,
        tail_std_delta_logratio = nrow(tail) > 1 ? std(tail.delta_logratio) : 0.0,
        tail_min_delta_logratio = nrow(tail) > 0 ? minimum(tail.delta_logratio) : NaN,
        tail_max_delta_logratio = nrow(tail) > 0 ? maximum(tail.delta_logratio) : NaN,
        tail_mean_mutant_fraction = nrow(tail) > 0 ? mean(tail.mutant_fraction) : NaN,
        tail_mean_t_s = nrow(tail) > 0 ? mean(tail.t_s) : NaN,
        empirical_sigma_zeta = nrow(body) > 1 ? std(body.zeta_i) : 0.0,
        min_log10_total_b = minimum(log10.(trace.total_b .+ BIOMASS_FLOOR)),
        winner_score = winner_score, winner_label = winner_label,
        threshold_outcome = stopping_reason in ("mutant_invasion_threshold", "resident_resistance_threshold"),
    )
end

function trace_sample(run_id::String, trace::DataFrame, row)
    if !SAVE_TRACE || TRACE_STEP <= 0
        return DataFrame()
    end
    keep = (trace.cycle .== 0) .| (mod.(trace.cycle, TRACE_STEP) .== 0) .| (trace.cycle .== trace.cycle[end])
    sample = copy(trace[keep, :])
    insertcols!(
        sample, 1,
        :run_id => fill(run_id, nrow(sample)),
        :R => fill(Int(row.R), nrow(sample)),
        :lag_type => fill(String(row.lag_type), nrow(sample)),
        :sigma_zeta => fill(Float64(row.sigma_zeta), nrow(sample)),
        :sigma_f_resident => fill(Float64(row.sigma_f_resident), nrow(sample)),
        :sigma_q_resident => fill(Float64(row.sigma_q_resident), nrow(sample)),
        :sigma_f_mutant => fill(Float64(row.sigma_f_mutant), nrow(sample)),
        :sigma_q_mutant => fill(Float64(row.sigma_q_mutant), nrow(sample)),
        :rep => fill(Int(row.rep), nrow(sample)),
    )
    return sample
end

function write_aggregated_table()
    isfile(RUNS_PATH) || return
    runs = CSV.read(RUNS_PATH, DataFrame)
    nrow(runs) == 0 && return
    agg = combine(
        groupby(runs, [:R, :lag_type, :sigma_zeta, :sigma_zeta_crit_theory, :sigma_f_resident, :sigma_q_resident, :sigma_f_mutant, :sigma_q_mutant, :theory_f, :theory_growth, :alpha_ess, :phys_lambda_m, :phys_lambda_s, :phys_tau0]),
        nrow => :n_reps_completed,
        :completion_fraction => mean => :mean_completion_fraction,
        :final_cycle => mean => :mean_final_cycle,
        :final_delta_logratio => mean => :mean_final_delta_logratio,
        :final_delta_logratio => safe_std => :std_final_delta_logratio,
        :tail_mean_delta_logratio => mean => :mean_tail_delta_logratio,
        :tail_mean_delta_logratio => safe_std => :std_tail_delta_logratio,
        :tail_mean_mutant_fraction => mean => :mean_tail_mutant_fraction,
        :empirical_sigma_zeta => mean => :mean_empirical_sigma_zeta,
        :winner_score => mean => :mean_winner_score,
        :winner_score => (x -> mean(x .> 0)) => :mutant_win_prob,
        :winner_score => (x -> mean(x .< 0)) => :resident_win_prob,
        :winner_score => (x -> mean(x .== 0)) => :unresolved_fraction,
        :stopping_reason => (x -> mean(x .== "mutant_invasion_threshold")) => :mutant_threshold_fraction,
        :stopping_reason => (x -> mean(x .== "resident_resistance_threshold")) => :resident_threshold_fraction,
        :stopping_reason => (x -> mean(x .== "max_cycles")) => :max_cycles_fraction,
        :stopping_reason => (x -> mean(x .== "numerical_failure")) => :numerical_failure_fraction,
    )
    CSV.write(AGG_PATH, agg)
end

function main()
    CSV.write(METADATA_PATH, make_metadata())
    manifest = build_manifest()
    CSV.write(MANIFEST_PATH, manifest)
    completed = completed_run_keys()
    p_sample = make_sampling_pars()

    println("manyR_symmetric_invasibility: mode=$(MODE), outdir=$(OUTDIR_NAME), axis=$(MUTANT_AXIS)")
    println("shard $(SHARD_INDEX)/$(SHARD_COUNT), assigned runs=$(nrow(manifest))")

    for (row_index, row) in enumerate(eachrow(manifest))
        key = run_key(
            Int(row.R), String(row.lag_type), Float64(row.sigma_zeta),
            Float64(row.sigma_f_resident), Float64(row.sigma_q_resident),
            Float64(row.sigma_f_mutant), Float64(row.sigma_q_mutant), Int(row.rep),
        )
        if key in completed
            manifest.status[row_index] = "completed_previous"
            continue
        end

        manifest.status[row_index] = "running"
        manifest.started_at[row_index] = string(now())
        CSV.write(MANIFEST_PATH, manifest)

        p_phys = phys(String(row.lag_type))
        p_env = make_env(Int(row.R), Float64(row.sigma_zeta))
        resident = make_genotype(Int(1), Int(row.R), Float64(row.theory_f), Float64(row.sigma_f_resident), Float64(row.sigma_q_resident))
        mutant = make_genotype(Int(2), Int(row.R), Float64(row.theory_f), Float64(row.sigma_f_mutant), Float64(row.sigma_q_mutant))
        env_history = generate_environment_history(p_env, Int(row.env_seed))
        Random.seed!(Int(row.pheno_seed))

        println(
            "run $(row_index)/$(nrow(manifest)): M=$(row.R), lag=$(row.lag_type), ",
            "sz=$(round(Float64(row.sigma_zeta), digits=3)), sf_res=$(row.sigma_f_resident), ",
            "sq_res=$(row.sigma_q_resident), sf_mut=$(row.sigma_f_mutant), ",
            "sq_mut=$(row.sigma_q_mutant), rep=$(row.rep)",
        )

        trace, stopping_reason, initial_logratio = simulate_invasibility(p_phys, p_env, resident, mutant, p_sample, env_history)
        append_csv(RUNS_PATH, DataFrame([summarize_run(row, trace, stopping_reason, initial_logratio)]))
        append_csv(TRACE_PATH, trace_sample(String(row.run_id), trace, row))

        manifest.status[row_index] = "completed"
        manifest.finished_at[row_index] = string(now())
        manifest.final_cycle[row_index] = trace.cycle[end]
        manifest.stopping_reason[row_index] = stopping_reason
        CSV.write(MANIFEST_PATH, manifest)
    end

    write_aggregated_table()
    println("outputs written to $(OUTDIR)")
end

main()
