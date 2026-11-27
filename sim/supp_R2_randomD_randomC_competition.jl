using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Dates, Printf, Random, Statistics

include(joinpath(@__DIR__, "common.jl"))

const MODE = lowercase(strip(get(ENV, "SUPP_RC_MODE", "smoke")))
const VALID_MODES = Set(["smoke", "pilot", "full"])
MODE in VALID_MODES || error("SUPP_RC_MODE must be one of smoke, pilot, full; got $(MODE)")
const SHARD_COUNT = parse_int_env("SUPP_RC_SHARD_COUNT", 1)
const SHARD_INDEX = parse_int_env("SUPP_RC_SHARD_INDEX", 1)
SHARD_COUNT >= 1 || error("SUPP_RC_SHARD_COUNT must be >= 1")
1 <= SHARD_INDEX <= SHARD_COUNT || error("SUPP_RC_SHARD_INDEX must satisfy 1 <= index <= count")
const SHARD_SUFFIX = SHARD_COUNT > 1 ? "_shard$(lpad(string(SHARD_INDEX), 2, '0'))of$(lpad(string(SHARD_COUNT), 2, '0'))" : ""

const OUTDIR_NAME = get(
    ENV,
    "SUPP_RC_OUTDIR",
    MODE == "full" ?
        "supp_R2_randomD_randomC_competition_v01$(SHARD_SUFFIX)" :
        "supp_R2_randomD_randomC_competition_v01_$(MODE)$(SHARD_SUFFIX)",
)
const OUTDIR = datadir("sims", OUTDIR_NAME)
mkpath(OUTDIR)

const RUNS_PATH = joinpath(OUTDIR, "competition_runs.csv")
const AGG_PATH = joinpath(OUTDIR, "competition_aggregated.csv")
const CALIBRATION_PATH = joinpath(OUTDIR, "calibration_runs.csv")
const CALIBRATION_AGG_PATH = joinpath(OUTDIR, "calibration_aggregated.csv")
const TRACE_PATH = joinpath(OUTDIR, "competition_trace_samples.csv")
const MANIFEST_PATH = joinpath(OUTDIR, "manifest.csv")
const METADATA_PATH = joinpath(OUTDIR, "metadata.csv")

const RESUME = get(ENV, "SUPP_RC_RESUME", "1") == "1"
const SAVE_TRACE = get(ENV, "SUPP_RC_SAVE_TRACE", MODE == "full" ? "0" : "1") == "1"

const PHYS_REF = PhysioPars(
    λ_m = 2.85,
    λ_s = 1.1,
    τ_0 = 1.0,
    lag_type = "carbon",
)

const DIST_TYPE = get(ENV, "SUPP_RC_PHENO_DIST", "beta")
const LOGD_MEAN = parse_float_env("SUPP_RC_LOGD_MEAN", 1.9459101490553132)
const D_VALUE = exp(LOGD_MEAN)
const C0_REF = parse_float_env("SUPP_RC_C0_REF", 1.0e12)
const BASE_SEED = parse_int_env("SUPP_RC_BASE_SEED", 20260514)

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

default_env_pairs(mode::String) =
    mode == "smoke" ? [(0.8, 0.0)] :
    [(0.0, 8.0), (0.8, 0.0), (0.8, 2.0), (0.8, 4.0), (1.0, 2.5), (1.0, 4.0)]

const ENV_PAIRS = parse_env_pairs_env("SUPP_RC_ENV_PAIRS", default_env_pairs(MODE))

const SIGMA_F_VALUES = sort(unique(round.(
    parse_float_list_env("SUPP_RC_SIGMA_F_VALUES", MODE == "smoke" ? [0.0075] : [0.004, 0.0075, 0.015]);
    digits = 10,
)))

const N_REPS = parse_int_env("SUPP_RC_REPS", MODE == "full" ? 50 : (MODE == "pilot" ? 5 : 1))
const NPHENO = parse_int_env("SUPP_RC_NPHENO", MODE == "full" ? 201 : (MODE == "pilot" ? 101 : 31))
const NCYCLES_MAX = parse_int_env("SUPP_RC_NCYCLES_MAX", MODE == "full" ? 20000 : (MODE == "pilot" ? 5000 : 300))
const MIN_CYCLES = parse_int_env("SUPP_RC_MIN_CYCLES", MODE == "full" ? 3000 : (MODE == "pilot" ? 1000 : 50))
const STOP_LOGRATIO = parse_float_env("SUPP_RC_STOP_LOGRATIO", 6.0)
const STOP_WINDOW = parse_int_env("SUPP_RC_STOP_WINDOW", MODE == "full" ? 750 : (MODE == "pilot" ? 250 : 25))
const STOP_CHECK_EVERY = parse_int_env("SUPP_RC_STOP_CHECK_EVERY", MODE == "full" ? 50 : (MODE == "pilot" ? 25 : 5))
const TAIL_WINDOW = parse_int_env("SUPP_RC_TAIL_WINDOW", MODE == "full" ? 2500 : (MODE == "pilot" ? 1000 : 50))
const TRACE_STEP = parse_int_env("SUPP_RC_TRACE_STEP", MODE == "full" ? 500 : (MODE == "pilot" ? 50 : 1))
const MANIFEST_WRITE_EVERY = parse_int_env("SUPP_RC_MANIFEST_WRITE_EVERY", 25)
const INITIAL_BIOMASS_BURNIN = parse_int_env("SUPP_RC_INITIAL_BIOMASS_BURNIN", MODE == "smoke" ? 20 : 5000)
const CALIBRATION_BURNIN = parse_int_env("SUPP_RC_CALIBRATION_BURNIN", MODE == "smoke" ? 20 : 5000)

const BIOMASS_FLOOR = 1.0e-300
const WIN_TOL = parse_float_env("SUPP_RC_WIN_TOL", 1.0e-9)

safe_std(x) = length(x) > 1 ? std(x) : 0.0
key_float(x::Float64) = round(x; digits = 10)
run_key(sigma_D::Float64, sigma_c::Float64, sigma_f::Float64, rep::Int) =
    (key_float(sigma_D), key_float(sigma_c), key_float(sigma_f), rep)
run_slug(sigma_D::Float64, sigma_c::Float64, sigma_f::Float64, rep::Int) =
    "sd_$(slug(sigma_D; digits = 3))__sc_$(slug(sigma_c; digits = 3))__sf_$(slug(sigma_f; digits = 6))__rep_$(rep)"
calibration_key(sigma_D::Float64, sigma_c::Float64, rep::Int) =
    (key_float(sigma_D), key_float(sigma_c), rep)

function append_csv(path::AbstractString, df::DataFrame)
    nrow(df) == 0 && return
    CSV.write(path, df; append = isfile(path), writeheader = !isfile(path))
end

function build_phi(f::Float64)
    f = clamp(f, 0.0, 1.0)
    return AllocationMatrix([f 1.0 - f; 1.0 - f f])
end

function make_env(logD_mean::Float64, sigma_D::Float64, sigma_c::Float64)
    return make_noise_env(
        R = 2,
        D = exp(logD_mean),
        sigma_zeta = sigma_D,
        c_0 = C0_REF,
        sigma_c_0 = sigma_c,
        distr_c_0 = "lognormal",
        distr_D = "gamma_logD",
    )
end

function make_genotype(id::Int, f::Float64, sigma_f::Float64)
    phi = build_phi(f)
    phi_proj = EvoPhenotypes.Evolution.project_mean_allocation_to_feasible_sigma(phi, sigma_f, DIST_TYPE)
    return Genotype(id, phi_proj, sigma_f, 0.0)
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
        l_thr = -8.0,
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

function sigma_eff_prediction(p_env::EnvPars)
    δ̄ = log(p_env.D)
    ed = exp(δ̄)
    coeff_D = (ed - 1.0) / (ed + 1.0)
    coeff_c = 2.0 * (ed - 1.0)^2 / (ed * (ed + 1.0))
    var_logD = (δ̄ * p_env.sigma_D)^2
    var_logc = p_env.distr_c_0 == "lognormal" ? log(1.0 + p_env.sigma_c_0^2) : 0.0
    return sqrt(max(0.0, (coeff_D * var_logD + coeff_c * var_logc) / δ̄^2))
end

function make_metadata(theory_f::Float64, sigma_crit::Float64, sigma_f_maximum::Float64)
    env_pairs_string = join(["$(p[1]):$(p[2])" for p in ENV_PAIRS], ";")
    return DataFrame(
        key = [
            "mode", "outdir", "script", "resume", "save_trace",
            "phys_lambda_m", "phys_lambda_s", "phys_tau0", "lag_type",
            "dist_type", "logd_mean", "d_value", "c0_ref",
            "env_pairs_sigmaD_sigmaC", "sigma_f_values", "sigma_f_max",
            "n_reps", "npheno", "ncycles_max", "min_cycles",
            "stop_logratio", "stop_window", "stop_check_every", "tail_window",
            "trace_step", "initial_biomass_burnin", "calibration_burnin",
            "base_seed", "environment_rng", "phenotype_rng",
            "shard_index", "shard_count", "shard_rule",
            "theory_f", "sigma_crit", "note",
        ],
        value = [
            MODE, OUTDIR_NAME, "sim/supp_R2_randomD_randomC_competition.jl",
            string(RESUME), string(SAVE_TRACE),
            string(PHYS_REF.λ_m), string(PHYS_REF.λ_s), string(PHYS_REF.τ_0), PHYS_REF.lag_type,
            DIST_TYPE, string(LOGD_MEAN), string(D_VALUE), string(C0_REF),
            env_pairs_string, join(string.(SIGMA_F_VALUES), ","), string(sigma_f_maximum),
            string(N_REPS), string(NPHENO), string(NCYCLES_MAX), string(MIN_CYCLES),
            string(STOP_LOGRATIO), string(STOP_WINDOW), string(STOP_CHECK_EVERY), string(TAIL_WINDOW),
            string(TRACE_STEP), string(INITIAL_BIOMASS_BURNIN), string(CALIBRATION_BURNIN),
            string(BASE_SEED),
            "pre-generated per (sigma_D,sigma_c,rep) and reused across sigma_f",
            "separate per full run",
            string(SHARD_INDEX), string(SHARD_COUNT),
            "global row index assigned when mod(global_index - 1, shard_count) == shard_index - 1",
            string(theory_f), string(sigma_crit),
            "Two-resource random-D random-c homogeneous-vs-heterogeneous fixed-strategy competition. The comparison variable is measured effective cycle-demand noise.",
        ],
    )
end

function build_manifest(sigma_f_maximum::Float64)
    rows = DataFrame(
        run_id = String[], mode = String[],
        sigma_D = Float64[], sigma_c = Float64[],
        sigma_f = Float64[], sigma_f_relative = Float64[],
        rep = Int[], env_pair_index = Int[], sigma_f_index = Int[],
        global_index = Int[], run_seed = Int[], env_seed = Int[], pheno_seed = Int[],
        status = String[], started_at = String[], finished_at = String[],
        final_cycle = Int[], stopping_reason = String[],
    )

    global_index = 0
    for (pair_index, pair) in enumerate(ENV_PAIRS), (sf_index, sigma_f) in enumerate(SIGMA_F_VALUES), rep in 1:N_REPS
        sigma_D, sigma_c = pair
        global_index += 1
        if mod(global_index - 1, SHARD_COUNT) != SHARD_INDEX - 1
            continue
        end
        env_seed = BASE_SEED + 10_000 * pair_index + rep
        pheno_seed = BASE_SEED + 1_000_000 + 100_000 * pair_index + 10_000 * sf_index + rep
        push!(rows, (
            run_slug(sigma_D, sigma_c, sigma_f, rep),
            MODE, sigma_D, sigma_c, sigma_f, sigma_f / sigma_f_maximum,
            rep, pair_index, sf_index, global_index,
            BASE_SEED + global_index, env_seed, pheno_seed,
            "planned", "", "", 0, "",
        ))
    end
    return rows
end

function completed_run_keys()
    if !(RESUME && isfile(RUNS_PATH))
        return Set{Tuple{Float64, Float64, Float64, Int}}()
    end
    old = CSV.read(RUNS_PATH, DataFrame)
    return Set(run_key(Float64(r.sigma_D), Float64(r.sigma_c), Float64(r.sigma_f), Int(r.rep)) for r in eachrow(old))
end

function completed_calibration_keys()
    if !(RESUME && isfile(CALIBRATION_PATH))
        return Set{Tuple{Float64, Float64, Int}}()
    end
    old = CSV.read(CALIBRATION_PATH, DataFrame)
    return Set(calibration_key(Float64(r.sigma_D), Float64(r.sigma_c), Int(r.rep)) for r in eachrow(old))
end

function generate_environment_history(p_env::EnvPars, env_seed::Int)
    Random.seed!(env_seed)
    C_old = 1
    rows = DataFrame(
        cycle = Int[], C_old = Int[], C_new = Int[],
        D_i = Float64[], logD_i = Float64[], zeta_D_i = Float64[],
        c_i = Float64[], logc_i = Float64[],
    )
    for d in 1:NCYCLES_MAX
        C_new = random_newcondition(C_old, p_env)
        D_i = draw_dilution(p_env)
        logD_i = log(D_i)
        c_i = draw_concentration(p_env)
        push!(rows, (d, C_old, C_new, D_i, logD_i, logD_i / log(p_env.D) - 1.0, c_i, log(c_i)))
        C_old = C_new
    end
    return rows
end

function stationary_initial_biomass(p_env::EnvPars, env_seed::Int)
    Random.seed!(env_seed - 7_000_000)
    N = stat_totalbiomas(p_env)
    for _ in 1:INITIAL_BIOMASS_BURNIN
        D_i = draw_dilution(p_env)
        c_i = draw_concentration(p_env)
        N = (N + c_i) / D_i
    end
    return N
end

function calibrate_environment(p_env::EnvPars, env_history::DataFrame, env_seed::Int, pair_index::Int, rep::Int)
    N = stationary_initial_biomass(p_env, env_seed)
    n = nrow(env_history)
    delta = Vector{Float64}(undef, n)
    biomass = Vector{Float64}(undef, n + 1)
    biomass[1] = N
    for i in 1:n
        row = env_history[i, :]
        N_next = (N + Float64(row.c_i)) / Float64(row.D_i)
        delta[i] = Float64(row.logD_i) + log((N_next + BIOMASS_FLOOR) / (N + BIOMASS_FLOOR))
        biomass[i + 1] = N_next
        N = N_next
    end
    burn = min(CALIBRATION_BURNIN, max(0, n - 2))
    idx = (burn + 1):n
    tail_delta = delta[idx]
    tail_biomass = biomass[(burn + 1):(n + 1)]
    sigma_eff = length(tail_delta) > 1 ? std(tail_delta) / LOGD_MEAN : 0.0
    mean_delta = mean(tail_delta)
    sigma_eff_mean_norm = length(tail_delta) > 1 ? std(tail_delta) / mean_delta : 0.0
    predicted = sigma_eff_prediction(p_env)
    return (
        calibration_id = "sd_$(slug(p_env.sigma_D; digits = 3))__sc_$(slug(p_env.sigma_c_0; digits = 3))__rep_$(rep)",
        mode = MODE,
        sigma_D = p_env.sigma_D,
        sigma_c = p_env.sigma_c_0,
        rep = rep,
        env_pair_index = pair_index,
        env_seed = env_seed,
        logd_mean = LOGD_MEAN,
        d_value = D_VALUE,
        sigma_eff_predicted = predicted,
        sigma_eff_measured = sigma_eff,
        sigma_eff_measured_mean_norm = sigma_eff_mean_norm,
        mean_delta = mean_delta,
        std_delta = length(tail_delta) > 1 ? std(tail_delta) : 0.0,
        mean_logD = mean(env_history.logD_i[idx]),
        std_logD = length(idx) > 1 ? std(env_history.logD_i[idx]) : 0.0,
        mean_logc = mean(env_history.logc_i[idx]),
        std_logc = length(idx) > 1 ? std(env_history.logc_i[idx]) : 0.0,
        min_log10_biomass = minimum(log10.(tail_biomass .+ BIOMASS_FLOOR)),
        max_log10_biomass = maximum(log10.(tail_biomass .+ BIOMASS_FLOOR)),
        burnin = burn,
        n_cycles = n,
    )
end

function should_stop(trace::DataFrame, cycle::Int)
    cycle < MIN_CYCLES && return ""
    cycle % STOP_CHECK_EVERY != 0 && return ""
    window_start = max(1, cycle - STOP_WINDOW + 1)
    recent = trace[trace.cycle .>= window_start, :]
    nrow(recent) < min(STOP_WINDOW, cycle) && return ""
    if minimum(recent.logratio) > STOP_LOGRATIO
        return "mutant_logratio_threshold"
    elseif maximum(recent.logratio) < -STOP_LOGRATIO
        return "resident_logratio_threshold"
    end
    return ""
end

function simulate_competition(
    p_env::EnvPars,
    resident::Genotype,
    mutant::Genotype,
    p_sample::EvoSimPars,
    env_history::DataFrame,
    env_seed::Int,
)
    biomass_total = stationary_initial_biomass(p_env, env_seed)
    b = [biomass_total / 2.0, biomass_total / 2.0]
    genotypes = [resident, mutant]
    stopping_reason = "max_cycles"

    rows = DataFrame(
        cycle = Int[],
        resident_b = Float64[], mutant_b = Float64[], total_b = Float64[],
        mutant_fraction = Float64[], logratio = Float64[],
        t_s = Float64[], D_i = Float64[], logD_i = Float64[], zeta_D_i = Float64[],
        c_i = Float64[], logc_i = Float64[], demand_delta_i = Float64[], zeta_eff_i = Float64[],
    )

    push!(rows, (
        0, b[1], b[2], sum(b), b[2] / sum(b),
        log((b[2] + BIOMASS_FLOOR) / (b[1] + BIOMASS_FLOOR)),
        0.0, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
    ))

    for d in 1:NCYCLES_MAX
        env_row = env_history[d, :]
        total_before = sum(b)
        C_old = Int(env_row.C_old)
        C_new = Int(env_row.C_new)
        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b, genotypes, p_sample)
        λ_vec = [grate_from_allocation(phi.phi[C_new, C_new], PHYS_REF) for phi in phi_phenos]
        T_vec = [t_lag(phi.phi[C_new, C_old] / phi.phi[C_new, C_new], PHYS_REF) for phi in phi_phenos]
        D_i = Float64(env_row.D_i)
        logD_i = Float64(env_row.logD_i)
        zeta_D_i = Float64(env_row.zeta_D_i)
        c_i = Float64(env_row.c_i)
        logc_i = Float64(env_row.logc_i)
        b_phenos_new, t_s = onecycle_dilution(λ_vec, T_vec, b_phenos, c_i, D_i, -1.0)

        b_next = aggregate_strains(b_phenos_new, strain_indices, length(genotypes))
        b_next, genotypes_next = remove_extinct(
            b_next, genotypes, p_sample.l_thr, p_sample.n_cells_per_unit, p_sample.extinction_mode,
        )

        resident_b = 0.0
        mutant_b = 0.0
        for (biomass, genotype) in zip(b_next, genotypes_next)
            if genotype.id == 1
                resident_b = biomass
            elseif genotype.id == 2
                mutant_b = biomass
            end
        end
        total_b = resident_b + mutant_b
        mutant_fraction = total_b > 0.0 ? mutant_b / total_b : NaN
        logratio = log((mutant_b + BIOMASS_FLOOR) / (resident_b + BIOMASS_FLOOR))
        demand_delta_i = logD_i + log((total_b + BIOMASS_FLOOR) / (total_before + BIOMASS_FLOOR))
        zeta_eff_i = demand_delta_i / LOGD_MEAN - 1.0

        push!(rows, (
            d, resident_b, mutant_b, total_b, mutant_fraction, logratio,
            t_s, D_i, logD_i, zeta_D_i, c_i, logc_i, demand_delta_i, zeta_eff_i,
        ))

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

    return rows, stopping_reason
end

function summarize_competition(
    row,
    trace::DataFrame,
    stopping_reason::String,
    theory_f::Float64,
    sigma_crit::Float64,
    sigma_f_maximum::Float64,
    calibration_summary,
)
    body = trace[trace.cycle .> 0, :]
    final_cycle = maximum(trace.cycle)
    tail_start = max(1, final_cycle - TAIL_WINDOW + 1)
    tail = body[body.cycle .>= tail_start, :]
    final_logratio = trace.logratio[end]
    winner_score = final_logratio > WIN_TOL ? 1 : (final_logratio < -WIN_TOL ? -1 : 0)
    winner_label = winner_score > 0 ? "mutant" : (winner_score < 0 ? "resident" : "neutral")

    return (
        run_id = String(row.run_id), mode = MODE,
        sigma_D = Float64(row.sigma_D), sigma_c = Float64(row.sigma_c),
        sigma_f = Float64(row.sigma_f), sigma_f_relative = Float64(row.sigma_f) / sigma_f_maximum,
        rep = Int(row.rep), env_pair_index = Int(row.env_pair_index),
        run_seed = Int(row.run_seed), env_seed = Int(row.env_seed), pheno_seed = Int(row.pheno_seed),
        theory_f = theory_f, sigma_f_max = sigma_f_maximum, sigma_crit = sigma_crit,
        sigma_eff_predicted = calibration_summary.sigma_eff_predicted,
        sigma_eff_measured = calibration_summary.sigma_eff_measured,
        sigma_eff_measured_mean_norm = calibration_summary.sigma_eff_measured_mean_norm,
        calibration_mean_delta = calibration_summary.mean_delta,
        calibration_std_delta = calibration_summary.std_delta,
        npheno = NPHENO, ncycles_max = NCYCLES_MAX, min_cycles = MIN_CYCLES,
        stop_logratio = STOP_LOGRATIO, stop_window = STOP_WINDOW, tail_window = TAIL_WINDOW,
        stopping_reason = stopping_reason, final_cycle = final_cycle,
        completion_fraction = final_cycle / NCYCLES_MAX,
        final_resident_b = trace.resident_b[end],
        final_mutant_b = trace.mutant_b[end],
        final_total_b = trace.total_b[end],
        final_mutant_fraction = trace.mutant_fraction[end],
        final_logratio = final_logratio,
        tail_mean_mutant_fraction = nrow(tail) > 0 ? mean(tail.mutant_fraction) : NaN,
        tail_std_mutant_fraction = nrow(tail) > 1 ? std(tail.mutant_fraction) : 0.0,
        tail_mean_logratio = nrow(tail) > 0 ? mean(tail.logratio) : NaN,
        tail_std_logratio = nrow(tail) > 1 ? std(tail.logratio) : 0.0,
        tail_mean_t_s = nrow(tail) > 0 ? mean(tail.t_s) : NaN,
        tail_std_t_s = nrow(tail) > 1 ? std(tail.t_s) : 0.0,
        empirical_sigma_D = nrow(body) > 1 ? std(body.zeta_D_i) : 0.0,
        empirical_sigma_eff_competition = nrow(body) > 1 ? std(body.demand_delta_i) / LOGD_MEAN : 0.0,
        min_log10_total_b = minimum(log10.(trace.total_b .+ BIOMASS_FLOOR)),
        winner_score = winner_score,
        winner_label = winner_label,
    )
end

function trace_sample(run_id::String, trace::DataFrame, row)
    if TRACE_STEP <= 0
        return DataFrame()
    end
    final_cycle = trace.cycle[end]
    keep = (trace.cycle .== 0) .| (mod.(trace.cycle, TRACE_STEP) .== 0) .| (trace.cycle .== final_cycle)
    sample = copy(trace[keep, :])
    insertcols!(
        sample, 1,
        :run_id => fill(run_id, nrow(sample)),
        :sigma_D => fill(Float64(row.sigma_D), nrow(sample)),
        :sigma_c => fill(Float64(row.sigma_c), nrow(sample)),
        :sigma_f => fill(Float64(row.sigma_f), nrow(sample)),
        :rep => fill(Int(row.rep), nrow(sample)),
    )
    return sample
end

function write_calibration_aggregated_table()
    if !isfile(CALIBRATION_PATH)
        return
    end
    rows = CSV.read(CALIBRATION_PATH, DataFrame)
    nrow(rows) == 0 && return
    agg = combine(
        groupby(rows, [:sigma_D, :sigma_c, :sigma_eff_predicted]),
        nrow => :n_reps_completed,
        :sigma_eff_measured => mean => :mean_sigma_eff_measured,
        :sigma_eff_measured => safe_std => :std_sigma_eff_measured,
        :sigma_eff_measured_mean_norm => mean => :mean_sigma_eff_measured_mean_norm,
        :mean_delta => mean => :mean_delta,
        :std_delta => mean => :mean_std_delta,
        :std_logD => mean => :mean_std_logD,
        :std_logc => mean => :mean_std_logc,
        :min_log10_biomass => minimum => :min_log10_biomass,
    )
    CSV.write(CALIBRATION_AGG_PATH, agg)
end

function write_aggregated_table()
    if !isfile(RUNS_PATH)
        return
    end
    run_rows = CSV.read(RUNS_PATH, DataFrame)
    nrow(run_rows) == 0 && return
    agg = combine(
        groupby(run_rows, [:sigma_D, :sigma_c, :sigma_f, :sigma_f_relative, :theory_f, :sigma_crit, :sigma_eff_predicted]),
        nrow => :n_reps_completed,
        :sigma_eff_measured => mean => :mean_sigma_eff_measured,
        :sigma_eff_measured => safe_std => :std_sigma_eff_measured,
        :completion_fraction => mean => :mean_completion_fraction,
        :final_cycle => mean => :mean_final_cycle,
        :final_logratio => mean => :mean_final_logratio,
        :final_logratio => safe_std => :std_final_logratio,
        :tail_mean_logratio => mean => :mean_tail_logratio,
        :tail_mean_logratio => safe_std => :std_tail_logratio,
        :tail_mean_mutant_fraction => mean => :mean_tail_mutant_fraction,
        :tail_mean_mutant_fraction => safe_std => :std_tail_mutant_fraction,
        :tail_mean_t_s => mean => :mean_tail_t_s,
        :tail_mean_t_s => safe_std => :std_tail_t_s,
        :empirical_sigma_D => mean => :mean_empirical_sigma_D,
        :empirical_sigma_eff_competition => mean => :mean_empirical_sigma_eff_competition,
        :min_log10_total_b => minimum => :min_log10_total_b,
        :winner_score => mean => :mean_winner_score,
        :winner_score => (x -> mean(x .> 0)) => :mutant_win_prob,
        :winner_score => (x -> mean(x .< 0)) => :resident_win_prob,
        :stopping_reason => (x -> mean(x .== "mutant_logratio_threshold")) => :mutant_threshold_fraction,
        :stopping_reason => (x -> mean(x .== "resident_logratio_threshold")) => :resident_threshold_fraction,
        :stopping_reason => (x -> mean(x .== "max_cycles")) => :max_cycles_fraction,
        :stopping_reason => (x -> mean(x .== "numerical_failure")) => :numerical_failure_fraction,
    )
    CSV.write(AGG_PATH, agg)
end

function main()
    p_sample = make_sampling_pars()
    env_det = make_env(LOGD_MEAN, 0.0, 0.0)
    theory_f = optimal_preallocation(PHYS_REF, env_det)
    sigma_crit = calculate_theoretical_threshold(PHYS_REF, env_det)
    sigma_f_maximum = EvoPhenotypes.Evolution.sigma_f_max(theory_f)

    CSV.write(METADATA_PATH, make_metadata(theory_f, sigma_crit, sigma_f_maximum))
    manifest = build_manifest(sigma_f_maximum)
    completed = completed_run_keys()
    completed_calibrations = completed_calibration_keys()
    CSV.write(MANIFEST_PATH, manifest)

    println("supp_R2_randomD_randomC_competition: mode=$(MODE), outdir=$(OUTDIR)")
    full_grid_runs = length(ENV_PAIRS) * length(SIGMA_F_VALUES) * N_REPS
    println("grid: $(length(ENV_PAIRS)) env pairs x $(length(SIGMA_F_VALUES)) sigma_f x $(N_REPS) reps = $(full_grid_runs) global runs")
    println("shard: $(SHARD_INDEX)/$(SHARD_COUNT), assigned runs=$(nrow(manifest))")
    println("theory_f=$(round(theory_f, digits=6)), sigma_f_max=$(round(sigma_f_maximum, digits=6)), sigma_crit=$(round(sigma_crit, digits=6))")

    calibration_cache = Dict{Tuple{Float64, Float64, Int}, Any}()

    for (row_index, row) in enumerate(eachrow(manifest))
        sigma_D = Float64(row.sigma_D)
        sigma_c = Float64(row.sigma_c)
        sigma_f = Float64(row.sigma_f)
        rep = Int(row.rep)
        pair_index = Int(row.env_pair_index)
        key = run_key(sigma_D, sigma_c, sigma_f, rep)
        if key in completed
            manifest.status[row_index] = "completed_previous"
            continue
        end

        run_id = String(row.run_id)
        env_seed = Int(row.env_seed)
        pheno_seed = Int(row.pheno_seed)
        p_env = make_env(LOGD_MEAN, sigma_D, sigma_c)
        env_history = generate_environment_history(p_env, env_seed)

        ckey = calibration_key(sigma_D, sigma_c, rep)
        if haskey(calibration_cache, ckey)
            calibration_summary = calibration_cache[ckey]
        else
            calibration_summary = calibrate_environment(p_env, env_history, env_seed, pair_index, rep)
            calibration_cache[ckey] = calibration_summary
            if !(ckey in completed_calibrations)
                append_csv(CALIBRATION_PATH, DataFrame([calibration_summary]))
                push!(completed_calibrations, ckey)
            end
        end

        manifest.status[row_index] = "running"
        manifest.started_at[row_index] = string(now())
        println(
            "run $(row_index)/$(nrow(manifest)): sigma_D=$(round(sigma_D, digits=3)), " *
            "sigma_c=$(round(sigma_c, digits=3)), sigma_f=$(round(sigma_f, digits=6)), " *
            "rep=$(rep), sigma_eff=$(round(calibration_summary.sigma_eff_measured, digits=3))",
        )

        resident = make_genotype(1, theory_f, 0.0)
        mutant = make_genotype(2, theory_f, sigma_f)
        Random.seed!(pheno_seed)
        trace, stopping_reason = simulate_competition(p_env, resident, mutant, p_sample, env_history, env_seed)

        summary = summarize_competition(
            row, trace, stopping_reason, theory_f, sigma_crit, sigma_f_maximum, calibration_summary,
        )
        append_csv(RUNS_PATH, DataFrame([summary]))
        if SAVE_TRACE
            append_csv(TRACE_PATH, trace_sample(run_id, trace, row))
        end

        manifest.status[row_index] = "completed"
        manifest.finished_at[row_index] = string(now())
        manifest.final_cycle[row_index] = summary.final_cycle
        manifest.stopping_reason[row_index] = stopping_reason

        if row_index % MANIFEST_WRITE_EVERY == 0
            CSV.write(MANIFEST_PATH, manifest)
            write_calibration_aggregated_table()
            write_aggregated_table()
        end
    end

    CSV.write(MANIFEST_PATH, manifest)
    write_calibration_aggregated_table()
    write_aggregated_table()
    println("outputs written to $(OUTDIR)")
end

main()
