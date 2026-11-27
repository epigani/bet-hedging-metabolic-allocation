# Fixed-strategy competition, M=2 resources, random dilution D (gamma-distributed log D), fixed supply c.
# A homogeneous resident (sigma_f=0) and a heterogeneous mutant (same mean allocation f=f_opt, variability sigma_f)
# start at equal biomass and compete without mutation under a shared environmental history.
# Configured through SUPP_COMP_* environment variables (see the constants below); output in data/sims/$SUPP_COMP_OUTDIR.
# Environmental histories are matched across sigma_f (seed depends on the noise index and replicate only);
# phenotype sampling uses a separate seed per run. NOTE: the column named `sigma_zeta` in the output tables stores the
# imposed dilution noise sigma_D (log-D standard deviation over mean log D); the growth-factor noise sigma_zeta is
# computed afterwards by the analysis (analysis/make_main_R2_invasibility_tables.py).

using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Dates, Printf, Random, Statistics

include("common.jl")

const MODE = lowercase(strip(get(ENV, "SUPP_COMP_MODE", "smoke")))
const VALID_MODES = Set(["smoke", "pilot", "full"])
MODE in VALID_MODES || error("SUPP_COMP_MODE must be one of smoke, pilot, full; got $(MODE)")
const SHARD_COUNT = parse_int_env("SUPP_COMP_SHARD_COUNT", 1)
const SHARD_INDEX = parse_int_env("SUPP_COMP_SHARD_INDEX", 1)
SHARD_COUNT >= 1 || error("SUPP_COMP_SHARD_COUNT must be >= 1")
1 <= SHARD_INDEX <= SHARD_COUNT || error("SUPP_COMP_SHARD_INDEX must satisfy 1 <= index <= count")
const SHARD_SUFFIX = SHARD_COUNT > 1 ? "_shard$(lpad(string(SHARD_INDEX), 2, '0'))of$(lpad(string(SHARD_COUNT), 2, '0'))" : ""

const OUTDIR_NAME = get(
    ENV,
    "SUPP_COMP_OUTDIR",
    MODE == "full" ?
        "supp_R2_randomD_fixedC_competition_v03$(SHARD_SUFFIX)" :
        "supp_R2_randomD_fixedC_competition_v03_$(MODE)$(SHARD_SUFFIX)",
)
const OUTDIR = datadir("sims", OUTDIR_NAME)
mkpath(OUTDIR)

const RUNS_PATH = joinpath(OUTDIR, "competition_runs.csv")
const AGG_PATH = joinpath(OUTDIR, "competition_aggregated.csv")
const TRACE_PATH = joinpath(OUTDIR, "competition_trace_samples.csv")
const MANIFEST_PATH = joinpath(OUTDIR, "manifest.csv")
const METADATA_PATH = joinpath(OUTDIR, "metadata.csv")

const RESUME = get(ENV, "SUPP_COMP_RESUME", "1") == "1"
const SAVE_TRACE = get(ENV, "SUPP_COMP_SAVE_TRACE", "1") == "1"

const PHYS_REF = PhysioPars(
    λ_m = 2.85,
    λ_s = 1.1,
    τ_0 = 1.0,
    lag_type = "carbon",
)

const DIST_TYPE = get(ENV, "SUPP_COMP_PHENO_DIST", "beta")
const LOGD_MEAN = parse_float_env("SUPP_COMP_LOGD_MEAN", 3.0)
const D_VALUE = exp(LOGD_MEAN)
const C0_REF = parse_float_env("SUPP_COMP_C0_REF", 1.0e12)
const BASE_SEED = parse_int_env("SUPP_COMP_BASE_SEED", 20260507)

default_sigma_zeta_values(mode::String) =
    mode == "full" ? collect(0.0:0.1:2.0) :
    mode == "pilot" ? [0.0, 0.8, 1.1, 1.2, 1.3, 1.5, 2.0] :
    [0.0, 1.2, 2.0]

const SIGMA_ZETA_VALUES = parse_float_list_env(
    "SUPP_COMP_SIGMA_ZETA_VALUES",
    default_sigma_zeta_values(MODE),
)

const SIGMA_F_MIN = parse_float_env("SUPP_COMP_SIGMA_F_MIN", 1.0e-4)
const SIGMA_F_MAX_FRAC = parse_float_env("SUPP_COMP_SIGMA_F_MAX_FRAC", 0.97)
const SIGMA_F_COUNT = parse_int_env(
    "SUPP_COMP_SIGMA_F_COUNT",
    MODE == "full" ? 19 : (MODE == "pilot" ? 9 : 4),
)
const SIGMA_F_VALUES_ENV = strip(get(ENV, "SUPP_COMP_SIGMA_F_VALUES", ""))

const N_REPS = parse_int_env(
    "SUPP_COMP_REPS",
    MODE == "full" ? 50 : (MODE == "pilot" ? 5 : 1),
)
const NPHENO = parse_int_env(
    "SUPP_COMP_NPHENO",
    MODE == "full" ? 201 : (MODE == "pilot" ? 101 : 31),
)
const NCYCLES_MAX = parse_int_env(
    "SUPP_COMP_NCYCLES_MAX",
    MODE == "full" ? 20000 : (MODE == "pilot" ? 5000 : 300),
)
const MIN_CYCLES = parse_int_env(
    "SUPP_COMP_MIN_CYCLES",
    MODE == "full" ? 3000 : (MODE == "pilot" ? 1000 : 50),
)
const STOP_LOGRATIO = parse_float_env("SUPP_COMP_STOP_LOGRATIO", 6.0)
const STOP_WINDOW = parse_int_env(
    "SUPP_COMP_STOP_WINDOW",
    MODE == "full" ? 750 : (MODE == "pilot" ? 250 : 25),
)
const STOP_CHECK_EVERY = parse_int_env(
    "SUPP_COMP_STOP_CHECK_EVERY",
    MODE == "full" ? 50 : (MODE == "pilot" ? 25 : 5),
)
const TAIL_WINDOW = parse_int_env(
    "SUPP_COMP_TAIL_WINDOW",
    MODE == "full" ? 2500 : (MODE == "pilot" ? 1000 : 50),
)
const TRACE_STEP = parse_int_env(
    "SUPP_COMP_TRACE_STEP",
    MODE == "full" ? 100 : (MODE == "pilot" ? 25 : 1),
)
const MANIFEST_WRITE_EVERY = parse_int_env("SUPP_COMP_MANIFEST_WRITE_EVERY", 25)

const BIOMASS_FLOOR = 1.0e-300
const WIN_TOL = parse_float_env("SUPP_COMP_WIN_TOL", 1.0e-9)

safe_std(x) = length(x) > 1 ? std(x) : 0.0
key_float(x::Float64) = round(x; digits = 10)
run_key(sigma_f::Float64, sigma_zeta::Float64, rep::Int) = (key_float(sigma_f), key_float(sigma_zeta), rep)
run_slug(sigma_f::Float64, sigma_zeta::Float64, rep::Int) =
    "sf_$(slug(sigma_f; digits = 6))__sz_$(slug(sigma_zeta; digits = 3))__rep_$(rep)"

function append_csv(path::AbstractString, df::DataFrame)
    nrow(df) == 0 && return
    CSV.write(path, df; append = isfile(path), writeheader = !isfile(path))
end

function build_phi(f::Float64)
    f = clamp(f, 0.0, 1.0)
    return AllocationMatrix([f 1.0 - f; 1.0 - f f])
end

function make_env(logD_mean::Float64, sigma_zeta::Float64)
    return make_noise_env(R = 2, D = exp(logD_mean), sigma_zeta = sigma_zeta, c_0 = C0_REF, distr_D = "gamma_logD")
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

function build_sigma_f_values(theory_f::Float64)
    sigma_f_maximum = EvoPhenotypes.Evolution.sigma_f_max(theory_f)
    if !isempty(SIGMA_F_VALUES_ENV)
        values = parse_float_list_env("SUPP_COMP_SIGMA_F_VALUES", Float64[])
    else
        upper = min(SIGMA_F_MAX_FRAC * sigma_f_maximum, sigma_f_maximum - 1.0e-8)
        values = collect(10.0 .^ range(log10(SIGMA_F_MIN), log10(upper), length = SIGMA_F_COUNT))
    end
    values = filter(x -> x > 0.0 && x < sigma_f_maximum, values)
    return sort(unique(round.(values; digits = 10))), sigma_f_maximum
end

function make_metadata(theory_f::Float64, sigma_crit::Float64, sigma_f_maximum::Float64, sigma_f_values::Vector{Float64})
    return DataFrame(
        key = [
            "mode",
            "outdir",
            "script",
            "resume",
            "save_trace",
            "phys_lambda_m",
            "phys_lambda_s",
            "phys_tau0",
            "lag_type",
            "dist_type",
            "logd_mean",
            "d_value",
            "c0_ref",
            "sigma_zeta_values",
            "sigma_f_values",
            "sigma_f_max",
            "n_reps",
            "npheno",
            "ncycles_max",
            "min_cycles",
            "stop_logratio",
            "stop_window",
            "stop_check_every",
            "tail_window",
            "trace_step",
            "base_seed",
            "environment_rng",
            "phenotype_rng",
            "shard_index",
            "shard_count",
            "shard_rule",
            "theory_f",
            "sigma_crit",
            "note",
        ],
        value = [
            MODE,
            OUTDIR_NAME,
            "sim/supp_R2_randomD_fixedC_competition.jl",
            string(RESUME),
            string(SAVE_TRACE),
            string(PHYS_REF.λ_m),
            string(PHYS_REF.λ_s),
            string(PHYS_REF.τ_0),
            PHYS_REF.lag_type,
            DIST_TYPE,
            string(LOGD_MEAN),
            string(D_VALUE),
            string(C0_REF),
            join(string.(SIGMA_ZETA_VALUES), ","),
            join(string.(sigma_f_values), ","),
            string(sigma_f_maximum),
            string(N_REPS),
            string(NPHENO),
            string(NCYCLES_MAX),
            string(MIN_CYCLES),
            string(STOP_LOGRATIO),
            string(STOP_WINDOW),
            string(STOP_CHECK_EVERY),
            string(TAIL_WINDOW),
            string(TRACE_STEP),
            string(BASE_SEED),
            "pre-generated per sigma_zeta and replicate",
            "separate per full run",
            string(SHARD_INDEX),
            string(SHARD_COUNT),
            "global row index assigned when mod(global_index - 1, shard_count) == shard_index - 1",
            string(theory_f),
            string(sigma_crit),
            "Two-resource random-D fixed-c homogeneous-vs-heterogeneous fixed-strategy competition. Initial biomasses are 50/50; no mutation occurs during the assay.",
        ],
    )
end

function build_manifest(sigma_f_values::Vector{Float64}, sigma_f_maximum::Float64)
    rows = DataFrame(
        run_id = String[],
        mode = String[],
        sigma_f = Float64[],
        sigma_f_relative = Float64[],
        sigma_zeta = Float64[],
        rep = Int[],
        global_index = Int[],
        run_seed = Int[],
        env_seed = Int[],
        pheno_seed = Int[],
        status = String[],
        started_at = String[],
        finished_at = String[],
        final_cycle = Int[],
        stopping_reason = String[],
    )

    global_index = 0
    for (sf_index, sigma_f) in enumerate(sigma_f_values), (sz_index, sigma_zeta) in enumerate(SIGMA_ZETA_VALUES), rep in 1:N_REPS
        global_index += 1
        if mod(global_index - 1, SHARD_COUNT) != SHARD_INDEX - 1
            continue
        end
        env_seed = BASE_SEED + 10_000 * sz_index + rep
        pheno_seed = BASE_SEED + 1_000_000 + 10_000 * sf_index + 100 * sz_index + rep
        push!(rows, (
            run_slug(sigma_f, sigma_zeta, rep),
            MODE,
            sigma_f,
            sigma_f / sigma_f_maximum,
            sigma_zeta,
            rep,
            global_index,
            BASE_SEED + global_index,
            env_seed,
            pheno_seed,
            "planned",
            "",
            "",
            0,
            "",
        ))
    end
    return rows
end

function completed_run_keys()
    if !(RESUME && isfile(RUNS_PATH))
        return Set{Tuple{Float64, Float64, Int}}()
    end
    old = CSV.read(RUNS_PATH, DataFrame)
    return Set(run_key(Float64(r.sigma_f), Float64(r.sigma_zeta), Int(r.rep)) for r in eachrow(old))
end

function generate_environment_history(p_env::EnvPars, env_seed::Int)
    Random.seed!(env_seed)
    C_old = 1
    rows = DataFrame(
        cycle = Int[],
        C_old = Int[],
        C_new = Int[],
        D_i = Float64[],
        logD_i = Float64[],
        zeta_i = Float64[],
        c_i = Float64[],
    )

    for d in 1:NCYCLES_MAX
        C_new = random_newcondition(C_old, p_env)
        D_i = draw_dilution(p_env)
        logD_i = log(D_i)
        zeta_i = logD_i / log(p_env.D) - 1.0
        c_i = draw_concentration(p_env)
        push!(rows, (d, C_old, C_new, D_i, logD_i, zeta_i, c_i))
        C_old = C_new
    end
    return rows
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
)
    biomass_total = stat_totalbiomas(p_env)
    b = [biomass_total / 2.0, biomass_total / 2.0]
    genotypes = [resident, mutant]
    stopping_reason = "max_cycles"

    rows = DataFrame(
        cycle = Int[],
        resident_b = Float64[],
        mutant_b = Float64[],
        total_b = Float64[],
        mutant_fraction = Float64[],
        logratio = Float64[],
        t_s = Float64[],
        D_i = Float64[],
        logD_i = Float64[],
        zeta_i = Float64[],
    )

    push!(rows, (
        0,
        b[1],
        b[2],
        sum(b),
        b[2] / sum(b),
        log((b[2] + BIOMASS_FLOOR) / (b[1] + BIOMASS_FLOOR)),
        0.0,
        NaN,
        NaN,
        NaN,
    ))

    for d in 1:NCYCLES_MAX
        env_row = env_history[d, :]
        C_old = Int(env_row.C_old)
        C_new = Int(env_row.C_new)
        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b, genotypes, p_sample)
        λ_vec = [grate_from_allocation(phi.phi[C_new, C_new], PHYS_REF) for phi in phi_phenos]
        T_vec = [t_lag(phi.phi[C_new, C_old] / phi.phi[C_new, C_new], PHYS_REF) for phi in phi_phenos]
        D_i = Float64(env_row.D_i)
        logD_i = Float64(env_row.logD_i)
        zeta_i = Float64(env_row.zeta_i)
        c_i = Float64(env_row.c_i)
        b_phenos_new, t_s = onecycle_dilution(λ_vec, T_vec, b_phenos, c_i, D_i, -1.0)

        b_next = aggregate_strains(b_phenos_new, strain_indices, length(genotypes))
        b_next, genotypes_next = remove_extinct(
            b_next,
            genotypes,
            p_sample.l_thr,
            p_sample.n_cells_per_unit,
            p_sample.extinction_mode,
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

        push!(rows, (
            d,
            resident_b,
            mutant_b,
            total_b,
            mutant_fraction,
            logratio,
            t_s,
            D_i,
            logD_i,
            zeta_i,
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
    run_id::String,
    trace::DataFrame,
    stopping_reason::String,
    sigma_f::Float64,
    sigma_f_maximum::Float64,
    sigma_zeta::Float64,
    rep::Int,
    run_seed::Int,
    env_seed::Int,
    pheno_seed::Int,
    theory_f::Float64,
    sigma_crit::Float64,
)
    body = trace[trace.cycle .> 0, :]
    final_cycle = maximum(trace.cycle)
    tail_start = max(1, final_cycle - TAIL_WINDOW + 1)
    tail = body[body.cycle .>= tail_start, :]
    final_logratio = trace.logratio[end]
    winner_score = final_logratio > WIN_TOL ? 1 : (final_logratio < -WIN_TOL ? -1 : 0)
    winner_label = winner_score > 0 ? "mutant" : (winner_score < 0 ? "resident" : "neutral")

    return (
        run_id = run_id,
        mode = MODE,
        sigma_f = sigma_f,
        sigma_f_relative = sigma_f / sigma_f_maximum,
        sigma_zeta = sigma_zeta,
        rep = rep,
        run_seed = run_seed,
        env_seed = env_seed,
        pheno_seed = pheno_seed,
        theory_f = theory_f,
        sigma_f_max = sigma_f_maximum,
        sigma_crit = sigma_crit,
        npheno = NPHENO,
        ncycles_max = NCYCLES_MAX,
        min_cycles = MIN_CYCLES,
        stop_logratio = STOP_LOGRATIO,
        stop_window = STOP_WINDOW,
        tail_window = TAIL_WINDOW,
        stopping_reason = stopping_reason,
        final_cycle = final_cycle,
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
        empirical_sigma_zeta = nrow(body) > 1 ? std(body.zeta_i) : 0.0,
        min_log10_total_b = minimum(log10.(trace.total_b .+ BIOMASS_FLOOR)),
        winner_score = winner_score,
        winner_label = winner_label,
    )
end

function trace_sample(run_id::String, trace::DataFrame, sigma_f::Float64, sigma_zeta::Float64, rep::Int)
    if TRACE_STEP <= 0
        return DataFrame()
    end
    final_cycle = trace.cycle[end]
    keep = (trace.cycle .== 0) .| (mod.(trace.cycle, TRACE_STEP) .== 0) .| (trace.cycle .== final_cycle)
    sample = copy(trace[keep, :])
    insertcols!(
        sample,
        1,
        :run_id => fill(run_id, nrow(sample)),
        :sigma_f => fill(sigma_f, nrow(sample)),
        :sigma_zeta => fill(sigma_zeta, nrow(sample)),
        :rep => fill(rep, nrow(sample)),
    )
    return sample
end

function write_aggregated_table()
    if !isfile(RUNS_PATH)
        return
    end
    run_rows = CSV.read(RUNS_PATH, DataFrame)
    nrow(run_rows) == 0 && return
    agg = combine(
        groupby(run_rows, [:sigma_f, :sigma_f_relative, :sigma_zeta, :theory_f, :sigma_crit]),
        nrow => :n_reps_completed,
        :completion_fraction => mean => :mean_completion_fraction,
        :final_cycle => mean => :mean_final_cycle,
        :final_logratio => mean => :mean_final_logratio,
        :final_logratio => safe_std => :std_final_logratio,
        :tail_mean_logratio => mean => :mean_tail_logratio,
        :tail_mean_logratio => safe_std => :std_tail_logratio,
        :final_mutant_fraction => mean => :mean_final_mutant_fraction,
        :tail_mean_mutant_fraction => mean => :mean_tail_mutant_fraction,
        :tail_mean_mutant_fraction => safe_std => :std_tail_mutant_fraction,
        :tail_mean_t_s => mean => :mean_tail_t_s,
        :tail_mean_t_s => safe_std => :std_tail_t_s,
        :empirical_sigma_zeta => mean => :mean_empirical_sigma_zeta,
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
    env_det = make_env(LOGD_MEAN, 0.0)
    theory_f = optimal_preallocation(PHYS_REF, env_det)
    sigma_crit = calculate_theoretical_threshold(PHYS_REF, env_det)
    sigma_f_values, sigma_f_maximum = build_sigma_f_values(theory_f)

    CSV.write(METADATA_PATH, make_metadata(theory_f, sigma_crit, sigma_f_maximum, sigma_f_values))
    manifest = build_manifest(sigma_f_values, sigma_f_maximum)
    completed = completed_run_keys()
    CSV.write(MANIFEST_PATH, manifest)

    println("supp_R2_randomD_fixedC_competition: mode=$(MODE), outdir=$(OUTDIR)")
    full_grid_runs = length(sigma_f_values) * length(SIGMA_ZETA_VALUES) * N_REPS
    println("grid: $(length(sigma_f_values)) sigma_f x $(length(SIGMA_ZETA_VALUES)) sigma_zeta x $(N_REPS) reps = $(full_grid_runs) global runs")
    println("shard: $(SHARD_INDEX)/$(SHARD_COUNT), assigned runs=$(nrow(manifest))")
    println("theory_f=$(round(theory_f, digits=6)), sigma_f_max=$(round(sigma_f_maximum, digits=6)), sigma_crit=$(round(sigma_crit, digits=6))")

    for (row_index, row) in enumerate(eachrow(manifest))
        sigma_f = Float64(row.sigma_f)
        sigma_zeta = Float64(row.sigma_zeta)
        rep = Int(row.rep)
        key = run_key(sigma_f, sigma_zeta, rep)
        if key in completed
            manifest.status[row_index] = "completed_previous"
            continue
        end

        run_id = String(row.run_id)
        run_seed = Int(row.run_seed)
        env_seed = Int(row.env_seed)
        pheno_seed = Int(row.pheno_seed)
        manifest.status[row_index] = "running"
        manifest.started_at[row_index] = string(now())

        println("run $(row_index)/$(nrow(manifest)): sigma_f=$(round(sigma_f, digits=6)), sigma_zeta=$(round(sigma_zeta, digits=3)), rep=$(rep), env_seed=$(env_seed), pheno_seed=$(pheno_seed)")
        p_env = make_env(LOGD_MEAN, sigma_zeta)
        resident = make_genotype(1, theory_f, 0.0)
        mutant = make_genotype(2, theory_f, sigma_f)
        env_history = generate_environment_history(p_env, env_seed)
        Random.seed!(pheno_seed)
        trace, stopping_reason = simulate_competition(p_env, resident, mutant, p_sample, env_history)

        summary = summarize_competition(
            run_id,
            trace,
            stopping_reason,
            sigma_f,
            sigma_f_maximum,
            sigma_zeta,
            rep,
            run_seed,
            env_seed,
            pheno_seed,
            theory_f,
            sigma_crit,
        )
        append_csv(RUNS_PATH, DataFrame([summary]))
        if SAVE_TRACE
            append_csv(TRACE_PATH, trace_sample(run_id, trace, sigma_f, sigma_zeta, rep))
        end

        manifest.status[row_index] = "completed"
        manifest.finished_at[row_index] = string(now())
        manifest.final_cycle[row_index] = summary.final_cycle
        manifest.stopping_reason[row_index] = stopping_reason

        if row_index % MANIFEST_WRITE_EVERY == 0
            CSV.write(MANIFEST_PATH, manifest)
            write_aggregated_table()
        end
    end

    CSV.write(MANIFEST_PATH, manifest)
    write_aggregated_table()
    println("outputs written to $(OUTDIR)")
end

main()
