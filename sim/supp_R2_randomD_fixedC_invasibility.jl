# Rare-mutant invasibility, M=2 resources, random dilution D, fixed supply c.
# Resident and mutant share the mean allocation f=f_opt and differ in variability sigma_f; the mutant starts at
# relative abundance SUPP_INV_INITIAL_MUTANT_FRACTION, no mutation. The invasion fitness is estimated downstream as
# final_delta_logratio / final_cycle. Configured through SUPP_INV_* environment variables; output in
# data/sims/$SUPP_INV_OUTDIR. NOTE: the column `sigma_zeta` stores the imposed dilution noise sigma_D.

using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Dates, Printf, Random, Statistics

include("common.jl")

const MODE = lowercase(strip(get(ENV, "SUPP_INV_MODE", "full")))
const VALID_MODES = Set(["smoke", "pilot", "full"])
MODE in VALID_MODES || error("SUPP_INV_MODE must be one of smoke, pilot, full; got $(MODE)")
const SHARD_COUNT = parse_int_env("SUPP_INV_SHARD_COUNT", 1)
const SHARD_INDEX = parse_int_env("SUPP_INV_SHARD_INDEX", 1)
SHARD_COUNT >= 1 || error("SUPP_INV_SHARD_COUNT must be >= 1")
1 <= SHARD_INDEX <= SHARD_COUNT || error("SUPP_INV_SHARD_INDEX must satisfy 1 <= index <= count")
const SHARD_SUFFIX = SHARD_COUNT > 1 ? "_shard$(lpad(string(SHARD_INDEX), 2, '0'))of$(lpad(string(SHARD_COUNT), 2, '0'))" : ""

const OUTDIR_NAME = get(
    ENV,
    "SUPP_INV_OUTDIR",
    MODE == "full" ?
        "supp_R2_randomD_fixedC_invasibility_v01$(SHARD_SUFFIX)" :
        "supp_R2_randomD_fixedC_invasibility_v01_$(MODE)$(SHARD_SUFFIX)",
)
const OUTDIR = datadir("sims", OUTDIR_NAME)
mkpath(OUTDIR)

const RUNS_PATH = joinpath(OUTDIR, "invasibility_runs.csv")
const AGG_PATH = joinpath(OUTDIR, "invasibility_aggregated.csv")
const TRACE_PATH = joinpath(OUTDIR, "invasibility_trace_samples.csv")
const MANIFEST_PATH = joinpath(OUTDIR, "manifest.csv")
const METADATA_PATH = joinpath(OUTDIR, "metadata.csv")

const RESUME = get(ENV, "SUPP_INV_RESUME", "1") == "1"
const SAVE_TRACE = get(ENV, "SUPP_INV_SAVE_TRACE", MODE == "full" ? "0" : "1") == "1"

const PHYS_REF = PhysioPars(
    λ_m = 2.85,
    λ_s = 1.1,
    τ_0 = 1.0,
    lag_type = "carbon",
)

const DIST_TYPE = get(ENV, "SUPP_INV_PHENO_DIST", "beta")
const LOGD_MEAN = parse_float_env("SUPP_INV_LOGD_MEAN", 1.9459101490553132)
const D_VALUE = exp(LOGD_MEAN)
const C0_REF = parse_float_env("SUPP_INV_C0_REF", 1.0e12)
const BASE_SEED = parse_int_env("SUPP_INV_BASE_SEED", 20260513)
const SIGMA_ZETA_VALUES = parse_float_list_env("SUPP_INV_SIGMA_ZETA_VALUES", MODE == "smoke" ? [0.8, 1.5] : [0.8, 1.5])

const SIGMA_F_MIN = parse_float_env("SUPP_INV_SIGMA_F_MIN", 1.0e-3)
const SIGMA_F_MAX_FRAC = parse_float_env("SUPP_INV_SIGMA_F_MAX_FRAC", 0.97)
const SIGMA_F_COUNT = parse_int_env("SUPP_INV_SIGMA_F_COUNT", MODE == "smoke" ? 2 : (MODE == "pilot" ? 5 : 10))
const SIGMA_F_VALUES_ENV = strip(get(ENV, "SUPP_INV_SIGMA_F_VALUES", ""))
const PAIR_TABLE_PATH = strip(get(ENV, "SUPP_INV_PAIR_TABLE", ""))

const N_REPS = parse_int_env("SUPP_INV_REPS", MODE == "smoke" ? 1 : (MODE == "pilot" ? 3 : 10))
const REP_START = parse_int_env("SUPP_INV_REP_START", 1)
const REP_END = parse_int_env("SUPP_INV_REP_END", N_REPS)
REP_START >= 1 || error("SUPP_INV_REP_START must be >= 1")
REP_END >= REP_START || error("SUPP_INV_REP_END must be >= SUPP_INV_REP_START")
const REP_VALUES = collect(REP_START:REP_END)
const NPHENO = parse_int_env("SUPP_INV_NPHENO", MODE == "smoke" ? 31 : 101)
const INITIAL_MUTANT_FRACTION = parse_float_env("SUPP_INV_INITIAL_MUTANT_FRACTION", 1.0e-7)
0.0 < INITIAL_MUTANT_FRACTION < 1.0 || error("SUPP_INV_INITIAL_MUTANT_FRACTION must be in (0,1)")

const NCYCLES_MAX = parse_int_env("SUPP_INV_NCYCLES_MAX", MODE == "smoke" ? 200 : (MODE == "pilot" ? 5000 : 20000))
const MIN_CYCLES = parse_int_env("SUPP_INV_MIN_CYCLES", MODE == "smoke" ? 25 : (MODE == "pilot" ? 500 : 3000))
const STOP_DELTA_LOGRATIO = parse_float_env("SUPP_INV_STOP_DELTA_LOGRATIO", 6.0)
const STOP_WINDOW = parse_int_env("SUPP_INV_STOP_WINDOW", MODE == "smoke" ? 20 : (MODE == "pilot" ? 250 : 750))
const STOP_CHECK_EVERY = parse_int_env("SUPP_INV_STOP_CHECK_EVERY", MODE == "smoke" ? 5 : 50)
const TAIL_WINDOW = parse_int_env("SUPP_INV_TAIL_WINDOW", MODE == "smoke" ? 50 : (MODE == "pilot" ? 1000 : 2500))
const WEAK_WIN_DELTA = parse_float_env("SUPP_INV_WEAK_WIN_DELTA", 1.0)
const TRACE_STEP = parse_int_env("SUPP_INV_TRACE_STEP", MODE == "full" ? 1000 : 25)
const MANIFEST_WRITE_EVERY = parse_int_env("SUPP_INV_MANIFEST_WRITE_EVERY", 25)

const BIOMASS_FLOOR = 1.0e-300

safe_std(x) = length(x) > 1 ? std(x) : 0.0
key_float(x::Float64) = round(x; digits = 10)
run_key(sz::Float64, sf_res::Float64, sf_mut::Float64, rep::Int) =
    (key_float(sz), key_float(sf_res), key_float(sf_mut), rep)
run_slug(sz::Float64, sf_res::Float64, sf_mut::Float64, rep::Int) =
    "sz_$(slug(sz; digits = 3))__sres_$(slug(sf_res; digits = 6))__smut_$(slug(sf_mut; digits = 6))__rep_$(rep)"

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

function build_sigma_f_values(theory_f::Float64)
    sigma_f_maximum = EvoPhenotypes.Evolution.sigma_f_max(theory_f)
    if !isempty(SIGMA_F_VALUES_ENV)
        values = parse_float_list_env("SUPP_INV_SIGMA_F_VALUES", Float64[])
    elseif !isempty(PAIR_TABLE_PATH)
        pairs = CSV.read(PAIR_TABLE_PATH, DataFrame)
        values = unique(vcat(Float64.(pairs.sigma_f_resident), Float64.(pairs.sigma_f_mutant)))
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
            "mode", "outdir", "script", "resume", "save_trace",
            "phys_lambda_m", "phys_lambda_s", "phys_tau0", "lag_type",
            "dist_type", "logd_mean", "d_value", "c0_ref",
            "sigma_zeta_values", "sigma_f_values", "sigma_f_max",
            "n_reps", "rep_start", "rep_end", "rep_values", "pair_table",
            "npheno", "initial_mutant_fraction",
            "ncycles_max", "min_cycles", "stop_delta_logratio", "stop_window",
            "stop_check_every", "tail_window", "weak_win_delta", "trace_step",
            "base_seed", "environment_rng", "phenotype_rng",
            "shard_index", "shard_count", "shard_rule",
            "theory_f", "sigma_crit", "note",
        ],
        value = [
            MODE, OUTDIR_NAME, "sim/supp_R2_randomD_fixedC_invasibility.jl", string(RESUME), string(SAVE_TRACE),
            string(PHYS_REF.λ_m), string(PHYS_REF.λ_s), string(PHYS_REF.τ_0), PHYS_REF.lag_type,
            DIST_TYPE, string(LOGD_MEAN), string(D_VALUE), string(C0_REF),
            join(string.(SIGMA_ZETA_VALUES), ","), join(string.(sigma_f_values), ","), string(sigma_f_maximum),
            string(N_REPS), string(REP_START), string(REP_END), join(string.(REP_VALUES), ","), PAIR_TABLE_PATH,
            string(NPHENO), string(INITIAL_MUTANT_FRACTION),
            string(NCYCLES_MAX), string(MIN_CYCLES), string(STOP_DELTA_LOGRATIO), string(STOP_WINDOW),
            string(STOP_CHECK_EVERY), string(TAIL_WINDOW), string(WEAK_WIN_DELTA), string(TRACE_STEP),
            string(BASE_SEED), "matched by sigma_zeta and replicate across the sigma_f resident-mutant grid",
            "separate per full run",
            string(SHARD_INDEX), string(SHARD_COUNT),
            "global row index assigned when mod(global_index - 1, shard_count) == shard_index - 1",
            string(theory_f), string(sigma_crit),
            "Rare-mutant fixed-strategy invasibility. Resident and mutant have f=f_opt and specified sigma_f. The mutant starts at low relative abundance; no mutation and no biomass pruning occur during the assay.",
        ],
    )
end

function build_manifest(sigma_f_values::Vector{Float64}, sigma_f_maximum::Float64)
    rows = DataFrame(
        run_id = String[],
        mode = String[],
        sigma_zeta = Float64[],
        sigma_f_resident = Float64[],
        sigma_f_mutant = Float64[],
        sigma_f_resident_relative = Float64[],
        sigma_f_mutant_relative = Float64[],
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

    planned_pairs = []
    if !isempty(PAIR_TABLE_PATH)
        pair_table = CSV.read(PAIR_TABLE_PATH, DataFrame)
        for pair in eachrow(pair_table)
            sigma_zeta = Float64(pair.sigma_zeta)
            sigma_f_resident = Float64(pair.sigma_f_resident)
            sigma_f_mutant = Float64(pair.sigma_f_mutant)
            sz_index = findfirst(x -> abs(x - sigma_zeta) <= 1.0e-8, SIGMA_ZETA_VALUES)
            isnothing(sz_index) && error("sigma_zeta=$(sigma_zeta) is not in SUPP_INV_SIGMA_ZETA_VALUES")
            res_index = nearest_index(sigma_f_values, sigma_f_resident)
            mut_index = nearest_index(sigma_f_values, sigma_f_mutant)
            push!(planned_pairs, (sz_index, sigma_zeta, res_index, sigma_f_resident, mut_index, sigma_f_mutant))
        end
    else
        for (sz_index, sigma_zeta) in enumerate(SIGMA_ZETA_VALUES),
            (res_index, sigma_f_resident) in enumerate(sigma_f_values),
            (mut_index, sigma_f_mutant) in enumerate(sigma_f_values)
            push!(planned_pairs, (sz_index, sigma_zeta, res_index, sigma_f_resident, mut_index, sigma_f_mutant))
        end
    end

    global_index = 0
    for (sz_index, sigma_zeta, res_index, sigma_f_resident, mut_index, sigma_f_mutant) in planned_pairs,
        rep in REP_VALUES
        global_index += 1
        if mod(global_index - 1, SHARD_COUNT) != SHARD_INDEX - 1
            continue
        end
        env_seed = BASE_SEED + 10_000 * sz_index + rep
        pheno_seed = BASE_SEED + 1_000_000 + 100_000 * sz_index + 1_000 * res_index + 10 * mut_index + rep
        push!(rows, (
            run_slug(sigma_zeta, sigma_f_resident, sigma_f_mutant, rep),
            MODE,
            sigma_zeta,
            sigma_f_resident,
            sigma_f_mutant,
            sigma_f_resident / sigma_f_maximum,
            sigma_f_mutant / sigma_f_maximum,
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

function nearest_index(values::Vector{Float64}, value::Float64)
    idx = argmin(abs.(values .- value))
    abs(values[idx] - value) <= 1.0e-8 || error("Value $(value) is not in sigma_f_values")
    return idx
end

function completed_run_keys()
    if !(RESUME && isfile(RUNS_PATH))
        return Set{Tuple{Float64, Float64, Float64, Int}}()
    end
    old = CSV.read(RUNS_PATH, DataFrame)
    return Set(run_key(Float64(r.sigma_zeta), Float64(r.sigma_f_resident), Float64(r.sigma_f_mutant), Int(r.rep)) for r in eachrow(old))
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
    if minimum(recent.delta_logratio) > STOP_DELTA_LOGRATIO
        return "mutant_invasion_threshold"
    elseif maximum(recent.delta_logratio) < -STOP_DELTA_LOGRATIO
        return "resident_resistance_threshold"
    end
    return ""
end

function simulate_invasibility(
    p_env::EnvPars,
    resident::Genotype,
    mutant::Genotype,
    p_sample::EvoSimPars,
    env_history::DataFrame,
)
    biomass_total = stat_totalbiomas(p_env)
    b = [(1.0 - INITIAL_MUTANT_FRACTION) * biomass_total, INITIAL_MUTANT_FRACTION * biomass_total]
    genotypes = [resident, mutant]
    initial_logratio = log((b[2] + BIOMASS_FLOOR) / (b[1] + BIOMASS_FLOOR))
    stopping_reason = "max_cycles"

    rows = DataFrame(
        cycle = Int[],
        resident_b = Float64[],
        mutant_b = Float64[],
        total_b = Float64[],
        mutant_fraction = Float64[],
        logratio = Float64[],
        delta_logratio = Float64[],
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
        initial_logratio,
        0.0,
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
        delta_logratio = logratio - initial_logratio

        push!(rows, (
            d,
            resident_b,
            mutant_b,
            total_b,
            mutant_fraction,
            logratio,
            delta_logratio,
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

    return rows, stopping_reason, initial_logratio
end

function classify_outcome(stopping_reason::String, tail::DataFrame)
    if stopping_reason == "mutant_invasion_threshold"
        return 1, "mutant"
    elseif stopping_reason == "resident_resistance_threshold"
        return -1, "resident"
    elseif stopping_reason == "numerical_failure"
        return 0, "numerical_failure"
    end
    if nrow(tail) == 0
        return 0, "unresolved"
    elseif minimum(tail.delta_logratio) > WEAK_WIN_DELTA
        return 1, "mutant_tail"
    elseif maximum(tail.delta_logratio) < -WEAK_WIN_DELTA
        return -1, "resident_tail"
    else
        return 0, "unresolved"
    end
end

function fit_tail_slope(cycles::AbstractVector, values::AbstractVector)
    n = length(cycles)
    n < 2 && return 0.0
    x = Float64.(cycles)
    y = Float64.(values)
    xbar = mean(x)
    ybar = mean(y)
    denom = sum((x .- xbar).^2)
    denom <= 0.0 && return 0.0
    return sum((x .- xbar) .* (y .- ybar)) / denom
end

function summarize_invasibility(
    run_id::String,
    trace::DataFrame,
    stopping_reason::String,
    sigma_zeta::Float64,
    sigma_f_resident::Float64,
    sigma_f_mutant::Float64,
    sigma_f_maximum::Float64,
    rep::Int,
    run_seed::Int,
    env_seed::Int,
    pheno_seed::Int,
    theory_f::Float64,
    sigma_crit::Float64,
    resident::Genotype,
    mutant::Genotype,
)
    body = trace[trace.cycle .> 0, :]
    final_cycle = maximum(trace.cycle)
    tail_start = max(1, final_cycle - TAIL_WINDOW + 1)
    tail = body[body.cycle .>= tail_start, :]
    winner_score, winner_label = classify_outcome(stopping_reason, tail)
    tail_slope = nrow(tail) > 1 ? fit_tail_slope(tail.cycle, tail.delta_logratio) : 0.0
    final_delta = trace.delta_logratio[end]

    return (
        run_id = run_id,
        mode = MODE,
        sigma_zeta = sigma_zeta,
        sigma_f_resident = sigma_f_resident,
        sigma_f_mutant = sigma_f_mutant,
        sigma_f_resident_relative = sigma_f_resident / sigma_f_maximum,
        sigma_f_mutant_relative = sigma_f_mutant / sigma_f_maximum,
        rep = rep,
        run_seed = run_seed,
        env_seed = env_seed,
        pheno_seed = pheno_seed,
        theory_f = theory_f,
        resident_mean_f = resident.mean_phi.phi[1, 1],
        mutant_mean_f = mutant.mean_phi.phi[1, 1],
        sigma_f_max = sigma_f_maximum,
        sigma_crit = sigma_crit,
        npheno = NPHENO,
        initial_mutant_fraction = INITIAL_MUTANT_FRACTION,
        ncycles_max = NCYCLES_MAX,
        min_cycles = MIN_CYCLES,
        stop_delta_logratio = STOP_DELTA_LOGRATIO,
        stop_window = STOP_WINDOW,
        tail_window = TAIL_WINDOW,
        weak_win_delta = WEAK_WIN_DELTA,
        stopping_reason = stopping_reason,
        final_cycle = final_cycle,
        completion_fraction = final_cycle / NCYCLES_MAX,
        final_resident_b = trace.resident_b[end],
        final_mutant_b = trace.mutant_b[end],
        final_total_b = trace.total_b[end],
        final_mutant_fraction = trace.mutant_fraction[end],
        final_logratio = trace.logratio[end],
        final_delta_logratio = final_delta,
        tail_mean_delta_logratio = nrow(tail) > 0 ? mean(tail.delta_logratio) : NaN,
        tail_std_delta_logratio = nrow(tail) > 1 ? std(tail.delta_logratio) : 0.0,
        tail_min_delta_logratio = nrow(tail) > 0 ? minimum(tail.delta_logratio) : NaN,
        tail_max_delta_logratio = nrow(tail) > 0 ? maximum(tail.delta_logratio) : NaN,
        tail_slope_delta_logratio = tail_slope,
        tail_mean_mutant_fraction = nrow(tail) > 0 ? mean(tail.mutant_fraction) : NaN,
        tail_mean_t_s = nrow(tail) > 0 ? mean(tail.t_s) : NaN,
        tail_std_t_s = nrow(tail) > 1 ? std(tail.t_s) : 0.0,
        empirical_sigma_zeta = nrow(body) > 1 ? std(body.zeta_i) : 0.0,
        min_log10_total_b = minimum(log10.(trace.total_b .+ BIOMASS_FLOOR)),
        winner_score = winner_score,
        winner_label = winner_label,
        threshold_outcome = stopping_reason in ("mutant_invasion_threshold", "resident_resistance_threshold"),
    )
end

function trace_sample(run_id::String, trace::DataFrame, sigma_zeta::Float64, sigma_f_resident::Float64, sigma_f_mutant::Float64, rep::Int)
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
        :sigma_zeta => fill(sigma_zeta, nrow(sample)),
        :sigma_f_resident => fill(sigma_f_resident, nrow(sample)),
        :sigma_f_mutant => fill(sigma_f_mutant, nrow(sample)),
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
        groupby(run_rows, [:sigma_zeta, :sigma_f_resident, :sigma_f_mutant, :sigma_f_resident_relative, :sigma_f_mutant_relative, :theory_f, :sigma_crit]),
        nrow => :n_reps_completed,
        :completion_fraction => mean => :mean_completion_fraction,
        :final_cycle => mean => :mean_final_cycle,
        :final_delta_logratio => mean => :mean_final_delta_logratio,
        :final_delta_logratio => safe_std => :std_final_delta_logratio,
        :tail_mean_delta_logratio => mean => :mean_tail_delta_logratio,
        :tail_mean_delta_logratio => safe_std => :std_tail_delta_logratio,
        :tail_slope_delta_logratio => mean => :mean_tail_slope_delta_logratio,
        :tail_mean_mutant_fraction => mean => :mean_tail_mutant_fraction,
        :tail_mean_t_s => mean => :mean_tail_t_s,
        :empirical_sigma_zeta => mean => :mean_empirical_sigma_zeta,
        :min_log10_total_b => minimum => :min_log10_total_b,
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
    p_sample = make_sampling_pars()
    env_det = make_env(LOGD_MEAN, 0.0)
    theory_f = optimal_preallocation(PHYS_REF, env_det)
    sigma_crit = calculate_theoretical_threshold(PHYS_REF, env_det)
    sigma_f_values, sigma_f_maximum = build_sigma_f_values(theory_f)

    CSV.write(METADATA_PATH, make_metadata(theory_f, sigma_crit, sigma_f_maximum, sigma_f_values))
    manifest = build_manifest(sigma_f_values, sigma_f_maximum)
    completed = completed_run_keys()
    CSV.write(MANIFEST_PATH, manifest)

    println("supp_R2_randomD_fixedC_invasibility: mode=$(MODE), outdir=$(OUTDIR)")
    full_grid_runs = length(SIGMA_ZETA_VALUES) * length(sigma_f_values)^2 * N_REPS
    println("grid: $(length(SIGMA_ZETA_VALUES)) sigma_zeta x $(length(sigma_f_values)) resident sigma_f x $(length(sigma_f_values)) mutant sigma_f x $(N_REPS) reps = $(full_grid_runs) global runs")
    println("shard: $(SHARD_INDEX)/$(SHARD_COUNT), assigned runs=$(nrow(manifest))")
    println("theory_f=$(round(theory_f, digits=6)), sigma_f_max=$(round(sigma_f_maximum, digits=6)), sigma_crit=$(round(sigma_crit, digits=6))")

    for (row_index, row) in enumerate(eachrow(manifest))
        sigma_zeta = Float64(row.sigma_zeta)
        sigma_f_resident = Float64(row.sigma_f_resident)
        sigma_f_mutant = Float64(row.sigma_f_mutant)
        rep = Int(row.rep)
        key = run_key(sigma_zeta, sigma_f_resident, sigma_f_mutant, rep)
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

        println(
            "run $(row_index)/$(nrow(manifest)): sigma_zeta=$(round(sigma_zeta, digits=3)), ",
            "sigma_f_res=$(round(sigma_f_resident, digits=6)), sigma_f_mut=$(round(sigma_f_mutant, digits=6)), ",
            "rep=$(rep), env_seed=$(env_seed), pheno_seed=$(pheno_seed)",
        )
        p_env = make_env(LOGD_MEAN, sigma_zeta)
        resident = make_genotype(1, theory_f, sigma_f_resident)
        mutant = make_genotype(2, theory_f, sigma_f_mutant)
        env_history = generate_environment_history(p_env, env_seed)
        Random.seed!(pheno_seed)
        trace, stopping_reason, _ = simulate_invasibility(p_env, resident, mutant, p_sample, env_history)

        summary = summarize_invasibility(
            run_id,
            trace,
            stopping_reason,
            sigma_zeta,
            sigma_f_resident,
            sigma_f_mutant,
            sigma_f_maximum,
            rep,
            run_seed,
            env_seed,
            pheno_seed,
            theory_f,
            sigma_crit,
            resident,
            mutant,
        )
        append_csv(RUNS_PATH, DataFrame([summary]))
        if SAVE_TRACE
            append_csv(TRACE_PATH, trace_sample(run_id, trace, sigma_zeta, sigma_f_resident, sigma_f_mutant, rep))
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
