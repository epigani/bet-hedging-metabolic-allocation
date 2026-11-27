#!/usr/bin/env julia
# Fixed-strategy four-genotype competition at points of the (lambda_opt tau_0 / r_opt, sigma_zeta) plane (gluconeogenic or carbon-source lag, M resources):
# homogeneous (H), now-or-later only (F: sigma_f > 0), all-in only (Q: sigma_q > 0), both (B). Same mean allocation, no mutations, no pruning.
# The environment history (resource transitions and dilutions) is shared by the four genotypes of a run; the phenotype sampling seed is per run.
#
# Configuration through environment variables:
#   FQRC_PLAN       plan CSV (required), FQRC_OUTDIR output name under data/sims (required), FQRC_SHARD "i/n" (rows i, i+n, ...)
#   FQRC_STOP_FRAC, FQRC_MIN_CYCLES, FQRC_HOLD   dominance rule: max fraction > STOP_FRAC held for HOLD consecutive cycles after >= MIN_CYCLES cycles
#   FQRC_LOGD_MAX   cap on log D;   FQRC_TRACE_EVERY   trace sampling
# Plan CSV columns: run_id, point, M, tau0, deltabar, sigma_D, sf, sq, spread_set, rep, ncycles, npheno, env_seed, pheno_seed, lambda_m, lambda_s
#   and optionally lag_type ("carbon" | "gluco"), f_mean (mean diagonal allocation), qw ("_"-joined weights q_k, k = 1..M-1, of the target (b + k) mod M:
#   mean off-diagonal allocation (1 - f) q_k), pw ("_"-joined probabilities of the switch b -> (b + k) mod M, circulant matrix).
using DrWatson
@quickactivate "EvoPhenotypes"
using EvoPhenotypes
using CSV, DataFrames, Random, Statistics, Printf, Dates, Distributions

const PLAN = ENV["FQRC_PLAN"]
const OUTNAME = ENV["FQRC_OUTDIR"]
const SHARD = split(get(ENV, "FQRC_SHARD", "1/1"), "/")
const SHARD_I = parse(Int, SHARD[1]); const SHARD_N = parse(Int, SHARD[2])
const OUTDIR = datadir("sims", OUTNAME * (SHARD_N > 1 ? "_shard$(lpad(SHARD_I, 2, '0'))of$(lpad(SHARD_N, 2, '0'))" : ""))
const C0 = 1.0e12
const TRACE_EVERY = parse(Int, get(ENV, "FQRC_TRACE_EVERY", "50"))
const STOP_FRAC = parse(Float64, get(ENV, "FQRC_STOP_FRAC", "0.9999"))
const MIN_CYCLES = parse(Int, get(ENV, "FQRC_MIN_CYCLES", "2000"))
const HOLD = parse(Int, get(ENV, "FQRC_HOLD", "1"))          # consecutive cycles the leader must stay above STOP_FRAC (1 = old rule)
const LOGD_MAX = parse(Float64, get(ENV, "FQRC_LOGD_MAX", "Inf"))  # cap on log D (numerical: exp(log D) overflows / b underflows beyond ~700)
const SLOPE_WINDOW = (200, 2000)
mkpath(OUTDIR)

function next_state(trans, C_old)
    u = rand(); acc = 0.0
    for j in axes(trans, 2)
        acc += trans[C_old, j]
        u <= acc && return j
    end
    return size(trans, 2)
end

function run_one(r)
    M = r.M
    p_phys = PhysioPars(λ_m = r.lambda_m, λ_s = r.lambda_s, τ_0 = r.tau0, lag_type = hasproperty(r, :lag_type) ? String(r.lag_type) : "carbon")
    p_env = EnvPars(R = M, D = exp(r.deltabar), sigma_D = r.sigma_D, distr_D = "gamma_logD", c_0 = C0, sigma_c_0 = 0.0,
        distr_c_0 = "constant", trans_mat = zeros(M, M))
    f = hasproperty(r, :f_mean) ? Float64(r.f_mean) : allocation_from_grate(r.lambda_s / (1 + r.tau0 * r.lambda_s / r.deltabar), p_phys)
    λopt = grate_from_allocation(f, p_phys)
    qw = hasproperty(r, :qw) ? parse.(Float64, split(String(r.qw), "_")) : fill(1 / (M - 1), M - 1)
    phi = [row == col ? f : (1 - f) * qw[mod(row - col, M)] for row in 1:M, col in 1:M]
    specs = [(0.0, 0.0), (r.sf, 0.0), (0.0, r.sq), (r.sf, r.sq)]   # H, F, Q, B
    names = ["H", "F", "Q", "B"]
    genotypes = [Genotype(i, EvoPhenotypes.Evolution.project_mean_allocation_to_feasible_sigma(AllocationMatrix(copy(phi)), s[1], "beta"), s[1], s[2]) for (i, s) in enumerate(specs)]
    p_sample = EvoSimPars(Ncycles = 1, S_0 = 4, inv_time = Inf, inv_type = "mutation_cf_fixedq", sigma_m_phi = 0.0, sigma_m_sf = 0.0,
        sigma_m_sq = 0.0, l_n0 = -5.0, l_thr = -300.0, print_step = 1, print_only_final = true, fixed_time_invasion = false,
        init_alloc = 0.5, init_biomass_mode = "equal", n_cells_per_unit = -1.0, sigma_pheno_init = 0.0,
        n_pheno_per_strain = r.npheno, pheno_dist = "beta", extinction_mode = "none")
    pw = hasproperty(r, :pw) ? parse.(Float64, split(String(r.pw), "_")) : fill(1 / (M - 1), M - 1)
    trans = zeros(M, M); for b in 1:M, k in 1:M-1; trans[b, mod1(b + k, M)] = pw[k]; end
    Random.seed!(r.env_seed)   # environment history, identical for all runs sharing env_seed
    n = r.ncycles
    Cold = Vector{Int}(undef, n); Cnew = Vector{Int}(undef, n); Dh = Vector{Float64}(undef, n)
    C = 1
    for d in 1:n
        Cold[d] = C; Cnew[d] = next_state(trans, C); Dh[d] = min(draw_dilution(p_env), exp(LOGD_MAX)); C = Cnew[d]
    end
    Random.seed!(r.pheno_seed)
    b = fill(stat_totalbiomas(p_env) / 4, 4)
    tr = DataFrame(run_id = String[], cycle = Int[], fH = Float64[], fF = Float64[], fQ = Float64[], fB = Float64[], total = Float64[])
    reason = "max_cycles"; dfin = n; run_ok = 0
    lf = Vector{Vector{Float64}}()
    for d in 1:n
        b_ph, phi_ph, idx = expand_phenotypes(b, genotypes, p_sample)
        λv = [grate_from_allocation(p.phi[Cnew[d], Cnew[d]], p_phys) for p in phi_ph]
        Tv = [t_lag(p.phi[Cnew[d], Cold[d]] / p.phi[Cnew[d], Cnew[d]], p_phys) for p in phi_ph]
        bn_ph, _ = onecycle_dilution(λv, Tv, b_ph, C0, Dh[d], -1.0)
        b = max.(aggregate_strains(bn_ph, idx, 4), 1e-300)
        fr = b ./ sum(b)
        push!(lf, log.(fr))
        if d % TRACE_EVERY == 0 || d == 1
            push!(tr, (r.run_id, d, fr[1], fr[2], fr[3], fr[4], sum(b)))
        end
        run_ok = maximum(fr) > STOP_FRAC ? run_ok + 1 : 0
        if d >= MIN_CYCLES && run_ok >= HOLD
            reason = "dominance"; dfin = d; push!(tr, (r.run_id, d, fr[1], fr[2], fr[3], fr[4], sum(b))); break
        end
    end
    fr = b ./ sum(b)
    # early log-ratio slope relative to H (all four types still at O(1) frequency)
    lo, hi = SLOPE_WINDOW; hi = min(hi, dfin)
    slopes = [NaN, NaN, NaN]
    if hi > lo + 50
        xs = collect(lo:hi)
        for (k, col) in enumerate((2, 3, 4))
            ys = [lf[d][col] - lf[d][1] for d in lo:hi]
            slopes[k] = cov(xs, ys) / var(xs)
        end
    end
    res = (run_id = r.run_id, point = r.point, M = M, tau0 = r.tau0, deltabar = r.deltabar, sigma_D = r.sigma_D,
        lambda_opt_tau0 = λopt * r.tau0, f_opt = f, spread_set = r.spread_set, sf = r.sf, sq = r.sq, rep = r.rep,
        npheno = r.npheno, env_seed = r.env_seed, pheno_seed = r.pheno_seed, final_cycle = dfin, stopping_reason = reason,
        fH = fr[1], fF = fr[2], fQ = fr[3], fB = fr[4], winner = names[argmax(fr)],
        slope_F_vs_H = slopes[1], slope_Q_vs_H = slopes[2], slope_B_vs_H = slopes[3],
        logD_cap = LOGD_MAX, hold = HOLD, frac_cycles_capped = mean(log.(Dh) .>= LOGD_MAX - 1e-9),
        sigma_zeta_measured = begin   # sd/mean of delta = log(1 + c/b) on the resident biomass map (log space, no underflow), whole pre-generated history
            lb = log(stat_totalbiomas(p_env) / C0); δ = Float64[]
            for d in 1:n
                push!(δ, lb > 0 ? log1p(exp(-lb)) : -lb + log1p(exp(lb)))
                lb = (lb > 0 ? lb + log1p(exp(-lb)) : log1p(exp(lb))) - log(Dh[d])
            end
            std(δ) / mean(δ)
        end)
    return res, tr
end

function main()
    plan = CSV.read(PLAN, DataFrame)
    CSV.write(joinpath(OUTDIR, "manifest.csv"), plan[mod.(0:nrow(plan) - 1, SHARD_N) .== SHARD_I - 1, :])
    CSV.write(joinpath(OUTDIR, "metadata.csv"), DataFrame(
        key = ["script", "plan", "created", "genotypes", "random_D", "random_c", "transition_process", "phenotype_distribution", "mutation_kernel",
            "pruning", "seeding", "lineage_cap", "stopping_rule", "tail_window", "note"],
        value = ["sim/supp_manyR_regime_competition_gneo.jl", PLAN, string(now()),
            "H (sf=0,sq=0), F (sf>0), Q (sq>0), B (sf>0,sq>0); same mean phi: f_mean, weights qw (default uniform); equal initial biomass",
            "gamma_logD", "no (c0=1e12)", "circulant by offset (plan column pw; default symmetric uniform, no self transitions)", "beta in f (shared f), Dirichlet(q/sigma_q^2) per column",
            "none (fixed strategies)", "none", "equal initial biomass", "none", "dominance: max fraction > $(STOP_FRAC) held for $(HOLD) consecutive cycles after >= $(MIN_CYCLES) cycles, else max cycles (undecided); log D capped at $(LOGD_MAX)",
            "slopes of log(b_i/b_H) over cycles $(SLOPE_WINDOW[1])-$(SLOPE_WINDOW[2])", "env history shared by the 4 genotypes; per-run phenotype seed"]))
    runs_path = joinpath(OUTDIR, "runs.csv"); tr_path = joinpath(OUTDIR, "traces.csv")
    done = isfile(runs_path) ? Set(CSV.read(runs_path, DataFrame).run_id) : Set{String}()
    for (i, r) in enumerate(eachrow(plan))
        mod(i - 1, SHARD_N) == SHARD_I - 1 || continue
        r.run_id in done && continue
        t0 = time()
        res, tr = run_one(r)
        CSV.write(runs_path, DataFrame([res]); append = isfile(runs_path), writeheader = !isfile(runs_path))
        CSV.write(tr_path, tr; append = isfile(tr_path), writeheader = !isfile(tr_path))
        @printf("[%s] %s winner=%s fr=(%.3f %.3f %.3f %.3f) cycles=%d %s (%.0fs)\n", now(), r.run_id, res.winner, res.fH, res.fF, res.fQ, res.fB, res.final_cycle, res.stopping_reason, time() - t0)
        flush(stdout)
    end
end
main()
