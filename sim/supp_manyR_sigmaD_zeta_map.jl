#!/usr/bin/env julia
# Map (deltabar, sigma_D) -> sigma_zeta = sd(delta)/mean(delta) on the stationary resident biomass map b' = (b + c)/D, delta = log(1 + c/b),
# with log D ~ Gamma(shape 1/sigma_D^2, scale deltabar sigma_D^2) capped at LOGD_MAX (same cap as the competition runs).
# Environment variables: MAP_N (steps per cell), MAP_OUT, FQRC_LOGD_MAX.  Computed in log b (no underflow). Output: MAP_OUT (default data/supporting/supp_manyR_sigmaD_to_sigma_zeta_map.csv; columns deltabar, sigma_D, sigma_zeta, mean_delta, frac_capped).
using Distributions, Random, Statistics, CSV, DataFrames, Base.Threads
const LOGD_MAX = parse(Float64, get(ENV, "FQRC_LOGD_MAX", "600"))
const N = parse(Int, get(ENV, "MAP_N", "1000000"))
const DBARS = exp.(range(log(0.3), log(24.0); length = 14))
const SDS = vcat([0.01, 0.02, 0.04, 0.07], collect(0.1:0.1:3.4))   # fine low end: targets sigma_zeta < 0.1 need sigma_D < 0.1

function cell(db, sd, seed)
    rng = Xoshiro(seed)
    g = Gamma(1 / sd^2, db * sd^2)
    lb = -log(expm1(db))
    s1 = 0.0; s2 = 0.0; nc = 0; burn = 5000
    for d in 1:(N + burn)
        δ = lb > 0 ? log1p(exp(-lb)) : -lb + log1p(exp(lb))
        if d > burn; s1 += δ; s2 += δ * δ; end
        lD = rand(rng, g)
        lD >= LOGD_MAX && (nc += 1; lD = LOGD_MAX)
        lb = (lb > 0 ? lb + log1p(exp(-lb)) : log1p(exp(lb))) - lD
    end
    m = s1 / N
    return (deltabar = db, sigma_D = sd, sigma_zeta = sqrt(s2 / N - m^2) / m, mean_delta = m, frac_capped = nc / (N + burn))
end

cells = [(db, sd) for db in DBARS for sd in SDS]
out = Vector{NamedTuple}(undef, length(cells))
@threads for i in eachindex(cells)
    out[i] = cell(cells[i][1], cells[i][2], 20261008 + i)
end
const MAP_OUT = get(ENV, "MAP_OUT", joinpath(@__DIR__, "..", "data", "supporting", "supp_manyR_sigmaD_to_sigma_zeta_map.csv"))
mkpath(dirname(MAP_OUT))
CSV.write(MAP_OUT, DataFrame(out))
println("written ", length(out), " cells")
