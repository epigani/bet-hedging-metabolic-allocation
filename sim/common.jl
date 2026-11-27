using EvoPhenotypes
using StatsFuns
using Roots
using Printf

parse_int_env(name::String, default::Int) = haskey(ENV, name) ? parse(Int, ENV[name]) : default
parse_float_env(name::String, default::Float64) = haskey(ENV, name) ? parse(Float64, ENV[name]) : default

function parse_float_list_env(name::String, default::Vector{Float64})
    if !haskey(ENV, name)
        return default
    end
    stripped = strip(ENV[name])
    isempty(stripped) && return default
    return [parse(Float64, strip(x)) for x in split(stripped, ",") if !isempty(strip(x))]
end

function parse_string_list_env(name::String, default::Vector{String})
    if !haskey(ENV, name)
        return default
    end
    stripped = strip(ENV[name])
    isempty(stripped) && return default
    return [strip(x) for x in split(stripped, ",") if !isempty(strip(x))]
end

function get_zeta_params(target_sigma_zeta::Float64)
    target_var = target_sigma_zeta^2
    if target_var < 1e-10
        return 0.0, 0.0
    end

    f(alpha) = begin
        λ = exp(normlogpdf(alpha) - normlogcdf(-alpha))
        var_alpha = (1.0 + alpha * λ - λ^2) / (λ - alpha)^2
        return var_alpha - target_var
    end

    alpha_min, alpha_max = -20.0, 20.0
    while f(alpha_min) > 0
        alpha_min *= 2.0
    end
    while f(alpha_max) < 0
        alpha_max *= 2.0
    end

    alpha_root = find_zero(f, (alpha_min, alpha_max))
    λ_root = exp(normlogpdf(alpha_root) - normlogcdf(-alpha_root))
    sigma_underlying = 1.0 / (λ_root - alpha_root)
    mu_underlying = -1.0 - alpha_root * sigma_underlying
    return mu_underlying, sigma_underlying
end

function make_noise_env(; R::Int = 2, D::Float64, sigma_zeta::Float64, c_0::Float64, sigma_c_0::Float64 = 0.0, distr_c_0::String = "constant", distr_D::String = "lognormal")
    if distr_D == "lognormal"
        mu_z, sigma_z = get_zeta_params(sigma_zeta)
    elseif distr_D == "gamma_logD"
        mu_z, sigma_z = 0.0, 0.0
    else
        error("Unsupported distr_D in make_noise_env: $distr_D")
    end
    env0 = EnvPars(
        R = R,
        D = D,
        sigma_D = sigma_zeta,
        distr_D = distr_D,
        c_0 = c_0,
        sigma_c_0 = sigma_c_0,
        distr_c_0 = distr_c_0,
        trans_mat = zeros(R, R),
        mu_z = mu_z,
        sigma_z = sigma_z,
    )

    return EnvPars(
        R = env0.R,
        D = env0.D,
        sigma_D = env0.sigma_D,
        distr_D = env0.distr_D,
        c_0 = env0.c_0,
        sigma_c_0 = env0.sigma_c_0,
        distr_c_0 = env0.distr_c_0,
        trans_mat = generate_transition_matrix(env0, "constant"),
        mu_z = env0.mu_z,
        sigma_z = env0.sigma_z,
    )
end

slug(x::Float64; digits::Int = 3) = replace(@sprintf("%0.*f", digits, x), "." => "p", "-" => "m")
