module Parameters
using LinearAlgebra

export PhysioPars, EnvPars, EvoSimPars, AllocationMatrix, Genotype, validate_parameters

# === IMMUTABLE DATA STRUCTURES (Fixed Parameters) ===

"""
    PhysioPars
"""
Base.@kwdef struct PhysioPars
    λ_m::Float64          # Maximum theoretical growth rate
    λ_s::Float64          # Maximum growth rate in each condition (average)
    τ_0::Float64          # Reference lag time
    lag_type::String      # Lag functional form
end

"""
    EnvPars
"""
Base.@kwdef struct EnvPars
    R::Int                # Number of resources
    D::Float64            # Reference dilution factor setting the target mean log-dilution scale
    sigma_D::Float64      # Variation in log dilution factor (σD)
    distr_D::String       # Distribution type for D
    c_0::Float64          # Total resource concentration (c₀)
    sigma_c_0::Float64    # Variation in resource concentration (σc₀)
    distr_c_0::String     # Distribution type for c₀
    trans_mat::Matrix{Float64} # Transition matrix
    mu_z::Float64 = 0.0     # Latent variable for the truncated normal distribution for log(D)
    sigma_z::Float64 = 0.0  # Latent variable for the truncated normal distribution for log(D)
end

"""
    EvoSimPars
"""
Base.@kwdef struct EvoSimPars
    Ncycles::Int
    S_0::Int
    inv_time::Float64
    inv_type::String
    sigma_m_phi::Float64
    sigma_m_sf::Float64     # Mutazione del bet-hedging attuale (sigma_f)
    sigma_m_sq::Float64
    l_n0::Float64
    l_thr::Float64
    print_step::Int
    print_only_final::Bool
    fixed_time_invasion::Bool
    init_alloc::Union{String, Float64} 
    init_biomass_mode::String = "random"
    n_cells_per_unit::Float64 = -1.0 # Number of cells per unit of biomass #NEW
    sigma_pheno_init::Float64 = 0.0 
    n_pheno_per_strain::Int = 5
    pheno_dist::String = "beta"
    extinction_mode::String = "absolute"
    mutation_axis_mode::String = "independent"
    mutation_axis_f_prob::Float64 = 0.5
end


"""
    Phenotype
"""

struct AllocationMatrix
    phi::Array{Float64, 2} 
end

"""
    Genotype
"""

struct Genotype                    
    id::Int                       # unique identifier for the genotype
    mean_phi::AllocationMatrix    # The center of the distribution (mean)
    sigma_f::Float64              # Bet-hedging sulla risorsa corrente
    sigma_q::Float64              # Bet-hedging sulla risorsa futura
end


function validate_parameters(p_phys::PhysioPars, p_env::EnvPars)
    if p_env.R < 2
        error("The model requires R >= 2 resources.")
    end

    if p_env.D <= 1.0
        error("The reference dilution factor D must satisfy D > 1.")
    end

    if !(0.0 < p_phys.λ_s < p_phys.λ_m)
        error("Physiological parameters must satisfy 0 < λ_s < λ_m.")
    end

    if p_phys.τ_0 < 0.0
        error("The lag timescale τ_0 must satisfy τ_0 >= 0.")
    end

    if p_env.sigma_D < 0.0
        error("The dilution variability sigma_D must satisfy sigma_D >= 0.")
    end

    if p_env.sigma_c_0 < 0.0
        error("The concentration variability sigma_c_0 must satisfy sigma_c_0 >= 0.")
    end

    if !(p_phys.lag_type in ("carbon", "gluco"))
        error("Invalid lag type: $(p_phys.lag_type). Use \"carbon\" or \"gluco\".")
    end

    if !(p_env.distr_D in ("lognormal", "gamma_logD", "binary", "loguniform"))
        error("Invalid dilution distribution type: $(p_env.distr_D).")
    end

    if !(p_env.distr_c_0 in ("constant", "lognormal", "binary", "normal"))
        error("Invalid concentration distribution type: $(p_env.distr_c_0).")
    end

    if p_env.distr_c_0 == "binary" && p_env.sigma_c_0 >= 1.0
        error("Binary concentration noise requires sigma_c_0 < 1.")
    end

    return nothing
end


end # module Parameters
