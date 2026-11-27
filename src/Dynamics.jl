module Dynamics

using LinearAlgebra, Roots
using ..Parameters
using ..Physiology
using ..Environment
using ..Evolution 
using UnPack
using Statistics, StatsBase

export find_depletion_time, onecycle_dilution, print_state, run_dynamics

# === CORE GROWTH DYNAMICS FUNCTIONS ===

"""
    find_depletion_time(λ::Vector{Float64}, T::Vector{Float64}, b::Vector{Float64}, c_i::Float64)

Numerically solves for the time (t) when the total accumulated biomass consumes 
the initial resource concentration (c_i).
"""
function find_depletion_time(λ::Vector{Float64}, T::Vector{Float64}, b::Vector{Float64}, c_i::Float64) 
    
    if length(b) == 0
        error("The biomass vector (b) is empty.")
    end

    # Troviamo il fenotipo che cresce più velocemente per stimare t0
    # Ignoriamo chi ha crescita <= 0
    valid_indices = findall(λ .> 0)
    
    if isempty(valid_indices)
        return 0.0
    end

    # Euristica per la guess iniziale: basata sul consumatore dominante
    iM = valid_indices[argmax(b[valid_indices] .* λ[valid_indices])]
    
    Tmin = minimum(T)
    
    if λ[iM] > 0 
        t0 = log(1.0 + c_i / b[iM]) / λ[iM] + T[iM]
    else
        return 0.0
    end

    ev = ones(length(b))
    
    # Equazione da risolvere: c_i - Biomassa_Consumata = 0
    leftc(x) = c_i - (ev' * (b .* exp.(λ .* (x * ev .- T) .* ((x * ev .- T) .> 0)) .- b)) 

    working_t0 = false
    number_of_tries = 0
    t = NaN
    
    while !working_t0 && number_of_tries < 100
        try
            t = find_zero(leftc, t0)
            working_t0 = true
        catch e
            number_of_tries += 1
            if leftc(t0) < 0
                t0 = (t0 - Tmin) / 2 + Tmin
            else
                t0 = (t0 - Tmin) * 2 + Tmin
            end
        end
    end

    if isnan(t)
        return 0.0
    end

    return t
end
    

"""
    onecycle_dilution(λ::Vector{Float64}, T::Vector{Float64}, b::Vector{Float64}, c_i::Float64, D_i::Float64, cells_per_unit::Float64)
    Calculate growth and dilution for one cycle, returning the new biomass vector and the time to depletion.
"""
function onecycle_dilution(λ::Vector{Float64}, T::Vector{Float64}, b::Vector{Float64}, c_i::Float64, D_i::Float64, cells_per_unit::Float64)
    t = find_depletion_time(λ, T, b, c_i)
    e = ones(length(b))
    
    # 1. Fase di Crescita (Deterministica sui Fenotipi)
    b_final_growth = b .* exp.(λ .* (t * e .- T) .* ((t * e .- T) .> 0))
    
    # 2. Fase di Diluizione
    if cells_per_unit > 0.0
        # Diluizione Stocastica (Poisson - Rumore Demografico)
        # Nota: poisson_dilution deve essere disponibile da Environment (o Evolution/Environment)
        # Assicurati che Environment esporti poisson_dilution.
        b_new = [poisson_dilution(biomass, D_i, cells_per_unit) for biomass in b_final_growth]
    else
        # Diluizione Deterministica
        b_new = b_final_growth ./ D_i
    end
    
    return b_new, t
end


# === OUTPUT AND PRINTING FUNCTIONS ===
"""
    print_state(...)
    Stampa lo stato del sistema (Genotipi).
"""
function print_state(d::Int, C_old::Int, genotypes::Vector{Genotype}, b::Vector{Float64}, 
                     D_i::Float64, c_i::Float64, t_s::Float64, 
                     mean_f_pop::Float64, std_f_pop::Float64, 
                     mu_z::Float64, sigma_z::Float64, fout) 
    for i in 1:length(b)
        g = genotypes[i]
        sf = g.sigma_f 
        sq = g.sigma_q
        
        current_phi = g.mean_phi
        φ_as_list = join([join(row, "_") for row in eachrow(current_phi.phi)], "_")
        
        # Add mu_z and sigma_z before phi
        line = join([string(d), string(C_old), c_i, D_i, t_s, b[i], sf, sq, mean_f_pop, std_f_pop, mu_z, sigma_z, φ_as_list], ",")
        write(fout, "\n" * line)
    end
end

# === MAIN DYNAMICS FUNCTION ===

function run_dynamics(p_phys::PhysioPars, p_env::EnvPars, p_evo::EvoSimPars, trans_mat_alpha, filename::String)

    validate_parameters(p_phys, p_env)

    @unpack R = p_env
    @unpack Ncycles, S_0, print_step, print_only_final = p_evo
    @unpack λ_m, λ_s, τ_0, lag_type = p_phys

    # Setup Ambiente
    new_trans_mat = generate_transition_matrix(p_env, trans_mat_alpha)

    p_env = EnvPars(
        R, 
        p_env.D, 
        p_env.sigma_D, 
        p_env.distr_D, 
        p_env.c_0, 
        p_env.sigma_c_0, 
        p_env.distr_c_0, 
        new_trans_mat,
        p_env.mu_z,
        p_env.sigma_z
    )

    # === INIZIALIZZAZIONE ===
    # 1. Inizializza i Genotipi (con media e variabilità)
    genotypes = allocation_initialcond(p_phys, p_env, p_evo) 
    
    # 2. Inizializza Biomassa Genotipi
    seed_biomass = 10.0^(p_evo.l_n0)
    b_genotypes = random_initialabd(
        p_env,
        length(genotypes);
        mode = p_evo.init_biomass_mode,
        seed_biomass = seed_biomass
    )
    
    C_old = 1 

    fout = open(filename, "w")
    # Header aggiornato: aggiunta colonna 'variability'
    write(fout, "cycle,C_old,c_i,D_i,t_s,abundance,sigma_f,sigma_q,mean_f_pop,std_f_pop,mu_z,sigma_z,phi") 
        
    if !print_only_final
        # Al ciclo 0 la popolazione è quella iniziale, mean_f_pop e std_f_pop 
        # possono essere passate come 0.0 o calcolate sui genotipi iniziali.
        print_state(0, 0, genotypes, b_genotypes, 0.0, 0.0, 0.0, 0.0, 0.0, p_env.mu_z, p_env.sigma_z, fout)
    end
    
    for d in 1:Ncycles
        
        C_new = random_newcondition(C_old, p_env) 

        # === STEP 1: ESPANSIONE FENOTIPICA (Respiro) ===
        # Esplodiamo i Genotipi in una lista piatta di Fenotipi usando Dirichlet
        # b_phenos: biomassa di ogni pacchetto fenotipico
        # phi_phenos: AllocationMatrix specifica per quel pacchetto
        # strain_indices: mappa per ricordarsi chi è figlio di chi
        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b_genotypes, genotypes, p_evo)

        # === STEP 2: CALCOLO TASSI SUI FENOTIPI ===
        # Calcoliamo lambda e T per ogni singolo fenotipo
        λ_vec = [grate_from_allocation(p.phi[C_new, C_new], p_phys) for p in phi_phenos]
        T_vec = [t_lag(p.phi[C_new, C_old] / p.phi[C_new, C_new], p_phys) for p in phi_phenos] 

        # === STEP 3: DINAMICA (Sui Fenotipi) ===
        D_i = draw_dilution(p_env)
        c_i = draw_concentration(p_env)

        # Il solver lavora sulla popolazione appiattita
        b_phenos_new, t_s = onecycle_dilution(λ_vec, T_vec, b_phenos, c_i, D_i, p_evo.n_cells_per_unit)

        # === STEP 4: AGGREGAZIONE (Fine Ciclo) ===
        # Sommiamo i sopravvissuti ritornando ai Genotipi genitori
        b_genotypes_new = aggregate_strains(b_phenos_new, strain_indices, length(genotypes))

        # === STEP 5: EVOLUZIONE (Sui Genotipi) ===
        invadenow = ( !p_evo.fixed_time_invasion && rand() < (1.0 / p_evo.inv_time) ) ||
                    ( p_evo.fixed_time_invasion && d == p_evo.inv_time )
        
        if ( invadenow )
            # La fitness evolutiva si basa sul successo aggregato del Genotipo
            offspring_production = (b_genotypes_new .* D_i) - b_genotypes
            
            # Seleziona genitore
            j = draw_who_mutate(offspring_production)

            if j !== nothing
                # Crea Mutante (Nuovo ID)
                # Nota: Qui la mutazione può colpire sia la media che la variabilità
                new_id = length(genotypes) + 1
                new_genotype = traits_invader_genotype(p_phys, p_env, p_evo, genotypes[j], new_id)

                push!(genotypes, new_genotype)

                # Inizializza mutante con piccola biomassa
                append!(b_genotypes_new, 10.0^(p_evo.l_n0))
            end
        end

        printnow = ( d % p_evo.print_step == 0 && !p_evo.print_only_final ) ||
                   ( d == Ncycles && p_evo.print_only_final )
        
        
        C_old = C_new
        
        # === STEP 6: ESTINZIONE (Sui Genotipi) ===
        # if d % 1000 == 0
        #     println("Ciclo $d: Numero di genotipi attivi = $(length(genotypes))")
        # end

        b_genotypes, genotypes = remove_extinct(
            b_genotypes_new,
            genotypes,
            p_evo.l_thr,
            p_evo.n_cells_per_unit,
            p_evo.extinction_mode
        )

        if ( printnow )
            weights = b_genotypes ./ (sum(b_genotypes) + 1e-16)
            f_values = [g.mean_phi.phi[1,1] for g in genotypes]
            
            m_f = sum(f_values .* weights)
            s_f = sqrt(sum(((f_values .- m_f).^2) .* weights))

            print_state(d, C_old, genotypes, b_genotypes, D_i, c_i, t_s, m_f, s_f, p_env.mu_z, p_env.sigma_z, fout)
        end
    
        if isempty(b_genotypes)
            println("Total extinction at cycle $d")
            break
        end
    end
    
    close(fout)
end

end # module Dynamics
