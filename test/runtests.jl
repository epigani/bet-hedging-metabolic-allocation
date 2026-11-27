using DrWatson, Test, Statistics
@quickactivate "evopreallocation_refactored"
using EvoPhenotypes
using Random
using ForwardDiff

# Here you include files using `srcdir`
# include(srcdir("file.jl"))

# Run test suite
println("Starting tests")
ti = time()

@testset "evopreallocation_refactored tests" begin
    @test 1 == 1

    @testset "Truncated Normal Moment Matching" begin
        target_mean = 0.72
        target_std = 0.10

        latent_mu, latent_sigma = EvoPhenotypes.Evolution.fit_truncnorm_latent_params(target_mean, target_std)
        matched_mean, matched_var = EvoPhenotypes.Evolution.truncnorm_moments(latent_mu, latent_sigma)

        @test isapprox(matched_mean, target_mean; atol = 1e-8)
        @test isapprox(sqrt(matched_var), target_std; atol = 1e-8)
    end

    @testset "Deterministic Extinction Modes" begin
        genotypes = [
            Genotype(1, AllocationMatrix([0.7 0.3; 0.3 0.7]), 0.0, 0.0),
            Genotype(2, AllocationMatrix([0.6 0.4; 0.4 0.6]), 0.0, 0.0),
        ]
        b = [1.0e-7, 100.0]

        b_none, g_none = remove_extinct(b, genotypes, -8.0, -1.0, "none")
        @test length(b_none) == 2
        @test length(g_none) == 2

        b_abs, g_abs = remove_extinct(b, genotypes, -8.0, -1.0, "absolute")
        @test length(b_abs) == 2
        @test length(g_abs) == 2

        b_rel, g_rel = remove_extinct(b, genotypes, -8.0, -1.0, "relative")
        @test length(b_rel) == 1
        @test length(g_rel) == 1
        @test isapprox(b_rel[1], 100.0; atol = 1e-12)
    end

    @testset "Equal Initial Biomass Mode" begin
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )

        b_eq = random_initialabd(p_env, 2; mode = "equal")
        @test length(b_eq) == 2
        @test isapprox(b_eq[1], b_eq[2]; atol = 1e-12)
        @test isapprox(sum(b_eq), stat_totalbiomas(p_env); atol = 1e-12)

        b_seed = random_initialabd(p_env, 2; mode = "resident_seeded_mutant", seed_biomass = 1e-5)
        @test isapprox(sum(b_seed), stat_totalbiomas(p_env); atol = 1e-12)
        @test isapprox(b_seed[2], 1e-5; atol = 1e-12)
        @test b_seed[1] > b_seed[2]
    end

    @testset "Explicit Transition Matrix Is Accepted" begin
        p_env = EnvPars(
            R = 3,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(3, 3)
        )
        w = [
            0.0 0.8 0.2;
            0.2 0.0 0.8;
            0.8 0.2 0.0;
        ]
        @test EvoPhenotypes.generate_transition_matrix(p_env, w) == w
    end

    @testset "Gamma logD Sampler Matches Target Moments" begin
        Random.seed!(1234)
        p_env = EnvPars(
            R = 2,
            D = 10.0,
            sigma_D = 1.2,
            distr_D = "gamma_logD",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2),
            mu_z = 0.0,
            sigma_z = 0.0,
        )

        draws = [draw_dilution(p_env) for _ in 1:6000]
        zeta = log.(draws) ./ log(p_env.D) .- 1.0

        @test isapprox(mean(zeta), 0.0; atol = 0.05)
        @test isapprox(std(zeta), 1.2; atol = 0.05)
    end

    @testset "Homogeneous Limit Is Exact" begin
        genotypes = [
            Genotype(1, AllocationMatrix([0.7 0.3; 0.3 0.7]), 0.0, 0.0),
            Genotype(2, AllocationMatrix([0.6 0.4; 0.4 0.6]), 0.0, 0.0),
        ]
        b = [2.0, 3.0]
        p_evo = EvoSimPars(
            Ncycles = 10,
            S_0 = 2,
            inv_time = 10.0,
            inv_type = "mutation_cf",
            sigma_m_phi = 0.05,
            sigma_m_sf = 0.0,
            sigma_m_sq = 0.0,
            l_n0 = -5.0,
            l_thr = -8.0,
            print_step = 1,
            print_only_final = false,
            fixed_time_invasion = false,
            init_alloc = 0.5,
            n_pheno_per_strain = 17,
            sigma_pheno_init = 0.0,
            pheno_dist = "truncnorm"
        )

        b_phenos, phi_phenos, strain_indices = expand_phenotypes(b, genotypes, p_evo)

        @test length(b_phenos) == 2
        @test length(phi_phenos) == 2
        @test strain_indices == [1, 2]
        @test b_phenos == b
        @test phi_phenos[1].phi == genotypes[1].mean_phi.phi
        @test phi_phenos[2].phi == genotypes[2].mean_phi.phi
    end

    @testset "Two-Resource Initialization Keeps q Variability Zero" begin
        p_phys = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )
        p_evo = EvoSimPars(
            Ncycles = 10,
            S_0 = 1,
            inv_time = 10.0,
            inv_type = "mutation_cf_fixedq",
            sigma_m_phi = 0.05,
            sigma_m_sf = 0.0,
            sigma_m_sq = 0.0,
            l_n0 = -5.0,
            l_thr = -8.0,
            print_step = 1,
            print_only_final = false,
            fixed_time_invasion = false,
            init_alloc = 0.7,
            sigma_pheno_init = 0.1,
            n_pheno_per_strain = 11,
            pheno_dist = "truncnorm"
        )

        genotypes = allocation_initialcond(p_phys, p_env, p_evo)
        @test length(genotypes) == 1
        @test isapprox(genotypes[1].sigma_f, 0.1; atol = 1e-12)
        @test genotypes[1].sigma_q == 0.0
        @test EvoPhenotypes.Evolution.can_match_truncnorm_moments(genotypes[1].mean_phi.phi[1, 1], genotypes[1].sigma_f)
    end

    @testset "Mutated f Stays in Bounds" begin
        Random.seed!(7)

        p_phys = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )
        p_evo = EvoSimPars(
            Ncycles = 10,
            S_0 = 1,
            inv_time = 10.0,
            inv_type = "mutation_cf",
            sigma_m_phi = 0.5,
            sigma_m_sf = 0.0,
            sigma_m_sq = 0.0,
            l_n0 = -5.0,
            l_thr = -8.0,
            print_step = 1,
            print_only_final = false,
            fixed_time_invasion = false,
            init_alloc = 0.98,
            n_cells_per_unit = -1.0,
            sigma_pheno_init = 0.0,
            n_pheno_per_strain = 1,
            pheno_dist = "beta"
        )

        parent = Genotype(1, AllocationMatrix([0.98 0.02; 0.02 0.98]), 0.0, 0.0)
        for _ in 1:50
            child_phi = traits_invader(p_phys, p_env, p_evo, parent.mean_phi)
            @test all((0.0 .<= child_phi.phi) .& (child_phi.phi .<= 1.0))
            @test all(isapprox.(vec(sum(child_phi.phi, dims = 1)), 1.0; atol = 1e-10))
        end
    end

    @testset "Zero sigma_m_phi Preserves Two-Resource Mean Allocation" begin
        Random.seed!(11)

        p_phys = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )
        p_evo = EvoSimPars(
            Ncycles = 10,
            S_0 = 1,
            inv_time = 10.0,
            inv_type = "mutation_cf_fixedq",
            sigma_m_phi = 0.0,
            sigma_m_sf = 0.05,
            sigma_m_sq = 0.0,
            l_n0 = -5.0,
            l_thr = -8.0,
            print_step = 1,
            print_only_final = false,
            fixed_time_invasion = false,
            init_alloc = 0.7,
            sigma_pheno_init = 0.0,
            n_pheno_per_strain = 1,
            pheno_dist = "truncnorm"
        )

        parent = AllocationMatrix([0.7 0.3; 0.3 0.7])
        child = traits_invader(p_phys, p_env, p_evo, parent)
        @test all(isapprox.(child.phi, parent.phi; atol = 1e-12))
    end

    @testset "Positive sigma_f Keeps Mean Allocation Feasible" begin
        Random.seed!(13)

        p_phys = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )
        p_evo = EvoSimPars(
            Ncycles = 10,
            S_0 = 1,
            inv_time = 10.0,
            inv_type = "mutation_cf_fixedq",
            sigma_m_phi = 1.0,
            sigma_m_sf = 0.0,
            sigma_m_sq = 0.0,
            l_n0 = -5.0,
            l_thr = -8.0,
            print_step = 1,
            print_only_final = false,
            fixed_time_invasion = false,
            init_alloc = 0.95,
            sigma_pheno_init = 0.05,
            n_pheno_per_strain = 1,
            pheno_dist = "truncnorm"
        )

        parent = Genotype(1, AllocationMatrix([0.95 0.05; 0.05 0.95]), 0.05, 0.0)
        child = traits_invader_genotype(p_phys, p_env, p_evo, parent, 2)
        f_child = child.mean_phi.phi[1, 1]
        @test f_child * (1.0 - f_child) > child.sigma_f^2
        @test EvoPhenotypes.Evolution.can_match_truncnorm_moments(f_child, child.sigma_f)
        sampled = [EvoPhenotypes.Evolution.sample_f_value(f_child, child.sigma_f, "truncnorm") for _ in 1:10]
        @test all(0.0 .<= sampled .<= 1.0)
    end

    @testset "Two-Resource Theory Sanity Checks" begin
        p_phys = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_env = EnvPars(
            R = 2,
            D = 100.0,
            sigma_D = 0.0,
            distr_D = "lognormal",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "lognormal",
            trans_mat = zeros(2, 2)
        )

        f_opt = optimal_preallocation(p_phys, p_env)

        cycle_time(f) = begin
            λ = grate_from_allocation(f, p_phys)
            T = t_lag((1.0 - f) / f, p_phys)
            log(p_env.D) / λ + T
        end

        f_grid = collect(range(0.5001, 0.9999; length = 5000))
        f_bruteforce = f_grid[argmin(cycle_time.(f_grid))]

        @test isapprox(f_opt, f_bruteforce; atol = 5e-4)

        λ_ess = λopt(p_phys, p_env)
        T_of_λ(λ) = begin
            f = allocation_from_grate(λ, p_phys)
            t_lag((1.0 - f) / f, p_phys)
        end
        T_prime = ForwardDiff.derivative(T_of_λ, λ_ess)
        T_double_prime = ForwardDiff.derivative(λ -> ForwardDiff.derivative(T_of_λ, λ), λ_ess)
        sigma_crit_manual = sqrt((1.0 / log(p_env.D)) * (2.0 + λ_ess * (T_double_prime / T_prime)))

        @test isapprox(calculate_theoretical_threshold(p_phys, p_env), sigma_crit_manual; atol = 1e-8)
        @test isapprox(calculate_theoretical_threshold(p_phys, p_env), 1.0612436854476743; atol = 1e-6)
        @test isapprox(calculate_theoretical_threshold(p_phys, p_env), calculate_theoretical_threshold_analytic_raw(p_phys, p_env); atol = 1e-10)
        @test isapprox(calculate_theoretical_threshold(p_phys, p_env), calculate_theoretical_threshold_analytic_code_like(p_phys, p_env); atol = 1e-10)
    end

    @testset "Analytic Threshold Audit" begin
        p_phys_carbon = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "carbon")
        p_phys_gluco = PhysioPars(λ_m = 2.85, λ_s = 1.1, τ_0 = 1.0, lag_type = "gluco")

        make_env(D) = EnvPars(
            R = 2,
            D = D,
            sigma_D = 0.0,
            distr_D = "gamma_logD",
            c_0 = 1.0,
            sigma_c_0 = 0.0,
            distr_c_0 = "constant",
            trans_mat = zeros(2, 2),
        )

        δ_boundary = calculate_theoretical_threshold_boundary_delta(p_phys_carbon)
        p_env_boundary = make_env(exp(δ_boundary))
        @test isapprox(optimal_preallocation_analytic_two_resource(p_phys_carbon, p_env_boundary), 0.5; atol = 1e-10)

        p_env_below = make_env(exp(1.6))
        p_env_above = make_env(exp(2.4))

        @test isapprox(λopt(p_phys_carbon, p_env_above), λopt_analytic_two_resource(p_phys_carbon, p_env_above); atol = 1e-12)
        @test isapprox(calculate_theoretical_threshold(p_phys_carbon, p_env_above), calculate_theoretical_threshold_analytic_raw(p_phys_carbon, p_env_above); atol = 1e-10)
        @test isapprox(calculate_theoretical_threshold(p_phys_carbon, p_env_above), calculate_theoretical_threshold_analytic_code_like(p_phys_carbon, p_env_above); atol = 1e-10)
        @test isapprox(calculate_theoretical_threshold(p_phys_carbon, p_env_below), 0.0; atol = 1e-12)
        @test isapprox(calculate_theoretical_threshold(p_phys_carbon, p_env_below), calculate_theoretical_threshold_analytic_code_like(p_phys_carbon, p_env_below); atol = 1e-12)
        @test calculate_theoretical_threshold_analytic_raw(p_phys_carbon, p_env_below) > 1.0

        @test isapprox(λopt(p_phys_gluco, p_env_above), λopt_analytic_two_resource(p_phys_gluco, p_env_above); atol = 1e-12)
        @test isapprox(optimal_preallocation(p_phys_gluco, p_env_above), optimal_preallocation_analytic_two_resource(p_phys_gluco, p_env_above); atol = 1e-12)
        @test isapprox(calculate_theoretical_threshold(p_phys_gluco, p_env_above), calculate_theoretical_threshold_analytic_raw(p_phys_gluco, p_env_above); atol = 1e-10)
        @test isapprox(calculate_theoretical_threshold(p_phys_gluco, p_env_below), 0.0; atol = 1e-12)
        @test isapprox(calculate_theoretical_threshold(p_phys_gluco, p_env_below), calculate_theoretical_threshold_analytic_code_like(p_phys_gluco, p_env_below); atol = 1e-12)
        @test calculate_theoretical_threshold_analytic_raw(p_phys_gluco, p_env_below) > 1.5
    end
end

ti = time() - ti
println("\nTest took total time of:")
println(round(ti/60, digits = 3), " minutes")
