using Test
using LinearAlgebra
using VMCBoseHubbard

include("configuration_history_test.jl")
include("threading_test.jl")
include("doublon_holon_test.jl")

@testset "optimizer convergence helpers" begin
    @test VMCBoseHubbard.snr_vector([0.0, 2.0, 2.0], [1.0, 1.0, 0.0]) == [0.0, 2.0, Inf]
    @test VMCBoseHubbard.max_resolved_gradient_components(9, 0.05) == 1
    @test VMCBoseHubbard.max_resolved_gradient_components(40, 0.05) == 2
    @test VMCBoseHubbard.max_resolved_gradient_components(1, 0.05) == 0
    @test VMCBoseHubbard.max_resolved_gradient_components(9, 0.0) == 0
    @test_throws ArgumentError VMCBoseHubbard.max_resolved_gradient_components(0, 0.05)
    @test_throws ArgumentError VMCBoseHubbard.max_resolved_gradient_components(9, 1.01)
    @test VMCBoseHubbard.convergence_criteria_met(20, 20, true, 4, 4)
    @test !VMCBoseHubbard.convergence_criteria_met(19, 20, true, 4, 4)
    @test !VMCBoseHubbard.convergence_criteria_met(20, 20, false, 4, 4)
    @test !VMCBoseHubbard.convergence_criteria_met(20, 20, true, 3, 4)
    @test_throws ArgumentError VMCBoseHubbard.optimization_summary(NamedTuple[], 0)

    skipped = VMCBoseHubbard.optimization_summary(
        NamedTuple[], 20; skipped = true
    )
    @test skipped.status == "skipped"
    @test skipped.iterations == 0
    @test ismissing(skipped.energy)

    empty_summary = VMCBoseHubbard.optimization_summary(NamedTuple[], 20)
    @test empty_summary.status == "stopped_before_valid_iteration"

    valid_iteration = (;
        converged = true,
        energy = -1.0,
        sem_energy = 0.01,
        energy_span = 0.02,
        energy_resolution = 0.1,
        energy_flat = true,
        num_resolved = 0,
        max_resolved_components = 1,
        gradient_unresolved = true,
        step_small = true,
        qualifying_iterations = 4,
        required_hits = 4,
    )
    converged = VMCBoseHubbard.optimization_summary([valid_iteration], 20)
    @test converged.status == "converged"
    @test converged.iterations == 1
    @test converged.energy_span == 0.02

    capped_iteration = merge(valid_iteration, (; converged = false))
    capped = VMCBoseHubbard.optimization_summary([capped_iteration], 1)
    @test capped.status == "max_iterations_reached"
    @test !capped.converged

    original = [0.2, -0.1, 0.7]
    wf = VMCBoseHubbard.JastrowWavefunction(zeros(3))
    updated = VMCBoseHubbard.unflatten_params(original, wf, 2)
    @test updated.vr[end] ≈ 0.0 atol = 1e-14
    @test all(isfinite, wf.vr)
end

@testset "optimizer learning-rate decay validation" begin
    lattice = Lattice1D(4)
    system = System(1.0, 1.0, 4, lattice)
    wavefunction = GutzwillerWavefunction(1.0, 4)

    @test_throws ArgumentError optimize_SR(system, wavefunction, 4; η_decay = 0.0)
    @test_throws ArgumentError optimize_SR(system, wavefunction, 4; η_decay = 1.01)
    @test_throws ArgumentError optimize_SR(system, wavefunction, 4; min_iters = 0)
end

@testset "periodic hypercubic lattices" begin
    square = Lattice2D(4, 6)

    @test (square.Lx, square.Ly) == (4, 6)
    @test length(square.neighbors) == 24
    @test all(length(neighbors) == 4 for neighbors in square.neighbors)
end

@testset "geometry-aware Jastrow observables" begin
    for lattice in (Lattice1D(7), Lattice2D(3, 4))
        n = [mod(i, 3) for i in eachindex(lattice.neighbors)]
        n[1] += 1
        from_site = 1
        to_site = first(lattice.neighbors[from_site])
        wf = JastrowWavefunction(collect(1.0:length(lattice_shell_distances(lattice))))

        delta_logpsi = VMCBoseHubbard.compute_delta_logpsi_jastrow(
            n, from_site, to_site, wf, VMCBoseHubbard.lattice_shell_indices(lattice)
        )
        hopped = copy(n)
        hopped[from_site] -= 1
        hopped[to_site] += 1
        direct_delta = dot(
            wf.vr,
            VMCBoseHubbard.logpsi_derivatives_jastrow(hopped, lattice) -
            VMCBoseHubbard.logpsi_derivatives_jastrow(n, lattice)
        )
        @test delta_logpsi ≈ direct_delta atol = 1e-12
    end


    lattice = Lattice1D(6)
    n = [1, 2, 0, 3, 1, 0]
    expected = [
        sum(n[i] * n[mod1(i + r, length(n))] for i in eachindex(n)) / length(n)
        for r in 1:fld(length(n), 2)
    ]
    @test VMCBoseHubbard.local_density_density_correlation(n, lattice) ≈ expected
end
