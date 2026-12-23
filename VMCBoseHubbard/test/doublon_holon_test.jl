using Test, Random

@testset "Doublon-holon binding" begin
    lattice = Lattice2D(4, 3)
    neighbors = lattice.neighbors
    shells = lattice_shell_indices(lattice)
    function direct_count(n)
        sum((n[i] == 0 && all(n[j] != 2 for j in neighbors[i])) ||
            (n[i] == 2 && all(n[j] != 0 for j in neighbors[i]))
            for i in eachindex(n))
    end
    rng = Xoshiro(91)
    for _ in 1:15
        n = rand(rng, 0:3, 12)
        @test doublon_holon_count(n, neighbors) == direct_count(n)
        site = rand(rng, eachindex(n))
        delta = n[site] == 0 ? 1 : rand(rng, (-1, 1))
        updated = copy(n)
        updated[site] += delta
        @test doublon_holon_delta(n, neighbors, site, delta) == direct_count(updated) - direct_count(n)
        source = findfirst(>(0), n)
        target = first(neighbors[source])
        updated = copy(n)
        updated[source] -= 1
        updated[target] += 1
        change = direct_count(updated) - direct_count(n)
        @test doublon_holon_delta(n, neighbors, source, -1, target, 1) == change
        v = collect(range(0.2, 0.0; length=length(lattice_shell_distances(lattice))))
        plain, bound = JastrowWavefunction(v), JastrowWavefunction(v, -0.7)
        ordinary = VMCBoseHubbard.compute_delta_logpsi_jastrow(n, source, target, plain, shells)
        actual = VMCBoseHubbard.compute_delta_logpsi_jastrow(n, source, target, bound, shells, neighbors)
        @test actual ≈ ordinary - 0.7 * change
    end
    n = ones(Int, 12)
    n[1] = 0
    n[neighbors[1][1]] = 2
    @test doublon_holon_count(n, neighbors) == 0
    n[neighbors[1][1]] = 1
    @test doublon_holon_count(n, neighbors) == 1
    n[1] = 3
    @test doublon_holon_count(n, neighbors) == 0

    sys = System(1.0, 4.0, 12, lattice)
    v = zeros(length(lattice_shell_distances(lattice)))
    n = [2, 0, ones(Int, 10)...]
    bound = JastrowWavefunction(v, -0.7)
    kinetic = 0.0
    for source in eachindex(n), target in neighbors[source]
        n[source] > 0 || continue
        hopped = copy(n)
        hopped[source] -= 1
        hopped[target] += 1
        kinetic -= n[source] * exp(bound.dh_binding * (direct_count(hopped) - direct_count(n)))
    end
    @test VMCBoseHubbard.local_kinetic_energy_jastrow(n, 1.0, 12, bound, lattice, shells) ≈ kinetic
    options = (; num_walkers=4, num_MC_steps=100, num_equil_steps=20, block_size=20)
    plain = MC_integration(sys, JastrowWavefunction(v), 12; options..., rng=Xoshiro(42))
    zero = MC_integration(sys, JastrowWavefunction(v, 0.0), 12; options..., rng=Xoshiro(42))
    @test plain.energies == zero.energies
    @test plain.acceptance_ratio == zero.acceptance_ratio
    wf, history = optimize_SR(sys, JastrowWavefunction(v, 0.0), 12;
                              options..., max_iters=1, max_step=0.2, rng=Xoshiro(77))
    @test length(history) == 1 && length(history[1].gradient) == length(v) + 1
    @test isfinite(wf.dh_binding) && 0 <= history[1].acceptance_ratio <= 1
end
