using Test
using Random
using Statistics
using Serialization

const VMC = VMCBoseHubbard

# Independent step-major reference: no batch/scheduling helpers or accumulators.
function serial_samples(sys, wf, n_max; seed, num_walkers, num_MC_steps, num_equil_steps,
                        initial_configurations=nothing)
    rng = Xoshiro(seed)
    rngs = [Xoshiro(rand(rng, UInt64)) for _ in 1:num_walkers]
    M = length(sys.lattice.neighbors)
    walkers = initial_configurations === nothing ?
              [VMC.ground_state_configuration(sys.N, M, n_max) for _ in 1:num_walkers] :
              [copy(initial_configurations[:, i]) for i in 1:num_walkers]
    shells = lattice_shell_indices(sys.lattice)
    samples = NamedTuple[]
    snapshots = [copy(walkers[1])]
    accepted = 0
    for step in 1:num_MC_steps
        for i in 1:num_walkers
            n = walkers[i]
            move_accepted = false
            from = rand(rngs[i], 1:M)
            to = rand(rngs[i], sys.lattice.neighbors[from])
            if n[from] > 0 && n[to] < n_max && from != to
                ratio = wf isa GutzwillerWavefunction ?
                    VMC.log_acceptance_ratio_gutzwiller(n, from, to, wf) :
                    VMC.log_acceptance_ratio_jastrow(n, from, to, wf, shells, sys.lattice.neighbors)
                if isfinite(ratio) && log(rand(rngs[i])) < ratio
                    n[from] -= 1
                    n[to] += 1
                    accepted += 1
                    move_accepted = true
                end
            end
            if step > num_equil_steps
                E, T, V = wf isa GutzwillerWavefunction ?
                    VMC.local_energy_gutzwiller(n, wf, sys, n_max) :
                    VMC.local_energy_jastrow(n, sys, n_max, wf, shells)
                if isfinite(E)
                    O = wf isa GutzwillerWavefunction ?
                        [VMC.logpsi_derivative_gutzwiller(n)] :
                        VMC.logpsi_derivatives_jastrow(n, sys.lattice)
                    if wf isa JastrowWavefunction && wf.dh_binding !== nothing
                        neighbors = sys.lattice.neighbors
                        isolated = sum((n[j] == 0 && all(n[k] != 2 for k in neighbors[j])) ||
                                       (n[j] == 2 && all(n[k] != 0 for k in neighbors[j]))
                                       for j in eachindex(n))
                        push!(O, isolated)
                    end
                    corr = VMC.local_density_density_correlation(n, sys.lattice)
                    holes, doublons = count(==(0), n) / M, count(==(2), n) / M
                    push!(samples, (; E, T, V, O, corr, holes, doublons, move_accepted))
                end
            end
            i == 1 && push!(snapshots, copy(n))
        end
    end
    return samples, snapshots, accepted
end

function check_serial_reference(sys, wf, num_walkers; block_size = 13)
    seed = 193
    num_MC_steps, num_equil_steps = 139, 5
    n_max = 3
    samples, snapshots, accepted = serial_samples(
        sys, wf, n_max; seed, num_walkers, num_MC_steps, num_equil_steps,
    )
    io = IOBuffer()
    result = MC_integration(
        sys, wf, n_max; num_walkers, num_MC_steps, num_equil_steps, block_size,
        final_run = true, rng = Xoshiro(seed), configuration_history = io,
    )
    blocks = [samples[i:(i + block_size - 1)]
              for i in 1:block_size:(length(samples) - block_size + 1)]
    used = wf isa GutzwillerWavefunction ? samples : reduce(vcat, blocks)
    Eblocks = [mean(s.E for s in b) for b in blocks]
    Tblocks = [mean(s.T for s in b) for b in blocks]
    Vblocks = [mean(s.V for s in b) for b in blocks]
    E = mean(Eblocks)
    O = mean(s.O for s in used)
    EO = mean(s.E .* s.O for s in used)
    OO = mean(s.O * s.O' for s in used)
    @test result.energies ≈ Eblocks
    @test result.mean_energy ≈ E
    @test result.sem_energy ≈ std(Eblocks) / sqrt(length(blocks))
    @test result.mean_kinetic ≈ mean(Tblocks)
    @test result.sem_kinetic ≈ std(Tblocks) / sqrt(length(blocks))
    @test result.mean_potential ≈ mean(Vblocks)
    @test result.sem_potential ≈ std(Vblocks) / sqrt(length(blocks))
    @test result.gradient ≈ 2 .* (EO .- E .* O) atol = 1e-10
    @test result.metric ≈ OO - O * O' atol = 1e-10
    gblocks = if wf isa GutzwillerWavefunction
        [2 .* (mean(s.E .* s.O for s in b) .-
               mean(s.E for s in b) .* mean(s.O for s in b)) for b in blocks]
    else
        [2 .* (mean(s.E .* s.O for s in b) .- E .* mean(s.O for s in b) .-
               mean(s.E for s in b) .* O .+ E .* O) for b in blocks]
    end
    @test result.gradient_standard_error ≈
        vec(std(reduce(hcat, gblocks), dims = 2)) ./ sqrt(length(blocks)) atol = 1e-12
    correlations = reduce(hcat, [mean(s.corr for s in b) for b in blocks])
    @test result.mean_density_density_corr ≈ vec(mean(correlations, dims = 2))
    @test result.sem_density_density_corr ≈
        vec(std(correlations, dims = 2)) ./ sqrt(length(blocks))
    @test result.num_samples == length(used)
    @test result.acceptance_ratio == accepted / (num_walkers * num_MC_steps)
    @test result.num_failed_moves == num_walkers * num_MC_steps - accepted
    rows = split(chomp(String(take!(io))), '\n')[2:end]
    @test [parse.(Int, split(row, ','))[2:end] for row in rows] == snapshots
    @test all(sum(n) == sys.N && all(x -> 0 <= x <= n_max, n) for n in snapshots)
    @test all(isfinite, result.gradient_standard_error)
end

function threading_snapshot()
    results = Any[]
    for lattice in (Lattice1D(6), Lattice2D(3, 3))
        sys = System(1.0, 3.0, length(lattice.neighbors), lattice)
        v = collect(range(0.2, 0.0; length = length(lattice_shell_distances(lattice))))
        wavefunctions = (GutzwillerWavefunction(0.7, 3), JastrowWavefunction(v),
                         JastrowWavefunction(v, -0.3))
        for wf in wavefunctions
            for num_walkers in (1, 3, 7)
                io = IOBuffer()
                Random.seed!(82)
                rng = num_walkers == 7 ? Random.default_rng() : Xoshiro(82)
                r = MC_integration(
                    sys, wf, 3; num_walkers, num_MC_steps = 139, num_equil_steps = 5,
                    block_size = 13, final_run = true, configuration_history = io,
                    rng,
                )
                push!(results, (Tuple(getfield(r, f) for f in fieldnames(VMCResults)),
                                String(take!(io))))
            end
            optimized, history = optimize_SR(
                sys, wf, 3; num_walkers = 7, num_MC_steps = 80, num_equil_steps = 5,
                block_size = 15, max_iters = 3, rng = Xoshiro(92),
            )
            push!(results, (VMC.flatten_params(optimized), history))
        end
    end
    lattice = Lattice1D(6)
    sys = System(1.0, 3.0, 6, lattice)
    wf = JastrowWavefunction([0.3, 0.2, 0.1, 0.0], -0.2)
    initial = hcat([1, 1, 1, 1, 1, 1], [2, 0, 1, 1, 1, 1], [0, 2, 0, 2, 1, 1])
    diagnostics, walker_diagnostics = IOBuffer(), IOBuffer()
    result = MC_integration(sys, wf, 3; num_walkers=3, num_MC_steps=80, num_equil_steps=0,
                            block_size=20, initial_configurations=initial,
                            block_diagnostics=diagnostics, walker_diagnostics,
                            walker_block_steps=10, rng=Xoshiro(123))
    push!(results, (Tuple(getfield(result, f) for f in fieldnames(VMCResults)),
                    String(take!(diagnostics)), String(take!(walker_diagnostics))))
    return results
end

if length(ARGS) == 2 && ARGS[1] == "--threading-snapshot"
    serialize(ARGS[2], threading_snapshot())
else
    @testset "serial reference and block semantics" begin
        for lattice in (Lattice1D(6), Lattice2D(3, 3))
            sys = System(1.0, 3.0, length(lattice.neighbors), lattice)
            v = collect(range(0.2, 0.0; length = length(lattice_shell_distances(lattice))))
            for wf in (GutzwillerWavefunction(0.7, 3), JastrowWavefunction(v),
                       JastrowWavefunction(v, -0.3))
                for walkers in (1, 3, 7)
                    check_serial_reference(sys, wf, walkers)
                end
            end
        end
    end

    @testset "explicit RNG and invalid sampling inputs" begin
        sys = System(1.0, 3.0, 6, Lattice1D(6))
        for wf in (GutzwillerWavefunction(0.7, 3),
                   JastrowWavefunction([0.3, 0.2, 0.1, 0.0]))
            sample(rng) = MC_integration(
                sys, wf, 3; num_walkers = 3, num_MC_steps = 100,
                num_equil_steps = 10, block_size = 15, rng,
            )
            r1 = sample(Xoshiro(22))
            rand(100)
            r2 = sample(Xoshiro(22))
            @test all(isequal(getfield(r1, f), getfield(r2, f)) for f in fieldnames(VMCResults))
            Random.seed!(112)
            r3 = MC_integration(sys, wf, 3; num_walkers = 1, num_MC_steps = 100,
                                num_equil_steps = 10, block_size = 15)
            Random.seed!(112)
            r4 = MC_integration(sys, wf, 3; num_walkers = 1, num_MC_steps = 100,
                                num_equil_steps = 10, block_size = 15)
            @test isequal(r3.energies, r4.energies)
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers = 0)
            @test_throws ArgumentError MC_integration(sys, wf, 3; block_size = 0)
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_MC_steps = -1)
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_equil_steps = -1)
            @test_logs (:warn, r"No valid") MC_integration(
                sys, wf, 3; num_walkers = 1, num_MC_steps = 0,
            )
        end

        @testset "Jastrow initial configurations and block diagnostics" begin
            sys = System(1.0, 3.0, 6, Lattice1D(6))
            wf = JastrowWavefunction([0.3, 0.2, 0.1, 0.0], -0.2)
            initial = hcat([1, 1, 1, 1, 1, 1], [2, 0, 1, 1, 1, 1], [0, 2, 0, 2, 1, 1])
            before = copy(initial)
            samples, snapshots, accepted = serial_samples(
                sys, wf, 3; seed=123, num_walkers=3, num_MC_steps=80, num_equil_steps=0,
                initial_configurations=initial)
            diagnostics, history, walker_diagnostics = IOBuffer(), IOBuffer(), IOBuffer()
            r = MC_integration(sys, wf, 3; num_walkers=3, num_MC_steps=80, num_equil_steps=0,
                               block_size=20, initial_configurations=initial,
                               block_diagnostics=diagnostics, configuration_history=history,
                               walker_diagnostics, walker_block_steps=10,
                               rng=Xoshiro(123))
            @test initial == before
            @test r.acceptance_ratio == accepted / 240
            rows = split(chomp(String(take!(diagnostics))), '\n')
            @test rows[1] == "block\tenergy\thole_density\tdoublon_density"
            blocks = [samples[i:i+19] for i in 1:20:length(samples)]
            parsed = [parse.(Float64, split(row, '\t')) for row in rows[2:end]]
            @test length(parsed) == length(blocks)
            @test [row[2] for row in parsed] ≈ [mean(s.E for s in b) for b in blocks]
            @test [row[3] for row in parsed] ≈ [mean(s.holes for s in b) for b in blocks]
            @test [row[4] for row in parsed] ≈ [mean(s.doublons for s in b) for b in blocks]
            walker_rows = split(chomp(String(take!(walker_diagnostics))), '\n')
            @test walker_rows[1] == "walker\tfirst_step\tlast_step\tenergy\thole_density\tdoublon_density\tacceptance_ratio"
            @test length(walker_rows) == 1 + 8 * 3
            for block in 1:8, walker in 1:3
                row = parse.(Float64, split(walker_rows[2 + (block - 1) * 3 + walker - 1], '\t'))
                subset = [samples[(step - 1) * 3 + walker] for step in (10 * block - 9):(10 * block)]
                @test row[1:3] == [walker, 10 * block - 9, 10 * block]
                @test row[4:7] ≈ [mean(s.E for s in subset), mean(s.holes for s in subset),
                                  mean(s.doublons for s in subset), mean(s.move_accepted for s in subset)]
            end
            without_walker_diagnostics = MC_integration(
                sys, wf, 3; num_walkers=3, num_MC_steps=80, num_equil_steps=0,
                block_size=20, initial_configurations=initial, rng=Xoshiro(123))
            @test all(isequal(getfield(r, f), getfield(without_walker_diagnostics, f))
                      for f in fieldnames(VMCResults))
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3,
                num_MC_steps=80, num_equil_steps=1, walker_diagnostics=IOBuffer(), walker_block_steps=10)
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3,
                num_MC_steps=80, num_equil_steps=0, walker_diagnostics=IOBuffer(), walker_block_steps=0)
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3,
                num_MC_steps=81, num_equil_steps=0, walker_diagnostics=IOBuffer(), walker_block_steps=10)
            @test parse.(Int, split(split(chomp(String(take!(history))), '\n')[2], ','))[2:end] == snapshots[1]
            @test_throws DimensionMismatch MC_integration(sys, wf, 3; num_walkers=2, initial_configurations=initial)
            invalid = copy(initial); invalid[1, 1] = -1
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3, initial_configurations=invalid)
            invalid = copy(initial); invalid[1, 1] = 4
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3, initial_configurations=invalid)
            invalid = copy(initial); invalid[1, 1] = 0
            @test_throws ArgumentError MC_integration(sys, wf, 3; num_walkers=3, initial_configurations=invalid)
        end
        wf = JastrowWavefunction(zeros(4))
        @test_logs (:warn, r"Only 2 completed blocks") MC_integration(
            sys, wf, 3; num_walkers = 1, num_MC_steps = 20,
            num_equil_steps = 0, block_size = 10,
        )
        broken = System(1.0, 3.0, 2, Lattice1D(2, [Int[], Int[]]))
        @test_throws Exception MC_integration(
            broken, GutzwillerWavefunction(0.7, 3), 3;
            num_walkers = 3, num_MC_steps = 1,
        )
    end

    @testset "cross-thread results and SR history" begin
        mktempdir() do dir
            snapshots = Any[]
            for threads in (1, 2, 4, 8)
                path = joinpath(dir, "snapshot-$threads")
                project = dirname(@__DIR__)
                cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=$threads -e 'using VMCBoseHubbard; include(popfirst!(ARGS))' $(@__FILE__) --threading-snapshot $path`
                run(addenv(cmd, "OPENBLAS_NUM_THREADS" => "1"))
                push!(snapshots, deserialize(path))
            end
            @test isequal(snapshots[1], snapshots[2])
            @test isequal(snapshots[1], snapshots[3])
            @test isequal(snapshots[1], snapshots[4])
        end
    end
end
