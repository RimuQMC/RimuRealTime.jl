using Rimu
using RimuRealTime
using Test

@testset "fubini_study_distance" begin
    basis = build_basis(HubbardReal1D(BoseFS(1, 1, 1)))
    x, y = rand(ComplexF64, length(basis)), rand(ComplexF64, length(basis))
    v, w = DVec(zip(basis, x)), DVec(zip(basis, y))

    @test fubini_study_distance(v, w) ≈ acos(abs(dot(x, y)) / (norm(x) * norm(y)))
    @test fubini_study_distance(v, (0.3 - 2.1im) * v) ≈ 0 atol = 1e-7
    @test fubini_study_distance(DVec(basis[1] => 1.0), DVec(basis[2] => 1.0)) ≈ π / 2
    @test isnan(fubini_study_distance(v, zerovector(v)))
end

@testset "Fubini-Study reporting" begin
    address = BoseFS(1, 1, 1)
    reference = DVec(address => 1.0 + 0.0im)
    deterministic = IsDeterministic{ComplexF64}()
    problem = QuantumDynamicsProblem(
        HubbardReal1D(address);
        time_step=0.01,
        last_step=10,
        initial_walkers=100,
        evolution_strategy=(PEC(), PEC(), ExactEvolution()),
        style=(IsDynamicSemistochastic{ComplexF64}(), deterministic, deterministic),
        replica_strategy=FullOverlaps(3; fubini_study=true),
        post_step_strategy=Projector(fs=FubiniStudyProjector(reference))
    )
    sim = solve(problem)
    df = DataFrame(sim)
    vecs = [sim.state[i].v for i in 1:3]

    for i in 1:3
        @test df[end, "fs_r$i"] ≈ fubini_study_distance(reference, vecs[i])
        for j in 1:3
            @test df.fubini_study[end][i, j] ≈ fubini_study_distance(vecs[i], vecs[j]) atol = 1e-7
        end
    end

    @test_throws ArgumentError FullOverlaps(2; vecnorm=false, fubini_study=true)
end
