module AlternatingMPC

using OSQP
using LinearAlgebra
using ToeplitzMatrices
using SparseArrays
using Statistics

export AlternatingMPCProblem, solve 

struct AlternatingMPCProblem
    H::SparseMatrixCSC{Float64, Int64}
    F::Matrix{Float64}
    G::Matrix{Float64}
    R̂_ϕ::SparseMatrixCSC{Float64, Int64}
    R̂_ψ::SparseMatrixCSC{Float64, Int64}
    R̄̄_ϕ::SparseMatrixCSC{Float64, Int64}
    R̄̄_ψ::SparseMatrixCSC{Float64, Int64}
    ϕ_min::Vector{Float64}
    ϕ_max::Vector{Float64}
    ψ_min::Vector{Float64}
    ψ_max::Vector{Float64}
    mϕ::Int
    mψ::Int
    N::Int
end


function AlternatingMPCProblem(A::SparseMatrixCSC, B::SparseMatrixCSC, C::SparseMatrixCSC, Q::SparseMatrixCSC, R_ϕ::SparseMatrixCSC, R_ψ::SparseMatrixCSC, ϕ_min, ϕ_max, ψ_min, ψ_max, N)

    n = size(A, 1)
    p = size(C, 1)

    m = size(B, 2)

    mϕ = size(R_ϕ, 1)
    mψ = size(R_ψ, 1)

    C̄ = spzeros(Float64, p * N, n * N)

    C̄ = kron(sparse(I, N, N), C)
    Q̄ = kron(sparse(I, N, N), Q)


    Aⁱ⁻¹ = [Matrix{Float64}(I, n, n) for _ in 1:N+1] # Array of matrix powers

    for i in 1:N
        Aⁱ⁻¹[i+1] .= Aⁱ⁻¹[i] * A
    end

    # Impulse response matrix ℋ

    ℋ = zeros(p * N, m * N)

    for i in 1:N
        for j in 1:i
            ℋ[(i-1)*p+1:i*p, (j-1)*m+1:j*m] .= C * Aⁱ⁻¹[i-j+1] * B
        end
    end

    # Hessian prototype

    H = ℋ' * Q̄ * ℋ

    ## Cross-term [r₁ᵀ r₂ᵀ ... rₙᵀ] * F * [u₁, u₂, ..., uₙ]

    F = Q̄ * ℋ

    ## Cross-term x₀ᵀ * G * [u₁, u₂, ..., uₙ]

    QC = Q * C

    QCAⁱ = mapreduce(X -> QC * X, vcat, Aⁱ⁻¹[2:end])

    G = QCAⁱ' * ℋ

    # ϕ₋₁' * R̂_ϕ * [ϕ₁, ϕ₂, ..., ϕₙ] term

    R̂_ϕ = spzeros(Float64, mϕ, N*mϕ)
    R̂_ϕ[1:mϕ, 1:mϕ] .= R_ϕ

    # ψ₋₁' * R̂_ψ * [ψ₁, ψ₂, ..., ψₙ] term

    R̂_ψ = spzeros(Float64, mψ, N*mψ)
    R̂_ψ[1:mψ, 1:mψ] .= R_ψ

    R̄̄_ϕ = kron(spdiagm(N, N, 1 => -ones(N-1), -1 => -ones(N-1)), R_ϕ) + kron(2*sparse(I, N, N),  R_ϕ)

    R̄̄_ϕ[end-mϕ+1:end, end-mϕ+1:end] ./= 2

    R̄̄_ψ = kron(spdiagm(N, N, 1 => -ones(N-1), -1 => -ones(N-1)), R_ψ) + kron(2*sparse(I, N, N),  R_ψ)

    R̄̄_ψ[end-mψ+1:end, end-mψ+1:end] ./= 2

    ϕ̄_min = repeat(ϕ_min, N)
    ϕ̄_max = repeat(ϕ_max, N)

    ψ̄_min = repeat(ψ_min, N)
    ψ̄_max = repeat(ψ_max, N)

    AlternatingMPCProblem(H, F, G, R̂_ϕ, R̂_ψ, R̄̄_ϕ, R̄̄_ψ, ϕ̄_min, ϕ̄_max, ψ̄_min, ψ̄_max, mϕ, mψ, N)

end


function solve_ϕ_step(problem::AlternatingMPCProblem, x0::Vector{Float64}, ψ::Matrix{Float64}, ϕ_prev::Vector{Float64}, ref::Matrix{Float64})

    H = problem.H

    F = problem.F

    G = problem.G

    R̂ = problem.R̂_ϕ

    R̄̄ = problem.R̄̄_ϕ

    N = problem.N
    m = problem.mϕ

    m_big = problem.mψ * problem.mϕ

    B_big = spzeros(m_big*N, m*N)

    for i = 1:N
        B_big[(i-1)*m_big + 1:i*m_big, (i-1)*m + 1:i*m] = kron(sparse(I, problem.mϕ, problem.mϕ), ψ[:, i])
    end

    H = B_big' * H * B_big + R̄̄  

    H = 0.5 * (H + H')

    q =  B_big' * (G' * x0 .- F' * vec(ref)) .- R̂' * ϕ_prev 


    A = sparse(Float64, I, m*N, m*N)

    model = OSQP.Model()

    settings = Dict(:verbose => false)

    OSQP.setup!(model; P=H, q=q, A=A, u=problem.ϕ_max, l=problem.ϕ_min, warm_starting=true, polish=true, settings...)

    results = OSQP.solve!(model)

    if results.info.status != :Solved
       error("OSQP did not solve the problem!")
    end

    ϕ = reshape(results.x, m, N)
    J = results.info.obj_val
    
    ϕ, J
end


function solve_ψ_step(problem::AlternatingMPCProblem, x0::Vector{Float64}, ϕ::Matrix{Float64}, ψ_prev::Vector{Float64}, ref::Matrix{Float64})

    H = problem.H

    F = problem.F

    G = problem.G

    R̂ = problem.R̂_ψ

    R̄̄ = problem.R̄̄_ψ

    N = problem.N
    m = problem.mψ

    m_big = problem.mψ * problem.mϕ

    B_big = spzeros(m_big*N, m*N)

    for i = 1:N
        B_big[(i-1)*m_big + 1:i*m_big, (i-1)*m + 1:i*m] = kron(ϕ[:, i], sparse(I, problem.mψ, problem.mψ))
    end

    H = B_big' * H * B_big +  R̄̄ 

    H = 0.5 * (H + H')

    q = B_big' * (G' * x0 .- F' * vec(ref)) .- R̂' * ψ_prev

    A = sparse(Float64, I, m*N, m*N)

    model = OSQP.Model()

    settings = Dict(:verbose => false)

    OSQP.setup!(model; P=H, q=q, A=A, u=problem.ψ_max, l=problem.ψ_min, warm_starting=true, polish=true, settings...)

    results = OSQP.solve!(model)

    if results.info.status != :Solved
        error("OSQP did not solve the problem!")
    end

    ψ = reshape(results.x, m, N)
    J = results.info.obj_val

    ψ, J
end


function solve(problem::AlternatingMPCProblem, x0::Vector{Float64}, ϕ::Matrix{Float64}, ref::Matrix{Float64}, ϕ_prev::Vector{Float64}, ψ_prev::Vector{Float64}; maxiter=50, tol=1e-4)

    ψ = nothing
    J = nothing

    iter_count = 0

    for iter = 1:maxiter

        ψ, _ = solve_ψ_step(problem, x0, ϕ, ψ_prev, ref)
        ϕ_next, J = solve_ϕ_step(problem, x0, ψ, ϕ_prev, ref)

        iter_count = iter

        if sqrt.(mean(abs2, ϕ_next - ϕ)) < tol
            ϕ = ϕ_next
            #println("Converged in $iter iterations")
            break
        end

        ϕ = ϕ_next

    end

    return ϕ, ψ, J, iter_count
  
end


end # module AlternatingMPC