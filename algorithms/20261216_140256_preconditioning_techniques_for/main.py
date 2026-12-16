import random
import math
from typing import List

from .types import SylvesterProblem, Matrix
from .engine import (
    solve_generalized_sylvester,
    solve_preconditioned,
    residual_norm,
    compute_diagonal_preconditioner,
    apply_preconditioner,
)

def random_matrix(rows: int, cols: int, low: int = -5, high: int = 5) -> Matrix:
    return [[float(random.randint(low, high)) for _ in range(cols)] for _ in range(rows)]

def make_test_problem() -> SylvesterProblem:
    """
    Construct a small (2×2) test problem with a known solution.
    We generate a random invertible X₀, then compute E = A·X₀·Bᵀ + C·X₀·Dᵀ.
    The solver should recover X₀ (up to floating‑point error).
    """
    size = 2
    # Random invertible matrices A, B, C, D
    while True:
        A = random_matrix(size, size)
        if abs(matrix_inf_norm(A)) > 0.1:
            break
    while True:
        B = random_matrix(size, size)
        if abs(matrix_inf_norm(B)) > 0.1:
            break
    while True:
        C = random_matrix(size, size)
        if abs(matrix_inf_norm(C)) > 0.1:
            break
    while True:
        D = random_matrix(size, size)
        if abs(matrix_inf_norm(D)) > 0.1:
            break

    # Random invertible X₀
    while True:
        X0 = random_matrix(size, size)
        # Simple determinant check for 2×2
        det = X0[0][0] * X0[1][1] - X0[0][1] * X0[1][0]
        if abs(det) > 0.1:
            break

    # Compute RHS E
    term1 = mat_mul(mat_mul(A, X0), mat_transpose(B))
    term2 = mat_mul(mat_mul(C, X0), mat_transpose(D))
    E = mat_add(term1, term2)

    return SylvesterProblem(A=A, B=B, C=C, D=D, E=E), X0

def matrix_inf_norm(M: Matrix) -> float:
    return max(sum(abs(x) for x in row) for row in M) if M else 0.0

def matrices_are_close(M1: Matrix, M2: Matrix, tol: float = 1e-8) -> bool:
    rows, cols = len(M1), len(M1[0])
    for i in range(rows):
        for j in range(cols):
            if abs(M1[i][j] - M2[i][j]) > tol:
                return False
    return True

def run_unit_tests() -> None:
    # Test 1: direct solve vs preconditioned solve on a random problem
    prob, X_true = make_test_problem()
    X_direct = solve_generalized_sylvester(prob)
    X_precond = solve_preconditioned(prob)

    # Verify residuals are tiny
    res_direct = residual_norm(prob, X_direct)
    res_precond = residual_norm(prob, X_precond)
    assert res_direct < 1e-8, f"Direct solver residual too large: {res_direct}"
    assert res_precond < 1e-8, f"Preconditioned solver residual too large: {res_precond}"

    # Verify that both solutions approximate the original X0
    assert matrices_are_close(X_direct, X_true), "Direct solver did not recover original X"
    assert matrices_are_close(X_precond, X_true), "Preconditioned solver did not recover original X"

    # Test 2: preconditioner properties (positivity and scaling effect)
    pre = compute_diagonal_preconditioner(prob)
    assert all(l > 0 for l in pre.L), "Left scaling contains non‑positive entry"
    assert all(r > 0 for r in pre.R), "Right scaling contains non‑positive entry"

    prob_pc = apply_preconditioner(prob, pre)
    # The transformed RHS should be scaled version of original RHS
    # Verify that scaling does not change the solution (already checked above)
    # but also that the transformed matrices have bounded infinity norm
    max_norm = max(
        matrix_inf_norm(prob_pc.A),
        matrix_inf_norm(prob_pc.B),
        matrix_inf_norm(prob_pc.C),
        matrix_inf_norm(prob_pc.D),
        matrix_inf_norm(prob_pc.E),
    )
    assert max_norm < 1e3, "Preconditioned matrices have unexpectedly large norm"

    print("All unit tests passed successfully.")

if __name__ == "__main__":
    random.seed(0)  # deterministic reproducibility
    run_unit_tests()
    # Demonstration with a fixed small problem
    prob_demo, X_expected = make_test_problem()
    X_sol = solve_preconditioned(prob_demo)
    print("Recovered solution (approx.):")
    for row in X_sol:
        print(row)
    print("Residual norm:", residual_norm(prob_demo, X_sol))
