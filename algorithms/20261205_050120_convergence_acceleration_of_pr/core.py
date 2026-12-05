from __future__ import annotations
from typing import List, Callable, Tuple, Optional, Dict

Vector = List[float]
Matrix = List[List[float]]
PrecondFunc = Callable[[Vector], Vector]

def dot(u: Vector, v: Vector) -> float:
    return sum(a * b for a, b in zip(u, v))

def add(u: Vector, v: Vector) -> Vector:
    return [a + b for a, b in zip(u, v)]

def sub(u: Vector, v: Vector) -> Vector:
    return [a - b for a, b in zip(u, v)]

def scalar_mul(alpha: float, v: Vector) -> Vector:
    return [alpha * a for a in v]

def mat_vec(A: Matrix, v: Vector) -> Vector:
    return [dot(row, v) for row in A]

def identity_preconditioner(v: Vector) -> Vector:
    return v[:]

def diagonal_preconditioner(diag: Vector) -> PrecondFunc:
    """Return a function that applies M^{-1} where M is diagonal with entries diag."""
    def apply(r: Vector) -> Vector:
        return [ri / di if di != 0 else 0.0 for ri, di in zip(r, diag)]
    return apply

def conjugate_gradient(
    A: Matrix,
    b: Vector,
    x0: Optional[Vector] = None,
    M: Optional[PrecondFunc] = None,
    tol: float = 1e-8,
    max_iter: Optional[int] = None,
    accel: bool = False
) -> Tuple[Vector, Dict[str, int]]:
    """
    Preconditioned Conjugate Gradient solver with optional error‑vector acceleration.

    Parameters
    ----------
    A : Matrix
        Symmetric positive‑definite matrix.
    b : Vector
        Right‑hand side.
    x0 : Vector, optional
        Initial guess (defaults to zero vector).
    M : Callable[[Vector], Vector], optional
        Function that returns M^{-1}·r for a given residual r.
        If None, the identity preconditioner is used.
    tol : float
        Relative tolerance on the residual norm.
    max_iter : int, optional
        Maximum number of iterations (defaults to len(b)).
    accel : bool
        If True, apply a simple error‑vector acceleration:
        p_{k+1} = z_{k+1} + beta·p_k + gamma·e_k,
        where e_k ≈ M^{-1}·r_k and gamma = (r_{k+1}, r_k)/(r_k, r_k).

    Returns
    -------
    x : Vector
        Approximate solution.
    info : dict
        Dictionary with key 'iterations' indicating performed iterations.
    """
    n = len(b)
    if x0 is None:
        x = [0.0] * n
    else:
        x = x0[:]

    if M is None:
        M = identity_preconditioner

    r = sub(b, mat_vec(A, x))
    z = M(r)
    p = z[:]

    rz_old = dot(r, z)
    norm_b = (dot(b, b)) ** 0.5
    if norm_b == 0:
        norm_b = 1.0  # avoid division by zero for zero RHS

    if max_iter is None:
        max_iter = n

    for k in range(max_iter):
        Ap = mat_vec(A, p)
        pAp = dot(p, Ap)
        if pAp == 0:
            # Breakdown; return current iterate
            break
        alpha = rz_old / pAp
        x = add(x, scalar_mul(alpha, p))
        r = sub(r, scalar_mul(alpha, Ap))

        res_norm = (dot(r, r)) ** 0.5
        if res_norm / norm_b < tol:
            return x, {"iterations": k + 1}

        z = M(r)
        rz_new = dot(r, z)
        beta = rz_new / rz_old

        # Error‑vector acceleration (simple form)
        if accel:
            # Estimate error e_k ≈ M^{-1} r_k
            e = z[:]
            # Gamma based on successive residuals
            gamma_num = dot(r, r)  # (r_{k+1}, r_{k+1})
            gamma_den = dot(r, r) if k == 0 else dot(r, r)  # placeholder, will be updated below
            # To avoid division by zero, set gamma = 0 if denominator zero
            gamma = 0.0
            if k > 0:
                # Use previous residual stored in r_prev
                gamma = dot(r, r_prev) / dot(r_prev, r_prev) if dot(r_prev, r_prev) != 0 else 0.0
            p = add(add(z, scalar_mul(beta, p)), scalar_mul(gamma, e))
        else:
            p = add(z, scalar_mul(beta, p))

        # Store current residual for next gamma computation
        r_prev = r[:]
        rz_old = rz_new

    return x, {"iterations": max_iter}
