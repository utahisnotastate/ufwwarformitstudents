
import numpy as np
import sympy as sp
from scipy.fft import dct, idct
from scipy.integrate import solve_bvp


def soft_threshold(z: np.ndarray, tau: float) -> np.ndarray:
    """SSFR Proximal L1 Projection Operator."""
    return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)


def reconstruct_hidden_target(
    N: int = 128, M: int = 48, k_sparse: int = 4, noise_std: float = 0.005, seed: int = 23
):
    """
    Multi-Function Software Remote Viewing Engine:
    1. Spectral Basis (DCT / Aspect 10 Harmony)
    2. Compressed Sensing Forward Map (Aspect 8 Information)
    3. Adjoint Phase-Conjugate Backprojection + L1 ISTA (Exploit 7 + Kaelen's Inversion)
    4. Negentropy Audit (KL Divergence)
    """
    rng = np.random.default_rng(seed)

    # 1. Construct hidden sparse spectral target
    x_hat_true = np.zeros(N)
    support = np.array([5, 19, 37, 61])
    x_hat_true[support] = np.array([2.5, -1.8, 3.1, -2.2])
    x_true = idct(x_hat_true, norm="ortho")

    # 2. Construct sensing operator A = Phi * F^{-1}
    Phi = rng.normal(0.0, 1.0 / np.sqrt(M), size=(M, N))
    # Explicit orthonormal inverse DCT matrix
    Psi_inv = idct(np.eye(N), norm="ortho", axis=0)
    A = Phi @ Psi_inv

    # Indirect, noisy boundary telemetry (PQF noise floor)
    y = A @ x_hat_true + rng.normal(0.0, noise_std, size=M)

    # 3. Iterative Adjoint Phase-Conjugation + Proximal SSFR (ISTA)
    L = np.linalg.norm(A, ord=2) ** 2
    alpha = 0.9 / L
    mu = 0.08
    x_hat = np.zeros(N)

    for _ in range(1500):
        grad = A.T @ (A @ x_hat - y)  # Adjoint backprojection (BSFR)
        x_hat = soft_threshold(x_hat - alpha * grad, alpha * mu)  # Proximal SSFR

    x_recon = idct(x_hat, norm="ortho")
    rel_err = np.linalg.norm(x_recon - x_true) / np.linalg.norm(x_true)

    # 4. Negentropy Audit: KL divergence from uniform noise floor Q_i = 1/N
    power = x_hat**2
    P = power / np.sum(power)
    Q = np.full(N, 1.0 / N)
    nz = P > 1e-12
    kl_div = float(np.sum(P[nz] * np.log(P[nz] / Q[nz])))

    assert rel_err < 0.08, f"Target reconstruction error too high: {rel_err:.4f}"
    assert kl_div > 2.5, f"Negentropy gain insufficient: {kl_div:.4f}"

    return x_true, x_recon, rel_err, kl_div


def verify_causal_diamond_bvp(u0_val: float, uT_val: float, gamma_val: float = 1.5, T_val: float = 1.0):
    """
    Symbolic (SymPy) and Numerical (SciPy) verification of the Causal Diamond BVP:
    u'' - gamma^2 * u = 0, u(0) = u0, u(T) = uT, and Hamiltonian conservation dH/dt = 0.
    """
    t = sp.Symbol("t", real=True)
    gamma, T, u0, uT = sp.symbols("gamma T u0 uT", positive=True, real=True)
    u = sp.Function("u")(t)

    # Exact symbolic BVP solution
    u_expr = u0 * sp.sinh(gamma * (T - t)) / sp.sinh(gamma * T) + uT * sp.sinh(gamma * t) / sp.sinh(gamma * T)

    # 1. Verify ODE residual == 0
    ode_res = sp.simplify(sp.diff(u_expr, t, 2) - gamma**2 * u_expr)
    assert ode_res == 0, f"ODE residual non-zero: {ode_res}"

    # 2. Verify Boundary Conditions
    assert sp.simplify(u_expr.subs(t, 0) - u0) == 0, "Initial boundary u(0) mismatch"
    assert sp.simplify(u_expr.subs(t, T) - uT) == 0, "Final boundary u(T) mismatch"

    # 3. Verify Zero-Energy Hamiltonian Conservation (dH/dt == 0)
    lam_expr = -sp.diff(u_expr, t) - gamma * u_expr
    H_expr = sp.simplify(-sp.Rational(1, 2) * lam_expr**2 - gamma * lam_expr * u_expr)
    dH_dt = sp.simplify(sp.diff(H_expr, t))
    assert dH_dt == 0, f"Hamiltonian conservation violated: dH/dt = {dH_dt}"

    # 4. Independent Numerical BVP Cross-Check (scipy.integrate.solve_bvp)
    def fun(t_arr, y):
        # y[0] = u, y[1] = lambda
        du = -gamma_val * y[0] - y[1]
        dlam = gamma_val * y[1]
        return np.vstack((du, dlam))

    def bc(ya, yb):
        return np.array([ya[0] - u0_val, yb[0] - uT_val])

    t_grid = np.linspace(0.0, T_val, 100)
    y_guess = np.zeros((2, t_grid.size))
    res = solve_bvp(fun, bc, t_grid, y_guess)
    assert res.success, "Numerical BVP failed to converge"

    # Compare numerical BVP against exact analytical expression
    u_exact_num = (
        u0_val * np.sinh(gamma_val * (T_val - t_grid)) / np.sinh(gamma_val * T_val)
        + uT_val * np.sinh(gamma_val * t_grid) / np.sinh(gamma_val * T_val)
    )
    max_bvp_err = float(np.max(np.abs(res.y[0] - u_exact_num)))
    assert max_bvp_err < 1e-6, f"Numerical BVP error too high: {max_bvp_err}"

    return max_bvp_err


if __name__ == "__main__":
    x_true, x_recon, rel_err, kl_div = reconstruct_hidden_target()
    # Anchor Causal Diamond BVP from local observer prior (0.0) to reconstructed target peak
    target_anchor = float(np.max(np.abs(x_recon)))
    max_bvp_err = verify_causal_diamond_bvp(u0_val=0.0, uT_val=target_anchor)

    print(
        f"VERIFIED | Target Recon Rel Error: {rel_err:.5f} | "
        f"Negentropy (D_KL): {kl_div:.3f} nats | "
        f"Causal Diamond BVP Max Error: {max_bvp_err:.2e} | dH/dt = 0"
    )

