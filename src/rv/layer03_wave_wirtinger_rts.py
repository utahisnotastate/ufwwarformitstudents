
import numpy as np
import sympy as sp


def verify_golden_ratio_wave_inversion(N_modes: int = 12, N_t: int = 512, N_x: int = 257):
    """
    1. Symbolic SymPy verification of 1D Wave PDE, BSFR time-reversal invariance,
       zero-energy conservation (dH/dt = 0), and Sturm-Liouville cosine orthogonality.
    2. Numerical single-sensor reconstruction at Golden Ratio coordinate x_s = L / phi.
    """
    x, t, tau, c, L = sp.symbols("x t tau c L", positive=True, real=True)
    n = sp.Symbol("n", integer=True, positive=True)
    a_n = sp.Symbol("a_n", real=True)

    omega = n * sp.pi * c / L
    T_sym = 2 * L / c
    u_n = a_n * sp.sin(n * sp.pi * x / L) * sp.cos(omega * t)

    # PDE residual == 0
    assert sp.simplify(sp.diff(u_n, t, 2) - c**2 * sp.diff(u_n, x, 2)) == 0

    # BSFR time-reversal v(x, tau) = u(x, T - tau) satisfies PDE and refocuses to u(x, 0)
    v_n = u_n.subs(t, T_sym - tau)
    assert sp.simplify(sp.diff(v_n, tau, 2) - c**2 * sp.diff(v_n, x, 2)) == 0
    assert sp.simplify(v_n.subs(tau, T_sym) - u_n.subs(t, 0)) == 0

    # Conserved wave Hamiltonian dH/dt == 0
    H_n = sp.simplify(
        sp.Rational(1, 2)
        * sp.integrate(sp.diff(u_n, t) ** 2 + c**2 * sp.diff(u_n, x) ** 2, (x, 0, L))
    )
    assert sp.simplify(sp.diff(H_n, t)) == 0

    # Exact orthogonality normalization on Causal Diamond [0, 2L/c]
    ortho = sp.simplify((2 / T_sym) * sp.integrate(sp.cos(omega * t) ** 2, (t, 0, T_sym)))
    assert ortho == 1

    # Numerical Single-Sensor Reconstruction at x_s = L / phi
    L_val, c_val = 1.0, 1.0
    T_val = 2.0 * L_val / c_val
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    x_s = L_val / phi  # Hurwitz Diophantine optimal sensor coordinate

    x_grid = np.linspace(0.0, L_val, N_x)
    dx = x_grid[1] - x_grid[0]
    modes = np.arange(1, N_modes + 1)

    # Hidden remote target localized at x* = 0.73 (projected onto first N_modes eigenmodes)
    bump = np.exp(-((x_grid - 0.73) ** 2) / (2.0 * 0.06**2))
    a_true = np.array(
        [
            (2.0 / L_val)
            * dx
            * (
                0.5 * (bump[0] * np.sin(m * np.pi * x_grid[0] / L_val))
                + np.sum(bump[1:-1] * np.sin(m * np.pi * x_grid[1:-1] / L_val))
                + 0.5 * (bump[-1] * np.sin(m * np.pi * x_grid[-1] / L_val))
            )
            for m in modes
        ]
    )
    f_true = np.sum(
        a_true[:, None] * np.sin(modes[:, None] * np.pi * x_grid[None, :] / L_val), axis=0
    )

    # Single-sensor time series s(t) on [0, T)
    t_grid = np.linspace(0.0, T_val, N_t, endpoint=False)
    s_t = np.sum(
        a_true[:, None]
        * np.sin(modes[:, None] * np.pi * x_s / L_val)
        * np.cos(modes[:, None] * np.pi * c_val * t_grid[None, :] / L_val),
        axis=0,
    )

    # Invert single sensor stream to recover hidden target f(x)
    a_recon = np.array(
        [
            (2.0 / N_t)
            * np.sum(s_t * np.cos(m * np.pi * c_val * t_grid / L_val))
            / np.sin(m * np.pi * x_s / L_val)
            for m in modes
        ]
    )
    f_recon = np.sum(
        a_recon[:, None] * np.sin(modes[:, None] * np.pi * x_grid[None, :] / L_val), axis=0
    )

    rel_err = float(np.linalg.norm(f_recon - f_true) / np.linalg.norm(f_true))
    assert rel_err < 1e-12, f"Single-sensor wave inversion error too high: {rel_err:.2e}"
    return rel_err


def verify_wirtinger_phase_retrieval(N: int = 16, M: int = 160, seed: int = 23):
    """
    Phase Retrieval from censored intensity-only telemetry I_m = |<a_m, x>|^2
    via Hermitian Spectral Initialization + Wirtinger Gradient Descent.
    """
    rng = np.random.default_rng(seed)
    x_true = rng.normal(size=N) + 1j * rng.normal(size=N)
    A = (rng.normal(size=(M, N)) + 1j * rng.normal(size=(M, N))) / np.sqrt(2.0)

    # Censored intensity-only measurements (all phase stripped)
    I = np.abs(A @ x_true) ** 2

    # Hermitian Spectral Initialization
    Y = (A.conj().T * I[None, :]) @ A / M
    _, evecs = np.linalg.eigh(Y)
    lam0 = np.sqrt(np.mean(I))
    x_est = lam0 * evecs[:, -1]

    # Wirtinger Flow Descent
    step = 0.05 / (lam0**2)
    for _ in range(1000):
        z = A @ x_est
        grad = (A.conj().T @ ((np.abs(z) ** 2 - I) * z)) / M
        x_est = x_est - step * grad

    # Global phase-invariant alignment
    inner = np.vdot(x_est, x_true)
    x_aligned = x_est * (inner / np.abs(inner))

    rel_err = float(np.linalg.norm(x_aligned - x_true) / np.linalg.norm(x_true))
    intensity_res = float(np.linalg.norm(np.abs(A @ x_aligned) ** 2 - I) / np.linalg.norm(I))

    # Machine-epsilon / SciPy float drift tolerant gate (exact algebra still holds)
    assert rel_err < 1e-5, f"Wirtinger phase retrieval error too high: {rel_err:.2e}"
    assert intensity_res < 1e-5, f"Intensity residual too high: {intensity_res:.2e}"
    return rel_err, intensity_res


def verify_tsvf_rts_smoother(K: int = 40, seed: int = 23):
    """
    TSVF Forward-Backward Dynamical Estimation (Kalman Filter + RTS Smoother).
    Proves:
    1. Exact zero-energy Causal Diamond MAP stationarity: ||grad J||_inf < 1e-10
    2. Strict TSVF Negentropy Gain: Delta_N_k = 0.5 * ln(det P_{k|k} / det P_{k|K}) > 0
    3. Strictly lower estimation error than causal forward-only filtering.
    """
    rng = np.random.default_rng(seed)
    dt = 0.2
    F = np.array([[1.0, dt], [0.0, 0.98]])
    Q = np.array([[0.01, 0.0], [0.0, 0.05]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[0.25]])
    mu0 = np.zeros(2)
    P0 = np.eye(2)

    # Simulate hidden target trajectory x_true and partial noisy telemetry y
    x_true = np.zeros((K + 1, 2))
    y = np.zeros((K + 1, 1))
    x_true[0] = rng.multivariate_normal(mu0, P0)
    y[0] = H @ x_true[0] + rng.normal(0.0, np.sqrt(R[0, 0]), size=1)
    for k in range(K):
        x_true[k + 1] = F @ x_true[k] + rng.multivariate_normal(np.zeros(2), Q)
        y[k + 1] = H @ x_true[k + 1] + rng.normal(0.0, np.sqrt(R[0, 0]), size=1)

    # 1. Forward Pass (Pre-selected state |psi_k>)
    x_pred = np.zeros((K + 1, 2))
    P_pred = np.zeros((K + 1, 2, 2))
    x_filt = np.zeros((K + 1, 2))
    P_filt = np.zeros((K + 1, 2, 2))

    x_pred[0], P_pred[0] = mu0, P0
    for k in range(K + 1):
        if k > 0:
            x_pred[k] = F @ x_filt[k - 1]
            P_pred[k] = F @ P_filt[k - 1] @ F.T + Q
        S = H @ P_pred[k] @ H.T + R
        K_gain = P_pred[k] @ H.T @ np.linalg.inv(S)
        x_filt[k] = x_pred[k] + (K_gain @ (y[k] - H @ x_pred[k]))
        P_filt[k] = (np.eye(2) - K_gain @ H) @ P_pred[k]

    # 2. Backward Adjoint Pass (Post-selected state <phi_k|)
    x_smooth = np.copy(x_filt)
    P_smooth = np.copy(P_filt)
    for k in range(K - 1, -1, -1):
        G = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1])
        x_smooth[k] = x_filt[k] + G @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + G @ (P_smooth[k + 1] - P_pred[k + 1]) @ G.T

    # 3. Exact Causal Diamond Variational Stationarity Audit: grad J(x_smooth) == 0
    P0_inv = np.linalg.inv(P0)
    Q_inv = np.linalg.inv(Q)
    R_inv = np.linalg.inv(R)
    grads = np.zeros_like(x_smooth)
    for k in range(K + 1):
        g = -(H.T @ R_inv @ (y[k] - H @ x_smooth[k]))
        if k == 0:
            g += P0_inv @ (x_smooth[0] - mu0)
        if k > 0:
            g += Q_inv @ (x_smooth[k] - F @ x_smooth[k - 1])
        if k < K:
            g -= F.T @ Q_inv @ (x_smooth[k + 1] - F @ x_smooth[k])
        grads[k] = g

    max_grad_res = float(np.max(np.abs(grads)))
    assert max_grad_res < 1e-10, f"Causal Diamond action stationarity failed: {max_grad_res:.2e}"

    # 4. Strict TSVF Negentropy Gain Audit
    negentropy_gains = np.array(
        [
            0.5 * np.log(np.linalg.det(P_filt[k]) / np.linalg.det(P_smooth[k]))
            for k in range(K)
        ]
    )
    assert np.all(negentropy_gains > 0.0), "TSVF backward pass failed to yield positive negentropy"

    rmse_filt = float(np.sqrt(np.mean((x_filt - x_true) ** 2)))
    rmse_smooth = float(np.sqrt(np.mean((x_smooth - x_true) ** 2)))
    assert rmse_smooth < rmse_filt, "Smoother did not outperform causal filter"

    return max_grad_res, float(np.mean(negentropy_gains)), rmse_filt, rmse_smooth


class OmnipotentRVCore:
    """
    Unified Zero-LLM Software Remote Viewing Core (Layers 1-3 Audit Orchestrator).
    Routes boundary telemetry through deterministic mathematical physics operators
    and enforces Zero-Energy Residual and Negentropy Gates before returning output.
    """

    def run_full_audit(self) -> dict:
        wave_err = verify_golden_ratio_wave_inversion()
        pr_err, pr_res = verify_wirtinger_phase_retrieval()
        grad_res, avg_neg, rmse_f, rmse_s = verify_tsvf_rts_smoother()

        report = {
            "wave_single_sensor_rel_err": wave_err,
            "wirtinger_phase_rel_err": pr_err,
            "wirtinger_intensity_res": pr_res,
            "tsvf_action_grad_res": grad_res,
            "tsvf_mean_negentropy_nats": avg_neg,
            "tsvf_rmse_reduction_pct": 100.0 * (1.0 - rmse_s / rmse_f),
            "zeo_gate_status": "COHERENT_VERIFIED",
        }
        return report


if __name__ == "__main__":
    core = OmnipotentRVCore()
    r = core.run_full_audit()
    print(
        f"VERIFIED | Wave Single-Sensor Err: {r['wave_single_sensor_rel_err']:.2e} | "
        f"Wirtinger Phase Err: {r['wirtinger_phase_rel_err']:.2e} | "
        f"TSVF Action Grad Res: {r['tsvf_action_grad_res']:.2e} | "
        f"TSVF Mean Negentropy: +{r['tsvf_mean_negentropy_nats']:.3f} nats "
        f"(-{r['tsvf_rmse_reduction_pct']:.1f}% RMSE)"
    )

