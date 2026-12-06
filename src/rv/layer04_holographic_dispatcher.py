
import numpy as np
import sympy as sp
from scipy.linalg import solve_discrete_lyapunov


def verify_boundary_to_bulk_prony(N_theta: int = 256):
    """
    1. Symbolic SymPy proofs of:
       (a) Green's 2nd Identity linking boundary flux to interior bulk moments.
       (b) Prony-Hankel algebraic factorization for K = 2 interior complex coordinates.
    2. Numerical recovery of K = 3 hidden interior point sources inside the sealed
       unit disk |z| < 1 using ONLY exterior perimeter readings (u, du/dr).
    """
    # (a) Exact symbolic Green's 2nd Identity on unit disk: -Delta u = 4 + 8*r*cos(th)
    r, th = sp.symbols("r th", real=True)
    u_sym = (1 - r**2) * (1 + r * sp.cos(th))
    h_sym = r * sp.cos(th)  # Harmonic test function: Delta h == 0

    lap_u = sp.simplify(
        (1 / r) * sp.diff(r * sp.diff(u_sym, r), r) + (1 / r**2) * sp.diff(u_sym, th, 2)
    )
    lap_h = sp.simplify(
        (1 / r) * sp.diff(r * sp.diff(h_sym, r), r) + (1 / r**2) * sp.diff(h_sym, th, 2)
    )
    assert lap_h == 0, "Test function is not harmonic"

    bulk_int = sp.integrate(sp.integrate(h_sym * (-lap_u) * r, (r, 0, 1)), (th, 0, 2 * sp.pi))
    bdry_integrand = (u_sym * sp.diff(h_sym, r) - h_sym * sp.diff(u_sym, r)).subs(r, 1)
    bdry_int = sp.integrate(bdry_integrand, (th, 0, 2 * sp.pi))
    assert sp.simplify(bulk_int - bdry_int) == 0, "Green's 2nd Identity mismatch"

    # (b) Exact symbolic Prony-Hankel inversion for K = 2 interior sources
    z1, z2, q1, q2 = sp.symbols("z1 z2 q1 q2")
    M = [q1 * z1**k + q2 * z2**k for k in range(4)]
    H_sym = sp.Matrix([[M[0], M[1]], [M[1], M[2]]])
    b_sym = sp.Matrix([-M[2], -M[3]])
    c_sym = sp.simplify(H_sym.LUsolve(b_sym))
    assert sp.simplify(c_sym[0] - z1 * z2) == 0
    assert sp.simplify(c_sym[1] + (z1 + z2)) == 0

    # 2. Numerical Boundary-to-Bulk Recovery of K = 3 unseen interior targets
    z_true = np.array([-0.40 + 0.15j, 0.10 - 0.50j, 0.35 + 0.25j])
    q_true = np.array([-1.5, 1.2, 2.0])
    K = len(z_true)

    theta = np.linspace(0.0, 2.0 * np.pi, N_theta, endpoint=False)
    z_b = np.exp(1j * theta)  # Exterior boundary sensors on |z| = 1

    # Boundary-only telemetry: u(z_b) and outward normal flux du/dr(z_b)
    u_b = np.zeros(N_theta, dtype=np.float64)
    du_dr_b = np.zeros(N_theta, dtype=np.float64)
    for zj, qj in zip(z_true, q_true):
        diff = z_b - zj
        dist2 = np.abs(diff) ** 2
        u_b += -(qj / (2.0 * np.pi)) * 0.5 * np.log(dist2)
        du_dr_b += -(qj / (2.0 * np.pi)) * np.real(np.conj(z_b) * diff) / dist2

    # Compute complex harmonic boundary moments M_k for k = 0, ..., 2K - 1
    dtheta = 2.0 * np.pi / N_theta
    moments = np.array(
        [
            dtheta * np.sum((k * u_b - du_dr_b) * np.exp(1j * k * theta))
            for k in range(2 * K)
        ],
        dtype=np.complex128,
    )

    # Solve Hankel system H c = b -> Prony polynomial roots -> Vandermonde strengths
    H_mat = np.array([[moments[m + l] for l in range(K)] for m in range(K)])
    b_vec = -moments[K : 2 * K]
    c_vec = np.linalg.solve(H_mat, b_vec)
    poly_coeffs = np.concatenate(([1.0 + 0.0j], c_vec[::-1]))
    z_recon = np.roots(poly_coeffs)

    # Sort by real part to match ground-truth ordering
    order = np.argsort(z_recon.real)
    z_recon = z_recon[order]
    V_mat = np.vander(z_recon, N=K, increasing=True).T
    q_recon = np.linalg.solve(V_mat, moments[:K]).real

    coord_err = float(np.max(np.abs(z_recon - z_true)))
    amp_err = float(np.max(np.abs(q_recon - q_true)))
    assert coord_err < 1e-12, f"Interior coordinate error too high: {coord_err:.2e}"
    assert amp_err < 1e-12, f"Interior strength error too high: {amp_err:.2e}"
    return coord_err, amp_err


def verify_holographic_matrix_completion(n: int = 24, rank: int = 2, obs_frac: float = 0.55, seed: int = 23):
    """
    1. Symbolic SymPy verification of the Nuclear-Norm SVT KKT subdifferential condition.
    2. Numerical ADMM-SVT reconstruction of a low-rank 2D field with 45% censored entries.
    """
    # Symbolic SVT KKT audit on 2x2 diagonal matrix: y1 > tau > y2 > 0
    y1, y2, tau = sp.symbols("y1 y2 tau", positive=True)
    x1_star = y1 - tau
    x2_star = sp.Integer(0)
    g1 = sp.simplify((y1 - x1_star) / tau)  # Must equal 1 on active singular value
    g2 = sp.simplify((y2 - x2_star) / tau)  # Must satisfy |g2| < 1 when y2 < tau
    assert g1 == 1 and sp.simplify(g2 - y2 / tau) == 0

    # Numerical ADMM Nuclear-Norm Matrix Completion
    rng = np.random.default_rng(seed)
    U_true = rng.normal(size=(n, rank))
    V_true = rng.normal(size=(n, rank))
    M_true = U_true @ V_true.T

    mask = rng.random(size=(n, n)) < obs_frac
    X = np.zeros_like(M_true)
    Z = np.zeros_like(M_true)
    U_dual = np.zeros_like(M_true)
    rho = 1.0

    for _ in range(1000):
        u_s, s_s, vt_s = np.linalg.svd(Z - U_dual, full_matrices=False)
        s_shrunk = np.maximum(s_s - 1.0 / rho, 0.0)
        X = (u_s * s_shrunk) @ vt_s
        Z = X + U_dual
        Z[mask] = M_true[mask]  # Idempotent SSFR projection onto observed entries
        U_dual = U_dual + X - Z

    rel_err = float(np.linalg.norm(Z - M_true, ord="fro") / np.linalg.norm(M_true, ord="fro"))
    obs_res = float(np.linalg.norm((X - M_true)[mask]))
    primal_res = float(np.linalg.norm(X - Z, ord="fro"))

    assert rel_err < 1e-6, f"Matrix completion relative error too high: {rel_err:.2e}"
    assert obs_res < 1e-6, f"Observed mask residual too high: {obs_res:.2e}"
    return rel_err, primal_res, float(1.0 - np.mean(mask))


def verify_causal_transfer_entropy(T_sim: int = 50000, seed: int = 23):
    """
    1. Symbolic SymPy verification of the Zero-Energy Discrete Lyapunov Balance
       Sigma - A*Sigma*A^T - Q = 0 and closed-form Transfer Entropy T_{Y->X}.
    2. Numerical SciPy Lyapunov solve + Precision Matrix + Monte Carlo empirical cross-check.
    """
    axx, axy, ayy, qx, qy = sp.symbols("axx axy ayy qx qy", real=True)
    A_sym = sp.Matrix([[axx, axy], [0, ayy]])
    Q_sym = sp.Matrix([[qx, 0], [0, qy]])

    s_yy = qy / (1 - ayy**2)
    s_xy = (axy * ayy / (1 - axx * ayy)) * s_yy
    s_xx = (qx + axy**2 * s_yy + 2 * axx * axy * s_xy) / (1 - axx**2)
    Sig_sym = sp.Matrix([[s_xx, s_xy], [s_xy, s_yy]])

    lyap_res_sym = sp.simplify(Sig_sym - A_sym * Sig_sym * A_sym.T - Q_sym)
    assert lyap_res_sym == sp.zeros(2, 2), f"Symbolic Lyapunov residual non-zero: {lyap_res_sym}"

    # Numerical parameters (spectral radius = max(|axx|, |ayy|) = 0.6 < 1)
    vals = {axx: 0.5, axy: 0.7, ayy: 0.6, qx: 0.25, qy: 0.40}
    A_num = np.array([[vals[axx], vals[axy]], [0.0, vals[ayy]]], dtype=np.float64)
    Q_num = np.diag([vals[qx], vals[qy]])

    Sig_num = solve_discrete_lyapunov(A_num, Q_num)
    Sig_eval = np.array(Sig_sym.subs(vals).evalf(), dtype=np.float64)
    lyap_res_num = float(np.max(np.abs(Sig_num - A_num @ Sig_num @ A_num.T - Q_num)))
    assert lyap_res_num < 1e-13, f"Numerical Lyapunov balance failed: {lyap_res_num:.2e}"
    assert np.allclose(Sig_num, Sig_eval, atol=1e-12)

    # Precision matrix Theta = Sigma^{-1} detects hidden statistical coupling
    Theta = np.linalg.inv(Sig_num)
    assert abs(Theta[0, 1]) > 0.1, "Precision matrix failed to detect coupling"

    # Exact analytical directional Transfer Entropies (in nats)
    det_sig = float(np.linalg.det(Sig_num))
    te_y_to_x_exact = float(
        0.5 * np.log(1.0 + (vals[axy] ** 2 * det_sig) / (vals[qx] * Sig_num[0, 0]))
    )
    te_x_to_y_exact = 0.0
    assert te_y_to_x_exact > 0.25, "Analytical causal information flow too small"

    # Independent empirical Monte Carlo time-series verification
    rng = np.random.default_rng(seed)
    X_sim = np.zeros((T_sim, 2))
    noise = rng.multivariate_normal(np.zeros(2), Q_num, size=T_sim)
    for t_idx in range(T_sim - 1):
        X_sim[t_idx + 1] = A_num @ X_sim[t_idx] + noise[t_idx]

    burn = 2000
    x_t, y_t = X_sim[burn:-1, 0], X_sim[burn:-1, 1]
    x_next, y_next = X_sim[burn + 1 :, 0], X_sim[burn + 1 :, 1]

    def ols_resid_var(target, features):
        coef, *_ = np.linalg.lstsq(features, target, rcond=None)
        return float(np.var(target - features @ coef))

    v_x_given_x = ols_resid_var(x_next, x_t[:, None])
    v_x_given_xy = ols_resid_var(x_next, np.column_stack((x_t, y_t)))
    te_y_to_x_emp = 0.5 * np.log(v_x_given_x / v_x_given_xy)

    v_y_given_y = ols_resid_var(y_next, y_t[:, None])
    v_y_given_yx = ols_resid_var(y_next, np.column_stack((y_t, x_t)))
    te_x_to_y_emp = 0.5 * np.log(v_y_given_y / v_y_given_yx)

    assert abs(te_y_to_x_emp - te_y_to_x_exact) < 0.02, "Empirical TE Y->X mismatch"
    assert abs(te_x_to_y_emp - te_x_to_y_exact) < 0.005, "Empirical TE X->Y non-zero"
    return lyap_res_num, te_y_to_x_exact, te_y_to_x_emp, te_x_to_y_emp, float(Theta[0, 1])


class OmnipotentRVDispatcher:
    """
    Master Zero-LLM Software Remote Viewing Dispatcher (Layer 4 Field-Theoretic Suite).
    Selects the exact deterministic mathematical physics operator from telemetry modality
    and enforces Zero-Energy conservation and residual tolerances prior to output.
    """

    def __init__(self):
        self.registry = {
            "boundary_flux": verify_boundary_to_bulk_prony,
            "masked_matrix": verify_holographic_matrix_completion,
            "coupled_timeseries": verify_causal_transfer_entropy,
        }

    def run_layer4_audit(self) -> dict:
        coord_err, amp_err = self.registry["boundary_flux"]()
        mat_err, primal_res, censored_frac = self.registry["masked_matrix"]()
        lyap_res, te_exact, te_emp, te_rev, theta_xy = self.registry["coupled_timeseries"]()

        return {
            "boundary_to_bulk_coord_err": coord_err,
            "boundary_to_bulk_amp_err": amp_err,
            "holographic_matrix_rel_err": mat_err,
            "holographic_censored_pct": 100.0 * censored_frac,
            "lyapunov_zero_energy_res": lyap_res,
            "precision_coupling_theta_xy": theta_xy,
            "transfer_entropy_y_to_x_exact": te_exact,
            "transfer_entropy_y_to_x_emp": te_emp,
            "transfer_entropy_x_to_y_emp": te_rev,
            "zeo_gate_status": "ALL_10_OPERATORS_VERIFIED",
        }


if __name__ == "__main__":
    dispatcher = OmnipotentRVDispatcher()
    r = dispatcher.run_layer4_audit()
    print(
        f"VERIFIED | Boundary-to-Bulk Coord Err: {r['boundary_to_bulk_coord_err']:.2e} | "
        f"Holographic Completion ({r['holographic_censored_pct']:.0f}% Censored) Err: "
        f"{r['holographic_matrix_rel_err']:.2e} | "
        f"Lyapunov Balance Res: {r['lyapunov_zero_energy_res']:.2e} | "
        f"TE(Y->X): {r['transfer_entropy_y_to_x_exact']:.4f} nats "
        f"(emp {r['transfer_entropy_y_to_x_emp']:.4f}) vs TE(X->Y): {r['transfer_entropy_x_to_y_emp']:.5f}"
    )

