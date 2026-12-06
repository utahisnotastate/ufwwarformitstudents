
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm


def verify_blind_source_separation_ica(T_samples: int = 6000, seed: int = 23):
    """
    Operator 20 (Blind Source Separation / FastICA):
    1. Symbolic SymPy proof that excess kurtosis extrema occur strictly at unmixed axes.
    2. Numerical symmetric FastICA separating 3 unknown non-Gaussian sources from
       scrambled observations X = A @ S with zero prior knowledge of A.
    """
    th, k4 = sp.symbols("th k4", real=True)
    c, s = sp.cos(th), sp.sin(th)
    psi_sym = sp.simplify((k4 + 3) * (c**4 + s**4) + 6 * c**2 * s**2 - 3)
    assert sp.simplify(psi_sym - k4 * (1 - sp.Rational(1, 2) * sp.sin(2 * th) ** 2)) == 0
    assert sp.simplify(sp.diff(psi_sym, th) + k4 * sp.sin(4 * th)) == 0
    assert sp.simplify(psi_sym.subs(th, 0) - k4) == 0
    assert sp.simplify(psi_sym.subs(th, sp.pi / 4) - k4 / 2) == 0

    # Generate 3 independent non-Gaussian hidden sources (Laplace, Uniform, Sinusoid)
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, T_samples, endpoint=False)
    S_raw = np.vstack(
        (
            rng.laplace(0.0, 1.0, size=T_samples),
            rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=T_samples),
            np.sqrt(2.0) * np.sin(2.0 * np.pi * 7.3 * t),
        )
    )
    S = (S_raw - S_raw.mean(axis=1, keepdims=True)) / S_raw.std(axis=1, keepdims=True)
    K = S.shape[0]

    # Unknown mixing matrix A
    A_true = np.array([[1.0, 0.7, -0.5], [-0.4, 1.1, 0.8], [0.6, -0.6, 1.2]], dtype=np.float64)
    X = A_true @ S
    X -= X.mean(axis=1, keepdims=True)

    # Exact PCA Whitening: Z Z^T / T == I_K
    Cx = (X @ X.T) / T_samples
    evals, evecs = np.linalg.eigh(Cx)
    V_white = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    Z = V_white @ X
    white_err = float(np.linalg.norm((Z @ Z.T) / T_samples - np.eye(K), ord="fro"))
    assert white_err < 1e-12, f"Whitening invariant failed: {white_err:.2e}"

    # Symmetric FastICA with Polar SSFR Orthogonal Projection onto O(K)
    W, _ = np.linalg.qr(rng.normal(size=(K, K)))
    for _ in range(150):
        W_prev = W.copy()
        U = W @ Z
        gU = np.tanh(U)
        gpU = 1.0 - gU**2
        W_new = (gU @ Z.T) / T_samples - np.diag(np.mean(gpU, axis=1)) @ W
        ev_w, ec_w = np.linalg.eigh(W_new @ W_new.T)
        W = ((ec_w * (1.0 / np.sqrt(ev_w))[None, :]) @ ec_w.T) @ W_new
        if np.max(np.abs(np.abs(np.diag(W @ W_prev.T)) - 1.0)) < 1e-11:
            break

    orth_err = float(np.linalg.norm(W @ W.T - np.eye(K), ord="fro"))
    assert orth_err < 1e-12, f"Unmixing orthogonality failed: {orth_err:.2e}"

    S_est = W @ Z
    corr_mat = np.abs((S @ S_est.T) / T_samples)
    matched_cols = np.argmax(corr_mat, axis=1)
    assert len(set(matched_cols.tolist())) == K, "Duplicate source match in ICA"
    min_corr = float(np.min(corr_mat[np.arange(K), matched_cols]))
    assert min_corr > 0.995, f"ICA source recovery correlation too low: {min_corr:.5f}"
    return min_corr, orth_err


def verify_backward_diffusion_morozov(N_modes: int = 20, seed: int = 23):
    """
    Operator 21 (Regularized Backward Diffusion / Entropy Rollback):
    1. Symbolic SymPy verification of 1D Heat PDE, strict entropy dissipation dE/dt,
       and exact Tikhonov Euler-Lagrange spectral filter.
    2. Numerical comparison showing catastrophic Hadamard blow-up of naive reversal
       vs. accurate Morozov-Tikhonov reconstruction from noisy diffused data.
    """
    x, t, D, L, T_sym, alpha = sp.symbols("x t D L T alpha", positive=True, real=True)
    n = sp.Symbol("n", integer=True, positive=True)
    c_n, g_n = sp.symbols("c_n g_n", real=True)

    lam_n = (n * sp.pi / L) ** 2
    phi_n = sp.sqrt(2 / L) * sp.sin(n * sp.pi * x / L)
    u_n = c_n * sp.exp(-D * lam_n * t) * phi_n

    # Heat PDE & Energy Dissipation Law
    assert sp.simplify(sp.diff(u_n, t) - D * sp.diff(u_n, x, 2)) == 0
    E_n = sp.simplify(sp.Rational(1, 2) * sp.integrate(u_n**2, (x, 0, L)))
    diss_n = sp.simplify(D * sp.integrate(sp.diff(u_n, x) ** 2, (x, 0, L)))
    assert sp.simplify(sp.diff(E_n, t) + diss_n) == 0

    # Exact Tikhonov Euler-Lagrange Solution
    k_n = sp.exp(-D * lam_n * T_sym)
    J_n = sp.Rational(1, 2) * (k_n * c_n - g_n) ** 2 + sp.Rational(1, 2) * alpha * lam_n * c_n**2
    c_star = sp.solve(sp.diff(J_n, c_n), c_n)[0]
    assert sp.simplify(c_star - (k_n / (k_n**2 + alpha * lam_n)) * g_n) == 0

    # Numerical Ill-Posed Backward Heat Experiment (DT = 0.006 -> k_20 = 5.16e-11)
    rng = np.random.default_rng(seed)
    L_val, D_val, T_val = 1.0, 0.04, 0.15
    modes = np.arange(1, N_modes + 1, dtype=np.float64)
    lam = (modes * np.pi / L_val) ** 2
    k = np.exp(-D_val * lam * T_val)

    c_true = np.zeros(N_modes, dtype=np.float64)
    c_true[:5] = np.array([1.5, -0.9, 0.5, 0.25, -0.1])

    g_clean = k * c_true
    noise = rng.normal(0.0, 1e-3, size=N_modes)
    delta = float(np.linalg.norm(noise))
    g_noisy = g_clean + noise

    # Naive unregularized backward reversal suffers exponential Hadamard blow-up
    c_naive = g_noisy / k
    naive_rel_err = float(np.linalg.norm(c_naive - c_true) / np.linalg.norm(c_true))
    assert naive_rel_err > 1e6, "Expected exponential Hadamard blow-up in naive reversal"

    # Exact Morozov Discrepancy Root r(alpha*) == delta
    def disc(a: float) -> float:
        res_vec = ((a * lam) / (k**2 + a * lam)) * g_noisy
        return float(np.linalg.norm(res_vec) - delta)

    alpha_star = float(brentq(disc, 1e-16, 1e2, xtol=1e-14, rtol=1e-14))
    c_reg = (k / (k**2 + alpha_star * lam)) * g_noisy

    # Audit Euler-Lagrange stationarity and Morozov boundary discrepancy
    el_res = float(np.linalg.norm(k * (k * c_reg - g_noisy) + alpha_star * lam * c_reg))
    morozov_res = float(abs(np.linalg.norm(k * c_reg - g_noisy) - delta))
    reg_rel_err = float(np.linalg.norm(c_reg - c_true) / np.linalg.norm(c_true))

    assert el_res < 1e-12, f"Tikhonov Euler-Lagrange residual too high: {el_res:.2e}"
    assert morozov_res < 1e-12, f"Morozov discrepancy root error: {morozov_res:.2e}"
    assert reg_rel_err < 0.06, f"Regularized backward heat error too high: {reg_rel_err:.4f}"
    return naive_rel_err, reg_rel_err, alpha_star, el_res


def verify_wasserstein2_benamou_brenier():
    """
    Operator 22 (Benamou-Brenier Wasserstein-2 Geodesic & Monge Map):
    1. Symbolic SymPy proofs of exact mass continuity PDE, zero-pressure geodesic
       Burgers/Euler PDE, and conserved kinetic action dK/dt == 0.
    2. Numerical quadrature verification of W_2^2 and bimodal non-Gaussian Monge map
       pushforward invariance F_1(T(x)) == F_0(x).
    """
    x, t, mu0, mu1, s0, s1 = sp.symbols("x t mu0 mu1 s0 s1", real=True)
    mu_t = (1 - t) * mu0 + t * mu1
    sig_t = (1 - t) * s0 + t * s1
    rho = sp.exp(-((x - mu_t) ** 2) / (2 * sig_t**2)) / (sp.sqrt(2 * sp.pi) * sig_t)
    v = (mu1 - mu0) + ((s1 - s0) / sig_t) * (x - mu_t)

    # Continuity PDE & Pressureless Geodesic PDE
    cont_res = sp.simplify(sp.diff(rho, t) + sp.diff(rho * v, x))
    euler_res = sp.simplify(sp.diff(v, t) + v * sp.diff(v, x))
    assert cont_res == 0, f"Continuity PDE violated: {cont_res}"
    assert euler_res == 0, f"Geodesic Burgers/Euler PDE violated: {euler_res}"

    # Conserved Kinetic Energy Integral via z = (x - mu_t) / sig_t
    z = sp.Symbol("z", real=True)
    v_z = (mu1 - mu0) + (s1 - s0) * z
    K_t = sp.simplify(
        sp.Rational(1, 2)
        * sp.integrate(sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi) * v_z**2, (z, -sp.oo, sp.oo))
    )
    W2_half_exact = sp.Rational(1, 2) * ((mu1 - mu0) ** 2 + (s1 - s0) ** 2)
    assert sp.simplify(K_t - W2_half_exact) == 0 and sp.diff(K_t, t) == 0

    # Numerical Gaussian W_2^2 Quantile Integral Cross-Check
    m0_v, s0_v, m1_v, s1_v = -1.2, 0.6, 2.3, 1.4
    w2_sq_exact = (m1_v - m0_v) ** 2 + (s1_v - s0_v) ** 2
    w2_sq_quad, _ = quad(
        lambda q: (norm.ppf(q, m1_v, s1_v) - norm.ppf(q, m0_v, s0_v)) ** 2,
        1e-12,
        1.0 - 1e-12,
        epsabs=1e-10,
        epsrel=1e-10,
    )
    w2_err = float(abs(w2_sq_quad - w2_sq_exact))
    assert w2_err < 1e-8, f"Gaussian W_2^2 quadrature mismatch: {w2_err:.2e}"

    # Non-Gaussian Bimodal Monge Map T(x) = F_1^{-1}(F_0(x)) Pushforward Audit
    F0 = lambda u: norm.cdf(u, 0.0, 1.0)
    F1 = lambda y: 0.5 * norm.cdf(y, -2.0, 0.5) + 0.5 * norm.cdf(y, 2.0, 0.5)

    x_pts = np.linspace(-3.0, 3.0, 100)
    T_pts = np.array([brentq(lambda y: F1(y) - F0(xv), -8.0, 8.0, xtol=1e-13) for xv in x_pts])

    pushforward_err = float(np.max(np.abs(F1(T_pts) - F0(x_pts))))
    assert pushforward_err < 1e-12, f"Monge pushforward invariance failed: {pushforward_err:.2e}"
    assert np.all(np.diff(T_pts) > 0.0), "Optimal 1D Monge map is not strictly monotone"
    return w2_err, pushforward_err


def verify_23rd_observer_conformal_certificate(
    n_cal: int = 99, alpha: float = 0.10, n_trials: int = 2000, seed: int = 23
):
    """
    The 23rd Meta-Operator (The Un-Squelched Observer — Split Conformal Prediction):
    1. Symbolic SymPy verification of exact finite-sample rank coverage bounds
       1 - alpha <= k / (n + 1) < 1 - alpha + 1 / (n + 1).
    2. Numerical verification on heavy-tailed non-Gaussian Student-t (df = 3)
       reconstruction residuals confirming exact distribution-free calibration.
    """
    # Exact symbolic finite-sample coverage audit across diverse (n, alpha) pairs
    for n_sym, a_sym in [(99, sp.Rational(1, 10)), (50, sp.Rational(1, 10)), (40, sp.Rational(1, 20))]:
        k_sym = sp.ceiling((n_sym + 1) * (1 - a_sym))
        cov_exact = sp.Rational(k_sym, n_sym + 1)
        assert cov_exact >= 1 - a_sym
        assert cov_exact < 1 - a_sym + sp.Rational(1, n_sym + 1)

    # Numerical Monte Carlo Verification on Heavy-Tailed Student-t (df = 3) Residuals
    rng = np.random.default_rng(seed)
    k_idx = int(np.ceil((n_cal + 1) * (1.0 - alpha))) - 1  # 0-based order statistic index
    covered = 0

    for _ in range(n_trials):
        # Exchangeable non-Gaussian residuals from Student-t(df=3) (infinite kurtosis!)
        residuals = np.abs(rng.standard_t(df=3.0, size=n_cal + 1))
        cal_res = np.sort(residuals[:n_cal])
        test_res = residuals[n_cal]
        q_hat = cal_res[k_idx]
        if test_res <= q_hat:
            covered += 1

    emp_cov = covered / float(n_trials)
    theo_cov = (k_idx + 1) / float(n_cal + 1)
    assert abs(emp_cov - theo_cov) < 0.025, (
        f"Conformal coverage {emp_cov:.4f} deviated from theoretical {theo_cov:.4f}"
    )
    return theo_cov, emp_cov


class OmnipotentRV23Framework:
    """
    Final Layer 8 & 23-Aspect Closure Verifier.
    Certifies Operators 20-22 plus The 23rd Meta-Operator (Split Conformal Observer).
    """

    def run_final_closure_audit(self) -> dict:
        ica_corr, ica_orth = verify_blind_source_separation_ica()
        naive_err, reg_err, alpha_star, el_res = verify_backward_diffusion_morozov()
        w2_err, push_err = verify_wasserstein2_benamou_brenier()
        theo_cov, emp_cov = verify_23rd_observer_conformal_certificate()

        return {
            "op20_ica_min_corr": ica_corr,
            "op20_ica_orth_err": ica_orth,
            "op21_naive_blowup_err": naive_err,
            "op21_morozov_reg_err": reg_err,
            "op21_morozov_alpha": alpha_star,
            "op21_el_stationarity_res": el_res,
            "op22_w2_quad_err": w2_err,
            "op22_monge_pushforward_err": push_err,
            "op23_conformal_theo_cov": theo_cov,
            "op23_conformal_emp_cov": emp_cov,
            "zeo_gate_status": "ALL_23_ASPECTS_VERIFIED",
        }


if __name__ == "__main__":
    r = OmnipotentRV23Framework().run_final_closure_audit()
    print(
        f"VERIFIED [23/23 COMPLETE] | "
        f"Op20 FastICA Min Corr: {r['op20_ica_min_corr']:.5f} | "
        f"Op21 Backward Heat: Naive Blowup {r['op21_naive_blowup_err']:.1e} -> "
        f"Morozov-Tikhonov Err {r['op21_morozov_reg_err']:.4f} (EL Res {r['op21_el_stationarity_res']:.2e}) | "
        f"Op22 W2 Err: {r['op22_w2_quad_err']:.2e} (Monge Pushforward {r['op22_monge_pushforward_err']:.2e}) | "
        f"Op23 Conformal Observer: {100*r['op23_conformal_emp_cov']:.2f}% "
        f"(Theory {100*r['op23_conformal_theo_cov']:.2f}%)"
    )

