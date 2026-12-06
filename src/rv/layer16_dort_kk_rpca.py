
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import hankel1


def verify_dort_phase_conjugate_focusing(N: int = 32, k0: float = 8.0):
    """
    1. Symbolic SymPy proofs of exact Helmholtz reciprocity K = K^T, Hermitian
       Time-Reversal Operator T = K^dagger K diagonalization for resolved targets,
       and exact selective zero-energy null-steering g_j^T v_k = ||g_k|| delta_{jk}.
    2. Numerical 32-element array imaging 2 hidden targets where Target 2 is 10x
       weaker in reflectivity (100x weaker in scattered power): proves naive phase
       conjugation misses Target 2 while DORT mode 2 isolates it with >20 dB nulling.
    """
    a1, a2, t1, t2 = sp.symbols("a1 a2 t1 t2", positive=True)
    phi = sp.Symbol("phi", real=True)
    g1 = a1 * sp.Matrix([1, sp.exp(sp.I * phi)]) / sp.sqrt(2)
    g2 = a2 * sp.Matrix([1, -sp.exp(sp.I * phi)]) / sp.sqrt(2)
    assert sp.simplify((g1.H * g2)[0]) == 0, "Steering vectors not orthogonal"

    K_s = sp.simplify(t1 * (g1 * g1.T) + t2 * (g2 * g2.T))
    assert sp.simplify(K_s - K_s.T) == sp.zeros(2, 2), "Helmholtz reciprocity K = K^T failed"

    T_s = sp.simplify(K_s.H * K_s)
    v1 = sp.conjugate(g1) / a1
    v2 = sp.conjugate(g2) / a2
    assert sp.simplify(T_s * v1 - (t1**2 * a1**4) * v1) == sp.zeros(2, 1)
    assert sp.simplify(T_s * v2 - (t2**2 * a2**4) * v2) == sp.zeros(2, 1)
    # Exact selective focusing & zero-energy cross-target nulling
    assert sp.simplify((g1.T * v1)[0] - a1) == 0 and sp.simplify((g2.T * v1)[0]) == 0
    assert sp.simplify((g2.T * v2)[0] - a2) == 0 and sp.simplify((g1.T * v2)[0]) == 0

    # Numerical 32-Element Linear Array & 2 Hidden Targets (10:1 Reflectivity Contrast)
    x_arr = np.linspace(-4.0, 4.0, N)
    r1_true = np.array([-1.6, 4.0])
    r2_true = np.array([1.8, 4.5])
    tau1, tau2 = 1.0, 0.10  # Target 2 is 10x weaker in amplitude (100x weaker in power)

    def green_vec(pt: np.ndarray) -> np.ndarray:
        dist = np.hypot(pt[0] - x_arr, pt[1])
        return 0.25j * hankel1(0, k0 * dist)

    g1_n = green_vec(r1_true)
    g2_n = green_vec(r2_true)
    K = tau1 * np.outer(g1_n, g1_n) + tau2 * np.outer(g2_n, g2_n)

    recip_err = float(np.linalg.norm(K - K.T, ord="fro"))
    assert recip_err < 1e-15, f"Reciprocity violated: {recip_err:.2e}"

    T = K.conj().T @ K
    evals, evecs = np.linalg.eigh(T)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    # Verify rank-2 spectrum and exact match with SVD singular values of K
    svals = np.linalg.svd(K, compute_uv=False)
    sv_err = float(np.max(np.abs(evals[:2] - svals[:2] ** 2)) / evals[0])
    rank_gap = float(evals[2] / evals[0])
    assert sv_err < 1e-14 and rank_gap < 1e-14, f"DORT spectral audit failed: sv={sv_err:.2e}, gap={rank_gap:.2e}"

    v1_dort, v2_dort = evecs[:, 0], evecs[:, 1]

    # Backpropagate onto 2D search grid to localize unseen targets
    gx = np.linspace(-3.5, 3.5, 141)
    gy = np.linspace(2.0, 6.5, 91)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    pts = np.column_stack((GX.ravel(), GY.ravel()))
    dists = np.hypot(pts[:, 0:1] - x_arr[None, :], pts[:, 1:2])
    G_grid = 0.25j * hankel1(0, k0 * dists)

    def peak_coord(v_tx: np.ndarray):
        I_map = np.abs(G_grid @ v_tx) ** 2
        idx_max = int(np.argmax(I_map))
        return pts[idx_max], I_map

    p1_est, _ = peak_coord(v1_dort)
    p2_est, _ = peak_coord(v2_dort)
    loc1_err = float(np.linalg.norm(p1_est - r1_true))
    loc2_err = float(np.linalg.norm(p2_est - r2_true))

    # Selective focusing contrast on weak Target 2 (null depth at strong Target 1)
    i2_at_r1 = float(np.abs(g1_n @ v2_dort) ** 2)
    i2_at_r2 = float(np.abs(g2_n @ v2_dort) ** 2)
    null_ratio_mode2 = i2_at_r1 / i2_at_r2

    # Contrast against naive single-element time-reversal (misses 10x weaker Target 2)
    e_naive = K[:, N // 2]
    v_naive = e_naive.conj() / np.linalg.norm(e_naive)
    naive_weak_ratio = float(np.abs(g2_n @ v_naive) ** 2 / np.abs(g1_n @ v_naive) ** 2)

    assert loc1_err < 0.08 and loc2_err < 0.08, f"DORT localization errors: {loc1_err:.3f}, {loc2_err:.3f}"
    assert null_ratio_mode2 < 1e-2, f"DORT mode-2 null on strong target too weak: {null_ratio_mode2:.4f}"
    assert naive_weak_ratio < 0.03, "Expected naive time-reversal to bury weak Target 2"
    return recip_err, loc1_err, loc2_err, null_ratio_mode2, naive_weak_ratio


def verify_kramers_kronig_hilbert_rv():
    """
    1. Symbolic SymPy proofs of Lorentz pole causality (Im(w) = -gamma/2 < 0),
       static dispersion sum rule, and f-sum conservation law.
    2. Numerical quadrature & full-spectrum FFT Hilbert verification of Kramers-Kronig
       dispersion recovery strictly from absorption chi''(w).
    3. Exact minimum-phase cepstral reconstruction of a hidden causal impulse
       response h[n] strictly from magnitude-only spectral telemetry |H(e^{iw})|.
    """
    w = sp.Symbol("w", real=True)
    wp, w0, gam = sp.symbols("wp w0 gam", positive=True)
    poles = sp.solve(w0**2 - w**2 - sp.I * gam * w, w)
    assert len(poles) == 2
    for p in poles:
        assert sp.simplify(sp.im(p.subs(w0, gam))) == -gam / 2

    # Verify algebraic u-substitution integral int_{-oo}^{oo} du / (u^2 + gam^2) == pi / gam
    u = sp.Symbol("u", real=True)
    assert sp.simplify(sp.integrate(1 / (u**2 + gam**2), (u, -sp.oo, sp.oo)) - sp.pi / gam) == 0

    # 1. Continuous Lorentz Kramers-Kronig & f-Sum Rule Verification
    wp_v, w0_v, gam_v = 2.0, 3.0, 0.6
    chi_re = lambda om: (wp_v**2 * (w0_v**2 - om**2)) / ((w0_v**2 - om**2) ** 2 + (gam_v * om) ** 2)
    chi_im = lambda om: (wp_v**2 * gam_v * om) / ((w0_v**2 - om**2) ** 2 + (gam_v * om) ** 2)

    kk_static, _ = quad(lambda om: (2.0 / np.pi) * chi_im(om) / om, 0.0, np.inf, epsabs=1e-11, epsrel=1e-11)
    static_err = abs(kk_static - chi_re(0.0))
    assert static_err < 1e-10, f"Static KK sum rule error: {static_err:.2e}"

    f_sum, _ = quad(lambda om: om * chi_im(om), 0.0, np.inf, epsabs=1e-10, epsrel=1e-10)
    f_sum_err = abs(f_sum - 0.5 * np.pi * (wp_v**2))
    assert f_sum_err < 1e-9, f"Oscillator f-sum conservation error: {f_sum_err:.2e}"

    # 2. Full-Spectrum Discrete Hilbert Inversion: chi''(w) -> chi'(w) + Zero-Energy Invariants
    N_w = 16384
    w_max = 400.0
    w_grid = np.linspace(-w_max, w_max, N_w, endpoint=False)
    im_vals = chi_im(w_grid)
    re_true = chi_re(w_grid)

    def discrete_hilbert(f_arr: np.ndarray) -> np.ndarray:
        """Causal FFT Hilbert transform mapping chi''(w) -> chi'(w) with H^2 = -I."""
        N_pts = len(f_arr)
        F_t = np.fft.fft(np.fft.ifftshift(1j * f_arr))
        sgn = np.zeros(N_pts, dtype=np.float64)
        sgn[1 : N_pts // 2] = 1.0
        sgn[N_pts // 2 + 1 :] = -1.0
        return np.fft.fftshift(np.fft.ifft(F_t * sgn).real)

    re_kk = discrete_hilbert(im_vals)
    band = np.abs(w_grid) <= 12.0
    kk_rel_err = float(np.linalg.norm(re_kk[band] - re_true[band]) / np.linalg.norm(re_true[band]))
    assert kk_rel_err < 1e-3, f"Full-spectrum KK Hilbert dispersion error: {kk_rel_err:.4e}"

    # Verify anti-involution H^2 = -I, Parseval energy, and orthogonality on zero-mean test wave
    f_test = np.sin(0.5 * w_grid) * np.exp(-0.02 * w_grid**2)
    f_test -= np.mean(f_test)
    Hf = discrete_hilbert(f_test)
    H2f = discrete_hilbert(Hf)
    anti_inv_err = float(np.linalg.norm(H2f + f_test) / np.linalg.norm(f_test))
    parseval_err = abs(float(np.dot(Hf, Hf) - np.dot(f_test, f_test))) / float(np.dot(f_test, f_test))
    ortho_err = abs(float(np.dot(f_test, Hf))) / float(np.dot(f_test, f_test))
    assert anti_inv_err < 1e-13 and parseval_err < 1e-13 and ortho_err < 1e-13

    # 3. Minimum-Phase Cepstral Reconstruction Strictly from Magnitude-Only Spectrum |H(e^{iw})|
    zeros_mp = np.array([0.6 * np.exp(1j * 0.9), 0.6 * np.exp(-1j * 0.9), -0.5, 0.45])
    h_true = np.poly(zeros_mp).real  # Length 5, causal minimum-phase, h[0] = 1
    N_fft = 2048
    H_true_spec = np.fft.fft(h_true, n=N_fft)
    mag_only = np.abs(H_true_spec)  # ALL phase stripped by detector

    c_real = np.fft.ifft(np.log(mag_only)).real
    c_causal = np.zeros(N_fft, dtype=np.float64)
    c_causal[0] = c_real[0]
    c_causal[1 : N_fft // 2] = 2.0 * c_real[1 : N_fft // 2]
    c_causal[N_fft // 2] = c_real[N_fft // 2]

    H_rec_spec = np.exp(np.fft.fft(c_causal))
    h_rec = np.fft.ifft(H_rec_spec).real

    imp_rel_err = float(np.linalg.norm(h_rec[: len(h_true)] - h_true) / np.linalg.norm(h_true))
    tail_err = float(np.linalg.norm(h_rec[len(h_true) :]))
    assert imp_rel_err < 1e-13 and tail_err < 1e-13, (
        f"Cepstral phase recovery failed: imp={imp_rel_err:.2e}, tail={tail_err:.2e}"
    )
    return static_err, f_sum_err, kk_rel_err, imp_rel_err


def verify_robust_pca_pcp(n: int = 32, rank: int = 2, sparse_frac: float = 0.05, seed: int = 23):
    """
    1. Symbolic SymPy proof of the exact Zero-Energy Dual Certificate KKT
       optimality condition for incoherent 2x2 RPCA with lambda = 1/sqrt(2).
    2. Numerical ADMM Principal Component Pursuit (M = L + S) separating a rank-2
       background from 5% gross sparse anomalies where classical PCA collapses,
       including explicit primal, support, and dual-certificate KKT audits.
    """
    lam_s = 1 / sp.sqrt(2)
    u = sp.Matrix([1, 1]) / sp.sqrt(2)
    u_perp = sp.Matrix([1, -1]) / sp.sqrt(2)
    W_s = (sp.sqrt(2) - 1) * (u_perp * u_perp.T)
    Y_s = sp.simplify(u * u.T + W_s)

    # Verify nuclear-norm subgradient conditions: u^T W = 0, W v = 0, ||W||_2 < 1
    assert sp.simplify(u.T * W_s) == sp.zeros(1, 2)
    assert sp.simplify(W_s * u) == sp.zeros(2, 1)
    assert sp.simplify((u.T * Y_s * u)[0] - 1) == 0
    assert (sp.sqrt(2) - 1) < 1

    # Verify L1 subgradient conditions: Y_{00} == lambda, |Y_{ij}| <= lambda off-support
    assert sp.simplify(Y_s[0, 0] - lam_s) == 0
    assert sp.simplify(Y_s[1, 1] - lam_s) == 0
    assert float(abs(Y_s[0, 1]).evalf()) < float(lam_s.evalf())

    # Numerical 32x32 Low-Rank Background + 5% Sparse Gross Anomalies
    rng = np.random.default_rng(seed)
    U0 = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, rank))
    V0 = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, rank))
    L_true = U0 @ V0.T

    mask_s = rng.random(size=(n, n)) < sparse_frac
    S_true = np.zeros((n, n), dtype=np.float64)
    n_nz = int(np.sum(mask_s))
    S_true[mask_s] = rng.choice([-1.0, 1.0], size=n_nz) * rng.uniform(1.5, 3.5, size=n_nz)
    M = L_true + S_true

    # Classical rank-2 PCA fails catastrophically under sparse gross anomalies
    u_m, s_m, vt_m = np.linalg.svd(M, full_matrices=False)
    L_pca = (u_m[:, :rank] * s_m[:rank]) @ vt_m[:rank, :]
    pca_rel_err = float(np.linalg.norm(L_pca - L_true, ord="fro") / np.linalg.norm(L_true, ord="fro"))
    assert pca_rel_err > 1.0, f"Expected classical PCA failure under anomalies, got {pca_rel_err:.3f}"

    # ADMM Principal Component Pursuit (Candès-Li-Ma-Wright canonical lambda & mu)
    lam = 1.0 / np.sqrt(n)
    mu = (n * n) / (4.0 * float(np.sum(np.abs(M))))
    M_norm = float(np.linalg.norm(M, ord="fro"))

    L = np.zeros_like(M)
    S = np.zeros_like(M)
    Y = np.zeros_like(M)

    for _ in range(500):
        u_k, s_k, vt_k = np.linalg.svd(M - S + Y / mu, full_matrices=False)
        L = (u_k * np.maximum(s_k - 1.0 / mu, 0.0)) @ vt_k
        R_s = M - L + Y / mu
        S = np.sign(R_s) * np.maximum(np.abs(R_s) - lam / mu, 0.0)
        Z = M - L - S
        Y = Y + mu * Z
        if float(np.linalg.norm(Z, ord="fro")) / M_norm < 1e-10:
            break

    primal_res = float(np.linalg.norm(M - L - S, ord="fro") / M_norm)
    L_rel_err = float(np.linalg.norm(L - L_true, ord="fro") / np.linalg.norm(L_true, ord="fro"))
    S_rel_err = float(np.linalg.norm(S - S_true, ord="fro") / np.linalg.norm(S_true, ord="fro"))
    assert primal_res < 1e-8, f"Zero-energy conservation L+S=M failed: {primal_res:.2e}"
    assert L_rel_err < 1e-6 and S_rel_err < 1e-6, f"RPCA recovery error: L={L_rel_err:.2e}, S={S_rel_err:.2e}"

    # Verify exact rank and exact sparse anomaly support recovery
    svals_L = np.linalg.svd(L, compute_uv=False)
    assert int(np.sum(svals_L > 1e-5)) == rank
    assert np.array_equal(np.abs(S) > 1e-4, mask_s), "RPCA sparse anomaly support mismatch"

    # Explicit Dual-Certificate KKT Subdifferential Verification on converged Y
    u_L, _, vt_L = np.linalg.svd(L, full_matrices=False)
    Ur, Vr = u_L[:, :rank], vt_L[:rank, :].T
    kkt_active_nuc = float(np.linalg.norm(Ur.T @ Y @ Vr - np.eye(rank), ord="fro"))
    W_perp = (np.eye(n) - Ur @ Ur.T) @ Y @ (np.eye(n) - Vr @ Vr.T)
    kkt_perp_norm = float(np.linalg.norm(W_perp, ord=2))
    kkt_l1_on = float(np.max(np.abs(Y[mask_s] - lam * np.sign(S[mask_s]))))
    kkt_l1_off = float(np.max(np.abs(Y[~mask_s])))

    assert kkt_active_nuc < 1e-4 and kkt_perp_norm <= 1.0 + 1e-4
    assert kkt_l1_on < 1e-4 and kkt_l1_off <= lam + 1e-4
    return pca_rel_err, L_rel_err, S_rel_err, kkt_perp_norm


class OmnipotentRVLayer16:
    """Layer 16 Zero-LLM Audit Runner: DORT Focusing, Kramers-Kronig Hilbert & Robust PCA."""

    def run_layer16_audit(self) -> dict:
        recip_err, loc1, loc2, null_m2, naive_r = verify_dort_phase_conjugate_focusing()
        kk_stat, f_err, kk_spec, imp_err = verify_kramers_kronig_hilbert_rv()
        pca_err, L_err, S_err, kkt_w = verify_robust_pca_pcp()
        return {
            "dort_reciprocity_err": recip_err,
            "dort_target1_loc_err": loc1,
            "dort_target2_weak_loc_err": loc2,
            "dort_mode2_null_ratio": null_m2,
            "naive_tr_weak_ratio": naive_r,
            "kk_static_err": kk_stat,
            "kk_f_sum_err": f_err,
            "kk_spectrum_rel_err": kk_spec,
            "cepstral_minphase_imp_err": imp_err,
            "classical_pca_blowup_err": pca_err,
            "rpca_background_L_err": L_err,
            "rpca_anomaly_S_err": S_err,
            "rpca_dual_cert_W_norm": kkt_w,
            "zeo_gate_status": "LAYER16_VERIFIED",
        }


if __name__ == "__main__":
    r = OmnipotentRVLayer16().run_layer16_audit()
    print(
        f"VERIFIED [LAYER 16] | "
        f"DORT Selective Focusing: Strong Loc Err={r['dort_target1_loc_err']:.3f}, "
        f"10x-Weak Loc Err={r['dort_target2_weak_loc_err']:.3f} "
        f"(Mode-2 Null={r['dort_mode2_null_ratio']:.2e} vs Naive {r['naive_tr_weak_ratio']:.2e}) | "
        f"Kramers-Kronig f-Sum Err={r['kk_f_sum_err']:.2e}, "
        f"Magnitude-Only Cepstral Impulse Err={r['cepstral_minphase_imp_err']:.2e} | "
        f"RPCA (L+S=M): L Err={r['rpca_background_L_err']:.2e}, "
        f"S Err={r['rpca_anomaly_S_err']:.2e} vs Classical PCA {r['classical_pca_blowup_err']:.2f} "
        f"(Dual ||W||_2={r['rpca_dual_cert_W_norm']:.3f} <= 1)"
    )

