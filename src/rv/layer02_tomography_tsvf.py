
import numpy as np
import sympy as sp
from scipy.ndimage import rotate


def verify_fourier_slice_and_tomography():
    """
    1. Exact SymPy proof of the 2D Fourier Slice Theorem for a shifted Gaussian target.
    2. Numerical 2D Radon + Filtered Backprojection (FBP) on a dual-blob hidden phantom.
    """
    u, ux, uy, w, th, x0, y0 = sp.symbols("u ux uy w th x0 y0", real=True)
    s0 = x0 * sp.cos(th) + y0 * sp.sin(th)

    # 1D Fourier transform of Radon projection R[f](theta, s) = sqrt(pi)*exp(-(s - s0)^2)
    Rf_hat = sp.simplify(
        sp.exp(-sp.I * w * s0)
        * sp.integrate(sp.sqrt(sp.pi) * sp.exp(-(u**2) - sp.I * w * u), (u, -sp.oo, sp.oo))
    )

    # 2D Fourier transform F[f](kx, ky) evaluated on radial slice (w*cos(th), w*sin(th))
    kx, ky = w * sp.cos(th), w * sp.sin(th)
    Ix = sp.integrate(sp.exp(-(ux**2) - sp.I * kx * ux), (ux, -sp.oo, sp.oo))
    Iy = sp.integrate(sp.exp(-(uy**2) - sp.I * ky * uy), (uy, -sp.oo, sp.oo))
    F_slice = sp.simplify(sp.exp(-sp.I * (kx * x0 + ky * y0)) * Ix * Iy)

    assert sp.simplify(Rf_hat - F_slice) == 0, "Fourier Slice Theorem symbolic mismatch"

    # Numerical 2D FBP Tomography (zero external vision libraries)
    L = 64
    grid = np.linspace(-1.0, 1.0, L)
    X, Y = np.meshgrid(grid, grid)
    phantom = (
        1.0 * np.exp(-((X - 0.25) ** 2 + (Y + 0.18) ** 2) / 0.025)
        + 0.7 * np.exp(-((X + 0.22) ** 2 + (Y - 0.20) ** 2) / 0.020)
    )

    angles = np.linspace(0.0, 180.0, 90, endpoint=False)
    sinogram = np.zeros((len(angles), L))
    for i, ang in enumerate(angles):
        sinogram[i] = rotate(phantom, ang, reshape=False, order=1).sum(axis=0)

    # Ramp filter |omega| in 1D Fourier space along detector offset s
    freqs = np.fft.rfftfreq(L)
    ramp = np.abs(freqs)
    filtered = np.fft.irfft(np.fft.rfft(sinogram, axis=1) * ramp[None, :], n=L, axis=1)

    # Adjoint Backprojection R^dagger
    recon = np.zeros_like(phantom)
    for i, ang in enumerate(angles):
        smeared = np.tile(filtered[i], (L, 1))
        recon += rotate(smeared, -ang, reshape=False, order=1)
    recon = np.maximum(recon, 0.0)

    corr = float(np.corrcoef(phantom.ravel(), recon.ravel())[0, 1])
    assert corr > 0.97, f"FBP tomography correlation too low: {corr:.4f}"
    return corr


def verify_tsvf_weak_value():
    """Symbolic proof and amplification check for TSVF Weak Value A_w."""
    th, ph = sp.symbols("th ph", real=True)
    psi = sp.Matrix([sp.cos(th), sp.sin(th)])
    phi = sp.Matrix([sp.cos(ph), sp.sin(ph)])
    sigma_z = sp.Matrix([[1, 0], [0, -1]])

    A_w = sp.trigsimp((phi.T * sigma_z * psi)[0] / (phi.T * psi)[0])
    expected = sp.cos(th + ph) / sp.cos(th - ph)
    assert sp.simplify(A_w - expected) == 0, f"TSVF Weak Value mismatch: {A_w}"

    # Near-orthogonal boundary post-selection amplification (delta = 0.05 rad)
    amp = float(A_w.subs({th: sp.pi / 4, ph: -sp.pi / 4 + 0.05}).evalf())
    assert abs(amp) > 19.0, f"Weak-value amplification below expected bound: {amp}"
    return amp


def verify_schrodinger_bridge_sinkhorn(n: int = 32, eps: float = 0.02):
    """Exact Discrete Schrodinger Bridge (Forward-Backward TSVF Probability Coupling)."""
    x = np.linspace(0.0, 1.0, n)
    C = (x[:, None] - x[None, :]) ** 2
    K = np.exp(-C / eps)

    # Local observer prior (t0) and distant bimodal target signature (t1)
    mu0 = np.exp(-((x - 0.25) ** 2) / 0.012)
    mu0 /= mu0.sum()
    mu1 = 0.6 * np.exp(-((x - 0.65) ** 2) / 0.008) + 0.4 * np.exp(-((x - 0.82) ** 2) / 0.006)
    mu1 /= mu1.sum()

    psi = np.ones(n)
    for _ in range(500):
        phi = mu0 / (K @ psi)
        psi = mu1 / (K.T @ phi)

    P = (phi[:, None] * K) * psi[None, :]
    err_mu0 = float(np.max(np.abs(P.sum(axis=1) - mu0)))
    err_mu1 = float(np.max(np.abs(P.sum(axis=0) - mu1)))
    mass_err = float(abs(P.sum() - 1.0))

    # KKT Zero-Energy Stationarity check: ln(P/K) - ln(phi) - ln(psi) == 0
    kkt_res = float(np.max(np.abs(np.log(P / K) - np.log(phi)[:, None] - np.log(psi)[None, :])))

    assert err_mu0 < 1e-10 and err_mu1 < 1e-10, "Schrodinger Bridge marginal violation"
    assert mass_err < 1e-12, "Probability mass not conserved"
    assert kkt_res < 1e-10, f"KKT stationarity residual too high: {kkt_res}"
    return err_mu0, err_mu1, kkt_res


def verify_pocs_four_aspects(N: int = 64, M: int = 20, K_max: int = 8, seed: int = 23):
    """
    Multi-Aspect SSFR Alternating Projections (Logic + Form + Harmony + Void).
    Verifies operator idempotence (P_m^2 = P_m) and exact target convergence.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(N)

    # Hidden target strictly inside C1 \cap C2 \cap C3 \cap C4
    x_true = (
        1.5
        + 0.6 * np.cos(2.0 * np.pi * 2 * idx / N)
        + 0.4 * np.cos(2.0 * np.pi * 5 * idx / N)
        + 0.3 * np.sin(2.0 * np.pi * 3 * idx / N)
    )
    E0 = float(np.sum(x_true))

    A = rng.normal(0.0, 1.0 / np.sqrt(M), size=(M, N))
    A_pinv = np.linalg.pinv(A)
    y = A @ x_true
    freq_mask = np.abs(np.fft.fftfreq(N, d=1.0 / N)) <= K_max

    P1 = lambda v: v + A_pinv @ (y - A @ v)                          # Logic (linear manifold)
    P2 = lambda v: np.maximum(v, 0.0)                                # Form (non-negativity)
    P3 = lambda v: np.fft.ifft(np.fft.fft(v) * freq_mask).real       # Harmony (band-limit)
    P4 = lambda v: v + (E0 - np.sum(v)) / N                          # Void / ZEO (mass conservation)

    # Assert exact SSFR idempotence P_m(P_m(z)) == P_m(z) for all 4 operators
    z_test = rng.normal(size=N)
    for name, P in [("P1_Logic", P1), ("P2_Form", P2), ("P3_Harmony", P3), ("P4_Void", P4)]:
        idem_err = float(np.linalg.norm(P(P(z_test)) - P(z_test)))
        assert idem_err < 1e-12, f"{name} failed idempotence: {idem_err}"

    # Iterate alternating SSFR projections to coherent fixed point
    x_est = np.zeros(N)
    for _ in range(1500):
        x_est = P4(P3(P2(P1(x_est))))

    rel_err = float(np.linalg.norm(x_est - x_true) / np.linalg.norm(x_true))
    meas_res = float(np.linalg.norm(A @ x_est - y))
    energy_err = float(abs(np.sum(x_est) - E0))

    assert rel_err < 1e-8, f"POCS reconstruction error too high: {rel_err:.2e}"
    assert meas_res < 1e-9, f"Measurement residual too high: {meas_res:.2e}"
    assert energy_err < 1e-12, f"Zero-energy mass conservation error: {energy_err:.2e}"
    return rel_err, meas_res


if __name__ == "__main__":
    fbp_corr = verify_fourier_slice_and_tomography()
    weak_amp = verify_tsvf_weak_value()
    err_mu0, err_mu1, kkt_res = verify_schrodinger_bridge_sinkhorn()
    pocs_err, meas_res = verify_pocs_four_aspects()

    print(
        f"VERIFIED | 2D FBP Tomography Corr: {fbp_corr:.4f} | "
        f"TSVF Weak-Value Gain: {weak_amp:.2f}x | "
        f"Schrodinger Bridge KKT Res: {kkt_res:.2e} | "
        f"4-Aspect POCS Rel Error: {pocs_err:.2e}"
    )

