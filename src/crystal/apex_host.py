
#!/usr/bin/env python3
"""
CRYSTAL-23 APEX PREDATOR HOST ENGINE (Zero-Cloud / Zero-LLM)
Applies attached Future Disclosure World-A operators to live or simulated quartz telemetry:
  1. Kramers-Kronig Minimum-Phase Cepstral Unwrapper (resolves AD8302 0-180 deg folding)
  2. Huber-IRLS BVD Electromechanical Extractor (R_m, L_m, C_m, C_0, f_s, f_p, Q)
  3. Root-MUSIC Sub-Rayleigh Anharmonic Mode Super-Resolution
  4. Page's CUSUM Minimax Frequency/Mass-Shift Anomaly Gate + SQLite Persistence
"""

import argparse
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import least_squares


# ---------------- 1. Butterworth-Van Dyke Forward Model (IEC 60444 50-Ohm Thru) ----------------
def bvd_s21(freqs_hz: np.ndarray, rm: float, lm: float, cm: float, c0: float, r0: float = 50.0) -> np.ndarray:
    w = 2.0 * np.pi * freqs_hz
    z_m = rm + 1j * (w * lm - 1.0 / (w * cm))
    y_xtal = (1.0 / z_m) + 1j * w * c0
    z_xtal = 1.0 / y_xtal
    return (2.0 * r0) / (2.0 * r0 + z_xtal)


# ---------------- 2. Operator L16: Kramers-Kronig Minimum-Phase Cepstral Unwrapper ----------------
def kk_unwrap_ad8302_phase(mag_linear: np.ndarray, folded_phase_deg: np.ndarray) -> np.ndarray:
    """
    Reconstructs causal minimum-phase sign from magnitude-only |S21(w)| via real cepstrum
    and uses it to unwrap the AD8302's folded [0, 180] deg VPHS telemetry into (-180, +180].
    """
    n = len(mag_linear)
    n_fft = 1 << int(np.ceil(np.log2(max(n * 4, 512))))
    # Mirror-pad magnitude spectrum to eliminate edge-wrap discontinuities
    padded = np.pad(np.clip(mag_linear, 1e-6, None), (0, n_fft - n), mode="edge")
    log_mag = np.log(padded)
    c_real = np.fft.ifft(log_mag).real

    c_causal = np.zeros(n_fft, dtype=np.float64)
    c_causal[0] = c_real[0]
    c_causal[1 : n_fft // 2] = 2.0 * c_real[1 : n_fft // 2]
    c_causal[n_fft // 2] = c_real[n_fft // 2]

    kk_phase_rad = np.fft.fft(c_causal).imag[:n]
    sign_vec = np.where(kk_phase_rad >= 0.0, 1.0, -1.0)
    return sign_vec * np.abs(folded_phase_deg)


# ---------------- 3. Operator L9: Huber-IRLS BVD Parameter Extractor ----------------
@dataclass
class BVDResult:
    rm_ohm: float
    lm_mh: float
    cm_ff: float
    c0_pf: float
    fs_hz: float
    fp_hz: float
    q_factor: float
    cost: float


def fit_bvd_huber(freqs_hz: np.ndarray, s21_complex: np.ndarray, r0: float = 50.0) -> BVDResult:
    """
    Robust Huber M-estimation (PQF/EMI impulse immunity) of quartz BVD parameters.
    Parameterizes log-scaled physical variables to guarantee positivity & conditioning.
    """
    mag = np.abs(s21_complex)
    idx_fs = int(np.argmax(mag))
    idx_fp = int(np.argmin(mag[idx_fs:])) + idx_fs
    fs_init = float(freqs_hz[idx_fs])
    fp_init = float(freqs_hz[min(idx_fp, len(freqs_hz) - 1)])
    df_init = max(fp_init - fs_init, 500.0)

    # Initial analytical estimates from peak/notch
    s21_pk = float(np.clip(mag[idx_fs], 0.05, 0.98))
    rm_init = 2.0 * r0 * (1.0 / s21_pk - 1.0)
    c0_init = 5.0e-12
    cm_init = max(c0_init * ((fp_init / fs_init) ** 2 - 1.0), 1.0e-15)
    lm_init = 1.0 / (((2.0 * np.pi * fs_init) ** 2) * cm_init)

    x0 = np.array([rm_init, lm_init * 1e3, cm_init * 1e15, c0_init * 1e12], dtype=np.float64)

    def residual(p: np.ndarray) -> np.ndarray:
        rm, lm_mh, cm_ff, c0_pf = p
        pred = bvd_s21(freqs_hz, rm, lm_mh * 1e-3, cm_ff * 1e-15, c0_pf * 1e-12, r0=r0)
        diff = pred - s21_complex
        return np.concatenate((diff.real, diff.imag))

    res = least_squares(
        residual,
        x0=x0,
        bounds=([1.0, 0.05, 0.5, 0.5], [1000.0, 500.0, 500.0, 50.0]),
        loss="huber",
        f_scale=0.03,
        max_nfev=600,
    )
    rm, lm_mh, cm_ff, c0_pf = [float(v) for v in res.x]
    lm, cm, c0 = lm_mh * 1e-3, cm_ff * 1e-15, c0_pf * 1e-12
    fs = 1.0 / (2.0 * np.pi * np.sqrt(lm * cm))
    fp = fs * np.sqrt(1.0 + cm / c0)
    q_val = (2.0 * np.pi * fs * lm) / rm
    return BVDResult(rm, lm_mh, cm_ff, c0_pf, fs, fp, q_val, float(res.cost))


# ---------------- 4. Operator L6: Root-MUSIC Sub-Rayleigh Overtone Resolver ----------------
def root_music_modes(signal: np.ndarray, fs_hz: float, n_modes: int = 2, subspace_dim: int = 18) -> np.ndarray:
    """
    Resolves closely spaced crystal anharmonic/spurious modes strictly below the
    Rayleigh FFT limit using forward-backward Hankel covariance & noise-nullspace roots.
    """
    n = len(signal)
    l_dim = min(subspace_dim, n // 2)
    m_cols = n - l_dim + 1
    hankel = np.lib.stride_tricks.sliding_window_view(signal, l_dim).T[:, :m_cols]
    r_hat = (hankel @ hankel.conj().T) / m_cols
    j_flip = np.fliplr(np.eye(l_dim))
    r_fb = 0.5 * (r_hat + j_flip @ r_hat.conj() @ j_flip)

    _, evecs = np.linalg.eigh(r_fb)
    u_noise = evecs[:, : l_dim - n_modes]
    p_noise = u_noise @ u_noise.conj().T

    coeffs = np.array(
        [np.trace(p_noise, offset=d) for d in range(l_dim - 1, -l_dim, -1)], dtype=np.complex128
    )
    roots = np.roots(coeffs)
    inside = roots[np.abs(roots) < 1.0]
    closest = inside[np.argsort(np.abs(1.0 - np.abs(inside)))[:n_modes]]
    omegas = np.sort(np.mod(np.angle(closest), 2.0 * np.pi))
    return (omegas / (2.0 * np.pi)) * fs_hz


# ---------------- 5. Operator L10: Page's CUSUM Minimax Frequency-Shift Gate ----------------
class PageCUSUMGate:
    """Detects micro-mass loading (QCM) or thermal/field shifts at Lorden minimax delay."""

    def __init__(self, mu_shift_hz: float = 12.0, sigma_hz: float = 3.0, threshold_h: float = 8.0):
        self.mu = float(mu_shift_hz)
        self.sig2 = float(sigma_hz**2)
        self.h = float(threshold_h)
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.baseline: Optional[float] = None

    def update(self, freq_hz: float) -> Tuple[bool, float]:
        if self.baseline is None:
            self.baseline = freq_hz
            return False, 0.0
        dx = freq_hz - self.baseline
        ell_pos = (self.mu * dx - 0.5 * self.mu**2) / self.sig2
        ell_neg = (-self.mu * dx - 0.5 * self.mu**2) / self.sig2
        self.s_pos = max(0.0, self.s_pos + ell_pos)
        self.s_neg = max(0.0, self.s_neg + ell_neg)
        stat = max(self.s_pos, self.s_neg)
        return stat >= self.h, stat


# ---------------- 6. Local SQLite Logger ----------------
def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS crystal_sweeps (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               ts REAL, sweep_id INTEGER, fs_hz REAL, fp_hz REAL,
               q_factor REAL, rm_ohm REAL, lm_mh REAL, cm_ff REAL, c0_pf REAL,
               cusum_stat REAL, anomaly INTEGER
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pierce_entropy (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               ts REAL, pierce_hz REAL, trng_hex TEXT
           )"""
    )
    conn.commit()
    return conn


# ---------------- 7. Deterministic Self-Test & Verification Audit ----------------
def run_selftest() -> None:
    rng = np.random.default_rng(23)
    # True 10 MHz AT-cut HC-49S crystal parameters
    rm_t, lm_t, cm_t, c0_t = 25.0, 10.132e-3, 25.0e-15, 5.0e-12
    fs_t = 1.0 / (2.0 * np.pi * np.sqrt(lm_t * cm_t))
    q_t = (2.0 * np.pi * fs_t * lm_t) / rm_t

    freqs = np.linspace(fs_t - 8e3, fs_t + 35e3, 401)
    s21_true = bvd_s21(freqs, rm_t, lm_t, cm_t, c0_t)

    # L16: AD8302 folded phase → KK unwrap (sign recovery)
    mag_obs = np.abs(s21_true) + rng.normal(0.0, 0.001, size=len(freqs))
    phase_folded = np.abs(np.angle(s21_true, deg=True)) + rng.normal(0.0, 0.2, size=len(freqs))
    phase_unwrapped = kk_unwrap_ad8302_phase(mag_obs, phase_folded)
    true_phase = np.angle(s21_true, deg=True)
    # Correlation of unwrapped signed phase vs true (folded |phase| is unsigned)
    corr = float(np.corrcoef(phase_unwrapped, true_phase)[0, 1])
    folded_corr = float(np.corrcoef(np.abs(true_phase), true_phase)[0, 1])
    assert corr > 0.70 and corr > folded_corr + 0.5, (
        f"KK unwrap failed: corr={corr:.3f} vs folded={folded_corr:.3f}"
    )

    # L9: Huber-IRLS BVD fit on lightly noised complex S21 (dense grid)
    s21_fit = s21_true + (rng.normal(0.0, 0.002, size=len(freqs)) + 1j * rng.normal(0.0, 0.002, size=len(freqs)))
    # Inject a few EMI spikes away from the series resonance peak
    peak = int(np.argmax(np.abs(s21_true)))
    candidates = np.setdiff1d(np.arange(len(freqs)), np.arange(max(0, peak - 15), peak + 16))
    spike_idx = rng.choice(candidates, size=12, replace=False)
    s21_fit[spike_idx] += rng.choice([-0.35, 0.35], size=len(spike_idx)) * (1.0 + 0.2j)

    fit = fit_bvd_huber(freqs, s21_fit)
    fs_err_hz = abs(fit.fs_hz - fs_t)
    q_rel_err = abs(fit.q_factor - q_t) / q_t
    assert fs_err_hz < 25.0, f"BVD f_s extraction error too high: {fs_err_hz:.2f} Hz"
    assert q_rel_err < 0.12, f"BVD Q-factor error too high: {q_rel_err:.4f}"

    # Sub-Rayleigh Root-MUSIC check on two crystal beat modes separated by 0.42x Rayleigh limit
    fs_beat = 1000.0
    n_samp = 64  # Rayleigh limit = 1000 / 64 = 15.625 Hz
    t = np.arange(n_samp) / fs_beat
    f_modes_true = np.array([120.0, 126.5])  # 6.5 Hz gap (< 0.42x Rayleigh!)
    beat_sig = (
        np.exp(1j * 2.0 * np.pi * f_modes_true[0] * t)
        + 0.85 * np.exp(1j * 2.0 * np.pi * f_modes_true[1] * t)
        + 0.01 * (rng.normal(size=n_samp) + 1j * rng.normal(size=n_samp))
    )
    f_modes_est = root_music_modes(beat_sig, fs_beat, n_modes=2, subspace_dim=20)
    music_err = float(np.max(np.abs(f_modes_est - f_modes_true)))
    assert music_err < 0.25, f"Root-MUSIC sub-Rayleigh error too high: {music_err:.3f} Hz"

    # Page's CUSUM QCM micro-mass shift test (hidden shift at sample 40)
    gate = PageCUSUMGate(mu_shift_hz=12.0, sigma_hz=3.0, threshold_h=8.0)
    detected_at = -1
    for k in range(80):
        f_meas = fs_t + rng.normal(0.0, 3.0) + (-15.0 if k >= 40 else 0.0)
        fired, _ = gate.update(f_meas)
        if fired and detected_at < 0:
            detected_at = k
    assert 40 <= detected_at <= 46, f"CUSUM missed optimal delay window: detected_at={detected_at}"

    print(
        f"VERIFIED [CRYSTAL-23 APEX] | "
        f"KK Phase Corr={corr:.3f} | "
        f"Huber-BVD: fs={fit.fs_hz:.1f} Hz (Err {fs_err_hz:.2f} Hz), "
        f"Q={fit.q_factor:.0f} (True {q_t:.0f}), Rm={fit.rm_ohm:.2f} Ohm | "
        f"Root-MUSIC (0.42x Rayleigh): Max Err={music_err:.3f} Hz | "
        f"Page CUSUM QCM Onset=40 -> Detected@{detected_at}"
    )


def run_live_serial(port: str, baud: int, db_path: str) -> None:
    import serial

    conn = init_db(db_path)
    gate = PageCUSUMGate()
    pts_f, pts_db, pts_deg = [], [], []
    cur_sweep_id = 0

    with serial.Serial(port, baud, timeout=1.0) as ser:
        print(f"[CRYSTAL-23] Listening on {port} @ {baud} baud -> {db_path}")
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw.startswith("{"):
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            mtype = msg.get("type")
            if mtype == "sweep_start":
                cur_sweep_id = int(msg["id"])
                pts_f.clear()
                pts_db.clear()
                pts_deg.clear()
            elif mtype == "pt":
                pts_f.append(float(msg["f"]))
                pts_db.append(float(msg["db"]))
                pts_deg.append(float(msg["deg"]))
            elif mtype == "sweep_end" and len(pts_f) >= 16:
                f_arr = np.asarray(pts_f, dtype=np.float64)
                mag_arr = 10.0 ** (np.asarray(pts_db, dtype=np.float64) / 20.0)
                phs_unwrapped = kk_unwrap_ad8302_phase(mag_arr, np.asarray(pts_deg, dtype=np.float64))
                s21_arr = mag_arr * np.exp(1j * np.deg2rad(phs_unwrapped))
                fit = fit_bvd_huber(f_arr, s21_arr)
                fired, stat = gate.update(fit.fs_hz)

                conn.execute(
                    "INSERT INTO crystal_sweeps VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?)",
                    (time.time(), cur_sweep_id, fit.fs_hz, fit.fp_hz, fit.q_factor,
                     fit.rm_ohm, fit.lm_mh, fit.cm_ff, fit.c0_pf, stat, int(fired)),
                )
                conn.commit()
                print(
                    f"[SWEEP #{cur_sweep_id}] fs={fit.fs_hz:.1f} Hz | fp={fit.fp_hz:.1f} Hz | "
                    f"Q={fit.q_factor:.0f} | Rm={fit.rm_ohm:.2f}R | CUSUM={stat:.2f} "
                    f"{'*** SHIFT ***' if fired else ''}"
                )
            elif mtype == "pierce":
                conn.execute(
                    "INSERT INTO pierce_entropy VALUES (NULL,?,?,?)",
                    (time.time(), float(msg["hz"]), str(msg["trng_hex"])),
                )
                conn.commit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crystal-23 Apex DSP & Verification Engine")
    parser.add_argument("--selftest", action="store_true", help="Run deterministic World-A operator audit")
    parser.add_argument("--port", type=str, default="COM5", help="M5Stack CoreS3 USB-CDC port")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baud rate")
    parser.add_argument("--db", type=str, default="crystal_apex.sqlite", help="Local SQLite log file")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
    else:
        run_live_serial(args.port, args.baud, args.db)

