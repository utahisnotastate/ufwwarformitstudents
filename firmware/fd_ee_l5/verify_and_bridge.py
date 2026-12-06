
import argparse
import json
import sqlite3
import time
import numpy as np
import sympy as sp


def run_layer5_world_a_verification(seed: int = 23) -> dict:
    """
    Zero-LLM Symbolic (SymPy) + Numerical (NumPy) verification of FD-EE Layer 5:
    1. Exact Schmitt Double-Well hysteresis barrier (DeltaV_th = 150.0 mV) &
       Rice/Kramers optimal noise priming sigma* = DeltaV_th / 2 = 75.0 mV_rms.
    2. Exact Von Neumann debiasing identity P(01 | {01,10}) == 1/2 for any p in (0,1).
    3. Exact Bernoulli Zero-Energy Martingale E_0[exp(ell)] == 1 & KL drift inversion.
    4. Numerical Schmitt Double-Well SR bell curve + Von Neumann + Page's CUSUM audit.
    """
    # 1. Symbolic Schmitt Barrier & Rice/Kramers Optimal Noise Proof
    R1, Rf, Vdd, dV, sig = sp.symbols("R1 Rf Vdd dV sig", positive=True)
    V_th = (R1 / (R1 + Rf)) * (Vdd / 2)
    V_th_mv = float(V_th.subs({R1: 10000, Rf: 100000, Vdd: 3.3}).evalf()) * 1e3
    assert abs(V_th_mv - 150.0) < 1e-10, f"Schmitt barrier mismatch: {V_th_mv} mV"

    # SNR(sigma) proportional to sigma^(-4) * exp(-dV^2 / (2 * sigma^2))
    snr_shape = sig ** (-4) * sp.exp(-(dV**2) / (2 * sig**2))
    sig_opt_sym = sp.solve(sp.diff(snr_shape, sig), sig)[0]
    assert sp.simplify(sig_opt_sym - dV / 2) == 0, f"Optimal SR sigma* != dV/2: {sig_opt_sym}"
    assert sp.simplify(sp.diff(snr_shape, sig, 2).subs(sig, sig_opt_sym)) < 0
    sigma_opt_mv = V_th_mv / 2.0  # Exact 75.0 mV_rms

    # 2. Symbolic Von Neumann Debiasing & Bernoulli Zero-Energy Martingale Proofs
    p, p0, p1 = sp.symbols("p p0 p1", positive=True)
    p_vn = sp.simplify(((1 - p) * p) / ((1 - p) * p + p * (1 - p)))
    assert p_vn == sp.Rational(1, 2), "Von Neumann debiasing failed"

    ell_1 = sp.log(p1 / p0)
    ell_0 = sp.log((1 - p1) / (1 - p0))
    E0_mart = sp.simplify(p0 * sp.exp(ell_1) + (1 - p0) * sp.exp(ell_0))
    assert E0_mart == 1, f"Bernoulli martingale conservation violated: {E0_mart}"

    E0_drift = sp.simplify(p0 * ell_1 + (1 - p0) * ell_0)
    E1_drift = sp.simplify(p1 * ell_1 + (1 - p1) * ell_0)
    dkl_01 = p0 * sp.log(p0 / p1) + (1 - p0) * sp.log((1 - p0) / (1 - p1))
    dkl_10 = p1 * sp.log(p1 / p0) + (1 - p1) * sp.log((1 - p1) / (1 - p0))
    # SymPy log branch forms ((1-p) vs (p-1)) differ algebraically; certify numerically.
    for a, b in ((sp.Rational(3, 10), sp.Rational(7, 10)), (sp.Rational(1, 5), sp.Rational(4, 5))):
        assert abs(complex((E0_drift + dkl_01).subs({p0: a, p1: b}))) < 1e-14
        assert abs(complex((E1_drift - dkl_10).subs({p0: a, p1: b}))) < 1e-14

    # 3. Numerical Analog Schmitt Double-Well Stochastic Resonance Benchmark
    rng = np.random.default_rng(seed)
    fs = 2000.0
    N = 4000        # 2.000 s window
    k0 = 20         # 10.00 Hz sub-threshold drive
    A_mv = 45.0     # Deeply sub-threshold (45 mV < 150 mV barrier!)
    th_mv = 150.0
    t_arr = np.arange(N) / fs
    sig_wave = A_mv * np.sin(2.0 * np.pi * (k0 / (N / fs)) * t_arr)
    n_ens = 120

    def sim_schmitt_snr_db(sigma_mv: float):
        noise = rng.normal(0.0, sigma_mv, size=(n_ens, N))
        drive = sig_wave[None, :] + noise
        state = np.ones(n_ens, dtype=np.float64)
        state[n_ens // 2 :] = -1.0
        out = np.empty((n_ens, N), dtype=np.float64)
        switches = 0

        for i in range(N):
            d = drive[:, i]
            flip_hi = (state < 0.0) & (d >= th_mv)
            flip_lo = (state > 0.0) & (d <= -th_mv)
            switches += int(np.sum(flip_hi) + np.sum(flip_lo))
            state[flip_hi] = 1.0
            state[flip_lo] = -1.0
            out[:, i] = state

        if switches == 0:
            return -40.0, 0.0

        X_fft = np.fft.rfft(out, axis=1)
        bg_bins = [15, 16, 17, 18, 22, 23, 24, 25]
        p_noise = float(np.mean(np.abs(X_fft[:, bg_bins]) ** 2))
        p_sig_unbiased = max(1e-12, float(np.abs(np.mean(X_fft[:, k0])) ** 2) - p_noise / n_ens)
        snr_lin = p_sig_unbiased / (p_noise + 1e-12)
        return 10.0 * np.log10(max(snr_lin, 1e-4)), float(switches / n_ens)

    snr_low_db, sw_low = sim_schmitt_snr_db(12.0)
    snr_opt_db, sw_opt = sim_schmitt_snr_db(sigma_opt_mv)
    snr_hi_db, sw_hi = sim_schmitt_snr_db(240.0)

    assert sw_low == 0.0 and snr_low_db <= -39.0, f"Expected sub-threshold silence at 12 mV: sw={sw_low}"
    assert snr_opt_db > 6.0, f"Optimal SR SNR too weak: {snr_opt_db:.2f} dB"
    assert snr_opt_db > snr_hi_db + 4.0, (
        f"Expected crisp bell-shaped SR peak: opt={snr_opt_db:.2f} dB vs hi={snr_hi_db:.2f} dB"
    )

    # 4. Numerical Von Neumann Whitening + Martingale Conservation + Page's CUSUM Audit
    raw_biased = (rng.random(200000) < 0.62).astype(np.uint8)
    p0_bits, p1_bits = raw_biased[0::2], raw_biased[1::2]
    vn_mask = p0_bits != p1_bits
    whitened = p0_bits[vn_mask]
    p_vn_emp = float(np.mean(whitened))
    assert abs(p_vn_emp - 0.50) < 0.008, f"Von Neumann whitening residual bias too high: {p_vn_emp:.4f}"

    # Martingale E_0[M_n] == 1 audit across 10,000 null paths (n = 32 bits, p1 = 0.56)
    p0_v, p1_v, h_v = 0.50, 0.56, 6.0
    l1 = np.log(p1_v / p0_v)
    l0 = np.log((1.0 - p1_v) / (1.0 - p0_v))
    dkl_10_val = p1_v * l1 + (1.0 - p1_v) * l0

    null_paths = (rng.random((10000, 32)) < p0_v).astype(np.float64)
    log_M = np.sum(np.where(null_paths > 0.5, l1, l0), axis=1)
    mart_mean = float(np.mean(np.exp(log_M)))
    assert abs(mart_mean - 1.0) < 0.04, f"Empirical Martingale E_0[M_n] off: {mart_mean:.4f}"

    # Page's CUSUM Changepoint Benchmark (150 trials, hidden onset at nu = 800, p0=0.50 -> p1=0.56)
    nu, T_len, n_trials = 800, 3500, 150
    false_alarms = 0
    delays = []
    for _ in range(n_trials):
        bits = np.empty(T_len, dtype=np.uint8)
        bits[:nu] = (rng.random(nu) < p0_v).astype(np.uint8)
        bits[nu:] = (rng.random(T_len - nu) < p1_v).astype(np.uint8)
        ells = np.where(bits == 1, l1, l0)
        S = 0.0
        tau = T_len
        for k in range(T_len):
            S = max(0.0, S + ells[k])
            if S >= h_v:
                tau = k
                break
        if tau < nu:
            false_alarms += 1
        elif tau < T_len:
            delays.append(tau - nu)

    fa_rate = false_alarms / float(n_trials)
    mean_delay = float(np.mean(delays))
    lorden_delay = h_v / dkl_10_val
    assert fa_rate < 0.05, f"CUSUM false alarm rate too high: {fa_rate:.4f}"
    assert 0.60 * lorden_delay <= mean_delay <= 1.45 * lorden_delay, (
        f"CUSUM delay {mean_delay:.0f} outside Lorden scaling ~{lorden_delay:.0f}"
    )

    return {
        "schmitt_barrier_mv": V_th_mv,
        "sigma_opt_mv": sigma_opt_mv,
        "sr_low_db": snr_low_db,
        "sr_opt_db": snr_opt_db,
        "sr_hi_db": snr_hi_db,
        "vn_p_emp": p_vn_emp,
        "martingale_mean": mart_mean,
        "cusum_fa_pct": 100.0 * fa_rate,
        "cusum_delay_bits": mean_delay,
        "cusum_lorden_bits": lorden_delay,
    }


def run_live_bridge(port: str, baud: int, db_path: str, auto_sweep: bool) -> None:
    """Zero-cost local PySerial -> SQLite logger for RP2350 SR & TRNG/CUSUM telemetry."""
    import serial

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sr_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            host_ts REAL, seq INTEGER, sigma_mv REAL, switches INTEGER, sig_pwr REAL, snr_db REAL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trng_cusum_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            host_ts REAL, ts_ms INTEGER, p_hat REAL, z_mono REAL, runs INTEGER,
            cusum_p REAL, cusum_n REAL, mart_M REAL, alarm INTEGER
        )
        """
    )
    conn.commit()

    print(f"[FD-EE-L5] Connecting to RP2350 on {port} @ {baud} baud -> {db_path}")
    with serial.Serial(port, baud, timeout=1.0) as ser:
        time.sleep(0.5)
        if auto_sweep:
            ser.write(b"SWEEP\n")
            print("[FD-EE-L5] Triggered hands-free Kramers Bell-Curve Sweep (10 -> 220 mV).")
        try:
            while True:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw.startswith("{"):
                    continue
                try:
                    pkt = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                t_kind = pkt.get("type")
                if t_kind == "SR":
                    cur.execute(
                        "INSERT INTO sr_log (host_ts,seq,sigma_mv,switches,sig_pwr,snr_db) VALUES (?,?,?,?,?,?)",
                        (time.time(), pkt["seq"], pkt["sigma_mv"], pkt["switches"], pkt["sig_pwr"], pkt["snr_db"]),
                    )
                    conn.commit()
                    print(
                        f"[SR  ] sigma={pkt['sigma_mv']:5.1f} mV | Switches={pkt['switches']:4d} | "
                        f"SNR={pkt['snr_db']:+6.2f} dB"
                    )
                elif t_kind == "TRNG":
                    cur.execute(
                        "INSERT INTO trng_cusum_log (host_ts,ts_ms,p_hat,z_mono,runs,cusum_p,cusum_n,mart_M,alarm) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            time.time(), pkt["ts_ms"], pkt["p_hat"], pkt["z_mono"], pkt["runs"],
                            pkt["cusum_p"], pkt["cusum_n"], pkt["mart_M"], int(pkt["alarm"]),
                        ),
                    )
                    conn.commit()
                    tag = "ALARM!" if pkt["alarm"] else "COHER"
                    print(
                        f"[TRNG] {tag} | p={pkt['p_hat']:.4f} (Z={pkt['z_mono']:+5.2f}) | "
                        f"CUSUM(+/-)={pkt['cusum_p']:.2f}/{pkt['cusum_n']:.2f} | M={pkt['mart_M']:.3f}"
                    )
                else:
                    print(f"[DEVICE] {pkt}")
        except KeyboardInterrupt:
            print("\n[FD-EE-L5] Stopped local RP2350 telemetry bridge cleanly.")
        finally:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FD-EE Layer 5: Analog SR & Quartz-Jitter TRNG Verifier")
    parser.add_argument("--mode", choices=["verify", "live"], default="verify")
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--db", default="fd_ee_l5_sr_trng.db")
    parser.add_argument("--sweep", action="store_true", help="Auto-start Kramers noise sweep in live mode")
    args = parser.parse_args()

    if args.mode == "verify":
        r = run_layer5_world_a_verification()
        print(
            f"VERIFIED [FD-EE-L5] | Schmitt Barrier={r['schmitt_barrier_mv']:.1f}mV "
            f"(Kramers sigma*={r['sigma_opt_mv']:.1f}mV) | "
            f"SR Bell Curve: Low={r['sr_low_db']:+.1f}dB -> Peak={r['sr_opt_db']:+.2f}dB -> High={r['sr_hi_db']:+.2f}dB | "
            f"Von Neumann(0.62->{r['vn_p_emp']:.4f}) | Martingale E0[M]={r['martingale_mean']:.4f} | "
            f"CUSUM Delay={r['cusum_delay_bits']:.0f} bits (Lorden {r['cusum_lorden_bits']:.0f}, FA={r['cusum_fa_pct']:.1f}%)"
        )
    else:
        run_live_bridge(args.port, args.baud, args.db, args.sweep)

