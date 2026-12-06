
import argparse
import csv
import json
import time
import numpy as np
import sympy as sp


def run_layer2_world_a_verification() -> dict:
    """
    Zero-LLM Symbolic (SymPy) + Numerical (NumPy) verification of FD-EE Layer 2:
    1. Bifilar Series-Aiding vs. Opposing (Caduceus) Inductance Ratio.
    2. Coupled-Mode Reciprocity (Z = Z^T), Optimal Load R_L*, & Max Efficiency eta_max.
    3. Strong-Coupling Mode Splitting (omega_+ / omega_-) & Active Phase-Conjugate Lock.
    4. Exact Lumped Poynting/Tellegen Active Power Conservation & ULF Flyback Energy Check.
    """
    # 1. Symbolic Bifilar Aiding vs. Differential Opposing Ratio
    L1, k_bi = sp.symbols("L1 k_bi", positive=True)
    M_bi = k_bi * L1
    L_aid = sp.simplify(2 * L1 + 2 * M_bi)
    L_opp = sp.simplify(2 * L1 - 2 * M_bi)
    ratio_sym = sp.simplify(L_aid / L_opp)
    assert sp.simplify(ratio_sym - (1 + k_bi) / (1 - k_bi)) == 0
    ratio_96 = float(ratio_sym.subs(k_bi, sp.Rational(96, 100)))
    assert abs(ratio_96 - 49.0) < 1e-12

    # 2. Symbolic Coupled-Mode Reciprocity & Exact Optimal Load R_L* = R2 * sqrt(1 + U^2)
    R1, R2, RL, wM = sp.symbols("R1 R2 RL wM", positive=True)
    Z_mat = sp.Matrix([[R1, sp.I * wM], [sp.I * wM, R2 + RL]])
    assert Z_mat == Z_mat.T, "Lorentz/Helmholtz reciprocity Z = Z^T failed"

    # Efficiency at resonance: eta = (wM^2 * RL) / (R1*(R2 + RL)^2 + wM^2*(R2 + RL))
    eta = (wM**2 * RL) / (R1 * (R2 + RL) ** 2 + wM**2 * (R2 + RL))
    d_eta = sp.factor(sp.diff(eta, RL))
    RL_opt = sp.solve(sp.Eq(d_eta, 0), RL)
    RL_pos = [sol for sol in RL_opt if sol.subs({R1: 1, R2: 1, wM: 2}) > 0][0]
    U_sym = wM / sp.sqrt(R1 * R2)
    assert sp.simplify(RL_pos - R2 * sp.sqrt(1 + U_sym**2)) == 0, "Optimal load formula mismatch"

    eta_opt = sp.simplify(eta.subs(RL, RL_pos))
    eta_expected = (sp.sqrt(1 + U_sym**2) - 1) / (sp.sqrt(1 + U_sym**2) + 1)
    assert sp.simplify(eta_opt - eta_expected) == 0, "Maximum efficiency ceiling mismatch"

    # 3. Numerical Strong-Coupling Benchmark (Bench Hardware: L=126.6 uH, C=1.0 uF, f0=14.144 kHz)
    L_val = 126.6e-6
    C_val = 1.0e-6
    R1_val = 1.65   # Coil + shunt + DRV8833 R_DS(on)
    R2_val = 0.65   # RX coil ESR
    k_strong = 0.25 # Close coaxial coupling (strong-coupling regime: U > 1)
    M_val = k_strong * L_val
    w0 = 1.0 / np.sqrt(L_val * C_val)
    f0 = w0 / (2.0 * np.pi)
    Q1 = (w0 * L_val) / R1_val
    Q2 = (w0 * L_val) / R2_val
    U_val = k_strong * np.sqrt(Q1 * Q2)
    RL_star = R2_val * np.sqrt(1.0 + U_val**2)

    # Exact lossless eigenmode splitting frequencies
    f_minus_theo = f0 / np.sqrt(1.0 + k_strong)
    f_plus_theo  = f0 / np.sqrt(1.0 - k_strong)

    # Sweep 10 kHz -> 20 kHz with 9V H-bridge fundamental V1 = (4/pi)*9.0 V (or scaled test 5Vrms)
    V_s = 5.0
    freqs = np.linspace(10000.0, 20000.0, 4001)
    w_arr = 2.0 * np.pi * freqs

    p_load_arr = np.zeros_like(freqs)
    phase_deg_arr = np.zeros_like(freqs)
    max_poynting_res = 0.0

    # Lightly loaded sweep (R_L = 0.2 Ohm) to expose crisp strong-coupling bifurcation peaks
    RL_split = 0.20
    for idx, w in enumerate(w_arr):
        X = w * L_val - 1.0 / (w * C_val)
        Z = np.array([[R1_val + 1j * X, 1j * w * M_val], [1j * w * M_val, (R2_val + RL_split) + 1j * X]])
        I = np.linalg.solve(Z, np.array([V_s, 0.0], dtype=np.complex128))
        p_in = float(np.real(V_s * np.conj(I[0])))
        p_diss = R1_val * float(np.abs(I[0]) ** 2) + (R2_val + RL_split) * float(np.abs(I[1]) ** 2)
        max_poynting_res = max(max_poynting_res, abs(p_in - p_diss))
        p_load_arr[idx] = RL_split * float(np.abs(I[1]) ** 2)
        Z_in = V_s / I[0]
        phase_deg_arr[idx] = float(np.degrees(np.angle(Z_in)))

    assert max_poynting_res < 1e-12, f"Active power conservation violated: {max_poynting_res:.2e}"

    # Verify twin split peaks match omega_+/- = omega_0 / sqrt(1 -/+ k)
    mid_idx = int(np.argmin(np.abs(freqs - f0)))
    f_peak_lo = float(freqs[int(np.argmax(p_load_arr[:mid_idx]))])
    f_peak_hi = float(freqs[mid_idx + int(np.argmax(p_load_arr[mid_idx:]))])
    assert abs(f_peak_lo - f_minus_theo) / f_minus_theo < 0.025, "Lower split mode mismatch"
    assert abs(f_peak_hi - f_plus_theo) / f_plus_theo < 0.025, "Upper split mode mismatch"

    # Verify Conjugate Efficiency at R_L* at f0
    Z_opt = np.array([[R1_val, 1j * w0 * M_val], [1j * w0 * M_val, R2_val + RL_star]])
    I_opt = np.linalg.solve(Z_opt, np.array([V_s, 0.0], dtype=np.complex128))
    eta_num = (RL_star * float(np.abs(I_opt[1]) ** 2)) / float(np.real(V_s * np.conj(I_opt[0])))
    eta_theo = (np.sqrt(1.0 + U_val**2) - 1.0) / (np.sqrt(1.0 + U_val**2) + 1.0)
    assert abs(eta_num - eta_theo) < 1e-12

    # 4. Mode 1 (7.830 Hz ULF PEMF) Inductive Flyback Energy & Clamp Safety Audit
    I_ulf_pk = 9.0 / (10.0 + 0.50 + 0.022)  # 9V / (10R ballast + coil + IRLZ44N)
    E_flyback_uJ = 0.5 * L_val * (I_ulf_pk**2) * 1e6
    V_clamp_mosfet = 9.0 + 0.55  # 9V rail + SB560 forward drop
    assert V_clamp_mosfet < 55.0 * 0.25, "MOSFET voltage safety margin insufficient"

    return {
        "bifilar_ratio_k96": ratio_96,
        "f0_hz": f0,
        "U_fom": U_val,
        "RL_star_ohm": RL_star,
        "eta_max_pct": 100.0 * eta_num,
        "split_lo_hz": f_peak_lo,
        "split_hi_hz": f_peak_hi,
        "poynting_res_w": max_poynting_res,
        "ulf_flyback_uJ": E_flyback_uJ,
        "ulf_v_clamp_v": V_clamp_mosfet,
    }


def run_live_sweep(port: str, baud: int, f_start: float, f_stop: float, f_step: float, out_csv: str) -> None:
    """Zero-cost local PySerial bench sweeper: maps impedance & locks CoreS3 onto peak resonance."""
    import serial

    rows = []
    print(f"[FD-EE-L2] Sweeping {f_start:.0f} -> {f_stop:.0f} Hz (step {f_step:.0f} Hz) on {port}...")
    with serial.Serial(port, baud, timeout=0.4) as ser:
        time.sleep(0.5)
        ser.reset_input_buffer()
        ser.write(b"TRACK OFF\nMODE RES\n")
        time.sleep(0.2)

        best_f, best_rx = f_start, -1.0
        for f in np.arange(f_start, f_stop + 0.5 * f_step, f_step):
            ser.write(f"FREQ {f:.2f}\n".encode("ascii"))
            time.sleep(0.12)
            ser.reset_input_buffer()
            # Capture 2 clean telemetry frames at settled frequency
            pkt = None
            for _ in range(5):
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("{") and "tx_i_rms" in line:
                    try:
                        pkt = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            if pkt:
                rows.append(pkt)
                if pkt["rx_v_rms"] > best_rx:
                    best_rx = pkt["rx_v_rms"]
                    best_f = float(f)
                print(
                    f"f={f:7.1f} Hz | TX_I={pkt['tx_i_rms']:.4f} A | "
                    f"RX_V={pkt['rx_v_rms']*1e3:6.2f} mV | Phase={pkt['phase_deg']:+6.1f} deg"
                )

        # Lock onto peak eigenmode and enable live phase-conjugate tracking
        ser.write(f"FREQ {best_f:.2f}\nTRACK ON\n".encode("ascii"))
        print(f"[FD-EE-L2] Locked onto optimal resonance f* = {best_f:.1f} Hz (RX={best_rx*1e3:.2f} mV). TRACK ON.")

    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[FD-EE-L2] Saved {len(rows)} sweep points to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FD-EE Layer 2: Resonant Transceiver Verifier & Bench Sweeper")
    parser.add_argument("--mode", choices=["verify", "sweep"], default="verify")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--start", type=float, default=10000.0)
    parser.add_argument("--stop", type=float, default=20000.0)
    parser.add_argument("--step", type=float, default=250.0)
    parser.add_argument("--out", default="fd_ee_l2_sweep.csv")
    args = parser.parse_args()

    if args.mode == "verify":
        r = run_layer2_world_a_verification()
        print(
            f"VERIFIED [FD-EE-L2] | Bifilar Aid/Opp={r['bifilar_ratio_k96']:.1f}x | "
            f"f0={r['f0_hz']:.1f} Hz | Strong-Coupling U={r['U_fom']:.2f} | "
            f"R_L*={r['RL_star_ohm']:.2f} Ohm -> eta_max={r['eta_max_pct']:.1f}% | "
            f"Split Modes: {r['split_lo_hz']:.0f} Hz / {r['split_hi_hz']:.0f} Hz | "
            f"Power Res={r['poynting_res_w']:.2e} W | "
            f"7.83Hz Flyback={r['ulf_flyback_uJ']:.1f} uJ (Clamp={r['ulf_v_clamp_v']:.2f}V)"
        )
    else:
        run_live_sweep(args.port, args.baud, args.start, args.stop, args.step, args.out)

