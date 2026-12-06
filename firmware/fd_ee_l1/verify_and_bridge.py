
import argparse
import json
import sqlite3
import time
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


def run_deterministic_world_a_verification() -> dict:
    """
    Zero-LLM Symbolic (SymPy) + Numerical (SciPy) verification of FD-EE Layer 1:
    1. Tellegen's Theorem (v^T * i == 0) on the 4-node, 5-branch harvester network.
    2. Maximum Power Transfer Theorem (R_in* == R_s, V_mppt == 0.5 * V_oc).
    3. Exact BQ25570 hardware resistor divider sizing (VBAT_OV & VOUT).
    4. Nonlinear harvester-supercap-buck ODE verifying instantaneous & integral energy balance.
    """
    # 1. Symbolic Tellegen's Theorem Proof on 3 non-ref nodes (1,2,3) + GND(0), 5 branches
    # Branches: b0(1->0 Src), b1(1->2 BoostIn), b2(2->0 Cap), b3(2->3 Buck), b4(3->0 Load)
    e1, e2, e3, i1, i3 = sp.symbols("e1 e2 e3 i1 i3", real=True)
    A = sp.Matrix([
        [1,  1, 0,  0, 0],  # Node 1
        [0, -1, 1,  1, 0],  # Node 2
        [0,  0, 0, -1, 1],  # Node 3
    ])
    e_vec = sp.Matrix([e1, e2, e3])
    i_vec = sp.Matrix([-i1, i1, i1 - i3, i3, i3])  # General KCL nullspace parameterization
    assert sp.simplify(A * i_vec) == sp.zeros(3, 1), "KCL violation"
    v_vec = A.T * e_vec
    tellegen_sum = sp.simplify((v_vec.T * i_vec)[0])
    assert tellegen_sum == 0, f"Tellegen conservation violated: {tellegen_sum}"

    # 2. Symbolic Maximum Power Transfer Proof (TEG / Rectenna MPPT)
    Voc, Rs, Rin = sp.symbols("Voc Rs Rin", positive=True)
    P_in = (Voc**2 * Rin) / (Rs + Rin) ** 2
    Rin_opt = sp.solve(sp.diff(P_in, Rin), Rin)[0]
    assert sp.simplify(Rin_opt - Rs) == 0, "MPPT R_in* != R_s"
    assert sp.simplify(sp.diff(P_in, Rin, 2).subs(Rin, Rin_opt)) < 0, "Not a local maximum"
    P_max = sp.simplify(P_in.subs(Rin, Rin_opt))
    assert sp.simplify(P_max - Voc**2 / (4 * Rs)) == 0
    V_mppt = sp.simplify(Voc * Rin_opt / (Rs + Rin_opt))
    assert sp.simplify(V_mppt - Voc / 2) == 0

    # 3. Exact BQ25570 Hardware Divider Verification
    V_bias = sp.Rational(121, 100)  # 1.21 V internal reference
    R_ov1, R_ov2 = sp.Rational(43, 10), sp.Rational(56, 10)   # 4.3M, 5.6M
    R_out1, R_out2 = sp.Rational(33, 10), sp.Rational(56, 10) # 3.3M, 5.6M
    V_ov_val = float((sp.Rational(3, 2) * V_bias * (1 + R_ov2 / R_ov1)).evalf())
    V_out_val = float((V_bias * (1 + R_out2 / R_out1)).evalf())
    assert 4.10 <= V_ov_val <= 4.25, f"VBAT_OV out of safe 5.5V supercap envelope: {V_ov_val:.3f}V"
    assert 3.15 <= V_out_val <= 3.45, f"VOUT out of 3.3V ESP32-S3 spec: {V_out_val:.3f}V"

    # 4. Numerical Nonlinear Harvester-Supercapacitor-Load Dynamics (120 s simulation)
    C_cap = 5.0       # 5.0 F supercapacitor
    R_esr = 0.08      # 80 mOhm ESR
    R_s_teg = 2.4     # 2.4 Ohm TEG internal resistance
    eta_boost = 0.85  # BQ25570 boost efficiency
    eta_buck = 0.90   # BQ25570 buck efficiency
    P_load_const = 0.015  # 15 mW regulated sensor load

    def voc_profile(t: float) -> float:
        # Ambient thermal wave: 0.95 V base +/- 0.25 V drift
        return 0.95 + 0.25 * np.sin(2.0 * np.pi * t / 60.0)

    def power_flows(t: float, v_c: float):
        v_oc = voc_profile(t)
        p_src = (v_oc**2) / (4.0 * R_s_teg)  # Exact 50% MPPT lock
        p_boost_out = eta_boost * p_src
        p_buck_in = P_load_const / eta_buck
        # Net power delivered to supercapacitor (including ESR dissipation)
        p_net = p_boost_out - p_buck_in
        # Solve v_c * i_c + R_esr * i_c^2 = p_net for i_c
        disc = max(v_c**2 + 4.0 * R_esr * p_net, 0.0)
        i_c = (-v_c + np.sqrt(disc)) / (2.0 * R_esr)
        p_cap_stored = v_c * i_c
        p_esr = R_esr * (i_c**2)
        p_loss = (1.0 - eta_boost) * p_src + (p_buck_in - P_load_const) + p_esr
        return p_src, p_cap_stored, P_load_const, p_loss, i_c

    def ode_rhs(t: float, y: np.ndarray):
        _, _, _, _, i_c = power_flows(t, float(y[0]))
        return [i_c / C_cap]

    t_eval = np.linspace(0.0, 120.0, 1201)
    sol = solve_ivp(ode_rhs, (0.0, 120.0), [2.50], t_eval=t_eval, method="DOP853", rtol=1e-11, atol=1e-13)
    assert sol.success, "Harvester ODE failed to converge"

    v_c_arr = sol.y[0]
    p_src_arr = np.zeros_like(t_eval)
    p_cap_arr = np.zeros_like(t_eval)
    p_load_arr = np.zeros_like(t_eval)
    p_loss_arr = np.zeros_like(t_eval)

    for idx, (t_i, vc_i) in enumerate(zip(t_eval, v_c_arr)):
        ps, pc, pl, ploss, _ = power_flows(float(t_i), float(vc_i))
        p_src_arr[idx], p_cap_arr[idx], p_load_arr[idx], p_loss_arr[idx] = ps, pc, pl, ploss

    # Instantaneous Tellegen Zero-Energy Residual Audit
    tellegen_res = np.abs(p_src_arr - p_cap_arr - p_load_arr - p_loss_arr)
    max_tellegen_res = float(np.max(tellegen_res))
    assert max_tellegen_res < 1e-12, f"Instantaneous Tellegen residual too high: {max_tellegen_res:.2e}"
    assert float(np.min(p_loss_arr)) >= 0.0, "Passivity violated (negative loss)"

    # Integral Energy Conservation Audit over [0, 120 s]
    dt = float(t_eval[1] - t_eval[0])
    e_net_int = float(np.trapezoid(p_src_arr - p_load_arr - p_loss_arr, dx=dt))
    e_cap_delta = 0.5 * C_cap * float(v_c_arr[-1] ** 2 - v_c_arr[0] ** 2)
    integral_err = abs(e_net_int - e_cap_delta)
    assert integral_err < 1e-6, f"Cumulative energy integral drift: {integral_err:.2e} J"

    return {
        "tellegen_symbolic": "EXACT_ZERO",
        "bq25570_vbat_ov_v": V_ov_val,
        "bq25570_vout_v": V_out_val,
        "v_cap_start_v": float(v_c_arr[0]),
        "v_cap_end_v": float(v_c_arr[-1]),
        "max_tellegen_res_w": max_tellegen_res,
        "integral_energy_err_j": integral_err,
    }


def run_live_serial_bridge(port: str, baud: int, db_path: str) -> None:
    """Zero-cost local PySerial -> SQLite logger with live Page's CUSUM loss-anomaly detector."""
    import serial  # Local import keeps verify mode dependency-minimal

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tellegen_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            host_ts REAL,
            ts_us INTEGER,
            v_src REAL, i_src REAL, p_src REAL,
            v_cap REAL, i_cap REAL, p_cap REAL,
            v_load REAL, i_load REAL, p_load REAL,
            p_loss REAL, fault INTEGER, cusum_s REAL
        )
        """
    )
    conn.commit()

    # Online Page's CUSUM state tracking sudden converter/shunt loss jumps (mu_shift=5mW, sigma=1mW)
    cusum_s = 0.0
    mu0_loss = None
    mu_shift = 0.005
    sigma_loss = 0.001
    h_thresh = 8.0

    print(f"[FD-EE-L1] Connecting to {port} @ {baud} baud -> logging to {db_path}")
    with serial.Serial(port, baud, timeout=0.5) as ser:
        batch = []
        last_commit = time.monotonic()
        try:
            while True:
                raw = ser.readline()
                if not raw:
                    continue
                try:
                    pkt = json.loads(raw.decode("utf-8", errors="ignore").strip())
                except json.JSONDecodeError:
                    continue
                if "p_loss" not in pkt:
                    print(f"[DEVICE] {pkt}")
                    continue

                p_loss = float(pkt["p_loss"])
                if mu0_loss is None:
                    mu0_loss = p_loss
                ell = (mu_shift * (p_loss - mu0_loss) - 0.5 * (mu_shift**2)) / (sigma_loss**2)
                cusum_s = max(0.0, cusum_s + ell)

                if cusum_s >= h_thresh:
                    print(f"[CUSUM ALERT] Loss anomaly detected! P_loss={p_loss*1e3:.2f} mW | S={cusum_s:.2f}")
                    cusum_s = 0.0

                batch.append((
                    time.time(), pkt["ts_us"],
                    pkt["v_src"], pkt["i_src"], pkt["p_src"],
                    pkt["v_cap"], pkt["i_cap"], pkt["p_cap"],
                    pkt["v_load"], pkt["i_load"], pkt["p_load"],
                    p_loss, pkt["fault"], cusum_s,
                ))

                if len(batch) >= 50 or (time.monotonic() - last_commit) >= 1.0:
                    cur.executemany(
                        "INSERT INTO tellegen_log (host_ts,ts_us,v_src,i_src,p_src,"
                        "v_cap,i_cap,p_cap,v_load,i_load,p_load,p_loss,fault,cusum_s) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
                    conn.commit()
                    print(
                        f"P_src={pkt['p_src']*1e3:6.2f}mW | P_cap={pkt['p_cap']*1e3:+6.2f}mW | "
                        f"P_load={pkt['p_load']*1e3:6.2f}mW | P_loss={p_loss*1e3:6.2f}mW | "
                        f"V_cap={pkt['v_cap']:.3f}V | Fault={pkt['fault']}"
                    )
                    batch.clear()
                    last_commit = time.monotonic()
        except KeyboardInterrupt:
            print("\n[FD-EE-L1] Stopping telemetry capture cleanly.")
        finally:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FD-EE Layer 1: Tellegen Micro-Harvester Verifier & Bridge")
    parser.add_argument("--mode", choices=["verify", "live"], default="verify")
    parser.add_argument("--port", default="COM5", help="M5Stack CoreS3 USB-CDC port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--db", default="fd_ee_l1_tellegen.db")
    args = parser.parse_args()

    if args.mode == "verify":
        r = run_deterministic_world_a_verification()
        print(
            f"VERIFIED [FD-EE-L1] | Tellegen={r['tellegen_symbolic']} | "
            f"BQ25570 VBAT_OV={r['bq25570_vbat_ov_v']:.3f}V, VOUT={r['bq25570_vout_v']:.3f}V | "
            f"Cap {r['v_cap_start_v']:.2f}V->{r['v_cap_end_v']:.3f}V | "
            f"Max Inst Tellegen Res={r['max_tellegen_res_w']:.2e}W | "
            f"Integral Energy Err={r['integral_energy_err_j']:.2e}J"
        )
    else:
        run_live_serial_bridge(args.port, args.baud, args.db)

