
import argparse
import json
import sqlite3
import time
import numpy as np
import sympy as sp


def build_sealed_k4_eit_model():
    """
    Sealed 12-node bench phantom matching Layer 7 of the Future Disclosure framework:
      - Nodes 0..7 : 8 exterior perimeter electrodes
      - Nodes 8..11: 4 completely sealed interior K_4 core nodes
      - Edges 0..7 : 8 exterior electrode leads (contact impedances)
      - Edges 8..13: 6 completely sealed interior K_4 core conductivities
    """
    n_B, n_I = 8, 4
    n_V = n_B + n_I
    lead_edges = [(0, 8), (1, 8), (2, 9), (3, 9), (4, 10), (5, 10), (6, 11), (7, 11)]
    core_edges = [(8, 9), (9, 10), (10, 11), (11, 8), (8, 10), (9, 11)]
    all_edges = lead_edges + core_edges

    # 40 directed adjacent-drive / non-overlapping adjacent-sense tetrapolar pairs (matches firmware!)
    schedule = []
    for a in range(n_B):
        b = (a + 1) % n_B
        for offset in range(2, 7):
            c = (a + offset) % n_B
            d = (c + 1) % n_B
            schedule.append((a, b, c, d))

    return n_B, n_V, lead_edges, core_edges, all_edges, schedule


def forward_tetrapolar_and_jacobian(sigma_leads: np.ndarray, sigma_core: np.ndarray):
    """
    Computes all 40 4-wire Kelvin transfer impedances Z_{(a,b),(c,d)} (Ohms) and
    the exact Geselowitz/Hellmann-Feynman Jacobian dZ/d(sigma_core) (40 x 6).
    """
    n_B, n_V, _, core_edges, all_edges, schedule = build_sealed_k4_eit_model()
    sig_all = np.concatenate((sigma_leads, sigma_core))

    L = np.zeros((n_V, n_V), dtype=np.float64)
    for (i, j), s in zip(all_edges, sig_all):
        L[i, i] += s
        L[j, j] += s
        L[i, j] -= s
        L[j, i] -= s

    # Ground node 0 as voltage gauge; solve L_red * U_red = I_red for all 8 adjacent dipole drives
    L_red = L[1:, 1:]
    I_drives = np.zeros((n_V, n_B), dtype=np.float64)
    for a in range(n_B):
        b = (a + 1) % n_B
        I_drives[a, a] = 1.0
        I_drives[b, a] = -1.0

    U = np.zeros((n_V, n_B), dtype=np.float64)
    U[1:, :] = np.linalg.solve(L_red, I_drives[1:, :])

    # Evaluate transfer impedances & exact Geselowitz Jacobian: dZ_{(a,b),(c,d)}/ds_e = -(du_ab)*(du_cd)
    z_vec = np.zeros(len(schedule), dtype=np.float64)
    J_core = np.zeros((len(schedule), len(core_edges)), dtype=np.float64)

    for k, (a, b, c, d) in enumerate(schedule):
        z_vec[k] = U[c, a] - U[d, a]
        for e_idx, (i, j) in enumerate(core_edges):
            du_drive = U[i, a] - U[j, a]
            du_sense = U[i, c] - U[j, c]
            J_core[k, e_idx] = -du_drive * du_sense

    return z_vec, J_core


def solve_sealed_core_gauss_newton(
    z_obs: np.ndarray,
    sigma_init: np.ndarray = None,
    lam_damp: float = 1e-6,
    max_iter: int = 25,
) -> np.ndarray:
    """Damped Gauss-Newton Calderón EIT inversion recovering all 6 sealed K_4 interior conductivities."""
    dummy_leads = np.ones(8, dtype=np.float64)  # Cancels identically in 4-wire Kelvin mode!
    sig = np.full(6, 1.0e-3, dtype=np.float64) if sigma_init is None else sigma_init.copy()

    for _ in range(max_iter):
        z_pred, J = forward_tetrapolar_and_jacobian(dummy_leads, sig)
        res = z_pred - z_obs
        if float(np.linalg.norm(res)) < 1e-12:
            break
        H = J.T @ J + lam_damp * np.eye(6)
        step = np.linalg.solve(H, -(J.T @ res))
        alpha = 1.0
        while np.any(sig + alpha * step <= 1e-5):
            alpha *= 0.5
        best_res = float(np.linalg.norm(res))
        while alpha > 1e-6:
            cand = sig + alpha * step
            if float(np.linalg.norm(forward_tetrapolar_and_jacobian(dummy_leads, cand)[0] - z_obs)) < best_res:
                sig = cand
                break
            alpha *= 0.5
        else:
            break
    return sig


def run_layer4_world_a_verification(seed: int = 23) -> dict:
    """
    Zero-LLM Symbolic (SymPy) + Numerical (NumPy) verification of FD-EE Layer 4:
    1. Exact Enhanced Howland Current Pump balance R1(R4+Rs)=R2*R3 -> R_out = inf, gm = -R2/(R1*Rs).
    2. Exact 0.00e+00 electrode contact-impedance immunity & Lorentz reciprocity Z_ij == Z_ji.
    3. Exact Geselowitz/Hellmann-Feynman Jacobian cross-checked vs. central finite differences.
    4. Noiseless (< 1e-12) and noisy (0.5% ADC noise) Gauss-Newton reconstruction of all
       6 completely sealed interior K_4 conductivities strictly from exterior 4-wire readings.
    """
    # 1. Symbolic Enhanced Howland Current Pump Nodal Proof
    R1, R2, R3, R4, Rs, dVin, dVL, dVout = sp.symbols("R1 R2 R3 R4 Rs dVin dVL dVout", real=True)
    # Relative to V_mid = 0: V_- = (R2*dVin + R1*dVout)/(R1+R2), V_+ = R3*dVL/(R3+R4)
    v_minus = (R2 * dVin + R1 * dVout) / (R1 + R2)
    v_plus = (R3 * dVL) / (R3 + R4)
    v_out_sol = sp.solve(sp.Eq(v_minus, v_plus), dVout)[0]
    I_load = sp.simplify((v_out_sol - dVL) / Rs + (v_plus - dVL) / R4)

    inv_Rout = sp.simplify(-sp.diff(I_load, dVL))
    inv_Rout_expected = (R1 * (R4 + Rs) - R2 * R3) / (R1 * Rs * (R3 + R4))
    assert sp.simplify(inv_Rout - inv_Rout_expected) == 0, "Howland output impedance formula mismatch"

    # Substitute exact bench values: R1=10k, R2=11k, R3=10k, R4=10k, Rs=1k
    bench_vals = {R1: 10000, R2: 11000, R3: 10000, R4: 10000, Rs: 1000}
    assert sp.simplify(inv_Rout.subs(bench_vals)) == 0, "Bench Howland bridge not balanced"
    gm_val = float(sp.diff(I_load, dVin).subs(bench_vals).evalf())
    assert abs(gm_val - (-1.1e-3)) < 1e-12, f"Bench Howland gm mismatch: {gm_val}"

    # Worst-case 0.1% resistor tolerance finite output impedance check
    tol_vals = {R1: 10010, R2: 10989, R3: 9990, R4: 10010, Rs: 1001}
    r_out_worst = abs(1.0 / float(inv_Rout.subs(tol_vals).evalf()))
    assert r_out_worst > 450e3, f"Worst-case 0.1% Howland R_out too low: {r_out_worst:.1f} Ohm"

    # 2. Numerical Contact-Impedance Immunity & Lorentz Reciprocity Audit
    # True sealed interior K_4 conductivities in Siemens (200 Ohm .. 1000 Ohm resistors -> 1..5 mS)
    sigma_core_true = np.array([2.2, 1.1, 3.4, 1.6, 4.0, 1.4], dtype=np.float64) * 1e-3
    leads_nominal = np.full(8, 1.0e-2, dtype=np.float64)       # 100 Ohm contact resistances
    leads_corrupted = np.array([0.3, 2.5, 0.7, 4.0, 0.5, 1.8, 0.4, 3.1]) * 1e-2  # Wild +/- 70% contact drift

    z_nom, J_ana = forward_tetrapolar_and_jacobian(leads_nominal, sigma_core_true)
    z_cor, _ = forward_tetrapolar_and_jacobian(leads_corrupted, sigma_core_true)

    contact_leak_err = float(np.max(np.abs(z_nom - z_cor)))
    assert contact_leak_err < 1e-12, f"4-wire contact impedance immunity failed: {contact_leak_err:.2e}"

    # Verify exact Lorentz Reciprocity Z_{(a,b),(c,d)} == Z_{(c,d),(a,b)} across all 40 pairs
    _, _, _, _, _, schedule = build_sealed_k4_eit_model()
    sched_map = {pair: idx for idx, pair in enumerate(schedule)}
    recip_err = max(
        abs(z_nom[k] - z_nom[sched_map[(c, d, a, b)]])
        for k, (a, b, c, d) in enumerate(schedule)
    )
    assert recip_err < 1e-12, f"Lorentz reciprocity violated: {recip_err:.2e}"

    # 3. Cross-check Exact Geselowitz/Hellmann-Feynman Jacobian vs. Central Finite Differences
    eps_fd = 1e-7
    J_fd = np.zeros_like(J_ana)
    for e_idx in range(6):
        dp = sigma_core_true.copy()
        dm = sigma_core_true.copy()
        dp[e_idx] += eps_fd
        dm[e_idx] -= eps_fd
        J_fd[:, e_idx] = (
            forward_tetrapolar_and_jacobian(leads_nominal, dp)[0]
            - forward_tetrapolar_and_jacobian(leads_nominal, dm)[0]
        ) / (2.0 * eps_fd)
    jac_rel_err = float(np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd))
    assert jac_rel_err < 1e-7, f"Geselowitz Jacobian mismatch vs FD: {jac_rel_err:.2e}"

    # 4. Exact Noiseless & Realistic Noisy Gauss-Newton Inversion from Uniform Blind Guess
    sig_rec_clean = solve_sealed_core_gauss_newton(z_nom, lam_damp=1e-12)
    clean_rel_err = float(np.linalg.norm(sig_rec_clean - sigma_core_true) / np.linalg.norm(sigma_core_true))
    assert clean_rel_err < 1e-10, f"Noiseless sealed-core EIT error too high: {clean_rel_err:.2e}"

    rng = np.random.default_rng(seed)
    z_noisy = z_nom + rng.normal(0.0, 0.005 * float(np.linalg.norm(z_nom) / np.sqrt(len(z_nom))), size=len(z_nom))
    sig_rec_noisy = solve_sealed_core_gauss_newton(z_noisy, lam_damp=1e-4)
    noisy_rel_err = float(np.linalg.norm(sig_rec_noisy - sigma_core_true) / np.linalg.norm(sigma_core_true))
    assert noisy_rel_err < 0.03, f"Noisy sealed-core EIT error too high: {noisy_rel_err:.4f}"

    return {
        "howland_gm_ma_v": gm_val * 1e3,
        "howland_rout_01pct_kohm": r_out_worst / 1e3,
        "contact_immunity_err_ohm": contact_leak_err,
        "lorentz_reciprocity_err_ohm": recip_err,
        "geselowitz_jac_rel_err": jac_rel_err,
        "eit_clean_rel_err": clean_rel_err,
        "eit_noisy_rel_err_pct": 100.0 * noisy_rel_err,
    }


def run_live_eit_bridge(port: str, baud: int, db_path: str, max_recip_pct: float) -> None:
    """Zero-cost local PySerial -> Real-Time Gauss-Newton EIT Solver -> SQLite Logger."""
    import serial

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS eit_core_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            host_ts REAL, frame_id INTEGER, recip_pct REAL,
            s8_9_ms REAL, s9_10_ms REAL, s10_11_ms REAL,
            s11_8_ms REAL, s8_10_ms REAL, s9_11_ms REAL,
            valid INTEGER
        )
        """
    )
    conn.commit()

    sig_prev = np.full(6, 1.5e-3, dtype=np.float64)
    print(f"[FD-EE-L4] Listening for 40-pair EIT frames on {port} @ {baud} baud -> {db_path}")

    with serial.Serial(port, baud, timeout=1.5) as ser:
        try:
            while True:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw.startswith("{"):
                    continue
                try:
                    pkt = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if "z_re" not in pkt or len(pkt["z_re"]) != 40:
                    print(f"[DEVICE] {pkt}")
                    continue

                z_obs = np.array(pkt["z_re"], dtype=np.float64)
                recip_pct = float(pkt["recip_pct"])
                valid = 1 if (pkt.get("i2c_ok", False) and recip_pct <= max_recip_pct) else 0

                # Warm-started Gauss-Newton sealed-core reconstruction (< 2 ms on CPU)
                sig_est = solve_sealed_core_gauss_newton(z_obs, sigma_init=sig_prev, lam_damp=1e-4, max_iter=10)
                if valid:
                    sig_prev = sig_est

                ms = sig_est * 1e3
                cur.execute(
                    "INSERT INTO eit_core_log (host_ts,frame_id,recip_pct,"
                    "s8_9_ms,s9_10_ms,s10_11_ms,s11_8_ms,s8_10_ms,s9_11_ms,valid) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (time.time(), pkt["frame"], recip_pct, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], valid),
                )
                conn.commit()
                tag = "LOCK" if valid else "RECIP_WARN"
                print(
                    f"[{tag:10s}] Frame #{pkt['frame']:4d} | Recip={recip_pct:5.2f}% | "
                    f"Sealed Core (mS): [{ms[0]:.2f}, {ms[1]:.2f}, {ms[2]:.2f}, {ms[3]:.2f}, {ms[4]:.2f}, {ms[5]:.2f}]"
                )
        except KeyboardInterrupt:
            print("\n[FD-EE-L4] Stopped local EIT reconstruction bridge.")
        finally:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FD-EE Layer 4: Sealed-Core Calderón EIT Verifier & Bridge")
    parser.add_argument("--mode", choices=["verify", "live"], default="verify")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--db", default="fd_ee_l4_eit.db")
    parser.add_argument("--max-recip", type=float, default=5.0)
    args = parser.parse_args()

    if args.mode == "verify":
        r = run_layer4_world_a_verification()
        print(
            f"VERIFIED [FD-EE-L4] | Howland gm={r['howland_gm_ma_v']:.2f}mA/V "
            f"(0.1% R_out={r['howland_rout_01pct_kohm']:.0f}kOhm) | "
            f"Contact Immunity={r['contact_immunity_err_ohm']:.2e}Ohm | "
            f"Lorentz Recip={r['lorentz_reciprocity_err_ohm']:.2e}Ohm | "
            f"Geselowitz Jac Err={r['geselowitz_jac_rel_err']:.2e} | "
            f"Sealed K4 Core Err: Clean={r['eit_clean_rel_err']:.2e}, Noisy={r['eit_noisy_rel_err_pct']:.2f}%"
        )
    else:
        run_live_eit_bridge(args.port, args.baud, args.db, args.max_recip)

