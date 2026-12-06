
import numpy as np
import sympy as sp


def project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {x >= 0, sum(x) = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[rho - 1] / float(rho)
    return np.maximum(v - theta, 0.0)


def project_density_matrix(rho_hat: np.ndarray) -> np.ndarray:
    """SSFR Idempotent Projection onto physical density matrices D_n."""
    H = 0.5 * (rho_hat + rho_hat.conj().T)
    evals, evecs = np.linalg.eigh(H)
    evals_proj = project_probability_simplex(evals)
    return (evecs * evals_proj[None, :]) @ evecs.conj().T


def partial_transpose_b(rho: np.ndarray) -> np.ndarray:
    """Partial transpose on subsystem B for a 2-qubit 4x4 density matrix."""
    return rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)


def verify_quantum_tomography_and_entanglement(p_true: float = 0.85, noise_std: float = 0.015, seed: int = 23):
    """
    1. Symbolic SymPy proofs of 16-operator Pauli orthogonality, exact Werner
       state eigenvalues, partial-transpose threshold p > 1/3, and Pauli inversion.
    2. Numerical noisy Pauli tomography + idempotent SSFR simplex projection +
       entanglement negativity and quantum mutual information audit.
    """
    I2 = sp.eye(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    paulis_sym = [I2, sx, sy, sz]
    basis_sym = [sp.kronecker_product(a, b) for a in paulis_sym for b in paulis_sym]

    # Verify exact Hilbert-Schmidt orthogonality Tr(E_i E_j) = 4 delta_ij
    for i in range(16):
        for j in range(i, 16):
            tr_val = sp.simplify((basis_sym[i] * basis_sym[j]).trace())
            assert tr_val == (4 if i == j else 0), f"Pauli orthogonality failed at ({i},{j})"

    # Exact symbolic Werner state and partial transpose eigenvalues
    p = sp.Symbol("p", real=True)
    phi_plus = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2)
    rho_W = sp.simplify(p * (phi_plus * phi_plus.H) + (1 - p) * sp.eye(4) / 4)

    # Verify exact Pauli inversion recovers rho_W identically
    rho_inv = sp.zeros(4, 4)
    for E in basis_sym:
        c_ab = sp.simplify((rho_W * E).trace())
        rho_inv += c_ab * E / 4
    assert sp.simplify(rho_inv - rho_W) == sp.zeros(4, 4)

    # Verify partial transpose eigenvalues and critical entanglement threshold p = 1/3
    rho_TB = sp.Matrix(
        [
            [rho_W[0, 0], rho_W[1, 0], rho_W[0, 2], rho_W[1, 2]],
            [rho_W[0, 1], rho_W[1, 1], rho_W[0, 3], rho_W[1, 3]],
            [rho_W[2, 0], rho_W[3, 0], rho_W[2, 2], rho_W[3, 2]],
            [rho_W[2, 1], rho_W[3, 1], rho_W[2, 3], rho_W[3, 3]],
        ]
    )
    eigs_TB = rho_TB.eigenvals()
    neg_eig = (1 - 3 * p) / 4
    pos_eig = (1 + p) / 4
    # SymPy may split algebraically-equal keys; accumulate multiplicities.
    neg_mult = pos_mult = 0
    for k, mult in eigs_TB.items():
        if sp.simplify(sp.expand(k - neg_eig)) == 0:
            neg_mult += int(mult)
        if sp.simplify(sp.expand(k - pos_eig)) == 0:
            pos_mult += int(mult)
    assert neg_mult == 1 and pos_mult == 3, (
        f"Partial-transpose spectrum mismatch: {eigs_TB} (neg={neg_mult}, pos={pos_mult})"
    )
    p_crit = sp.solve(sp.Eq((1 - 3 * p) / 4, 0), p)[0]
    assert p_crit == sp.Rational(1, 3)

    # Numerical Noisy Pauli Tomography + SSFR Physical Projection
    rng = np.random.default_rng(seed)
    paulis_np = [
        np.eye(2, dtype=np.complex128),
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    basis_np = [np.kron(a, b) for a in paulis_np for b in paulis_np]

    ket = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho_true = p_true * np.outer(ket, ket.conj()) + 0.25 * (1.0 - p_true) * np.eye(4)

    # Measure noisy Pauli correlators (keep c_00 = Tr(rho) = 1 exact)
    corrs = np.array([np.real(np.trace(rho_true @ E)) for E in basis_np])
    noisy_corrs = corrs.copy()
    noisy_corrs[1:] += rng.normal(0.0, noise_std, size=15)

    rho_lin = sum(c * E for c, E in zip(noisy_corrs, basis_np)) / 4.0
    rho_phys = project_density_matrix(rho_lin)

    # Assert SSFR idempotence: P_D(P_D(rho_lin)) == P_D(rho_lin)
    idem_err = float(np.linalg.norm(project_density_matrix(rho_phys) - rho_phys, ord="fro"))
    assert idem_err < 1e-14, f"Density simplex projection not idempotent: {idem_err:.2e}"

    # Verify physical constraints: unit trace & positive semidefinite
    assert abs(float(np.real(np.trace(rho_phys))) - 1.0) < 1e-14
    assert float(np.min(np.linalg.eigvalsh(rho_phys))) >= -1e-14

    frob_err = float(np.linalg.norm(rho_phys - rho_true, ord="fro"))
    assert frob_err < 0.06, f"Quantum tomography error too high: {frob_err:.4f}"

    # Compute Peres-Horodecki Negativity & Quantum Mutual Information I(A:B)
    eigs_pt = np.linalg.eigvalsh(partial_transpose_b(rho_phys))
    negativity = float(0.5 * (np.sum(np.abs(eigs_pt)) - 1.0))
    negativity_exact = (3.0 * p_true - 1.0) / 4.0
    assert negativity > 0.35 and abs(negativity - negativity_exact) < 0.03

    def vn_entropy(mat: np.ndarray) -> float:
        ev = np.linalg.eigvalsh(mat)
        ev = ev[ev > 1e-15]
        return float(-np.sum(ev * np.log(ev)))

    rho_A = np.trace(rho_phys.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_B = np.trace(rho_phys.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    qmi = vn_entropy(rho_A) + vn_entropy(rho_B) - vn_entropy(rho_phys)
    assert qmi > 0.70, f"Quantum mutual information too low: {qmi:.4f}"
    return frob_err, negativity, qmi


def verify_calderon_inverse_conductivity():
    """
    1. Symbolic SymPy proof of the Zero-Energy Hellmann-Feynman Envelope Theorem
       for the Dirichlet-to-Neumann boundary map on a sealed interior node.
    2. Numerical nonlinear Gauss-Newton reconstruction of all 14 conductivities
       (8 boundary leads + 6 completely sealed K_4 interior edges) strictly from
       exterior boundary voltage-current pairs.
    """
    s1, s2, g0, g2, h0, h2 = sp.symbols("s1 s2 g0 g2 h0 h2", positive=True)
    u1 = (s1 * g0 + s2 * g2) / (s1 + s2)
    v1 = (s1 * h0 + s2 * h2) / (s1 + s2)
    power = (s1 * s2 / (s1 + s2)) * (h0 - h2) * (g0 - g2)

    assert sp.simplify(sp.diff(power, s1) - (h0 - v1) * (g0 - u1)) == 0
    assert sp.simplify(sp.diff(power, s2) - (v1 - h2) * (u1 - g2)) == 0

    # Sealed 12-node network: 8 exterior boundary nodes (0..7), 4 interior K_4 nodes (8..11)
    n_B, n_I = 8, 4
    n_V = n_B + n_I
    edges = [
        # 8 boundary leads
        (0, 8), (1, 8), (2, 9), (3, 9), (4, 10), (5, 10), (6, 11), (7, 11),
        # 6 completely sealed interior K_4 core edges
        (8, 9), (9, 10), (10, 11), (11, 8), (8, 10), (9, 11),
    ]
    n_E = len(edges)
    triu_i, triu_j = np.triu_indices(n_B, k=1)  # 28 independent off-diagonal DtN pairs

    sigma_true = np.array(
        [1.2, 1.8, 0.9, 2.1, 1.5, 1.1, 2.4, 0.8, 1.7, 0.7, 2.3, 1.3, 0.95, 1.95],
        dtype=np.float64,
    )

    def dtn_and_jacobian(sig: np.ndarray):
        L = np.zeros((n_V, n_V), dtype=np.float64)
        for (i, j), s in zip(edges, sig):
            L[i, i] += s
            L[j, j] += s
            L[i, j] -= s
            L[j, i] -= s
        L_BB = L[:n_B, :n_B]
        L_BI = L[:n_B, n_B:]
        L_IB = L[n_B:, :n_B]
        L_II = L[n_B:, n_B:]

        U_I = -np.linalg.solve(L_II, L_IB)
        U = np.vstack((np.eye(n_B), U_I))  # Columns are harmonic potentials u^(a)
        Lambda = L_BB + L_BI @ U_I

        # Exact Hellmann-Feynman Envelope Jacobian: d(Lambda_ab)/d(sig_e) = (u_i^a - u_j^a)(u_i^b - u_j^b)
        J = np.zeros((len(triu_i), n_E), dtype=np.float64)
        for e_idx, (i, j) in enumerate(edges):
            du = U[i, :] - U[j, :]
            J[:, e_idx] = du[triu_i] * du[triu_j]
        return Lambda[triu_i, triu_j], J

    obs_vec, _ = dtn_and_jacobian(sigma_true)

    # Cross-check exact Envelope Jacobian against central finite differences
    sig_chk = np.ones(n_E, dtype=np.float64)
    _, J_ana = dtn_and_jacobian(sig_chk)
    eps_fd = 1e-6
    J_fd = np.zeros_like(J_ana)
    for k in range(n_E):
        dp = sig_chk.copy()
        dm = sig_chk.copy()
        dp[k] += eps_fd
        dm[k] -= eps_fd
        J_fd[:, k] = (dtn_and_jacobian(dp)[0] - dtn_and_jacobian(dm)[0]) / (2.0 * eps_fd)
    jac_err = float(np.max(np.abs(J_ana - J_fd)))
    assert jac_err < 1e-8, f"Envelope Jacobian mismatch vs FD: {jac_err:.2e}"

    # Nonlinear Gauss-Newton Inversion from uniform blind initial guess sigma = 1
    sig_est = np.ones(n_E, dtype=np.float64)
    for _ in range(30):
        pred, J = dtn_and_jacobian(sig_est)
        res = pred - obs_vec
        if np.linalg.norm(res) < 1e-13:
            break
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        alpha = 1.0
        while np.any(sig_est + alpha * step <= 0.05):
            alpha *= 0.5
        while alpha > 1e-6:
            cand = sig_est + alpha * step
            if np.linalg.norm(dtn_and_jacobian(cand)[0] - obs_vec) < np.linalg.norm(res):
                sig_est = cand
                break
            alpha *= 0.5

    max_err_all = float(np.max(np.abs(sig_est - sigma_true)))
    max_err_interior = float(np.max(np.abs(sig_est[8:] - sigma_true[8:])))
    assert max_err_all < 1e-11 and max_err_interior < 1e-11, (
        f"Calderon interior conductivity error too high: {max_err_interior:.2e}"
    )
    return jac_err, max_err_interior


def verify_hodge_topological_void_rv(seed: int = 23):
    """
    1. Symbolic SymPy verification of B1*B2 = 0 and Betti-1 void detection
       (beta_1 = 0 for filled square vs. beta_1 = 1 for hollow square).
    2. Numerical 4x4 triangulated annulus (16V, 32E, 16T, hidden center void):
       verifies SSFR Hodge projectors, Pythagorean energy conservation, and
       exact localization of the 4 edges framing the unseen interior void.
    """
    # Symbolic 4-vertex filled square (edges: (0,1),(0,2),(1,2),(1,3),(2,3); tris: (0,1,2),(1,2,3))
    B1_sym = sp.Matrix(
        [
            [-1, -1, 0, 0, 0],
            [1, 0, -1, -1, 0],
            [0, 1, 1, 0, -1],
            [0, 0, 0, 1, 1],
        ]
    )
    B2_sym = sp.Matrix(
        [
            [1, 0],
            [-1, 0],
            [1, 1],
            [0, -1],
            [0, 1],
        ]
    )
    assert B1_sym * B2_sym == sp.zeros(4, 2), "Symbolic boundary-of-boundary B1*B2 != 0"
    L1_filled = B1_sym.T * B1_sym + B2_sym * B2_sym.T
    assert L1_filled.rank() == 5  # beta_1 = 5 - 5 = 0 (no void)

    # Remove diagonal & triangles -> 4-edge hollow square has beta_1 = 4 - 3 = 1
    B1_hollow = B1_sym[:, [0, 1, 3, 4]]
    L1_hollow = B1_hollow.T * B1_hollow
    assert (4 - L1_hollow.rank()) == 1

    # Numerical 4x4 Annulus Complex with unseen central void at square (1,1)
    n = 4
    n_V = n * n
    edges_set = set()
    triangles = []
    for r in range(n - 1):
        for c in range(n - 1):
            v00 = r * n + c
            v01 = r * n + (c + 1)
            v10 = (r + 1) * n + c
            v11 = (r + 1) * n + (c + 1)
            edges_set.update([(v00, v01), (v00, v10), (v01, v11), (v10, v11)])
            if not (r == 1 and c == 1):  # Leave center square empty (hidden void!)
                edges_set.add((v01, v10))
                triangles.append((v00, v01, v10))
                triangles.append((v01, v10, v11))

    edges = sorted(edges_set)
    edge_idx = {e: k for k, e in enumerate(edges)}
    n_E, n_T = len(edges), len(triangles)
    assert (n_V, n_E, n_T) == (16, 32, 16)

    B1 = np.zeros((n_V, n_E), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        B1[u, k] = -1.0
        B1[v, k] = 1.0

    B2 = np.zeros((n_E, n_T), dtype=np.float64)
    for t_idx, (i, j, k) in enumerate(triangles):
        B2[edge_idx[(i, j)], t_idx] = 1.0
        B2[edge_idx[(j, k)], t_idx] = 1.0
        B2[edge_idx[(i, k)], t_idx] = -1.0

    assert np.max(np.abs(B1 @ B2)) == 0.0, "Numerical B1 @ B2 != 0"
    L1 = B1.T @ B1 + B2 @ B2.T
    evals_L1, evecs_L1 = np.linalg.eigh(L1)
    betti_1 = int(np.sum(evals_L1 < 1e-10))
    assert betti_1 == 1, f"Expected Betti_1 = 1 void, got {betti_1}"

    # Construct Exact SSFR Orthogonal Hodge Projectors
    P_grad = np.linalg.pinv(B1) @ B1
    P_curl = B2 @ np.linalg.pinv(B2)
    P_harm = np.eye(n_E) - P_grad - P_curl

    for P in (P_grad, P_curl, P_harm):
        assert np.linalg.norm(P @ P - P, ord="fro") < 1e-12
    assert np.linalg.norm(P_grad @ P_curl, ord="fro") < 1e-12
    assert np.linalg.norm(L1 @ P_harm, ord="fro") < 1e-12

    # Inject mixed gradient + curl + void-wrapping flow and recover components
    rng = np.random.default_rng(seed)
    f_grad_true = B1.T @ rng.normal(size=n_V)
    f_curl_true = B2 @ rng.normal(size=n_T)
    f_harm_true = 2.5 * evecs_L1[:, 0]
    f_total = f_grad_true + f_curl_true + f_harm_true

    fg, fc, fh = P_grad @ f_total, P_curl @ f_total, P_harm @ f_total
    split_err = float(
        max(
            np.linalg.norm(fg - f_grad_true),
            np.linalg.norm(fc - f_curl_true),
            np.linalg.norm(fh - f_harm_true),
        )
    )
    pyth_err = float(abs(np.dot(f_total, f_total) - (np.dot(fg, fg) + np.dot(fc, fc) + np.dot(fh, fh))))
    assert split_err < 1e-12 and pyth_err < 1e-11

    # Verify peak harmonic edge magnitudes pinpoint the exact 4 edges framing the hidden void
    top4_edges = {edges[i] for i in np.argsort(np.abs(fh))[-4:]}
    void_boundary = {(5, 6), (5, 9), (6, 10), (9, 10)}
    assert top4_edges == void_boundary, f"Void localization mismatch: {top4_edges}"
    return betti_1, split_err, pyth_err


class OmnipotentRVLayer7:
    """Layer 7 Zero-LLM Audit Runner: Quantum Tomography, Calderón EIT & Hodge Topology."""

    def run_layer7_audit(self) -> dict:
        qt_err, neg, qmi = verify_quantum_tomography_and_entanglement()
        jac_err, eit_err = verify_calderon_inverse_conductivity()
        betti_1, hodge_err, pyth_err = verify_hodge_topological_void_rv()
        return {
            "quantum_tomography_frob_err": qt_err,
            "entanglement_negativity": neg,
            "quantum_mutual_info_nats": qmi,
            "calderon_envelope_jac_err": jac_err,
            "calderon_sealed_interior_err": eit_err,
            "hodge_betti_1_voids": betti_1,
            "hodge_split_err": hodge_err,
            "hodge_pythagorean_err": pyth_err,
            "zeo_gate_status": "ALL_19_OPERATORS_VERIFIED",
        }


if __name__ == "__main__":
    r = OmnipotentRVLayer7().run_layer7_audit()
    print(
        f"VERIFIED | Quantum Tomography Err: {r['quantum_tomography_frob_err']:.4f} "
        f"(Negativity={r['entanglement_negativity']:.3f}, QMI={r['quantum_mutual_info_nats']:.3f} nats) | "
        f"Calderon Sealed-Core Err: {r['calderon_sealed_interior_err']:.2e} "
        f"(Envelope Jac Err: {r['calderon_envelope_jac_err']:.2e}) | "
        f"Hodge Void Betti_1={r['hodge_betti_1_voids']} "
        f"(Split Err: {r['hodge_split_err']:.2e}, Energy Cons: {r['hodge_pythagorean_err']:.2e})"
    )

