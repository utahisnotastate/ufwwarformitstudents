#!/usr/bin/env python3
"""Heaven Class Demo 07 — RPCA background vs anomaly (Kaelen soft entry / RV Layer 16)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer16_dort_kk_rpca import verify_robust_pca_pcp


def main() -> None:
    print("[HEAVEN] Kaelen's Inversion soft entry — RPCA L+S=M (noise carries the signal)")
    pca_err, L_err, S_err, kkt_w = verify_robust_pca_pcp(seed=23)
    print(
        f"VERIFIED [DEMO 07 RPCA] | L Err: {L_err:.2e} | "
        f"S Err: {S_err:.2e} | "
        f"Classical PCA blowup: {pca_err:.2f} | "
        f"Dual ||W||_2={kkt_w:.3f}"
    )


if __name__ == "__main__":
    main()
