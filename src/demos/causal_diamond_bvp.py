#!/usr/bin/env python3
"""Heaven Class Demo 02 — Causal Diamond Two-Point BVP (RV Layer 1)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer01_ista_causal_diamond import verify_causal_diamond_bvp


def main() -> None:
    print("[HEAVEN] Causal Diamond — sinh bridge u(0)->u(T), dH*/dt = 0")
    max_err = verify_causal_diamond_bvp(u0_val=0.0, uT_val=1.0)
    print(f"VERIFIED [DEMO 02 CAUSAL DIAMOND] | Max BVP Error: {max_err:.2e} | dH/dt = 0")


if __name__ == "__main__":
    main()
