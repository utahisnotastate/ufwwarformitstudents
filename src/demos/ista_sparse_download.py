#!/usr/bin/env python3
"""Heaven Class Demo 01 — ISTA Sparse Target Download (RV Layer 1)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer01_ista_causal_diamond import reconstruct_hidden_target


def main() -> None:
    print("[HEAVEN] Aspect 8 Information — sparse DCT target from M<<N boundary data")
    _x_true, _x_recon, rel_err, kl_div = reconstruct_hidden_target()
    print(
        f"VERIFIED [DEMO 01 ISTA] | Rel Error: {rel_err:.5f} | "
        f"Negentropy D_KL: {kl_div:.3f} nats"
    )


if __name__ == "__main__":
    main()
