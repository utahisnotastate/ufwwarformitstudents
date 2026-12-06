#!/usr/bin/env python3
"""Heaven Class Demo 05 — Root-MUSIC sub-Rayleigh super-resolution (RV Layer 6)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer06_music_koopman_fisher import OmnipotentRVLayer6


def main() -> None:
    print("[HEAVEN] Root-MUSIC — emitters below the Rayleigh diffraction limit")
    r = OmnipotentRVLayer6().run_layer6_audit()
    print(
        f"VERIFIED [DEMO 05 ROOT-MUSIC] | Freq Err: {r['music_subrayleigh_freq_err']:.2e} | "
        f"Null Res: {r['music_nullspace_res']:.2e} | "
        f"Rayleigh fraction: {r['music_rayleigh_fraction']:.2f}x"
    )


if __name__ == "__main__":
    main()
