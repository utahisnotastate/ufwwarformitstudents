#!/usr/bin/env python3
"""Heaven Class Demo 06 — Golden-ratio single-sensor wave time-reversal (RV Layer 3)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer03_wave_wirtinger_rts import (
    OmnipotentRVCore,
    verify_golden_ratio_wave_inversion,
)


def main() -> None:
    print("[HEAVEN] Phase-conjugate wave TR — single sensor at x_s = L/phi")
    wave_err = verify_golden_ratio_wave_inversion()
    # Full Layer 3 core (Wirtinger + RTS) — tolerances patched for modern SciPy
    r = OmnipotentRVCore().run_full_audit()
    print(
        f"VERIFIED [DEMO 06 WAVE TR] | Single-Sensor Rel Err: {wave_err:.2e} | "
        f"Wirtinger Phase Err: {r['wirtinger_phase_rel_err']:.2e} | "
        f"TSVF Negentropy: +{r['tsvf_mean_negentropy_nats']:.3f} nats"
    )


if __name__ == "__main__":
    main()
