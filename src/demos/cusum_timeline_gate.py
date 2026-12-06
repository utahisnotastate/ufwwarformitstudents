#!/usr/bin/env python3
"""Heaven Class Demo 04 — Page CUSUM / Chronos-Splicer changepoint gate (RV Layer 10)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from rv.layer10_nlos_cusum import OmnipotentRVLayer10


def main() -> None:
    print("[HEAVEN] Chronos-Splicer — martingale + Page CUSUM minimax onset detection")
    r = OmnipotentRVLayer10().run_layer10_audit()
    print(
        f"VERIFIED [DEMO 04 CUSUM] | Delay: {r['cusum_mean_delay']:.1f} "
        f"(Lorden {r['cusum_lorden_delay']:.1f}) | "
        f"FA={100 * r['cusum_false_alarm_rate']:.2f}% | "
        f"E0[M_n]={r['martingale_null_mean']:.4f}"
    )


if __name__ == "__main__":
    main()
