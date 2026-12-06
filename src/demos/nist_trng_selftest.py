#!/usr/bin/env python3
"""Heaven Class Demo 08 — NIST SP 800-22 / 800-90B crystal TRNG self-test."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from crystal.trng_nist import run_selftest


def main() -> None:
    print("[HEAVEN] Quartz entropy core — local NIST certify (clean pass / bias fail)")
    run_selftest()


if __name__ == "__main__":
    main()
