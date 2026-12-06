#!/usr/bin/env python3
"""Heaven Class Demo 03 — Crystal-23 Apex operator self-test."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from crystal.apex_host import run_selftest


def main() -> None:
    print("[HEAVEN] Crystal-23 — L16 KK unwrap / L9 Huber BVD / L6 Root-MUSIC / L10 CUSUM")
    run_selftest()


if __name__ == "__main__":
    main()
