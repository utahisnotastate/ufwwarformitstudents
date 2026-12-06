# Firmware Scaffolds

| Directory | Board | Lab |
|-----------|-------|-----|
| `crystal23/` | M5Stack CoreS3 (+ Pico2 ring-down, AtomS3 mesh) | Crystal-23 |
| `fd_ee_l1/` | CoreS3 | Spark-Harvest |
| `fd_ee_l2/` | CoreS3 | ResoLock |
| `fd_ee_l3/` | CoreS3 | PhotoniLock |
| `fd_ee_l4/` | CoreS3 | TomograPad (phantom only) |
| `fd_ee_l5/` | Pico 2 (RP2350) | StochaKey |

Always run the matching `verify_and_bridge.py --mode verify` (or crystal `apex_host.py --selftest`) **before** live serial.

See `docs/05_labs/` for BOM, wiring, and safety.
