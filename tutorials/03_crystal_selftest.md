# Tutorial 03 — Crystal-23 Apex Self-Test

No BOM. Exercises L16 / L9 / L6 / L10 on synthetic 10 MHz BVD data.

## Run

```bash
cd src/demos
python crystal_selftest.py
python nist_trng_selftest.py
```

## Operators exercised

| Op | Name | Gate |
|----|------|------|
| L16 | Kramers–Kronig phase unwrap | Signed phase from folded AD8302 |
| L9 | Huber-IRLS BVD fit | \(f_s\) error / \(Q\) relative error |
| L6 | Root-MUSIC | Sub-Rayleigh spurious modes |
| L10 | Page CUSUM | Detect \(f_s\) step at minimax delay |

## Optional UI

```bash
cd src/crystal
uvicorn dashboard:app --host 127.0.0.1 --port 8023
```

## Next

[04_cusum_timeline_gate.md](04_cusum_timeline_gate.md)
