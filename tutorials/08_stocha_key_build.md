# Tutorial 08 — StochaKey Build (Optional Hardware)

Best coolness×buildability hardware lab (~$19 Pico 2 kit).

## Soft prerequisites

```bash
cd src/demos
python rpca_anomaly_split.py
python cusum_timeline_gate.py
python nist_trng_selftest.py
```

## Host verify (no board)

```bash
python firmware/fd_ee_l5/verify_and_bridge.py --mode verify
```

## Flash path

1. Install PlatformIO  
2. Open `firmware/fd_ee_l5/` (`platformio.ini` → `rpipico2`)  
3. Upload `src/main.cpp`  
4. `python verify_and_bridge.py --mode live`

Full BOM / wiring: [`docs/05_labs/05_stocha_key.md`](../docs/05_labs/05_stocha_key.md)

Welcome to Heaven Class copper.
