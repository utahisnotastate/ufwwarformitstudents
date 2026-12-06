# Lab Crystal-23 — Quartz VNA / Ring-Down / Mesh / NIST

**Firmware:** [`firmware/crystal23/`](../../firmware/crystal23/)  
**Host:** `src/crystal/apex_host.py --selftest`

## Stages

1. **CoreS3 BVD VNA** — Si5351A + AD8302 + ADS1115; 20 dB pi-pad ≤100 µW drive  
2. **RP2350 ring-down** — PIO burst → High-Z → DMA envelope → \(Q=-\pi f_s/\mathrm{slope}(\ln V)\)  
3. **Shielded enclosure + 4-node AtomS3 Fisher mesh**  
4. **NIST SP 800-22 / 800-90B** TRNG certification (`trng_nist.py`)

## Soft path

```bash
cd src/demos
python crystal_selftest.py
python nist_trng_selftest.py
cd ../crystal
uvicorn dashboard:app --host 127.0.0.1 --port 8023
```

## Doctrine

- Never drive quartz from raw Si5351 (+10 dBm) — mandatory attenuator  
- 3.3 V analog LDO; BAT54S ADC clamps on ring-down  
- Air-gapped: USB-CDC + SQLite + localhost FastAPI only  
