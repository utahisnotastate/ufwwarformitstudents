# Lab L5 — StochaKey-23 (Stochastic Resonance + Quartz TRNG + CUSUM)

**Best first hardware lab.**  
**Platform:** Raspberry Pi Pico 2 (RP2350)  
**Firmware:** [`firmware/fd_ee_l5/`](../../firmware/fd_ee_l5/)  
**Host:** `python firmware/fd_ee_l5/verify_and_bridge.py --mode verify`

## World-A thesis

Kaelen’s Inversion → analog Schmitt double-well + optimal Kramers noise + quartz⊗thermal XOR jitter → Von Neumann whitening → Page CUSUM (“Psi-Lamp”).

## BOM highlights (~$19)

- Pico 2, MCP4922 DAC, MCP6022 + MCP6001, 74HCU04 + 4 MHz crystal, 74HC14, 74HC86, LEDs

## Soft path (no BOM)

```bash
cd src/demos
python rpca_anomaly_split.py      # noise carries structure
python cusum_timeline_gate.py     # Chronos-Splicer
python nist_trng_selftest.py      # entropy certify
```

## Safety

- Tie unused CMOS inputs; stay on 3.3 V; no mains coupling
