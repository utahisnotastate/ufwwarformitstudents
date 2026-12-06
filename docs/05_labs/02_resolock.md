# Lab L2 — ResoLock-23 (7.83 Hz Schumann + NFMR)

**Platform:** CoreS3 reused  
**Firmware:** [`firmware/fd_ee_l2/`](../../firmware/fd_ee_l2/)  
**Host:** `python firmware/fd_ee_l2/verify_and_bridge.py --mode verify`

## World-A thesis

Scalar / Schumann lore → bifilar near-field magnetic resonance + exact **7.830 Hz** ULF PEMF. Body implements **DRV8833 H-bridge + TC4427A/IRLZ44N** ULF chopper (not Class-E — match the firmware, not the marketing matrix).

## BOM highlights

- AD9833 DDS, DRV8833, TC4427A + IRLZ44N, 2× INA128P, MCP6002
- Bifilar 22 AWG + 1 µF MKP, 9 V/3 A PSU
- Add-on ~$64

## Safety

- Thermal / flyback (SB560 / TVS); ADC input clamps
- Coil winding discipline; do not run unattended at high duty

## Sanctum link

See [`docs/03_survival_arsenal/04_sanctum_field.md`](../03_survival_arsenal/04_sanctum_field.md) — focus metaphor grounded in ULF / phase tracking, not RF jamming.
