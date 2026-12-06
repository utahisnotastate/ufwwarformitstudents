# Lab L4 — TomograPad-8 (Calderón EIT Phantom)

**Platform:** CoreS3  
**Firmware:** [`firmware/fd_ee_l4/`](../../firmware/fd_ee_l4/)  
**Host:** `python firmware/fd_ee_l4/verify_and_bridge.py --mode verify`

## World-A thesis

Holographic Press → 8-electrode **tetrapolar** EIT; Geselowitz Jacobian; Lorentz reciprocity self-audit. Software phantom first via `src/rv/layer07_quantum_eit_hodge.py` (`verify_calderon_inverse_conductivity`).

## BOM highlights

- AD9833, MCP23017, BSS138, 4× CD74HC4067, OPA2188 Howland (~330 µA pk), INA128P
- Acrylic/saline or resistor phantom
- Add-on ~$43

## SAFETY — NON-NEGOTIABLE

**Phantom only.** IEC 60601-1: do **not** attach electrodes to skin without medical-grade isolation. Heaven Class builds toys that see inside **sealed cores**, not people.
