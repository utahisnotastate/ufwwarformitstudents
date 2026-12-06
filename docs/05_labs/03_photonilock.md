# Lab L3 — PhotoniLock-850 (NIR Lock-In)

**Platform:** CoreS3  
**Firmware:** [`firmware/fd_ee_l3/`](../../firmware/fd_ee_l3/)  
**Host:** `python firmware/fd_ee_l3/verify_and_bridge.py --mode verify`

## World-A thesis

“Censored light” / plasmonic lore → eye-safe **850 nm** TX + daylight-filtered PD TIA + **quadrature digital lock-in** (MSC coherence gate). Front-end op-amp in body: **MCP6022** (not OPA380).

## BOM highlights

- SFH 4545 LED, BPW34FA PD, MCP6022 (+ MCP6001), 2N2222A, copper foil baffle
- Add-on ~$19

## Safety

- IEC 62471 NIR eye safety — no staring into beam
- Star-ground the TIA; keep PD leads short

## Soft demo without optics

Use RV Layer 16 KK / RPCA demos and Layer 15 DOT language in Software RV source for the math of sub-noise optical recovery.
