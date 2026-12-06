# Lab L6 — Convergence III / Mesh TDOA (Matrix MVP)

**Status:** FD-EE Layer 6 **body was never emitted** in the source (L5 triplicated instead). Heaven Protocol does **not invent** a full EE-L6 BOM.

## Matrix MVP (from FD-EE master table)

- 4-node ESP-NOW / SX1262 sync timestamping
- Zero-cloud FastAPI / Mosquitto
- Huber-IRLS + conformal gating
- Fisher consensus multilateration

## Concrete stand-in already in-repo

Use **Crystal-23 Batch 3** 4-node ESP-NOW Fisher mesh:

- Firmware: [`firmware/crystal23/mesh/mesh_fisher_node.cpp`](../../firmware/crystal23/mesh/mesh_fisher_node.cpp)
- Math: RV Layer 6 `verify_decentralized_cell_fusion` in `src/rv/layer06_music_koopman_fisher.py`
- TDOA / NLOS stretch: `src/rv/layer10_nlos_cusum.py`

When a true FD-EE-L6 body appears, drop it under `firmware/fd_ee_l6/` and link here.
