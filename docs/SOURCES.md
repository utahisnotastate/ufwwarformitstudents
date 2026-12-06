# Sources — Future Disclosure Corpora

This repository **distills** (does not vendor wholesale) three World-A translation documents:

| File | Role in Heaven Protocol |
|------|-------------------------|
| `Future Disclosure _Remote Viewing via Software_.md` | 23-aspect OmnipotentRV operators (Layers 1–24) |
| `Future Disclosure Electrical Engineering.md` | FD-EE L1–L5 bench builds (L5 deduped; L6 matrix-only) |
| `Future Disclosure Crystal Engineering.md` | Crystal-23 Apex (BVD VNA, ring-down, mesh, NIST TRNG) |

Local author paths (not committed):

```
C:\Users\utahh\Documents\Future Disclosure\Remote Viewing\
```

## Software RV layer map (repo coverage)

| Layers | Theme | Repo module |
|--------|-------|-------------|
| 1 | ISTA + Causal Diamond BVP | `src/rv/layer01_ista_causal_diamond.py` |
| 2 | Radon / weak-value / Schrödinger Bridge / POCS | `src/rv/layer02_tomography_tsvf.py` |
| 3 | Wave TR + Wirtinger + RTS (`OmnipotentRVCore`) | `src/rv/layer03_wave_wirtinger_rts.py` |
| 4 | Green–Prony / ADMM-SVT / Transfer Entropy | `src/rv/layer04_holographic_dispatcher.py` |
| 5 | Graph harmonic / Inverse Jacobi / D-Optimal | `src/rv/layer05_manifold_active.py` |
| 6 | Root-MUSIC / Koopman / Fisher fusion | `src/rv/layer06_music_koopman_fisher.py` |
| 7 | Pauli tomography / Calderón EIT / Hodge | `src/rv/layer07_quantum_eit_hodge.py` |
| 8 | FastICA / Morozov / \(W_2\) / Split Conformal Op 23 | `src/rv/layer08_ica_ot_conformal.py` |
| 10 | NLOS + CUSUM + PDE-RKHS | `src/rv/layer10_nlos_cusum.py` |
| 16 | DORT / Kramers–Kronig / RPCA | `src/rv/layer16_dort_kk_rpca.py` |

## FD-EE map

| Layer | Product name | Firmware |
|-------|--------------|----------|
| L1 | Spark-Harvest 3X | `firmware/fd_ee_l1/` |
| L2 | ResoLock-23 | `firmware/fd_ee_l2/` |
| L3 | PhotoniLock-850 | `firmware/fd_ee_l3/` |
| L4 | TomograPad-8 | `firmware/fd_ee_l4/` |
| L5 | StochaKey-23 | `firmware/fd_ee_l5/` |
| L6 | Convergence III (matrix MVP) | See `docs/05_labs/06_mesh_tdoa.md` + crystal mesh |

## Crystal-23 artifacts

| Artifact | Path |
|----------|------|
| Apex host DSP | `src/crystal/apex_host.py` |
| NIST TRNG cert | `src/crystal/trng_nist.py` |
| Local dashboard | `src/crystal/dashboard.py` |
| CoreS3 firmware | `firmware/crystal23/src/main.cpp` |
| Ring-down PIO | `firmware/crystal23/ringdown/` |
| Enclosure SCAD | `firmware/crystal23/crystal23_enclosure.scad` |
| Fisher mesh | `firmware/crystal23/mesh/mesh_fisher_node.cpp` |
