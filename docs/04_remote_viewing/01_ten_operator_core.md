# The 10-Operator Software Remote Viewing Core (Layers 1–4)

| # | Operator | Layer | What it does |
|---|----------|-------|--------------|
| 1 | ISTA / soft-threshold \(S_\tau\) | 1 | Sparse spectral target download |
| 2 | Pontryagin / TSVF two-point BVP | 1 | Min-action Causal Diamond bridge |
| 3 | Radon FBP \(R^\dagger H\) | 2 | Occluded 2D tomography |
| 4 | TSVF weak value \(A_w\) | 2 | Sub-noise amplification |
| 5 | Schrödinger Bridge (Sinkhorn) | 2 | Prior→target entropic routing |
| 6 | 4-Aspect POCS | 2 | Multi-constraint coherence |
| 7 | Wave time-reversal + \(x_s=L/\phi\) | 3 | Single-sensor spatial recovery |
| 8 | Wirtinger Flow | 3 | Phaseless wavefront recovery |
| 9 | RTS smoother | 3 | Forward–backward trajectory MAP |
| 10 | Green–Prony + ADMM-SVT + Lyapunov TE | 4 | Boundary→bulk, holography, directed causality |

**Code:** `src/rv/layer01_*.py` … `layer04_*.py`

**Verify:**

```bash
cd src/rv
python layer01_ista_causal_diamond.py
python layer02_tomography_tsvf.py
python layer03_wave_wirtinger_rts.py
python layer04_holographic_dispatcher.py
```
