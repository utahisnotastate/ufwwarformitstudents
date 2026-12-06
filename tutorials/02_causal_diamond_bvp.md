# Tutorial 02 — Causal Diamond BVP

Bridge observer prior \(u(0)\) to target anchor \(u(T)\) with conserved Hamiltonian.

## Run

```bash
cd src/demos
python causal_diamond_bvp.py
```

## Math punchline

\[
\ddot u - \gamma^2 u = 0,\quad
u^*(t)=u_0\frac{\sinh(\gamma(T-t))}{\sinh(\gamma T)}+u_T\frac{\sinh(\gamma t)}{\sinh(\gamma T)},\quad
\frac{dH^*}{dt}=0.
\]

SymPy proves the ODE residual is zero; SciPy `solve_bvp` matches the closed form.

## Next

[03_crystal_selftest.md](03_crystal_selftest.md)
