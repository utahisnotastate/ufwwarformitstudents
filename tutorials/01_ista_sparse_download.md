# Tutorial 01 — ISTA Sparse Target Download

**Hell Class:** Guess the hidden board from incomplete probes.  
**Heaven Class:** Compressed sensing + L1 ISTA.

## Run

```bash
cd src/demos
python ista_sparse_download.py
```

Expect `VERIFIED [DEMO 01 ISTA]` with relative error \(<0.08\) and \(D_{KL}>2.5\).

## What just happened

1. Sparse DCT coefficients = hidden “Aspect 8” target  
2. Random \(\Phi\) with \(M\ll N\) = censored boundary telemetry + PQF noise  
3. Adjoint \(A^T\) backprojection + soft-threshold = BSFR + SSFR  
4. KL vs uniform floor = negentropy gate  

## Next

[02_causal_diamond_bvp.md](02_causal_diamond_bvp.md)
