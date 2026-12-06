# MODULE 02: UNIFIED FIELD → INVERSE / CAUSAL DIAMOND OPS

## // THE OLD WORLD DELUSION //
**World-A Concept:** Kirchhoff’s Laws (\(V=IR\)) and Maxwell as homework grind.  
**The Error:** Treating the circuit as the ontology instead of a sensing geometry.  
**The "Hell Class" Approach:** Nodal analysis of a 50-node mesh by hand.

## // THE FUTURE REALIZATION //
**Heaven Class:** Electricity / fields show up as **boundary telemetry**. The job is to recover the hidden interior / future / sparse target via inverse operators inside a **Causal Diamond**.

### The World-A Field Program
Instead of solving only for discrete \(V\) and \(I\), we solve

\[
y = \Phi x + \eta
\]

then reconstruct \(x^*\) with adjoint BSFR + proximal SSFR (ISTA), auditing

\[
D_{KL}(P\parallel Q) > 0,\qquad H^*=\mathrm{const}.
\]

### Implementation
* **Software:** `src/rv/layer01_ista_causal_diamond.py` — ISTA + sinh-bridge BVP.  
* **Field relax lore:** `src/vacuum_solver.py` still demos volumetric stress relaxation (optional TF).  
* **Runtime “Vacuum GPU”:** OmnipotentRV + local FastAPI dashboards — reconstruct probability structure, conformal-certify it.

> **LAB / TUTORIALS:** Track A (`tutorials/01_*.md`, `02_*.md`)  
> **GLOSSARY:** [`docs/06_glossary.md`](../06_glossary.md)
