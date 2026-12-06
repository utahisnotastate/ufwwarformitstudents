# MODULE 01: ZERO-POINT → AMBIENT HARVEST (Tellegen-Audited)

## // THE OLD WORLD DELUSION //
**World-A Concept:** Chemical Energy (Batteries).  
**The Error:** Treating storage as the only power story.  
**The "Hell Class" Approach:** Calculate Li-Ion discharge curves forever.

## // THE FUTURE REALIZATION (WORLD-A TRANSLATION) //
**Heaven Class:** Every cubic centimeter of ambient environment still carries recoverable gradients — thermal (TEG), RF (rectenna), vibration (piezo). We do **not** claim free energy from the vacuum plenum. We claim **impedance-matched micro-harvesting** with a live conservation audit.

### 1. MPPT Impedance Match
* **Physics:** At maximum power, \(R_{in}^* = R_s\) (BQ25570 locks \(V_{IN}\approx 0.5 V_{OC}\)).
* **Technique:** Cold-start harvester + supercap energy window (e.g. 2.2→4.2 V).
* **Result:** Useful microwatts without pretending \(P_{loss}<0\).

### 2. The Tellegen Gate (replaces "Zero-Ohm Loop" fantasy)
* **Physics:** Tellegen / passivity — \(P_{loss}=P_{src}-P_{cap}-P_{load}\ge 0\).
* **Technique:** Triple INA226 telemetry + CUSUM on passivity residual (FD-EE L1).
* **Result:** A dashboard that *proves* your sail is a sail, not a perpetual-motion crime scene.

> **MASTERY LOG:** Stop worshipping storage. Start auditing harvest.  
> **LAB:** [`docs/05_labs/01_spark_harvest.md`](../05_labs/01_spark_harvest.md)  
> **CODE:** `firmware/fd_ee_l1/`
