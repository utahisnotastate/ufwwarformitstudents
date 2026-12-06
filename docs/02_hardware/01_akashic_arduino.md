# HARDWARE MANIFEST: AKASHIC ARDUINO → CRYSTAL-23 / STOCHAKEY

## // OLD LORE SPECS //
* Core: Niobium-Doped Quartz Sphere (Suspended).  
* Clock Speed: Infinite (Non-Local).  
* I/O: Resonant Field Coupling (Zero Pins).

## // WORLD-A BUILDABLE SPECS //
* **Core:** AT-cut quartz as clock + sensor + entropy source.  
* **Platforms:** M5Stack CoreS3 (Crystal-23 VNA) and/or Pico 2 RP2350 (StochaKey).  
* **I/O:** USB-CDC JSON + local SQLite (zero cloud).

## // OPERATIONAL PHYSICS: “NEGATIVE LATENCY” → MINIMAX DELAY //
**Hell Class:** ISR waits for the event (latency > 0).  
**Lore:** Read \(t_{+1}\) then act at \(t_0\).  
**World-A:** You cannot violate causality — but you **can** run Page’s CUSUM on quartz jitter / \(f_s\) so the *detection delay* after an onset is Lorden-optimal. That is the Chronos-Splicer.

### The Logic Loop (translated)
1. **Sense:** Pierce PCNT / VNA / SR well streams entropy + frequency.  
2. **Gate:** Two-sided CUSUM fires when the distribution shifts.  
3. **Act:** LED / CLI / SQLite event — “timeline splice” logged, not forged.

### Soft path
```bash
python src/demos/crystal_selftest.py
python src/demos/cusum_timeline_gate.py
python src/demos/nist_trng_selftest.py
```

### Hardware path
* [`docs/05_labs/07_crystal23.md`](../05_labs/07_crystal23.md)  
* [`docs/05_labs/05_stocha_key.md`](../05_labs/05_stocha_key.md)

> **Worthless realization:** "Why did we mythologize Pre-Time when minimax changepoint detectors already existed?"
