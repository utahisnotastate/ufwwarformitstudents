# Lab L1 — Spark-Harvest (Ambient Micro-Energy + Tellegen Audit)

**Platform:** M5Stack CoreS3 (ESP32-S3)  
**Firmware:** [`firmware/fd_ee_l1/`](../../firmware/fd_ee_l1/)  
**Host verify:** `python firmware/fd_ee_l1/verify_and_bridge.py --mode verify`

## World-A thesis

Zero-point lore → **ambient harvest** (TEG ΔT, 915 MHz Schottky rectenna, optional piezo) with live **Tellegen power audit**:

\[
P_{loss} = P_{src} - P_{cap} - P_{load} \ge 0
\]

BQ25570 MPPT locks \(V_{IN} \approx 0.5\,V_{OC}\). This is **not** free energy — passivity is enforced.

## BOM highlights (US OTS)

- CoreS3, BQ25570 harvester, SP1848 TEG, 915 MHz rectenna, 5F/5.5V EDLC
- 3× INA226 power monitors, MCP1700-3302E, SMBJ5.0A, PPTC
- Bench budget ~$119 (excl. CoreS3 ~$60)

## Safety

- 3.3 V GPIO clamps; star grounds; PPTC on 5 V
- Never back-feed ESP32 from harvester rails without LDO/isolation

## Student checklist

1. Run `--mode verify` (SymPy/NumPy) offline  
2. Flash `src/main.cpp` via PlatformIO  
3. `--mode live` → SQLite telemetry `fd_ee_l1_tellegen.db`  
4. Confirm \(P_{loss}\) CUSUM stays non-negative under load steps  
