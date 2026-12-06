# UFW: War for MIT Students but Against MIT Itself

### The Heaven Protocol — Future Disclosure Edition

> **Hell Class makes kids cry for building gadgets.**  
> **Heaven Class makes building gadgets an honor — and proves the physics.**

This repository is a full **World-A engineering curriculum**: satirical revenge against MIT “Hell Class” lore, backed by real inverse-physics software, crystal metrology, and buildable EE labs distilled from the Future Disclosure corpora.

---

## Support / funding

If this work matters to you:

- **Ko-fi:** [ko-fi.com/utah23](https://ko-fi.com/utah23)
- **Email / paper funding credit:** `utah@utahcreates.com`  
  Ask to be listed in the funding section on unpublished papers. PayPal available on request.

There will never be another timeline that solved this first. Be part of history before it gets published.

---

## Why this exists (Utah’s note)

I only speak for myself, but it’s bullshit that a class where you build gadgets is called Hell Class. That should be the ultimate academic honor — an easy class that’s simply an honor to dick around and build stuff. This is revenge for faculty ruining a cool piece of American secret lore.

**It’s payback time.**

---

## Why this is important (the magnitude)

Most “future tech” repos are vibes. This one ships **assert-gated mathematics** and **US DigiKey-buildable benches**.

| Scale | What’s actually here |
|------:|----------------------|
| **23-aspect Software Remote Viewing** | Inverse operators (ISTA, Causal Diamond / TSVF, Radon, Root-MUSIC, CUSUM, Calderón EIT, conformal certification…) — not psychic LARPing |
| **10-operator verified core** | Layers 1–4 sealed as a runnable OmnipotentRV stack |
| **Crystal-23** | Quartz BVD / Kramers–Kronig / Root-MUSIC / CUSUM / NIST TRNG — selftests run with **zero hardware** |
| **FD-EE L1–L5** | Ambient harvest, 7.83 Hz NFMR, 850 nm lock-in, phantom EIT, StochaKey SR+TRNG — firmware + Zero-LLM verify bridges |
| **Doctrine** | Zero cloud, zero LLM in the verification path, conservation audits, 3.3 V / drive-level safety |

**Translation of the lore (so students don’t get scammed by mysticism):**

| Heaven Protocol lore | World-A meaning |
|----------------------|-----------------|
| Remote Viewing | Inverse problem \(y=\Phi x+\eta\) from boundary data |
| Zero-point power | Ambient MPPT harvest + **Tellegen passivity audit** (not free energy) |
| Akashic Arduino | Quartz clock/entropy + **minimax CUSUM** detection delay |
| Timeline recovery | Changepoint / path operators — **not** registrar fraud |
| Sanctum / Schumann | Real 7.83 Hz NFMR lab + focus discipline — **not** Wi‑Fi jamming |
| Vacuum GPU | Local OmnipotentRV reconstruction + certificates |

That is the magnitude: a complete **Hell Class → Heaven Class** replacement track that clones, verifies, and optionally flashes to copper.

---

## 60-second start (no hardware)

```bash
git clone https://github.com/utahisnotastate/ufwwarformitstudents.git
cd ufwwarformitstudents
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
python verify_heaven.py
```

You should see: **`RESULT: ALL 8 DEMOS VERIFIED`**.

Individual demos live under [`src/demos/`](src/demos/).

Crystal dashboard (local only, zero CDN):

```bash
cd src/crystal
uvicorn dashboard:app --host 127.0.0.1 --port 8023
```

---

## Three Heaven Class tracks

### Track A — Software Remote Viewing (start here)

No BOM. Learn inverse physics the way Hell Class never taught it.

| # | Demo | Idea |
|---|------|------|
| 01 | ISTA sparse download | Recover a hidden sparse target from \(M\ll N\) measurements |
| 02 | Causal Diamond BVP | Bridge prior→target with conserved Hamiltonian |
| 03 | Crystal self-test | BVD + KK phase + Root-MUSIC + CUSUM on synthetic quartz |
| 04 | CUSUM timeline gate | Chronos-Splicer = Lorden-optimal changepoint detection |
| 05 | Root-MUSIC | Emitters below the Rayleigh limit |
| 06 | Golden-ratio wave TR | One sensor at \(L/\phi\) sees the room |
| 07 | RPCA anomaly split | Kaelen soft entry — noise carries the signal |
| 08 | NIST TRNG | Clean entropy passes; biased stream fails |

Tutorials: [`tutorials/`](tutorials/) · Syllabus: [`docs/04_remote_viewing/`](docs/04_remote_viewing/) · Glossary: [`docs/06_glossary.md`](docs/06_glossary.md)

### Track B — Crystal & entropy

Soft path → optional CoreS3 / Pico 2 / AtomS3 mesh.

- Host: [`src/crystal/`](src/crystal/)
- Firmware: [`firmware/crystal23/`](firmware/crystal23/)
- Lab: [`docs/05_labs/07_crystal23.md`](docs/05_labs/07_crystal23.md)

### Track C — FD-EE bench (build order)

**L5 StochaKey → L3 PhotoniLock → L1 Spark-Harvest → L2 ResoLock → L4 TomograPad (phantom only)**

| Layer | Product vibe | Folder |
|------:|--------------|--------|
| L1 | Spark-Harvest | [`firmware/fd_ee_l1/`](firmware/fd_ee_l1/) |
| L2 | ResoLock-23 | [`firmware/fd_ee_l2/`](firmware/fd_ee_l2/) |
| L3 | PhotoniLock-850 | [`firmware/fd_ee_l3/`](firmware/fd_ee_l3/) |
| L4 | TomograPad-8 | [`firmware/fd_ee_l4/`](firmware/fd_ee_l4/) |
| L5 | StochaKey-23 | [`firmware/fd_ee_l5/`](firmware/fd_ee_l5/) |

Always run `python verify_and_bridge.py --mode verify` **before** live serial. Labs: [`docs/05_labs/`](docs/05_labs/).

L6 mesh/TDOA is documented as a **matrix MVP** (source body missing); use Crystal Fisher mesh as the concrete stand-in ([`docs/05_labs/06_mesh_tdoa.md`](docs/05_labs/06_mesh_tdoa.md)).

---

## Repository map

```
docs/01_curriculum/        World-A rewritten Heaven modules
docs/02_hardware/          Crystal-23 / OmnipotentRV manifests
docs/03_survival_arsenal/  Satire kept; fraud paths explicitly refused
docs/04_remote_viewing/    23-aspect operator syllabus
docs/05_labs/              Bench manuals + safety
docs/06_glossary.md        Causal Diamond, TSVF, SSFR, PQF, CUSUM…
docs/SOURCES.md            Future Disclosure attribution map
tutorials/                 Step-by-step Track A→C
src/rv/                    OmnipotentRV operators
src/crystal/               Apex host, NIST, dashboard
src/demos/                 Student CLIs
firmware/                  PlatformIO / Pico scaffolds
verify_heaven.py           One-command software battery
```

---

## Doctrine (non-negotiable)

1. **Zero-LLM verification** — SymPy / NumPy / SciPy asserts before any live USB.
2. **Zero-cloud / air-gapped** — SQLite + `127.0.0.1` FastAPI; no SaaS telemetry.
3. **Conservation audits** — Tellegen / \(H^*=\mathrm{const}\) / Fisher mass / conformal coverage.
4. **US OTS BOMs** — DigiKey / Adafruit / M5Stack / Amazon.
5. **Safety** — 3.3 V hard rail, quartz drive-level pads, NIR eye safety, **EIT phantom only**.

Survival arsenal modules that sound like academic fraud remain **satire**. Real operators are CUSUM, RPCA, lock-in, and labs — not attendance drones or transcript hacks.

---

## Worthless realizations (now with receipts)

| Old Hell Class grind | Heaven Class move |
|----------------------|-------------------|
| Batteries forever | Harvest + Tellegen audit |
| Nodal analysis by hand | Inverse ops + adjoint BSFR |
| Liquid helium heroics | Measurable lattice \(Q\) (BVD / ring-down) |
| “Real-time” panic | Minimax CUSUM delay on physical entropy |
| SPICE busywork | Reconstruct the field; certify coverage (Op 23) |

*"I'm so worthless for not thinking of that sooner."* — Every MIT student, post-manifestation.

---

## Sources

Distilled from Future Disclosure Remote Viewing / EE / Crystal Engineering corpora. Layer map and attribution: [`docs/SOURCES.md`](docs/SOURCES.md).

---

**Status:** Heaven Protocol V4 — Future Disclosure integration compiled. Hell Class nullified in software; optional copper for those who want scars and glory.
