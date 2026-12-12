# Drishti: an air pollution action system for Noida (Team Drishti, Sanrakshan'26)

Open `index.html` in any browser. It works offline and needs no server.

## Screens in the demo
- **Inspection list**: real hotspots from Nov to Dec 2026 (when Noida had 8 working stations), the Red and Orange units within reach, and a ranked list for the inspector with reasons (category, consent status from the public register, position against the wind). Names are partly hidden in this public demo.
- **Camera check**: a public vision model (CLIPSeg, no training) marks smoke in each frame of stock video, says whether it is dark or white, and rates darkness on the Ringelmann scale.
- **Smog forecast**: next-day PM2.5 per station, trained on 2019 to 2023 and tested on 2024 to Dec 2026.
- **Sources**: which wind direction brings dirtier air to each station, and the units that lie that way.
- **Alert desk, Data checks, Public view**: replay of the November 2025 smog spell, automatic data checks, and the resident's view.

## What is in here
- `scripts/`: the pipeline. Original steps: `build_hourly.py` → `forecast.py` → `forecast2.py` → `severe2.py` → `dq.py` → `attrib.py` → `areas.py` → `geo_build.py` → `upwind.py` → `replay.py` → `export.py`. New steps: `hotspots.py` → `prep.py` (Noida outline, unit risk list) → `prep_portal.py` → `build_portal.py`.
- `camera/`: `run_cam.py` and `score.py` run the smoke model on a video; `stack.json` and `plant.json` are the readings shown in the demo.
- `data/`: CPCB hourly data, the consent register with sector-level locations, the Noida outline, and the bundle the portal reads.

## Method in brief
Forecasts use gradient-boosted trees on past PM2.5, PM10, NO2 and weather. Results that use next-day measured weather stand in for an IMD forecast, so they are a best case. Hotspots are hours when one station reads more than 80 µg/m³ above, and 1.6 times, the middle of the other stations for 3 or more hours. In calm wind the search covers units within 2 km; otherwise it covers units within 6 km upwind. Consent status comes from the public UPPCB register and must be verified before any action.

## Sources
CPCB CAAQMS data repository (airquality.cpcb.gov.in); UPPCB OCMMS (upocmms.nic.in); Noida boundary and sector locations from OpenStreetMap (© OpenStreetMap contributors, ODbL); camera demo on Pexels stock video; CLIPSeg (CIDAS/clipseg-rd64-refined).
