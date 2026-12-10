# Drishti: AI air-quality pilot for Noida (Team Drishti, Sanrakshan'26)

Open `index.html` in any browser. It works offline and needs no server.

## What is in here
- `index.html`: the demo portal (forecast + backtest, source finder, alert desk replay, data checks, public view)
- `scripts/`: the full pipeline, in run order:
  `build_hourly.py` → `forecast.py` → `forecast2.py` → `severe2.py` → `dq.py` → `attrib.py` → `areas.py` → `geo_build.py` → `upwind.py` → `replay.py` → `export.py`
- `data/noida_hourly.parquet`: CPCB CAAQMS hourly data, 8 Noida stations, 2019–Dec 2026
- `data/units_geo.csv`: UPPCB OCMMS consent register (Noida + Greater Noida ROs), with sector-level locations
- `cv/drishti_dust_detection_colab.ipynb`: construction-dust detector (train on Colab GPU)

## Method in one paragraph
Daily PM2.5 per station is forecast 1–2 days ahead with gradient-boosted trees using past PM2.5, PM10, NO2, wind, temperature and humidity. Trained on 2019–2023, tested on Jan 2024–Dec 2026 (unseen). Baselines: copy-yesterday and day-of-year average. Uncertainty bands are calibrated on 2023 residuals. Source direction uses winter wind-direction excess over the city mean; upwind units come from the consent register. Weather-feed results use next-day measured weather as a stand-in for an IMD forecast, so they are an upper bound.

## Sources
CPCB CAAQMS data repository (airquality.cpcb.gov.in); UPPCB OCMMS (upocmms.nic.in); OpenStreetMap / Nominatim (© OpenStreetMap contributors, ODbL).
