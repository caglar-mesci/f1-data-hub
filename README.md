# F1 Data Hub

[![Live demo](https://img.shields.io/badge/Live-Demo-E10600?style=flat-square)](https://f1-data-caglarmesci.streamlit.app/)

Compare any two Formula 1 drivers lap by lap: lap times, sector splits, the gap between them, tyre stints and pit stops. Built with Streamlit on free, public F1 data.

Live: https://f1-data-caglarmesci.streamlit.app/

## Coverage

| Seasons | Sessions | Data | Source |
|---|---|---|---|
| 2023 – now | Practice, sprint, qualifying, race, testing | Lap and sector times, tyre stints, pit stops, team colours, driver headshots, track maps | [OpenF1](https://openf1.org) |
| 1996 – 2022 | Races | Lap times; pit stops from 2011 | [Jolpica-Ergast](https://github.com/jolpica/jolpica-f1) |

New races appear automatically. Nothing is stored in the repository: data is fetched on demand and cached (event lists for 1 hour, session laps for 6 hours, career stats and images for 24 hours or longer). Failed requests are never cached, so a temporary API error clears itself on the next visit.

## Features

- **Homepage:** the latest race's top 10 with a one-click link into its analysis, and a world champions list. Title counts update automatically once a season is complete, and each driver has a profile with live career totals.
- **Driver comparison:** large driver photos in team colours and a head-to-head table (result, best lap, average pace, best sectors, ideal lap, laps, pit stops).
- **Timing:** fastest lap per driver for the whole field, with headshots and gaps.
- **Pace:** lap-time history and lap-time distribution.
- **Sectors:** sector times by lap (2023 onwards).
- **Delta:** per-lap gap between the two drivers plus the cumulative gap.
- **Tyres:** stint timeline for the two drivers and for the whole field (2023 onwards).
- **Lap data:** every lap in the selected range.
- **Filters:** a lap range, plus a quick-laps filter that drops in/out laps and laps slower than 107% of the fastest.

## Project structure

- `app.py`: Streamlit UI only (homepage, dashboard, Plotly charts, styling).
- `data_loader.py`: all API access: OpenF1 and Jolpica-Ergast clients, per-host request pacing, retry with back-off on rate limits, caching.
- `utils.py`: lap filtering, KPIs, stint detection and time formatting.
- `.streamlit/config.toml`: theme.

## Run locally

Requires Python 3.10+.

```bash
git clone https://github.com/caglar-mesci/f1-data-hub.git
cd f1-data-hub
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

## Why not FastF1?

Earlier versions used FastF1. Its timing-data download now requires a paid F1 TV account, which made every session fail with "no data" on the deployed site. OpenF1 and Jolpica-Ergast are free and need no account.

## Disclaimer

F1 Data Hub is a non-commercial educational and hobby project. It is not affiliated with, endorsed by or associated with Formula 1, the FIA or any team. F1, FORMULA ONE and related marks are trademarks of Formula One Licensing B.V. Driver headshots and track maps © Formula 1; champion photos and circuit layout diagrams come from Wikimedia Commons (see Wikipedia for licences).

Built by [Çağlar Mesci](https://github.com/caglar-mesci).
