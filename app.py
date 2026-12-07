"""
F1 Data Hub - Streamlit frontend.

Data comes from data_loader.py (OpenF1 for 2023+, Jolpica-Ergast for 1996-2022);
all charts are interactive Plotly figures.

Design: a timing-sheet look. Flat near-black surfaces, 1px rules, condensed
uppercase headings, monospaced timing figures, square corners, no emoji.
"""

import html
from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data_loader import (
    DataSourceError,
    SessionData,
    fetch_driver_career_stats,
    fetch_wikipedia_image,
    get_event_info,
    get_events,
    get_latest_race_result,
    get_recent_world_champions,
    get_sessions,
    get_supported_years,
    load_session,
    source_for_year,
)
from utils import (
    build_stints,
    compute_kpis,
    filter_by_lap_range,
    fmt_timedelta,
    format_dataframe_timedeltas,
    get_fastest_sectors,
    laps_for_pace,
    laps_for_strategy,
    td_series_to_seconds,
)

F1_RED = "#E10600"
GITHUB_URL = "https://github.com/caglar-mesci"

COMPOUND_COLORS = {
    "SOFT": "#DA291C",
    "MEDIUM": "#FFD12E",
    "HARD": "#F0F0EC",
    "INTERMEDIATE": "#43B02A",
    "WET": "#0067AD",
}

CHAMPION_DATA = {
    "Michael Schumacher": {
        "nat": "GER",
        "championships": 7,
        "championship_years": "1994, 1995, 2000, 2001, 2002, 2003, 2004",
        "teams": "Jordan, Benetton, Ferrari, Mercedes",
        "career_span": "1991 – 2006, 2010 – 2012",
        "races": 308,
        "wins": 91,
        "poles": 68,
        "podiums": 155,
        "bio": "Der Rekordweltmeister. The most dominant driver of his era, winning five consecutive titles with Ferrari (2000–2004). His 91 wins stood as the all-time record for over a decade."
    },
    "Lewis Hamilton": {
        "nat": "GBR",
        "championships": 7,
        "championship_years": "2008, 2014, 2015, 2017, 2018, 2019, 2020",
        "teams": "McLaren, Mercedes, Ferrari",
        "career_span": "2007 – present",
        "races": 391,
        "wins": 106,
        "poles": 118,
        "podiums": 207,
        "bio": "The most decorated driver in Formula 1 history. Hamilton holds records for the most wins (106), poles (118) and podiums (207). Tied Schumacher's 7-title record in 2020."
    },
    "Juan Manuel Fangio": {
        "nat": "ARG",
        "championships": 5,
        "championship_years": "1951, 1954, 1955, 1956, 1957",
        "teams": "Alfa Romeo, Maserati, Mercedes-Benz, Ferrari",
        "career_span": "1950 – 1958",
        "races": 58,
        "wins": 24,
        "poles": 29,
        "podiums": 35,
        "bio": "Widely considered the greatest racing driver of all time. Fangio won 5 championships with 4 different constructors — a feat unmatched to this day. His win rate of 47% remains extraordinary."
    },
    "Alain Prost": {
        "nat": "FRA",
        "championships": 4,
        "championship_years": "1985, 1986, 1989, 1993",
        "teams": "McLaren, Renault, Ferrari, Williams",
        "career_span": "1980 – 1991, 1993",
        "races": 202,
        "wins": 51,
        "poles": 33,
        "podiums": 106,
        "bio": "Known as 'The Professor' for his calculated, cerebral driving style. Prost and Senna's rivalry remains the most iconic in F1 history. He was the first driver to win 4 world titles."
    },
    "Sebastian Vettel": {
        "nat": "GER",
        "championships": 4,
        "championship_years": "2010, 2011, 2012, 2013",
        "teams": "BMW Sauber, Toro Rosso, Red Bull, Ferrari, Aston Martin",
        "career_span": "2007 – 2022",
        "races": 300,
        "wins": 53,
        "poles": 57,
        "podiums": 122,
        "bio": "The youngest world champion at the time (2010, age 23). Vettel dominated the 2011 season winning 11 races. After Red Bull, he had a celebrated spell at Ferrari before retiring in 2022."
    },
    "Max Verstappen": {
        "nat": "NED",
        "championships": 4,
        "championship_years": "2021, 2022, 2023, 2024",
        "teams": "Toro Rosso, Red Bull Racing",
        "career_span": "2015 – present",
        "races": 244,
        "wins": 71,
        "poles": 64,
        "podiums": 131,
        "bio": "The youngest driver to start an F1 race (17 years old in 2015) and the youngest race winner. Verstappen's dominance saw him shatter records, including 19 wins in a single season (2023) and 4 world titles."
    },
}

# English Wikipedia page titles used for the champion portraits.
WIKI_TITLES = {
    "Michael Schumacher": "Michael_Schumacher",
    "Lewis Hamilton": "Lewis_Hamilton",
    "Juan Manuel Fangio": "Juan_Manuel_Fangio",
    "Alain Prost": "Alain_Prost",
    "Sebastian Vettel": "Sebastian_Vettel",
    "Max Verstappen": "Max_Verstappen",
}

# Jolpica-Ergast driver ids used for the live career totals and recent titles.
ERGAST_IDS = {
    "Michael Schumacher": "michael_schumacher",
    "Lewis Hamilton": "hamilton",
    "Juan Manuel Fangio": "fangio",
    "Alain Prost": "prost",
    "Sebastian Vettel": "vettel",
    "Max Verstappen": "max_verstappen",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #0B0B0C; --surface: #121214; --surface-2: #18181B; --rule: #242427; --rule-strong: #34343A;
  --text: #EDEDED; --muted: #8E8E93; --faint: #5E5E63; --red: #E10600; --purple: #B26BFF;
  --cond: 'Barlow Condensed', 'Arial Narrow', sans-serif;
  --sans: 'IBM Plex Sans', 'Segoe UI', sans-serif;
  --mono: 'IBM Plex Mono', 'Consolas', monospace;
}
.stApp { background: var(--bg); }
.stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, input, textarea,
.stButton button p, .stTabs [role="tab"] p, [data-baseweb="select"] div, .stCaption, .stAlert p {
  font-family: var(--sans) !important;
}
[data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 3.4rem; max-width: 1240px; }  /* clear the Streamlit Cloud toolbar */
h1, h2, h3, h4 { font-family: var(--cond) !important; text-transform: uppercase; letter-spacing: .02em;
                 font-weight: 700 !important; }
section[data-testid="stSidebar"] { border-right: 1px solid var(--rule); background: #0E0E10; }
hr { border-color: var(--rule) !important; }

/* Buttons: square, flat */
.stButton button { border-radius: 2px; font-weight: 500; letter-spacing: .02em; }
.stButton button[kind="primary"] { background: var(--red); border-color: var(--red); }
.stButton button[kind="tertiary"] p { color: var(--muted); text-transform: uppercase; letter-spacing: .08em;
                                       font-size: .8rem; font-weight: 600; }
.stButton button[kind="tertiary"]:hover p { color: var(--text); }

/* Tabs: underline style */
.stTabs [role="tablist"] { gap: 1.6rem; border-bottom: 1px solid var(--rule); }
.stTabs [role="tab"] { padding: .5rem 0; }
.stTabs [role="tab"] p { text-transform: uppercase; letter-spacing: .08em; font-size: .82rem; font-weight: 600; }

/* Shared type */
.label { font-family: var(--mono); font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); }
.rule-title { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
              border-bottom: 1px solid var(--rule-strong); padding-bottom: .35rem; margin: 2.4rem 0 .2rem; }
.rule-title h2 { margin: 0; padding: 0; font-size: 1.7rem; }
.rule-title .label { text-align: right; }

/* Masthead */
.st-key-masthead { border-bottom: 1px solid var(--rule); padding-bottom: .35rem; margin-bottom: .6rem; }
.mast { display: flex; align-items: baseline; gap: .9rem; }
.mast-word { font-family: var(--cond); font-weight: 700; font-size: 1.55rem; letter-spacing: .04em; color: var(--text); }
.mast-word b { color: var(--red); }
.mast-sub { font-family: var(--mono); font-size: .72rem; color: var(--faint); letter-spacing: .1em; text-transform: uppercase; }

/* Homepage intro */
.intro h1 { font-size: 3.3rem !important; line-height: .98; margin: .5rem 0 .9rem; padding: 0; max-width: 12ch; }
.intro p { color: #BDBDC2; font-size: 1.02rem; line-height: 1.6; max-width: 46ch; }
.coverage { display: grid; grid-template-columns: max-content 1fr; gap: .45rem 1.4rem; margin: 1.6rem 0 0;
            border-top: 1px solid var(--rule); padding-top: 1rem; font-size: .92rem; }
.coverage dt { font-family: var(--mono); color: var(--text); font-size: .84rem; }
.coverage dd { margin: 0; color: var(--muted); }

/* Result / timing tables */
.sheet { width: 100%; border-collapse: collapse; font-size: .9rem; }
.sheet th { font-family: var(--mono); font-weight: 500; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase;
            color: var(--faint); text-align: left; padding: .35rem .5rem; border-bottom: 1px solid var(--rule-strong); }
.sheet td { padding: .42rem .5rem; border-bottom: 1px solid var(--rule); vertical-align: middle; }
.sheet td.num, .sheet th.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.sheet td.pos { font-family: var(--mono); color: var(--muted); width: 2.4rem; }
.sheet td.code { font-family: var(--cond); font-weight: 700; font-size: 1.05rem; letter-spacing: .04em; }
.sheet .teambar { display: inline-block; width: 3px; height: 1.05rem; vertical-align: -3px; margin-right: .55rem;
                  background: var(--team, #555); }
.sheet tr.sel td { background: var(--surface-2); }
.sheet tr.sel td.code { color: var(--text); }
.sheet .thumb { width: 30px; height: 30px; object-fit: cover !important; object-position: top !important;
                max-width: none !important; background: var(--team, #333); vertical-align: middle; }
.sheet .thumb-fallback { display: inline-block; width: 30px; height: 30px; background: var(--team, #333); vertical-align: middle; }
.sheet-wrap { overflow-x: auto; }
/* Streamlit draws grid borders on markdown tables; keep only the horizontal rules */
.sheet, .h2h { border: 0 !important; margin: 0 !important; }
.sheet th, .sheet td, .h2h th, .h2h td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important;
                                         background: transparent; }
.sheet tr, .h2h tr { background: transparent !important; }

.race-card { border: 1px solid var(--rule); background: var(--surface); padding: 1rem 1.1rem .4rem; }
.race-card h3 { font-size: 1.6rem; margin: .2rem 0 .1rem; padding: 0; }

/* Champions list */
.st-key-champ_head { border-bottom: 1px solid var(--rule-strong); }
[class*="st-key-champrow_"] { border-bottom: 1px solid var(--rule); padding: .55rem 0; }
.ch-rank { font-family: var(--mono); color: var(--faint); font-size: .95rem; }
.ch-photo { width: 64px; height: 64px; object-fit: cover !important; object-position: 50% 18% !important;
            max-width: none !important; display: block; filter: grayscale(.15); }
.ch-photo-fallback { width: 64px; height: 64px; background: var(--surface-2); display: flex; align-items: center;
                     justify-content: center; font-family: var(--cond); font-weight: 700; color: var(--muted); }
.ch-name { font-family: var(--cond); font-weight: 700; font-size: 1.35rem; text-transform: uppercase; letter-spacing: .02em; line-height: 1.05; }
.ch-sub { color: var(--muted); font-size: .8rem; margin-top: .15rem; }
.ch-titles { font-family: var(--mono); font-size: 2rem; font-weight: 600; line-height: 1; }
.ch-titles small { font-size: .7rem; color: var(--muted); letter-spacing: .1em; margin-left: .25rem; }
.ch-years { font-family: var(--mono); font-size: .8rem; color: #BDBDC2; line-height: 1.55; }
.ch-head { font-family: var(--mono); font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }

/* Champion profile dialog */
.prof { display: flex; gap: 1.3rem; align-items: flex-end; border-bottom: 1px solid var(--rule); padding-bottom: 1rem; }
.prof-photo { width: 150px; height: 180px; object-fit: cover !important; object-position: 50% 15% !important; max-width: none !important; }
.prof-name { font-family: var(--cond); font-weight: 700; font-size: 2.3rem; text-transform: uppercase; line-height: 1; margin: .2rem 0 .35rem; }
.prof-titles { font-family: var(--mono); color: var(--red); font-size: .9rem; letter-spacing: .06em; }
.figs { display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--rule); }
.fig { padding: .9rem 0 .8rem; }
.fig + .fig { border-left: 1px solid var(--rule); padding-left: 1rem; }
.fig-num { font-family: var(--mono); font-size: 1.8rem; font-weight: 500; line-height: 1.1; }
.prof-bio { color: #C8C8CC; line-height: 1.65; margin: 1rem 0; }
.facts { display: grid; grid-template-columns: max-content 1fr; gap: .4rem 1.4rem; font-size: .92rem; }
.facts dt { font-family: var(--mono); font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); padding-top: .2rem; }
.facts dd { margin: 0; }

/* Event header */
.event { display: grid; grid-template-columns: 1fr 260px; gap: 2rem; align-items: end;
         border-bottom: 1px solid var(--rule-strong); padding: .4rem 0 1rem; margin-bottom: 1.1rem; }
.event-title { display: flex; align-items: center; gap: .8rem; }
.event-title h1 { font-size: 2.9rem !important; line-height: 1; margin: .25rem 0; padding: 0; }
.event-flag { height: 1.5rem; width: auto; outline: 1px solid var(--rule-strong); }
.event-official { color: var(--muted); font-size: .85rem; margin-bottom: .6rem; }
.event-meta { display: flex; flex-wrap: wrap; gap: .2rem 1.4rem; }
.event-meta span { font-family: var(--mono); font-size: .78rem; color: #BDBDC2; }
.event-meta span b { color: var(--faint); font-weight: 400; margin-right: .4rem; }
.event-meta a { color: #BDBDC2 !important; text-decoration: none; border-bottom: 1px solid var(--red); }
.event-media { border: 1px solid var(--rule); background: var(--surface); height: 150px;
               display: flex; align-items: center; justify-content: center; padding: .6rem; }
.event-media img { max-width: 100%; max-height: 100%; object-fit: contain !important; }
.event-media.photo img { background: #EDEDED; padding: 4px; }
@media (max-width: 820px) { .event { grid-template-columns: 1fr; } .event-title h1 { font-size: 2.1rem !important; } }

/* Driver panels */
.drv { border: 1px solid var(--rule); background: var(--surface); }
.drv-photo { position: relative; height: 230px; background: var(--team); display: flex; align-items: flex-end;
             justify-content: center; overflow: hidden; }
.drv-photo img { height: 100%; width: auto; max-width: none !important; object-fit: contain !important; }
.drv-photo .drv-num { position: absolute; top: .5rem; left: .7rem; font-family: var(--cond); font-weight: 700;
                      font-size: 3.4rem; line-height: 1; color: rgba(0,0,0,.28); }
.drv-photo.fallback span { font-family: var(--cond); font-weight: 700; font-size: 6rem; color: rgba(0,0,0,.35);
                           align-self: center; }
.drv-meta { padding: .7rem .9rem .8rem; border-top: 3px solid var(--team); }
.drv-code { font-family: var(--cond); font-weight: 700; font-size: 2.2rem; line-height: .95; letter-spacing: .03em; }
.drv-name { font-size: 1rem; font-weight: 500; }
.drv-team { color: var(--muted); font-size: .82rem; font-family: var(--mono); margin-top: .15rem; }
.drv.right .drv-meta { text-align: right; }
.drv.right .drv-photo .drv-num { left: auto; right: .7rem; }

/* Head-to-head table */
.h2h { width: 100%; border-collapse: collapse; }
.h2h td, .h2h th { padding: .5rem .3rem; border-bottom: 1px solid var(--rule); }
.h2h th { font-family: var(--mono); font-weight: 400; font-size: .66rem; letter-spacing: .12em;
          text-transform: uppercase; color: var(--faint); text-align: center; white-space: nowrap; }
.h2h td { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: .98rem; color: var(--muted); width: 38%; }
.h2h td.l { text-align: left; }
.h2h td.r { text-align: right; }
.h2h td.win { color: var(--text); font-weight: 600; }
.h2h td.l.win { box-shadow: inset 3px 0 0 var(--red); padding-left: .6rem; }
.h2h td.r.win { box-shadow: inset -3px 0 0 var(--red); padding-right: .6rem; }
.h2h td.best { color: var(--purple); }
.h2h tr.head td { font-family: var(--cond); font-weight: 700; font-size: 1.3rem; color: var(--text); border-bottom: 1px solid var(--rule-strong); }
.h2h .sub { display: block; font-size: .66rem; color: var(--faint); font-weight: 400; }

/* Phones: keep the masthead and champion rows compact instead of stacking every column */
@media (max-width: 640px) {
  .mast-sub { display: none; }
  .st-key-masthead [data-testid="stHorizontalBlock"] { flex-direction: row !important; flex-wrap: wrap !important; gap: 0 1.2rem !important; }
  .st-key-masthead [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 0 0 auto !important; }
  .st-key-masthead [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) { flex: 1 0 100% !important; }
  .st-key-champ_head { display: none; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] { flex-direction: row !important; flex-wrap: wrap !important; gap: .5rem .9rem !important; align-items: center; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) { display: none; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) { flex: 0 0 64px !important; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) { flex: 1 1 0 !important; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) { flex: 0 0 auto !important; }
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(5),
  [class*="st-key-champrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(6) { flex: 1 0 100% !important; }
  [class*="st-key-champrow_"] .ch-years { padding: .1rem 0 .9rem; }
  .rule-title { flex-direction: column; align-items: flex-start; }
  .rule-title .label { text-align: left; }
  .intro h1 { font-size: 2.6rem !important; }
}

/* Footer */
.foot { border-top: 1px solid var(--rule); margin-top: 3rem; padding-top: 1rem; display: grid;
        grid-template-columns: max-content 1fr; gap: .4rem 2.5rem; font-size: .78rem; color: var(--faint); line-height: 1.6; }
.foot b { color: var(--muted); font-weight: 500; }
.foot a { color: var(--muted) !important; text-decoration: none; border-bottom: 1px solid var(--rule-strong); }
@media (max-width: 820px) { .foot { grid-template-columns: 1fr; } }
</style>
"""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def esc(value) -> str:
    """HTML-escape any (possibly API-derived) value for unsafe_allow_html blocks."""
    return html.escape(str(value), quote=True)


def safe_url(url) -> Optional[str]:
    """Only allow plain https image/link URLs into HTML."""
    return url if isinstance(url, str) and url.startswith("https://") else None


def headshot_variant(url: Optional[str], size: str) -> Optional[str]:
    """OpenF1 headshots point at the 93px '1col' rendition; F1's media server also serves
    '1col-retina' (186px) and '4col' (432px)."""
    url = safe_url(url)
    if url and "/1col/" in url:
        return url.replace("/1col/", f"/{size}/")
    return url


def fmt_date(value: Optional[str]) -> Optional[str]:
    try:
        return date.fromisoformat(str(value)[:10]).strftime("%d %b %Y").upper()
    except (ValueError, TypeError):
        return None


def goto(page: str) -> None:
    st.session_state.page = page


def render_masthead() -> None:
    with st.container(key="masthead"):
        c1, c2, c3 = st.columns([6, 1, 1.6], vertical_alignment="center")
        c1.markdown(
            f'<div class="mast"><span class="mast-word"><b>F1</b> DATA HUB</span>'
            f'<span class="mast-sub">Lap timing archive · 1996–{date.today().year}</span></div>',
            unsafe_allow_html=True,
        )
        c2.button("Home", type="tertiary", on_click=goto, args=("homepage",), key="nav_home")
        c3.button("Compare drivers", type="tertiary", on_click=goto, args=("explore",), key="nav_compare")


def render_footer() -> None:
    st.markdown(
        f'''<div class="foot">
          <div><b>F1 Data Hub</b><br>Built by Çağlar Mesci · <a href="{GITHUB_URL}" target="_blank">GitHub</a></div>
          <div>A non-commercial educational and hobby project. It is not affiliated with, endorsed by or associated
          with Formula 1, the FIA or any team. F1, FORMULA ONE and related marks are trademarks of Formula One
          Licensing B.V. Data from <a href="https://openf1.org" target="_blank">OpenF1</a> and
          <a href="https://github.com/jolpica/jolpica-f1" target="_blank">Jolpica-Ergast</a>. Driver headshots and
          track maps © Formula 1; champion photos and circuit layout diagrams from Wikimedia Commons
          (see Wikipedia for licences).</div>
        </div>''',
        unsafe_allow_html=True,
    )


def recent_champions() -> Dict[int, Dict[str, str]]:
    """Champions of completed seasons after the hard-coded baseline; {} on any failure."""
    try:
        return get_recent_world_champions() or {}
    except Exception:
        return {}


def champions_with_titles(recent: Dict[int, Dict[str, str]]) -> List[Tuple[str, Dict]]:
    """CHAMPION_DATA with title counts/years recomputed from the stored baseline plus recent
    seasons, sorted by title count (descending; ties keep the stored order)."""
    result = []
    for name, data in CHAMPION_DATA.items():
        d = dict(data)
        years = {int(y) for y in str(d["championship_years"]).replace(" ", "").split(",") if y.isdigit()}
        years |= {int(y) for y, c in recent.items() if c.get("driver_id") == ERGAST_IDS[name]}
        if years:
            d["championships"] = len(years)
            d["championship_years"] = ", ".join(str(y) for y in sorted(years))
        result.append((name, d))
    return sorted(result, key=lambda item: -item[1]["championships"])  # stable sort keeps tie order


def fmt_gap(seconds: float) -> str:
    return f"{seconds:+.3f} s"


def style_fig(fig: go.Figure, height: int = 420, y_title: Optional[str] = None,
              x_title: Optional[str] = None) -> go.Figure:
    """Shared flat styling for every Plotly chart."""
    grid = "#1F1F22"
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, Consolas, monospace", size=12, color="#A8A8AD"),
        margin=dict(l=8, r=8, t=36, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#141416", bordercolor="#34343A", font=dict(family="IBM Plex Mono", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(family="IBM Plex Sans", size=12, color="#EDEDED")),
    )
    fig.update_xaxes(gridcolor=grid, zeroline=False, showline=True, linecolor="#34343A", ticks="outside",
                     tickcolor="#34343A")
    fig.update_yaxes(gridcolor=grid, zeroline=False, showline=False)
    if y_title:
        fig.update_yaxes(title_text=y_title, title_font=dict(size=11))
    if x_title:
        fig.update_xaxes(title_text=x_title, title_font=dict(size=11))
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": "hover"})


def line_dash(idx: int, same_colour: bool) -> str:
    return "dash" if (idx == 1 and same_colour) else "solid"


def section(title: str, note: str = "") -> None:
    st.markdown(f'<div class="rule-title"><h2>{esc(title)}</h2><span class="label">{esc(note)}</span></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Homepage
# ---------------------------------------------------------------------------

@st.dialog("Driver profile", width="large")
def champion_dialog(name: str) -> None:
    d = dict(champions_with_titles(recent_champions()))[name]
    with st.spinner("Fetching career totals..."):
        live = fetch_driver_career_stats(ERGAST_IDS[name])
    for key in ("races", "wins", "podiums"):
        if live.get(key):
            d[key] = live[key]
    if live.get("poles"):
        # Ergast qualifying data only starts in 2003, so never go below the stored figure.
        d["poles"] = max(d["poles"], live["poles"])

    portrait = safe_url(fetch_wikipedia_image(WIKI_TITLES[name]))
    photo = f'<img class="prof-photo" src="{esc(portrait)}" alt="{esc(name)}">' if portrait else ""
    win_rate = d["wins"] / d["races"] * 100 if d["races"] else 0
    figs = "".join(f'<div class="fig"><div class="fig-num">{esc(v)}</div><div class="label">{l}</div></div>'
                   for l, v in (("Races", d["races"]), ("Wins", d["wins"]), ("Podiums", d["podiums"]),
                                ("Poles", d["poles"])))
    st.markdown(
        f"""
        <div class="prof">{photo}
          <div><div class="label">{esc(d['nat'])} · {esc(d['career_span'])}</div>
          <div class="prof-name">{esc(name)}</div>
          <div class="prof-titles">{esc(d['championships'])} × WORLD CHAMPION</div></div>
        </div>
        <div class="figs">{figs}</div>
        <p class="prof-bio">{esc(d['bio'])}</p>
        <dl class="facts">
          <dt>Titles</dt><dd class="mono">{esc(d['championship_years'])}</dd>
          <dt>Teams</dt><dd>{esc(d['teams'])}</dd>
          <dt>Win rate</dt><dd class="mono">{win_rate:.1f}%</dd>
        </dl>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Races, wins and podiums are synced from Jolpica-Ergast (cached for 24 hours)." if live else
               "Live career totals are unavailable right now; stored figures are shown.")


def open_race(season: int, race_name: str) -> None:
    """Jump to the dashboard with a race preselected."""
    st.session_state.sel_year = season
    st.session_state.sel_event = race_name
    st.session_state.sel_session = "Race"
    st.session_state.page = "explore"


def latest_race_html(race: Dict) -> str:
    rows = "".join(
        f'<tr><td class="pos">{esc(r["position"])}</td><td class="code">{esc(r["code"])}</td>'
        f'<td>{esc(r["name"])}<div class="muted" style="font-size:.76rem">{esc(r["team"])}</div></td>'
        f'<td class="num">{esc(r["time"])}</td><td class="num">{esc(r["points"])}</td></tr>'
        for r in race["results"]
    )
    meta = " · ".join(x for x in (f"Round {race.get('round')}" if race.get("round") else None,
                                  race.get("circuit"), fmt_date(race.get("date"))) if x)
    return (
        f'<div class="race-card"><div class="label">Latest race · {esc(race.get("season", ""))}</div>'
        f'<h3>{esc(race.get("race_name", ""))}</h3><div class="label" style="margin-bottom:.6rem">{esc(meta)}</div>'
        f'<div class="sheet-wrap"><table class="sheet"><tr><th>Pos</th><th></th><th>Driver</th>'
        f'<th class="num">Time</th><th class="num">Pts</th></tr>{rows}</table></div></div>'
    )


def render_homepage() -> None:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="intro">
              <div class="label">Lap-level data · 1996 – {date.today().year}</div>
              <h1>Compare any two drivers, lap by lap.</h1>
              <p>Pick a season, a Grand Prix and a session, then put two drivers side by side:
              lap times, sector splits, the gap between them, tyre stints and pit stops.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open the comparison", type="primary", on_click=goto, args=("explore",), key="cta_compare")
        st.markdown(
            """
            <dl class="coverage">
              <dt>2023 – now</dt><dd>Every session: practice, sprint, qualifying, race, testing.
              Lap and sector times, tyres, pit stops.</dd>
              <dt>1996 – 2022</dt><dd>Races: lap times, plus pit stops from 2011.</dd>
            </dl>
            """,
            unsafe_allow_html=True,
        )
    with right:
        try:
            race = get_latest_race_result()
        except Exception:
            race = {}
        if race.get("results"):
            st.markdown(latest_race_html(race), unsafe_allow_html=True)
            try:
                season = int(race["season"])
            except (KeyError, TypeError, ValueError):
                season = None
            if season:
                st.button(f"Analyse the {race['race_name']}", key="open_latest", width="stretch",
                          on_click=open_race, args=(season, race["race_name"]))

    # World champions
    recent = recent_champions()
    note = ""
    if recent:
        y = max(recent)
        note = f"Reigning champion: {recent[y]['name']} ({y})"
    section("World champions", note)

    with st.container(key="champ_head"):
        h = st.columns([0.45, 0.85, 2.6, 0.95, 3.0, 1.0], vertical_alignment="bottom")
        for col, text in zip(h, ["#", "", "Driver", "Titles", "Title years", ""]):
            col.markdown(f'<div class="ch-head">{text}</div>', unsafe_allow_html=True)

    champions = champions_with_titles(recent)
    rank, prev = 0, None
    for i, (name, d) in enumerate(champions, start=1):
        if d["championships"] != prev:  # equal title counts share a rank
            rank, prev = i, d["championships"]
        portrait = safe_url(fetch_wikipedia_image(WIKI_TITLES[name]))  # cached for a week
        photo = (f'<img class="ch-photo" src="{esc(portrait)}" alt="{esc(name)}" loading="lazy">' if portrait else
                 f'<div class="ch-photo-fallback">{esc(d["nat"])}</div>')
        with st.container(key=f"champrow_{ERGAST_IDS[name]}"):
            c = st.columns([0.45, 0.85, 2.6, 0.95, 3.0, 1.0], vertical_alignment="center")
            c[0].markdown(f'<div class="ch-rank">{rank:02d}</div>', unsafe_allow_html=True)
            c[1].markdown(photo, unsafe_allow_html=True)
            c[2].markdown(f'<div class="ch-name">{esc(name)}</div>'
                          f'<div class="ch-sub">{esc(d["nat"])} · {esc(d["teams"])}</div>', unsafe_allow_html=True)
            c[3].markdown(f'<div class="ch-titles">{d["championships"]}</div>', unsafe_allow_html=True)
            c[4].markdown(f'<div class="ch-years">{esc(d["championship_years"])}</div>', unsafe_allow_html=True)
            if c[5].button("Profile", key=f"champ_{ERGAST_IDS[name]}", width="stretch"):
                champion_dialog(name)


# ---------------------------------------------------------------------------
# Dashboard: sidebar
# ---------------------------------------------------------------------------

def keyed_select(label: str, options: List, key: str, default_index: int, **kwargs):
    """Selectbox whose value lives in session_state[key]; drops a stale value that is no
    longer among the options (e.g. after the season changes) instead of erroring."""
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    if key in st.session_state:
        return st.selectbox(label, options, key=key, **kwargs)
    return st.selectbox(label, options, index=default_index, key=key, **kwargs)


def render_sidebar() -> Optional[Tuple[int, str, object, str, object, bool]]:
    """Sidebar selectors. Returns (year, event, event key, session name, session key, quicklaps) or None."""
    with st.sidebar:
        st.markdown('<div class="label" style="margin:.2rem 0 .6rem">Session</div>', unsafe_allow_html=True)

        year = keyed_select("Season", get_supported_years(), "sel_year", 0)

        try:
            events = get_events(year)
        except DataSourceError as exc:
            st.error(f"Could not load the {year} calendar. {exc}")
            return None
        if not events:
            st.info(f"No {year} events have started yet. Pick an earlier season.")
            return None

        event_names = list(events)
        event = keyed_select("Grand Prix", event_names, "sel_event", len(event_names) - 1)

        try:
            sessions = get_sessions(year, events[event])
        except DataSourceError as exc:
            st.error(f"Could not load sessions for this event. {exc}")
            return None
        if not sessions:
            st.info("No session of this event has finished yet.")
            return None

        session_names = list(sessions)
        default = session_names.index("Race") if "Race" in session_names else len(session_names) - 1
        session_name = keyed_select("Session", session_names, "sel_session", default)

        st.divider()
        quicklaps = st.toggle("Quick laps only", value=True,
                              help="Ignore in/out laps and laps slower than 107% of the fastest "
                                   "(safety car, traffic) in pace and delta charts.")
        if source_for_year(year) == "OpenF1":
            st.caption("Source: [OpenF1](https://openf1.org). All sessions, sectors, tyres and pit stops.")
        else:
            st.caption("Source: [Jolpica-Ergast](https://github.com/jolpica/jolpica-f1). Race lap times "
                       "(pit stops from 2011); no sectors or tyres before 2023.")
    return year, event, events[event], session_name, sessions[session_name], quicklaps


# ---------------------------------------------------------------------------
# Dashboard: header, driver panels, head-to-head, timing tower
# ---------------------------------------------------------------------------

def event_header_html(year: int, event: str, session_name: str, source: str, info: Dict) -> str:
    flag = safe_url(info.get("flag_image"))
    flag_html = f'<img class="event-flag" src="{esc(flag)}" alt="">' if flag else ""
    official = info.get("official_name")
    official_html = (f'<div class="event-official">{esc(official)}</div>'
                     if official and str(official).strip().lower() != event.lower() else "")
    place = ", ".join(str(info[k]) for k in ("location", "country") if info.get(k))
    meta = [("Circuit", info.get("circuit_name")), ("Place", place or None),
            ("Date", fmt_date(info.get("date"))), ("Data", source)]
    meta_html = "".join(f"<span><b>{k}</b>{esc(v)}</span>" for k, v in meta if v)
    wiki = info.get("race_wiki_url") or ""
    wiki = safe_url(wiki) or (("https://" + wiki[len("http://"):]) if wiki.startswith("http://") else None)
    if wiki:
        meta_html += f'<span><a href="{esc(wiki)}" target="_blank">Wikipedia ↗</a></span>'
    media_html = ""
    for key, kind in (("track_image", "track"), ("race_photo", "photo"), ("circuit_photo", "photo")):
        url = safe_url(info.get(key))
        if url:
            media_html = (f'<div class="event-media {kind}"><img src="{esc(url)}" '
                          f'alt="{esc(info.get("circuit_name") or event)}" loading="lazy"></div>')
            break
    return (
        f'<div class="event"><div><div class="label">{esc(year)} · {esc(session_name)}</div>'
        f'<div class="event-title">{flag_html}<h1>{esc(event)}</h1></div>{official_html}'
        f'<div class="event-meta">{meta_html}</div></div>{media_html}</div>'
    )


def driver_position(session: SessionData, code: str) -> Optional[int]:
    if code in session.drivers.index:
        pos = session.drivers.at[code, "Position"]
        if pos is not None and not pd.isna(pos):
            return int(pos)
    return None


def driver_panel_html(session: SessionData, code: str, right: bool = False) -> str:
    color = esc(session.color(code))
    photo = headshot_variant(session.headshot(code), "4col")
    pos = driver_position(session, code)
    pos_html = f'<span class="drv-num">P{pos}</span>' if pos else ""
    if photo:
        photo_html = f'<div class="drv-photo">{pos_html}<img src="{esc(photo)}" alt="{esc(session.full_name(code))}"></div>'
    else:
        photo_html = f'<div class="drv-photo fallback">{pos_html}<span>{esc(code)}</span></div>'
    team = session.team(code) or "Unknown team"
    return (
        f'<div class="drv{" right" if right else ""}" style="--team:{color}">{photo_html}'
        f'<div class="drv-meta"><div class="drv-code">{esc(code)}</div>'
        f'<div class="drv-name">{esc(session.full_name(code))}</div>'
        f'<div class="drv-team">{esc(team)}</div></div></div>'
    )


def _cmp(a, b) -> Optional[int]:
    """1 if a is lower (better), 2 if b is, None if equal or missing."""
    if a is None or b is None or pd.isna(a) or pd.isna(b) or a == b:
        return None
    return 1 if a < b else 2


def h2h_html(session: SessionData, d1: str, d2: str, kpis: Dict, avg_n: Dict, sectors: Optional[Dict]) -> str:
    rows = []
    p1, p2 = driver_position(session, d1), driver_position(session, d2)
    if p1 or p2:
        rows.append(("Classified", f"P{p1}" if p1 else "—", f"P{p2}" if p2 else "—", _cmp(p1, p2), False, "", ""))
    k1, k2 = kpis[d1], kpis[d2]
    rows.append(("Best lap", fmt_timedelta(k1["best"]), fmt_timedelta(k2["best"]), _cmp(k1["best"], k2["best"]),
                 False, "", ""))
    rows.append(("Average pace", fmt_timedelta(k1["avg"]), fmt_timedelta(k2["avg"]), _cmp(k1["avg"], k2["avg"]),
                 False, f"{avg_n[d1]} laps", f"{avg_n[d2]} laps"))
    if sectors:
        for k, label in (("s1", "Sector 1"), ("s2", "Sector 2"), ("s3", "Sector 3")):
            a, b = sectors[d1]["raw"][k], sectors[d2]["raw"][k]
            rows.append((label, sectors[d1][k], sectors[d2][k], _cmp(a, b), True, "", ""))
        rows.append(("Ideal lap", sectors[d1]["ideal"], sectors[d2]["ideal"],
                     _cmp(sectors[d1].get("ideal_raw"), sectors[d2].get("ideal_raw")), False, "", ""))
    rows.append(("Laps", k1["laps"], k2["laps"], None, False, "", ""))
    rows.append(("Pit stops", k1["pits"], k2["pits"], None, False, "", ""))

    body = ""
    for label, v1, v2, win, purple, s1, s2 in rows:
        c1 = "l" + (" win" if win == 1 else "") + (" best" if purple and win == 1 else "")
        c2 = "r" + (" win" if win == 2 else "") + (" best" if purple and win == 2 else "")
        sub1 = f'<span class="sub">{esc(s1)}</span>' if s1 else ""
        sub2 = f'<span class="sub">{esc(s2)}</span>' if s2 else ""
        body += (f'<tr><td class="{c1}">{esc(v1)}{sub1}</td><th>{esc(label)}</th>'
                 f'<td class="{c2}">{esc(v2)}{sub2}</td></tr>')

    b1, b2 = k1["best"], k2["best"]
    gap = ""
    if pd.notna(b1) and pd.notna(b2) and b1 != b2:
        faster = d1 if b1 < b2 else d2
        gap = f"{faster} faster by {abs((b2 - b1).total_seconds()):.3f}s"
    head = (f'<tr class="head"><td class="l">{esc(d1)}</td><th>{esc(gap) or "Head to head"}</th>'
            f'<td class="r">{esc(d2)}</td></tr>')
    return f'<table class="h2h">{head}{body}</table>'


def timing_tower_html(session: SessionData, laps: pd.DataFrame, highlight: Tuple[str, str]) -> Optional[str]:
    valid = laps.dropna(subset=["LapTime"])
    if valid.empty:
        return None
    best = valid.groupby("Driver")["LapTime"].min().sort_values()
    counts = laps.groupby("Driver")["LapNumber"].nunique()
    leader = best.iloc[0]
    rows = ""
    for i, (code, t) in enumerate(best.items(), start=1):
        color = esc(session.color(code))
        shot = headshot_variant(session.headshot(code), "1col-retina")
        thumb = (f'<img class="thumb" src="{esc(shot)}" alt="" loading="lazy">' if shot
                 else '<span class="thumb-fallback"></span>')
        gap = "—" if i == 1 else f"+{(t - leader).total_seconds():.3f}"
        pos = driver_position(session, code)
        rows += (
            f'<tr class="{"sel" if code in highlight else ""}" style="--team:{color}">'
            f'<td class="pos">{i:02d}</td><td style="width:38px">{thumb}</td>'
            f'<td class="code"><span class="teambar"></span>{esc(code)}</td>'
            f'<td>{esc(session.full_name(code))}</td><td class="muted">{esc(session.team(code))}</td>'
            f'<td class="num">{esc(fmt_timedelta(t))}</td><td class="num muted">{gap}</td>'
            f'<td class="num muted">{int(counts.get(code, 0))}</td>'
            f'<td class="num muted">{f"P{pos}" if pos else "—"}</td></tr>'
        )
    return (
        '<div class="sheet-wrap"><table class="sheet"><tr><th>#</th><th></th><th>Driver</th><th></th>'
        '<th>Team</th><th class="num">Best lap</th><th class="num">Gap</th><th class="num">Laps</th>'
        f'<th class="num">Result</th></tr>{rows}</table></div>'
    )


def sector_bests(laps: pd.DataFrame) -> Dict[str, object]:
    """Fastest sectors as text plus raw values and the ideal lap."""
    res = dict(get_fastest_sectors(laps))
    raw = {}
    for col, k in (("Sector1Time", "s1"), ("Sector2Time", "s2"), ("Sector3Time", "s3")):
        vals = laps[col].dropna() if col in laps.columns else pd.Series(dtype="timedelta64[ns]")
        raw[k] = vals.min() if not vals.empty else pd.NaT
    res["raw"] = raw
    if all(pd.notna(v) for v in raw.values()):
        res["ideal_raw"] = sum(raw.values(), pd.Timedelta(0))
        res["ideal"] = fmt_timedelta(res["ideal_raw"])
    else:
        res["ideal_raw"], res["ideal"] = None, "N/A"
    return res


# ---------------------------------------------------------------------------
# Dashboard: charts
# ---------------------------------------------------------------------------

def lap_hover(series: pd.Series) -> List[str]:
    return [fmt_timedelta(v) for v in series]


def pace_chart(session: SessionData, data: List[Tuple[str, pd.DataFrame]], same_colour: bool) -> go.Figure:
    fig = go.Figure()
    for i, (code, laps) in enumerate(data):
        laps = laps.dropna(subset=["LapTime"])
        fig.add_trace(go.Scatter(
            x=laps["LapNumber"], y=td_series_to_seconds(laps["LapTime"]), name=code,
            mode="lines+markers",
            line=dict(color=session.color(code), width=2, dash=line_dash(i, same_colour)),
            marker=dict(size=4),
            customdata=lap_hover(laps["LapTime"]),
            hovertemplate=f"{code}  %{{customdata}}<extra></extra>",
        ))
    return style_fig(fig, x_title="LAP", y_title="LAP TIME (S)")


def distribution_chart(session: SessionData, data: List[Tuple[str, pd.DataFrame]]) -> go.Figure:
    fig = go.Figure()
    for code, laps in data:
        laps = laps.dropna(subset=["LapTime"])
        fig.add_trace(go.Box(
            y=td_series_to_seconds(laps["LapTime"]), name=code, boxpoints="all", jitter=0.4, pointpos=0,
            marker=dict(color=session.color(code), size=4, opacity=0.6),
            line=dict(color=session.color(code), width=1.5), fillcolor="rgba(255,255,255,0.03)",
            customdata=lap_hover(laps["LapTime"]),
            hovertemplate="%{customdata}<extra>" + code + "</extra>",
        ))
    style_fig(fig, height=400, y_title="LAP TIME (S)")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def sectors_chart(session: SessionData, data: List[Tuple[str, pd.DataFrame]], same_colour: bool) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=("SECTOR 1", "SECTOR 2", "SECTOR 3"),
                        horizontal_spacing=0.06)
    for c, col in enumerate(("Sector1Time", "Sector2Time", "Sector3Time"), start=1):
        for i, (code, laps) in enumerate(data):
            laps = laps.dropna(subset=[col])
            fig.add_trace(go.Scatter(
                x=laps["LapNumber"], y=td_series_to_seconds(laps[col]), name=code, legendgroup=code,
                showlegend=(c == 1), mode="lines+markers",
                line=dict(color=session.color(code), width=1.8, dash=line_dash(i, same_colour)),
                marker=dict(size=3),
                customdata=lap_hover(laps[col]),
                hovertemplate=f"{code}  %{{customdata}}<extra></extra>",
            ), row=1, col=c)
    style_fig(fig, height=380)
    fig.update_yaxes(title_text="SECONDS", title_font=dict(size=11), row=1, col=1)
    fig.update_xaxes(title_text="LAP", title_font=dict(size=11))
    fig.update_annotations(font=dict(size=12, color="#8E8E93", family="IBM Plex Mono"))
    return fig


def delta_chart(session: SessionData, d1: str, d2: str, merged: pd.DataFrame) -> go.Figure:
    delta = merged["delta_s"]
    colors = [session.color(d1) if v < 0 else session.color(d2) for v in delta]
    cumulative = delta.cumsum()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=merged["LapNumber"], y=delta, name="Lap delta", marker=dict(color=colors, opacity=0.9, line=dict(width=0)),
        customdata=list(zip(lap_hover(merged["LapTime_1"]), lap_hover(merged["LapTime_2"]))),
        hovertemplate=f"Δ %{{y:+.3f}}s  {d1} %{{customdata[0]}} · {d2} %{{customdata[1]}}<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=merged["LapNumber"], y=cumulative, name="Cumulative", mode="lines",
        line=dict(color="#EDEDED", width=1.6),
        hovertemplate="Cumulative %{y:+.3f}s<extra></extra>",
    ), secondary_y=True)
    # Align both zero lines so the bars and the cumulative line share a baseline.
    def span(s: pd.Series) -> Tuple[float, float]:
        lo, hi = float(min(s.min(), 0)), float(max(s.max(), 0))
        pad = (hi - lo) * 0.08 or 0.5
        return lo - pad, hi + pad
    (a_lo, a_hi), (b_lo, b_hi) = span(delta), span(cumulative)
    ratio = max(-a_lo / a_hi if a_hi else 1, -b_lo / b_hi if b_hi else 1)
    fig.add_hline(y=0, line=dict(color="#5E5E63", width=1))
    style_fig(fig, height=420, x_title="LAP")
    fig.update_yaxes(title_text=f"LAP DELTA (S) · + = {d1} SLOWER", range=[-a_hi * ratio, a_hi] if a_hi else None,
                     secondary_y=False)
    fig.update_yaxes(title_text="CUMULATIVE (S)", range=[-b_hi * ratio, b_hi] if b_hi else None,
                     secondary_y=True, showgrid=False, tickformat=".1f", nticks=6)
    return fig


def strategy_chart(rows: List[Tuple[str, List[Dict]]], max_lap: int) -> go.Figure:
    fig = go.Figure()
    seen = set()
    labels = [label for label, _ in rows]
    for label, stints in rows:
        for s in stints:
            comp = str(s["compound"]).upper()
            color = COMPOUND_COLORS.get(comp, "#8A8A8A")
            life = s.get("end_tyre_life")
            life_txt = f"{int(life)}" if life is not None and not pd.isna(life) else "?"
            fig.add_trace(go.Bar(
                y=[label], x=[s["length"]], base=[s["start_lap"] - 1], orientation="h",
                name=comp.title(), legendgroup=comp, showlegend=comp not in seen,
                marker=dict(color=color, line=dict(color="#0B0B0C", width=2)),
                text=f"{comp[0]} {s['length']}", textposition="inside", insidetextanchor="middle",
                textfont=dict(color="#FFFFFF" if comp == "WET" else "#111111", size=11, family="IBM Plex Mono"),
                hovertemplate=(f"<b>{label}</b> · {comp.title()}<br>Laps {s['start_lap']}–{s['end_lap']} "
                               f"({s['length']} laps)<br>Tyre age at end: {life_txt}<extra></extra>"),
            ))
            seen.add(comp)
    style_fig(fig, height=max(180, 30 * len(rows) + 100), x_title="LAP")
    fig.update_layout(barmode="overlay", hovermode="closest", bargap=0.35)
    fig.update_xaxes(range=[0, max_lap + 0.5])
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], gridcolor="rgba(0,0,0,0)",
                     tickfont=dict(family="Barlow Condensed", size=14, color="#EDEDED"))
    return fig


def stints_table(stints: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(stints)
    df.insert(0, "Stint", range(1, len(df) + 1))
    df = df.rename(columns={"compound": "Compound", "start_lap": "From lap", "end_lap": "To lap",
                            "length": "Laps", "start_tyre_life": "Tyre age start",
                            "end_tyre_life": "Tyre age end"})
    for col in ("Tyre age start", "Tyre age end"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def lap_table(session: SessionData, laps: pd.DataFrame) -> pd.DataFrame:
    cols = ["LapNumber", "LapTime"]
    if session.has_sectors:
        cols += ["Sector1Time", "Sector2Time", "Sector3Time"]
    if session.has_tyres:
        cols += ["Compound", "TyreLife"]
    cols += ["PitIn", "PitOut"]
    df = laps[[c for c in cols if c in laps.columns]].copy()
    if "TyreLife" in df.columns:
        df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="coerce").astype("Int64")
    df = format_dataframe_timedeltas(df)
    return df.rename(columns={"LapNumber": "Lap", "LapTime": "Lap time", "Sector1Time": "S1",
                              "Sector2Time": "S2", "Sector3Time": "S3", "TyreLife": "Tyre age",
                              "PitIn": "Pit in", "PitOut": "Pit out"})


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def render_dashboard(year: int, event: str, event_key, session_name: str, session_key, quicklaps: bool) -> None:
    source = source_for_year(year)
    try:
        info = get_event_info(year, event, event_key)
    except Exception:  # the header is decoration: never let it break the page
        info = {}
    st.markdown(event_header_html(year, event, session_name, source, info), unsafe_allow_html=True)

    with st.spinner(f"Loading {year} {event}, {session_name}..."):
        session, error = load_session(year, event, session_name, session_key)

    if session is None:
        st.error(f"This session could not be loaded. {error or ''}")
        st.caption("Try another session or event, or come back later if the data has not been published yet.")
        if st.button("Retry"):  # failures are never cached, so this re-fetches
            load_session.clear(year, event, session_name, session_key)
            st.rerun()
        return
    for note in session.notes:
        st.caption(note)

    codes = session.driver_codes()
    if len(codes) < 2:
        st.warning("This session has fewer than two drivers with lap data, so there is nothing to compare.")
        return

    label = lambda c: f"{c} · {session.full_name(c)}"  # noqa: E731
    min_lap = int(session.laps["LapNumber"].min())
    max_lap = int(session.laps["LapNumber"].max())

    c1, c2, c3 = st.columns([1, 1, 1.3])
    d1 = c1.selectbox("Driver 1", codes, index=0, format_func=label)
    d2 = c2.selectbox("Driver 2", codes, index=1, format_func=label)
    with c3:
        if max_lap > min_lap:
            lap_range = st.slider("Lap range", min_lap, max_lap, (min_lap, max_lap))
        else:
            lap_range = (min_lap, max_lap)
            st.caption(f"Only lap {min_lap} is available.")

    if d1 == d2:
        st.warning("Pick two different drivers to compare.")
        return

    same_colour = session.color(d1).lower() == session.color(d2).lower()
    pair = (d1, d2)
    range_laps = {c: filter_by_lap_range(session.driver_laps(c), lap_range) for c in pair}
    pace_laps = {c: laps_for_pace(session.driver_laps(c), quicklaps, lap_range) for c in pair}
    strat_laps = {c: laps_for_strategy(session.driver_laps(c), lap_range) for c in pair}

    kpis = {}
    for c in pair:
        k = compute_kpis(range_laps[c])  # pit stops and lap count need in/out laps
        k["avg"] = compute_kpis(pace_laps[c])["avg"] if not pace_laps[c].empty else pd.NaT
        kpis[c] = k
    avg_n = {c: int(pace_laps[c]["LapTime"].notna().sum()) for c in pair}
    sectors = {c: sector_bests(range_laps[c]) for c in pair} if session.has_sectors else None

    # Driver panels and head-to-head
    left, mid, right = st.columns([1, 1.25, 1], gap="medium")
    left.markdown(driver_panel_html(session, d1), unsafe_allow_html=True)
    mid.markdown(h2h_html(session, d1, d2, kpis, avg_n, sectors), unsafe_allow_html=True)
    right.markdown(driver_panel_html(session, d2, right=True), unsafe_allow_html=True)
    if same_colour:
        st.caption(f"Both drivers share a team colour, so {d2} is drawn with a dashed line in the charts.")
    st.write("")

    t_tower, t_pace, t_sec, t_delta, t_tyre, t_data = st.tabs(
        ["Timing", "Pace", "Sectors", "Delta", "Tyres", "Lap data"])
    duo = [(c, pace_laps[c]) for c in pair]
    has_pace = any(not l.dropna(subset=["LapTime"]).empty for _, l in duo)
    empty_msg = "No timed laps in this lap range" + (" after the quick-laps filter." if quicklaps else ".")

    with t_tower:
        tower = timing_tower_html(session, filter_by_lap_range(session.laps, lap_range), pair)
        if tower is None:
            st.info("No timed laps in this lap range.")
        else:
            st.caption("Fastest lap per driver in the selected lap range. Your two drivers are highlighted.")
            st.markdown(tower, unsafe_allow_html=True)

    with t_pace:
        if not has_pace:
            st.info(empty_msg)
        else:
            show_chart(pace_chart(session, duo, same_colour))
            st.markdown('<div class="label">Lap time distribution</div>', unsafe_allow_html=True)
            show_chart(distribution_chart(session, duo))

    with t_sec:
        if not session.has_sectors:
            st.info("Sector times are only available from 2023 onwards.")
        elif not has_pace:
            st.info(empty_msg)
        else:
            show_chart(sectors_chart(session, duo, same_colour))

    with t_delta:
        merged = pd.merge(
            pace_laps[d1][["LapNumber", "LapTime"]].dropna(),
            pace_laps[d2][["LapNumber", "LapTime"]].dropna(),
            on="LapNumber", suffixes=("_1", "_2"),
        )
        if merged.empty:
            st.info("No laps where both drivers set a time in this range. Try widening the lap range "
                    "or turning off the quick-laps filter.")
        else:
            merged["delta_s"] = td_series_to_seconds(merged["LapTime_1"]) - td_series_to_seconds(merged["LapTime_2"])
            show_chart(delta_chart(session, d1, d2, merged))
            total = merged["delta_s"].sum()
            st.caption(f"Bars: {d1}'s lap time minus {d2}'s on each lap both completed, coloured by the "
                       f"faster driver. Over {len(merged)} matched laps {d1} is {fmt_gap(total)} vs {d2}.")

    with t_tyre:
        if not session.has_tyres:
            st.info("Tyre data is only available from 2023 onwards.")
        else:
            stints = {c: build_stints(strat_laps[c]) for c in pair}
            if not any(stints.values()):
                st.info("No tyre compound data for these drivers in this lap range.")
            else:
                show_chart(strategy_chart([(c, stints[c]) for c in pair], lap_range[1]))
                cols = st.columns(2)
                for col, c in zip(cols, pair):
                    with col:
                        st.markdown(f'<div class="label">{esc(c)} · {esc(session.full_name(c))}</div>',
                                    unsafe_allow_html=True)
                        if stints[c]:
                            st.dataframe(stints_table(stints[c]), hide_index=True, width="stretch")
                        else:
                            st.caption("No stints in this range.")
            with st.expander("Whole field"):
                rows = [(c, build_stints(laps_for_strategy(session.driver_laps(c), lap_range))) for c in codes]
                rows = [r for r in rows if r[1]]
                if rows:
                    show_chart(strategy_chart(rows, lap_range[1]))
                else:
                    st.caption("No tyre data available.")

    with t_data:
        st.caption("Every lap in the selected range (quick-laps filter not applied).")
        cols = st.columns(2)
        for col, c in zip(cols, pair):
            with col:
                st.markdown(f'<div class="label">{esc(c)} · {esc(session.full_name(c))}</div>',
                            unsafe_allow_html=True)
                if range_laps[c].empty:
                    st.caption("No laps in this range.")
                else:
                    st.dataframe(lap_table(session, range_laps[c]), hide_index=True, width="stretch", height=420)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="F1 Data Hub", page_icon=":material/timer:", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    if "page" not in st.session_state:
        st.session_state.page = "homepage"

    render_masthead()
    if st.session_state.page == "homepage":
        render_homepage()
    else:
        selection = render_sidebar()
        if selection is None:
            st.info("Choose a season, Grand Prix and session in the sidebar.")
        else:
            render_dashboard(*selection)
    render_footer()


if __name__ == "__main__":
    main()
