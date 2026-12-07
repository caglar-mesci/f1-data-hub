"""
data_loader.py
---------------
All data fetching for F1 Data Hub lives here, so app.py stays UI-only.

Data sources (both free, no account needed):
- OpenF1 (https://openf1.org), 2023 onwards: every session (practice,
  qualifying, sprint, race, testing) with lap times, sector times, tyre stints,
  pit stops and team colours.
- Jolpica-Ergast (https://api.jolpi.ca), 1996-2022: race lap times and pit
  stops (no sector or tyre data exists for these years).

FastF1 is no longer used: downloading its timing data now requires a paid
F1 TV account, which made every session load fail with "no data".
"""

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

OPENF1_URL = "https://api.openf1.org/v1"
JOLPICA_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_FIRST_YEAR = 2023
FIRST_LAP_DATA_YEAR = 1996
JOLPICA_FIRST_PIT_YEAR = 2011

# Used when a source has no team colours (Jolpica) or a team colour is missing.
FALLBACK_COLORS = [
    "#E10600", "#3671C6", "#27F4D2", "#FF8000", "#229971", "#FF87BC",
    "#64C4FF", "#B6BABD", "#52E252", "#6692FF", "#FFD12E", "#C92D4B",
]

_http = requests.Session()
_http.headers["User-Agent"] = "F1DataHub/2.0"


class DataSourceError(Exception):
    """Raised when an upstream API cannot be reached or keeps rate limiting."""


# Minimum spacing between requests to one host, below the public burst limits
# (OpenF1 ~3/s, Jolpica ~4/s). Shared by all sessions of the app process.
_MIN_INTERVAL = {"api.openf1.org": 0.4, "api.jolpi.ca": 0.3}
_last_call: Dict[str, float] = {}
_pace_lock = threading.Lock()


def _pace(url: str) -> None:
    host = url.split("/")[2]
    gap = _MIN_INTERVAL.get(host)
    if not gap:
        return
    with _pace_lock:
        wait = _last_call.get(host, 0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def _get_json(url: str, params: Optional[dict] = None, retries: int = 5, timeout: int = 25) -> Any:
    """GET a JSON endpoint, pacing requests per host and backing off exponentially on
    rate limits (honouring Retry-After). Returns None when the endpoint has no data (404).
    Raises DataSourceError once every attempt has failed."""
    last_error = "rate limited"
    for attempt in range(retries):
        _pace(url)
        try:
            resp = _http.get(url, params=params, timeout=timeout)
            if resp.status_code == 404:
                return None
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = "rate limited" if resp.status_code == 429 else f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                if attempt < retries - 1:
                    time.sleep(min(delay, 20))
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
            if attempt < retries - 1:
                time.sleep(min(2 ** attempt, 10))
    host = url.split("/")[2]
    raise DataSourceError(f"{host} is not responding right now ({last_error}). Please try again in a minute.")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Session data model
# ---------------------------------------------------------------------------

@dataclass
class SessionData:
    """A loaded session: one row per lap in `laps`, one row per driver in `drivers`.

    laps columns: Driver, LapNumber, LapTime, Sector1Time, Sector2Time,
    Sector3Time, Compound, TyreLife, PitIn, PitOut
    drivers index: Abbreviation; columns: FullName, TeamName, TeamColor, Position,
    HeadshotUrl (official F1 headshot from OpenF1, None for Jolpica seasons)
    """
    year: int
    event_name: str
    session_name: str
    source: str
    laps: pd.DataFrame
    drivers: pd.DataFrame
    has_sectors: bool = True
    has_tyres: bool = True
    notes: List[str] = field(default_factory=list)

    def driver_codes(self) -> List[str]:
        return list(self.drivers.index)

    def driver_laps(self, code: str) -> pd.DataFrame:
        return self.laps[self.laps["Driver"] == code].sort_values("LapNumber")

    def full_name(self, code: str) -> str:
        return str(self.drivers.at[code, "FullName"]) if code in self.drivers.index else code

    def team(self, code: str) -> str:
        return str(self.drivers.at[code, "TeamName"]) if code in self.drivers.index else ""

    def color(self, code: str) -> str:
        return str(self.drivers.at[code, "TeamColor"]) if code in self.drivers.index else "#888888"

    def headshot(self, code: str) -> Optional[str]:
        if code in self.drivers.index and "HeadshotUrl" in self.drivers.columns:
            url = self.drivers.at[code, "HeadshotUrl"]
            return url if isinstance(url, str) and url.startswith("https://") else None
        return None


# ---------------------------------------------------------------------------
# Seasons, events, sessions
# ---------------------------------------------------------------------------

def get_supported_years() -> List[int]:
    """Seasons with lap-level data, newest first."""
    return list(range(_now().year, FIRST_LAP_DATA_YEAR - 1, -1))


def source_for_year(year: int) -> str:
    return "OpenF1" if year >= OPENF1_FIRST_YEAR else "Jolpica-Ergast"


@st.cache_data(ttl=3600, show_spinner=False)
def get_events(year: int) -> Dict[str, Any]:
    """Return {event name: event key} for events that have already started."""
    now = _now()
    events: Dict[str, Any] = {}
    if year >= OPENF1_FIRST_YEAR:
        meetings = _get_json(f"{OPENF1_URL}/meetings", {"year": year}) or []
        meetings.sort(key=lambda m: m.get("date_start") or "")
        seen: Dict[str, int] = {}
        for m in meetings:
            start = _parse_dt(m.get("date_start"))
            if start is None or start > now:
                continue
            name = m.get("meeting_name") or m.get("meeting_official_name") or f"Meeting {m['meeting_key']}"
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:  # e.g. two pre-season tests in one year
                name = f"{name} {seen[name]}"
            events[name] = m["meeting_key"]
    else:
        data = _get_json(f"{JOLPICA_URL}/{year}.json", {"limit": 100}) or {}
        for race in data.get("MRData", {}).get("RaceTable", {}).get("Races", []):
            if _parse_dt(race.get("date")) and _parse_dt(race["date"]) <= now:
                events[race["raceName"]] = int(race["round"])
    return events


@st.cache_data(ttl=1800, show_spinner=False)
def get_sessions(year: int, event_key: Any) -> Dict[str, Any]:
    """Return {session name: session key} for sessions of an event that have finished."""
    if year < OPENF1_FIRST_YEAR:
        return {"Race": event_key}
    now = _now()
    sessions = _get_json(f"{OPENF1_URL}/sessions", {"meeting_key": event_key}) or []
    sessions.sort(key=lambda s: s.get("date_start") or "")
    result: Dict[str, Any] = {}
    for s in sessions:
        end = _parse_dt(s.get("date_end"))
        if s.get("is_cancelled") or end is None or end > now:
            continue
        result[s.get("session_name") or f"Session {s['session_key']}"] = s["session_key"]
    return result


# ---------------------------------------------------------------------------
# Session loading
# ---------------------------------------------------------------------------

def _seconds_to_td(series: pd.Series) -> pd.Series:
    return pd.to_timedelta(pd.to_numeric(series, errors="coerce"), unit="s")


def _load_openf1(year: int, event_name: str, session_name: str, session_key: int) -> SessionData:
    params = {"session_key": session_key}
    laps_raw = _get_json(f"{OPENF1_URL}/laps", params) or []
    drivers_raw = _get_json(f"{OPENF1_URL}/drivers", params) or []
    stints_raw = _get_json(f"{OPENF1_URL}/stints", params) or []
    pits_raw = _get_json(f"{OPENF1_URL}/pit", params) or []
    results_raw = _get_json(f"{OPENF1_URL}/session_result", params) or []

    if not laps_raw:
        raise DataSourceError("No lap data has been published for this session yet.")

    # Drivers
    positions = {r.get("driver_number"): r.get("position") for r in results_raw}
    drivers: Dict[int, Dict[str, Any]] = {}
    for i, d in enumerate(drivers_raw):
        num = d.get("driver_number")
        if num is None or num in drivers:
            continue
        colour = d.get("team_colour")
        drivers[num] = {
            "Abbreviation": d.get("name_acronym") or str(num),
            "FullName": (f"{d.get('first_name', '')} {d.get('last_name', '')}".strip()
                         or d.get("full_name") or str(num)),
            "TeamName": d.get("team_name") or "",
            "TeamColor": f"#{colour}" if colour else FALLBACK_COLORS[i % len(FALLBACK_COLORS)],
            "Position": positions.get(num),
            "HeadshotUrl": d.get("headshot_url"),
        }

    laps = pd.DataFrame(laps_raw)
    for num in laps["driver_number"].unique():
        if num not in drivers:
            drivers[num] = {"Abbreviation": str(num), "FullName": f"Car {num}", "TeamName": "",
                            "TeamColor": FALLBACK_COLORS[len(drivers) % len(FALLBACK_COLORS)], "Position": None,
                            "HeadshotUrl": None}

    laps["Driver"] = laps["driver_number"].map(lambda n: drivers[n]["Abbreviation"])
    laps["LapNumber"] = laps["lap_number"].astype(int)
    laps["LapTime"] = _seconds_to_td(laps.get("lap_duration"))
    laps["Sector1Time"] = _seconds_to_td(laps.get("duration_sector_1"))
    laps["Sector2Time"] = _seconds_to_td(laps.get("duration_sector_2"))
    laps["Sector3Time"] = _seconds_to_td(laps.get("duration_sector_3"))
    laps["PitOut"] = laps.get("is_pit_out_lap", False).fillna(False).astype(bool)

    # Tyres: map every lap to the stint it belongs to
    laps["Compound"] = None
    laps["TyreLife"] = pd.NA
    for st_ in stints_raw:
        num, start = st_.get("driver_number"), st_.get("lap_start")
        if num is None or start is None:
            continue
        end = st_.get("lap_end") or 10_000
        mask = (laps["driver_number"] == num) & laps["LapNumber"].between(start, end)
        compound = st_.get("compound")
        if compound and compound.upper() != "UNKNOWN":
            laps.loc[mask, "Compound"] = compound.upper()
        laps.loc[mask, "TyreLife"] = (st_.get("tyre_age_at_start") or 0) + laps.loc[mask, "LapNumber"] - start + 1

    # Pit stops: the lap on which a driver entered the pit lane
    pit_laps = {(p.get("driver_number"), p.get("lap_number")) for p in pits_raw}
    laps["PitIn"] = [(n, l) in pit_laps for n, l in zip(laps["driver_number"], laps["LapNumber"])]

    drivers_df = pd.DataFrame(drivers.values()).set_index("Abbreviation")
    drivers_df = drivers_df[~drivers_df.index.duplicated()]
    # Keep only drivers who actually set laps, ordered by result then name
    drivers_df = drivers_df[drivers_df.index.isin(laps["Driver"].unique())]
    drivers_df = drivers_df.sort_values(["Position", "FullName"], na_position="last")

    cols = ["Driver", "LapNumber", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
            "Compound", "TyreLife", "PitIn", "PitOut"]
    return SessionData(year, event_name, session_name, "OpenF1", laps[cols].copy(), drivers_df,
                       has_sectors=True, has_tyres=bool(stints_raw))


def _parse_lap_time(value: str) -> pd.Timedelta:
    try:
        parts = value.split(":")
        seconds = float(parts[-1]) + (int(parts[-2]) * 60 if len(parts) > 1 else 0)
        seconds += int(parts[-3]) * 3600 if len(parts) > 2 else 0
        return pd.Timedelta(seconds=seconds)
    except (ValueError, AttributeError, IndexError):
        return pd.NaT


def _load_jolpica(year: int, event_name: str, round_no: int) -> SessionData:
    base = f"{JOLPICA_URL}/{year}/{round_no}"
    results = _get_json(f"{base}/results.json", {"limit": 100}) or {}
    races = results.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    if not races:
        raise DataSourceError("No results have been published for this race.")

    drivers: Dict[str, Dict[str, Any]] = {}
    teams: List[str] = []
    for r in races[0].get("Results", []):
        d = r["Driver"]
        team = r.get("Constructor", {}).get("name", "")
        if team not in teams:
            teams.append(team)
        code = d.get("code") or d["familyName"][:3].upper()
        if any(v["Abbreviation"] == code for v in drivers.values()):
            code = d["driverId"][:3].upper() + d["driverId"][-1].upper()
        drivers[d["driverId"]] = {
            "Abbreviation": code,
            "FullName": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
            "TeamName": team,
            "TeamColor": FALLBACK_COLORS[teams.index(team) % len(FALLBACK_COLORS)],
            "Position": int(r["position"]) if str(r.get("position", "")).isdigit() else None,
            "HeadshotUrl": None,
        }

    # Lap times are paginated by timing row (about 1,000 rows per race)
    rows: List[Dict[str, Any]] = []
    offset, total = 0, 1
    while offset < total:
        page = _get_json(f"{base}/laps.json", {"limit": 100, "offset": offset}) or {}
        mr = page.get("MRData", {})
        total = int(mr.get("total", 0))
        for race in mr.get("RaceTable", {}).get("Races", []):
            for lap in race.get("Laps", []):
                for t in lap.get("Timings", []):
                    rows.append({"driverId": t["driverId"], "LapNumber": int(lap["number"]),
                                 "LapTime": _parse_lap_time(t.get("time"))})
        offset += 100

    if not rows:
        raise DataSourceError(f"Lap-by-lap timing is not available for the {year} {event_name}.")

    pits = _get_json(f"{base}/pitstops.json", {"limit": 100}) or {}
    pit_laps = set()
    for race in pits.get("MRData", {}).get("RaceTable", {}).get("Races", []):
        for p in race.get("PitStops", []):
            pit_laps.add((p["driverId"], int(p["lap"])))

    laps = pd.DataFrame(rows)
    laps = laps[laps["driverId"].isin(drivers)]
    laps["Driver"] = laps["driverId"].map(lambda i: drivers[i]["Abbreviation"])
    for col in ("Sector1Time", "Sector2Time", "Sector3Time"):
        laps[col] = pd.NaT
    laps["Compound"] = None
    laps["TyreLife"] = pd.NA
    laps["PitIn"] = [(d, l) in pit_laps for d, l in zip(laps["driverId"], laps["LapNumber"])]
    laps["PitOut"] = [(d, l - 1) in pit_laps for d, l in zip(laps["driverId"], laps["LapNumber"])]

    drivers_df = pd.DataFrame(drivers.values()).set_index("Abbreviation")
    drivers_df = drivers_df[drivers_df.index.isin(laps["Driver"].unique())]
    drivers_df = drivers_df.sort_values(["Position", "FullName"], na_position="last")

    cols = ["Driver", "LapNumber", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
            "Compound", "TyreLife", "PitIn", "PitOut"]
    notes = ["Sector times and tyre data are only available from 2023 onwards."]
    if year < JOLPICA_FIRST_PIT_YEAR:
        notes.append(f"Pit stop data is only available from {JOLPICA_FIRST_PIT_YEAR}, so pit stops show as 0.")
    return SessionData(year, event_name, "Race", "Jolpica-Ergast", laps[cols].reset_index(drop=True),
                       drivers_df, has_sectors=False, has_tyres=False, notes=notes)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _load_session_cached(year: int, event_name: str, session_name: str, session_key: Any) -> SessionData:
    # Only successful loads are cached: an exception here is never stored, so a
    # transient failure (rate limit, timeout) is retried on the next run.
    if year >= OPENF1_FIRST_YEAR:
        return _load_openf1(year, event_name, session_name, session_key)
    return _load_jolpica(year, event_name, session_key)


def load_session(year: int, event_name: str, session_name: str, session_key: Any) -> Tuple[Optional[SessionData], Optional[str]]:
    """Load a session. Returns (session, None) on success or (None, error message)."""
    try:
        return _load_session_cached(year, event_name, session_name, session_key), None
    except DataSourceError as exc:
        return None, str(exc)
    except Exception as exc:  # keep the UI alive whatever the upstream returns
        return None, f"Unexpected error while loading this session ({type(exc).__name__}: {exc})."


load_session.clear = _load_session_cached.clear  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Champion career stats (homepage)
# ---------------------------------------------------------------------------

def fetch_driver_career_stats(driver_id: str) -> Dict[str, int]:
    """Career races, wins, podiums and poles for one driver from Jolpica-Ergast.
    Cached for 24h when complete. Returns {} if the API is unavailable (not cached)."""
    try:
        return _career_stats_cached(driver_id)
    except DataSourceError:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def _career_stats_cached(driver_id: str) -> Dict[str, int]:
    def total(path: str) -> Optional[int]:
        data = _get_json(f"{JOLPICA_URL}/drivers/{driver_id}/{path}.json", {"limit": 1}, retries=3, timeout=10)
        try:
            return int(data["MRData"]["total"]) if data else None
        except (KeyError, ValueError, TypeError):
            return None

    stats: Dict[str, int] = {}
    races, p1, p2, p3, poles = (total("results"), total("results/1"), total("results/2"),
                                total("results/3"), total("qualifying/1"))
    if races:
        stats["races"] = races
    if p1 is not None and p2 is not None and p3 is not None:
        stats["wins"] = p1
        stats["podiums"] = p1 + p2 + p3
    if poles:  # qualifying data only exists from 2003; keep the stored figure otherwise
        stats["poles"] = poles
    return stats


def fetch_wikipedia_image(page_title: str) -> Optional[str]:
    """Thumbnail URL (Wikimedia Commons) of an English Wikipedia page, or None.
    A found or definitely-missing image is cached for a week; a failed request is not."""
    try:
        return _wikipedia_image_cached(page_title)
    except DataSourceError:
        return None


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def _wikipedia_image_cached(page_title: str) -> Optional[str]:
    data = _get_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_title}", retries=2, timeout=8)
    url = ((data or {}).get("thumbnail") or {}).get("source")
    return url if isinstance(url, str) and url.startswith("https://") else None


def _wiki_title(url: Optional[str]) -> Optional[str]:
    if url and "wikipedia.org/wiki/" in url:
        return url.split("/wiki/", 1)[1]
    return None


def get_event_info(year: int, event_name: str, event_key: Any) -> Dict[str, Any]:
    """See _event_info_cached; adds Wikipedia photos and returns {} on failure (not cached)."""
    try:
        info = dict(_event_info_cached(year, event_name, event_key))
    except DataSourceError:
        return {}
    race_title, circuit_title = _wiki_title(info.get("race_wiki_url")), _wiki_title(info.get("circuit_wiki_url"))
    info["race_photo"] = fetch_wikipedia_image(race_title) if race_title else None
    info["circuit_photo"] = fetch_wikipedia_image(circuit_title) if circuit_title else None
    return info


@st.cache_data(ttl=86400, show_spinner=False)
def _event_info_cached(year: int, event_name: str, event_key: Any) -> Dict[str, Any]:
    """Visuals and facts for the selected event, every value optional:
    official_name, circuit_name, location, country, date,
    track_image (circuit layout, OpenF1, 2023+), flag_image (OpenF1, 2023+),
    race_wiki_url, circuit_wiki_url (race_photo / circuit_photo are added by get_event_info).
    Raises DataSourceError so a failed lookup is never cached."""
    info: Dict[str, Any] = {}
    if year >= OPENF1_FIRST_YEAR:
        meeting = (_get_json(f"{OPENF1_URL}/meetings", {"meeting_key": event_key}, retries=2) or [{}])[0]
        info.update({
            "official_name": meeting.get("meeting_official_name"),
            "circuit_name": meeting.get("circuit_short_name"),
            "location": meeting.get("location"),
            "country": meeting.get("country_name"),
            "date": (meeting.get("date_start") or "")[:10] or None,
            "track_image": meeting.get("circuit_image"),
            "flag_image": meeting.get("country_flag"),
        })
    schedule = _get_json(f"{JOLPICA_URL}/{year}.json", {"limit": 100}, retries=2) or {}
    for race in schedule.get("MRData", {}).get("RaceTable", {}).get("Races", []):
        same_round = year < OPENF1_FIRST_YEAR and int(race["round"]) == event_key
        if same_round or race.get("raceName") == event_name:
            circuit = race.get("Circuit", {})
            loc = circuit.get("Location", {})
            info["date"] = race.get("date") or info.get("date")  # race day, not the first practice day
            if not info.get("circuit_name"):
                info["circuit_name"] = circuit.get("circuitName")
            if not info.get("location"):
                info["location"] = loc.get("locality")
            if not info.get("country"):
                info["country"] = loc.get("country")
            info["race_wiki_url"] = race.get("url")
            info["circuit_wiki_url"] = circuit.get("url")
            break
    for key in ("track_image", "flag_image"):
        if not (isinstance(info.get(key), str) and info[key].startswith("https://")):
            info[key] = None
    return info


# Titles up to this season are settled history and kept in app.py's CHAMPION_DATA;
# every completed season after it is looked up from Jolpica-Ergast.
LAST_HARDCODED_CHAMPIONSHIP = 2024


def get_recent_world_champions() -> Dict[int, Dict[str, str]]:
    """See _recent_champions_cached; {} when the API fails (not cached)."""
    try:
        return _recent_champions_cached()
    except DataSourceError:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def _recent_champions_cached() -> Dict[int, Dict[str, str]]:
    """World Drivers' Champions of completed seasons after LAST_HARDCODED_CHAMPIONSHIP:
    {season: {"driver_id", "name"}}. A season counts only once its final race has run,
    so a mid-season leader is never shown as champion. Cached 24h; {} on failure."""
    champions: Dict[int, Dict[str, str]] = {}
    today = _now()
    for year in range(LAST_HARDCODED_CHAMPIONSHIP + 1, today.year + 1):
        try:
            schedule = _get_json(f"{JOLPICA_URL}/{year}.json", {"limit": 100}, retries=3) or {}
            races = schedule.get("MRData", {}).get("RaceTable", {}).get("Races", [])
            if not races:
                continue
            last_race = max(races, key=lambda r: int(r["round"]))
            last_date = _parse_dt(last_race.get("date"))
            if last_date is None or last_date >= today:
                continue  # season still running
            standings = _get_json(f"{JOLPICA_URL}/{year}/driverstandings/1.json", retries=3) or {}
            lists = standings.get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
            if not lists or int(lists[0].get("round", 0)) < int(last_race["round"]):
                continue  # final classification not published yet
            driver = lists[0]["DriverStandings"][0]["Driver"]
            champions[year] = {"driver_id": driver["driverId"],
                               "name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()}
        except (KeyError, IndexError, ValueError, TypeError):
            continue  # malformed season data; DataSourceError propagates so nothing partial is cached
    return champions


def get_latest_race_result(top: int = 10) -> Dict[str, Any]:
    """See _latest_race_cached; {} on failure (not cached)."""
    try:
        return _latest_race_cached(top)
    except DataSourceError:
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def _latest_race_cached(top: int = 10) -> Dict[str, Any]:
    """The most recent completed Grand Prix (Jolpica-Ergast): {season, round, race_name, date,
    circuit, locality, country, results: [{position, code, name, team, time, points}]}.
    Falls back to the previous season's finale early in the year. {} on failure."""
    for path in ("current/last", f"{_now().year - 1}/last"):
        data = _get_json(f"{JOLPICA_URL}/{path}/results.json", {"limit": top}, retries=3) or {}
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races or not races[0].get("Results"):
            continue
        race = races[0]
        circuit = race.get("Circuit", {})
        results = []
        for r in race["Results"][:top]:
            d = r.get("Driver", {})
            time_txt = (r.get("Time") or {}).get("time") or r.get("status", "")
            results.append({
                "position": r.get("position"),
                "code": d.get("code") or d.get("familyName", "")[:3].upper(),
                "name": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
                "team": (r.get("Constructor") or {}).get("name", ""),
                "time": time_txt,
                "points": r.get("points"),
            })
        return {
            "season": race.get("season"), "round": race.get("round"), "race_name": race.get("raceName"),
            "date": race.get("date"), "circuit": circuit.get("circuitName"),
            "locality": circuit.get("Location", {}).get("locality"),
            "country": circuit.get("Location", {}).get("country"),
            "results": results,
        }
    return {}
