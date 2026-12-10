"""ABBA Almere dashboard. See README.md and TECHNIEK.md for operation and methods."""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from pandas.api.types import is_datetime64_any_dtype
from plotly.subplots import make_subplots
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from zoneinfo import ZoneInfo
from security import api_url, MAX_PAGES
from rain_analysis import aggregate, lag_correlations, analysis_inflow, regression_indicators

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
st.set_page_config(page_title="ABBA Almere", page_icon="💧", layout="wide")

APP_VERSION = "2026.18"
DEFAULT_PUMP_NAME = "Achillesstraat"
EU_TZ = ZoneInfo("Europe/Amsterdam")
LIZARD_BASE = "https://flevoland.lizard.net/api/v4"
RASTER_UUID_PRECIP = "730d6675-35dd-4a35-aa9b-bfb8155f9ca7"  # 5-min neerslag
PUMP_ORGANISATIONS = "Almere,Urk"
BIT_INDEX_P1 = 9
BIT_INDEX_P2 = 9
MAX_QUERY_DAYS = 31



@dataclass(frozen=True)
class Period:
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp

    @property
    def label(self) -> str:
        start = self.start_utc.tz_convert(EU_TZ).strftime("%Y-%m-%d %H:%M")
        end = self.end_utc.tz_convert(EU_TZ).strftime("%Y-%m-%d %H:%M")
        return f"{start} t/m {end}"


# -----------------------------------------------------------------------------
# HTTP / Lizard helpers
# -----------------------------------------------------------------------------
def get_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.7,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session = requests.Session()
    session.mount("https://", adapter)
    return session


def get_token_from_secrets() -> str:
    """Optional convenience: put LIZARD_API_KEY in .streamlit/secrets.toml."""
    try:
        return str(st.secrets.get("LIZARD_API_KEY", "") or "").strip()
    except Exception:
        return ""


def auth_headers(token: str) -> dict[str, str]:
    username_password = f"__key__:{token.strip()}"
    encoded = base64.b64encode(username_password.encode()).decode()
    return {"Accept": "application/json", "Authorization": f"Basic {encoded}"}


def lizard_get(token: str, path_or_url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        url = api_url(path_or_url)
        with get_session() as session:
            response = session.get(url, params=params, headers=auth_headers(token),
                                   timeout=(5.0, 30.0), allow_redirects=False)
        if 300 <= response.status_code < 400:
            raise ValueError("Onverwachte redirect")
        if response.status_code == 401:
            st.error("401 Unauthorized — controleer de Lizard API key.")
            st.stop()
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        st.error("Timeout bij ophalen van data uit Lizard. Probeer een kortere periode of later opnieuw.")
        st.stop()
    except (requests.exceptions.RequestException, ValueError):
        st.error("Lizard-verzoek mislukt. Controleer verbinding, rechten en API-configuratie.")
        st.stop()


def get_all_pages(token: str, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    url: str | None = path
    current_params: dict[str, Any] | None = params
    seen = set()
    while url:
        if url in seen or len(seen) >= MAX_PAGES:
            st.error("Paginering afgebroken: herhaling of te veel pagina’s. Kies een kortere periode.")
            st.stop()
        seen.add(url)
        data = lizard_get(token, url, current_params)
        rows.extend(data.get("results", []))
        url = data.get("next")
        current_params = None
    return rows


# -----------------------------------------------------------------------------
# Data ophalen
# -----------------------------------------------------------------------------
@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def list_pumpstations(token: str) -> pd.DataFrame:
    rows = []
    for pump in get_all_pages(
        token,
        "/pumpstations/",
        {"organisation__name__in": PUMP_ORGANISATIONS, "page_size": 100},
    ):
        code = str(pump.get("code") or "").strip()
        name = str(pump.get("name") or "").strip()
        if not code and not name:
            continue
        rows.append({"uuid": pump.get("uuid"), "code": code, "name": name})

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["label_code"] = df["code"] + " — " + df["name"]
    df["label_name"] = df["name"] + " — " + df["code"]
    return df


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def list_timeseries_for_prefix(token: str, prefix: str) -> pd.DataFrame:
    rows = []
    for ts in get_all_pages(
        token,
        "/timeseries/",
        {
            "location__code__startswith": prefix,
            "page_size": 500,
            "expand": "observation_type,location",
        },
    ):
        observation = ts.get("observation_type") or {}
        parameter = observation.get("parameter") if isinstance(observation, dict) else None
        unit = observation.get("unit") if isinstance(observation, dict) else None
        parameter_name = (parameter.get("name") or parameter.get("code") or "").strip() if isinstance(parameter, dict) else str(parameter or "").strip()
        unit_name = (unit.get("name") or unit.get("symbol") or "").strip() if isinstance(unit, dict) else str(unit or "").strip()

        location = ts.get("location") or {}
        location_code = str(location.get("code") or "").strip() if isinstance(location, dict) else ""
        location_uuid = str(location.get("uuid") or "").strip() if isinstance(location, dict) else ""
        label = str(ts.get("label") or ts.get("name") or ts.get("code") or "").strip()
        code = str(ts.get("code") or "").strip()
        base_label = parameter_name or label or code or str(ts.get("uuid") or "")
        nice = f"{location_code} · {base_label}" if location_code else base_label
        if code:
            nice = f"{nice} ({code})"

        rows.append(
            {
                "uuid": ts.get("uuid"),
                "param": parameter_name.lower(),
                "unit": unit_name,
                "label": label,
                "code": code,
                "location": location_code,
                "location_uuid": location_uuid,
                "nice": nice,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("nice", key=lambda s: s.str.casefold()).reset_index(drop=True)


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def get_lt5_metadata(token: str, prefix: str) -> dict[str, Any]:
    exact = lizard_get(token, "/locations/", {"code": f"{prefix}#LT5", "page_size": 1})
    results = exact.get("results", [])
    if not results:
        starts = lizard_get(token, "/locations/", {"code__startswith": f"{prefix}#LT5", "page_size": 1})
        results = starts.get("results", [])
    if not results:
        return {}
    detail = lizard_get(token, f"/locations/{results[0]['uuid']}/")
    return detail.get("extra_metadata") or {}


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def get_location_detail(token: str, loc_uuid: str) -> dict[str, Any]:
    return lizard_get(token, f"/locations/{loc_uuid}/") if loc_uuid else {}


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def fetch_events(token: str, ts_uuid: str | None, start_iso: str, end_iso: str) -> pd.DataFrame:
    """Haal alle eventpagina’s op en normaliseer timestamps naar UTC."""
    if not ts_uuid:
        return pd.DataFrame(columns=["time", "value"])
    rows = []
    for event in get_all_pages(
        token,
        f"/timeseries/{ts_uuid}/events/",
        {"time__gte": start_iso, "time__lte": end_iso, "page_size": 5000},
    ):
        rows.append((pd.to_datetime(event.get("time"), utc=True), event.get("value")))

    df = pd.DataFrame(rows, columns=["time", "value"])
    if df.empty:
        return df
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["time", "value"]).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def fetch_precip_raster(token: str, lat: float, lon: float, start_iso: str, end_iso: str, interval: str = "5m") -> pd.DataFrame:
    """Haal puntneerslag op; eenheid en tijdlabel moeten worden bevestigd."""
    data = lizard_get(
        token,
        f"/rasters/{RASTER_UUID_PRECIP}/point/",
        {"geom": f"POINT({lon} {lat})", "srs": "EPSG:4326", "start": start_iso, "end": end_iso, "interval": interval},
    )
    if isinstance(data, dict) and isinstance(data.get("values"), list):
        df = pd.DataFrame(data["values"], columns=["time", "neerslag"])
    elif isinstance(data, dict) and isinstance(data.get("results"), list):
        df = pd.DataFrame([(row.get("time"), row.get("value")) for row in data["results"]], columns=["time", "neerslag"])
    else:
        return pd.DataFrame(columns=["time", "neerslag"])

    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["neerslag"] = pd.to_numeric(df["neerslag"], errors="coerce")
    return df.dropna().sort_values("time").reset_index(drop=True)


# -----------------------------------------------------------------------------
# Berekening
# -----------------------------------------------------------------------------
def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(str(value).replace(",", "."))
    except Exception:
        return default


def to_local(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert(EU_TZ)


def period_from_datetimes(start_date: date, start_time: time, end_date: date, end_time: time) -> Period:
    start_local = pd.Timestamp(datetime.combine(start_date, start_time), tz=EU_TZ)
    end_local = pd.Timestamp(datetime.combine(end_date, end_time), tz=EU_TZ)
    return Period(start_utc=start_local.tz_convert("UTC"), end_utc=end_local.tz_convert("UTC"))


def set_last_week_period() -> None:
    now = pd.Timestamp.now(tz=EU_TZ).floor("min")
    start = now - pd.Timedelta(days=7)
    st.session_state["__abba_start_date__"] = start.date()
    st.session_state["__abba_start_time__"] = start.time().replace(second=0, microsecond=0)
    st.session_state["__abba_end_date__"] = now.date()
    st.session_state["__abba_end_time__"] = now.time().replace(second=0, microsecond=0)


def queue_period_update(start: pd.Timestamp, end: pd.Timestamp, message: str | None = None) -> None:
    """Apply a new period on the next Streamlit run, before date/time widgets are created."""
    if start.tzinfo is None:
        start = start.tz_localize(EU_TZ)
    else:
        start = start.tz_convert(EU_TZ)
    if end.tzinfo is None:
        end = end.tz_localize(EU_TZ)
    else:
        end = end.tz_convert(EU_TZ)
    st.session_state["__abba_pending_period__"] = (start.floor("min"), end.ceil("min"))
    if message:
        st.session_state["__abba_period_toast__"] = message
    st.rerun()


def ensure_period_state() -> None:
    pending_period = st.session_state.pop("__abba_pending_period__", None)
    if pending_period is not None:
        start, end = pending_period
        st.session_state["__abba_start_date__"] = start.date()
        st.session_state["__abba_start_time__"] = start.time().replace(second=0, microsecond=0)
        st.session_state["__abba_end_date__"] = end.date()
        st.session_state["__abba_end_time__"] = end.time().replace(second=0, microsecond=0)
        return

    if any(key not in st.session_state for key in ["__abba_start_date__", "__abba_start_time__", "__abba_end_date__", "__abba_end_time__"]):
        set_last_week_period()


def waterhoogte_to_debiet_noneq(df_h: pd.DataFrame, a_peil: float, b_peil: float, opp: float) -> pd.DataFrame:
    """Bereken netto debiet uit peilverandering, nat oppervlak en werkelijk meetinterval."""
    if df_h.empty:
        return pd.DataFrame(columns=["time", "debiet", "debiet_in", "debiet_uit", "dt_s", "within_abba"])

    df = df_h.sort_values("time").copy()
    df["clip"] = df["value"].clip(lower=b_peil, upper=a_peil)
    df["dt_s"] = df["time"].diff().dt.total_seconds()
    in_range = df["value"].between(b_peil, a_peil)
    df["within_abba"] = in_range & in_range.shift(1, fill_value=False)
    df["gradient"] = df["clip"].diff() / df["dt_s"]
    df = df[df["dt_s"] > 0].copy()
    df["debiet"] = df["gradient"] * float(opp) * 3600.0  # m³/uur; positief = vulling/instroom, negatief = netto lediging
    df = df.dropna(subset=["debiet"])
    df["debiet_in"] = np.where(df["debiet"] > 0, df["debiet"], np.nan)
    df["debiet_uit"] = np.where(df["debiet"] < 0, df["debiet"], np.nan)
    return df[["time", "debiet", "debiet_in", "debiet_uit", "dt_s", "within_abba"]]


def estimate_vuldebiet_nearest_two(df: pd.DataFrame) -> pd.Series:
    """
    Schat het vuldebiet op elk rekentijdstip uit de twee dichtstbijzijnde
    positieve debietpunten.

    De afgeleide uit de waterhoogte is een netto debiet:
      positief: vulling / aanvoer
      negatief: netto lediging = vulling - pompdebiet

    Bij lediging moet voor het pompdebiet daarom het vuldebiet weer worden
    opgeteld: pompdebiet = vuldebiet - netto_debiet. Intern houden we
    pompdebiet negatief aan, dus: netto_debiet - vuldebiet.
    """
    if df.empty or "debiet_in" not in df:
        return pd.Series(dtype=float)

    inflow = df.loc[df["debiet_in"].notna() & (df["debiet_in"] > 0), ["time", "debiet_in"]].copy()
    if inflow.empty:
        return pd.Series(0.0, index=df.index, dtype=float)

    inflow = inflow.sort_values("time")
    source_t = inflow["time"].astype("int64").to_numpy(dtype=np.int64)
    source_q = inflow["debiet_in"].to_numpy(dtype=float)
    target_t = df["time"].astype("int64").to_numpy(dtype=np.int64)

    estimates: list[float] = []
    for t in target_t:
        pos = int(np.searchsorted(source_t, t))
        # Neem wat buren rond de invoegpositie en kies daaruit de twee dichtstbijzijnde.
        candidate_idx = range(max(0, pos - 3), min(len(source_t), pos + 3))
        candidates = sorted(((abs(int(source_t[i]) - int(t)), i) for i in candidate_idx), key=lambda x: x[0])[:2]

        if not candidates:
            estimates.append(0.0)
        elif candidates[0][0] == 0:
            estimates.append(float(source_q[candidates[0][1]]))
        elif len(candidates) == 1:
            estimates.append(float(source_q[candidates[0][1]]))
        else:
            d1, i1 = candidates[0]
            d2, i2 = candidates[1]
            w1 = 1.0 / max(float(d1), 1.0)
            w2 = 1.0 / max(float(d2), 1.0)
            estimates.append(float((source_q[i1] * w1 + source_q[i2] * w2) / (w1 + w2)))

    return pd.Series(estimates, index=df.index, dtype=float)


def bedrijf_from_status(df_status: pd.DataFrame, label: str, bit_index: int) -> pd.DataFrame:
    col = f"bedrijf_{label}"
    if df_status.empty:
        return pd.DataFrame(columns=["time", col])

    df = df_status.copy()
    status = pd.to_numeric(df["value"], errors="coerce").fillna(0).astype(np.int64)
    df[col] = (np.right_shift(status.to_numpy(), int(bit_index)) & 1).astype(float)
    return df[["time", col]].drop_duplicates("time", keep="last").sort_values("time")


def abba_berekenen_noneq(
    df_h: pd.DataFrame,
    df_p1: pd.DataFrame,
    df_p2: pd.DataFrame,
    a_peil: float,
    b_peil: float,
    opp: float,
    period: Period,
) -> pd.DataFrame:
    """Koppel pompstatus aan netto debiet en corrigeer lediging voor geschatte aanvoer."""
    df = waterhoogte_to_debiet_noneq(df_h, a_peil, b_peil, opp)
    df = df[(df["time"] >= period.start_utc) & (df["time"] <= period.end_utc)].sort_values("time")
    if df.empty:
        return df

    for source, label, bit_index in [(df_p1, "P1", BIT_INDEX_P1), (df_p2, "P2", BIT_INDEX_P2)]:
        status = bedrijf_from_status(source, label, bit_index)
        col = f"bedrijf_{label}"
        if status.empty:
            df[col] = 0.0
        else:
            df = pd.merge_asof(df, status, on="time", direction="backward")
            df[col] = df[col].fillna(0.0).round(0)

    # Schat het actuele vuldebiet uit de twee dichtstbijzijnde positieve
    # vulpunten. Bij netto lediging geldt:
    #   netto_debiet = vuldebiet - pompdebiet
    # dus intern negatief pompdebiet = netto_debiet - vuldebiet.
    df["vuldebiet_schatting"] = estimate_vuldebiet_nearest_two(df)
    lediging = df["debiet"] < 0
    gecorrigeerd_pompdebiet = df["debiet"] - df["vuldebiet_schatting"]

    # Pompdebiet alleen bij lediging en alleen als de betreffende pomp draait.
    # Intern negatief, visualisatie later positief.
    df["debiet_pomp_P1"] = np.where(lediging, df["bedrijf_P1"] * gecorrigeerd_pompdebiet, 0.0)
    df["debiet_pomp_P2"] = np.where(lediging, df["bedrijf_P2"] * gecorrigeerd_pompdebiet, 0.0)
    return df.reset_index(drop=True)


def calculate_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Integreer de bestaande ABBA-pompwaarden en tel starts per pomp."""
    if df.empty:
        return {
            "p1_hours": 0.0,
            "p1_switches": 0,
            "p1_ratio": 0.0,
            "p2_hours": 0.0,
            "p2_switches": 0,
            "p2_ratio": 0.0,
            "total_hours": 0.0,
            "total_switches": 0,
            "total_ratio": 0.0,
        }

    work = df.sort_values("time").copy()
    dt_h = work["time"].diff().dt.total_seconds().fillna(0.0) / 3600.0

    def per_pump(label: str) -> tuple[float, int, float, float]:
        status = pd.to_numeric(work[f"bedrijf_{label}"], errors="coerce").fillna(0.0).round(0)
        q = pd.to_numeric(work[f"debiet_pomp_{label}"], errors="coerce").fillna(0.0)
        hours = float((status * dt_h).sum())
        switches = int((status.diff().fillna(0) > 0).sum())
        volume = float((-q * dt_h).sum())
        ratio = volume / hours if hours > 0 else 0.0
        return hours, switches, ratio, volume

    p1_hours, p1_switches, p1_ratio, p1_volume = per_pump("P1")
    p2_hours, p2_switches, p2_ratio, p2_volume = per_pump("P2")
    total_hours = p1_hours + p2_hours
    total_volume = p1_volume + p2_volume

    return {
        "p1_hours": p1_hours,
        "p1_switches": p1_switches,
        "p1_ratio": p1_ratio,
        "p2_hours": p2_hours,
        "p2_switches": p2_switches,
        "p2_ratio": p2_ratio,
        "total_hours": total_hours,
        "total_switches": p1_switches + p2_switches,
        "total_ratio": total_volume / total_hours if total_hours > 0 else 0.0,
    }


def prepare_plot_data(df_out: pd.DataFrame, precip: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    plot_df = df_out.copy()
    plot_df["time_local"] = to_local(plot_df["time"])
    plot_df["debiet_pomp_P1_pos"] = -plot_df["debiet_pomp_P1"].fillna(0.0)
    plot_df["debiet_pomp_P2_pos"] = -plot_df["debiet_pomp_P2"].fillna(0.0)

    if precip is None or precip.empty:
        return plot_df, None

    pr = precip.copy()
    pr["time_local"] = to_local(pr["time"])
    pr["dag"] = pr["time_local"].dt.date
    pr["neerslag_cum_dag"] = pr.groupby("dag")["neerslag"].cumsum()
    return plot_df, pr.drop(columns=["dag"])


def apply_debiet_clip_for_plot(plot_df: pd.DataFrame, d_lo: float, d_hi: float) -> pd.DataFrame:
    """Clip alleen de zichtbare debietreeksen in de grafiek/export_plot.

    De rekenoutput en KPI's blijven bewust ongeclipt. Intern is pompdebiet
    negatief, maar in de grafiek tonen we pompdebieten positief. Daarom moet
    clippen plaatsvinden ná het aanmaken van de positieve plotkolommen.
    """
    clipped = plot_df.copy()
    cols = ["debiet_in", "debiet_pomp_P1_pos", "debiet_pomp_P2_pos", "vuldebiet_schatting"]
    for col in cols:
        if col in clipped.columns:
            clipped[col] = pd.to_numeric(clipped[col], errors="coerce").clip(lower=d_lo, upper=d_hi)
    return clipped


# -----------------------------------------------------------------------------
# Selectie helpers
# -----------------------------------------------------------------------------
def contains_any(text: str, words: list[str]) -> bool:
    low = str(text or "").lower()
    return any(word in low for word in words)


def preferred_timeseries(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    if df.empty:
        return df

    if kind == "water":
        mask = df["param"].apply(lambda x: contains_any(x, ["waterhoogte", "waterstand", "nap"])) | df["label"].apply(
            lambda x: contains_any(x, ["waterhoogte", "waterstand", "nap"])
        )
        preferred = df[mask].copy()
        location_hint = "LT5"
    else:
        mask = df["param"].apply(lambda x: contains_any(x, ["pompstatus", "status"])) | df["label"].apply(
            lambda x: contains_any(x, ["pompstatus", "status"])
        )
        preferred = df[mask].copy()
        location_hint = kind.upper()

    if preferred.empty:
        preferred = df.copy()

    preferred["_rank"] = np.where(preferred["location"].str.contains(location_hint, case=False, na=False), 0, 1)
    return preferred.sort_values(["_rank", "nice"], key=lambda s: s.str.casefold() if pd.api.types.is_string_dtype(s) else s).drop(columns=["_rank"]).reset_index(drop=True)


def select_timeseries(label: str, df: pd.DataFrame, optional: bool = False, select_first_if_available: bool = True, key: str | None = None) -> str | None:
    empty_label = "— geen —" if optional else "— kies —"
    options = [empty_label] + (df["nice"].tolist() if not df.empty else [])
    default = 1 if len(options) > 1 and select_first_if_available else 0
    selected = st.selectbox(label, options, index=default, key=key)
    if selected.startswith("—"):
        return None
    return str(df.loc[df["nice"] == selected, "uuid"].iloc[0])


# -----------------------------------------------------------------------------
# Grafiek en export
# -----------------------------------------------------------------------------
def create_figure(plot_df: pd.DataFrame, precip_df: pd.DataFrame | None, graph_mode: str = "Pan") -> go.Figure:
    """Maak drie grafieken met gekoppelde tijdassen en standaard pan."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=("Pompbedrijf", "Debiet", "Neerslag"),
    )

    fig.add_trace(
        go.Scatter(x=plot_df["time_local"], y=plot_df["bedrijf_P1"], mode="lines", line_shape="hv", name="P1 bedrijf"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["time_local"], y=plot_df["bedrijf_P2"], mode="lines", line_shape="hv", name="P2 bedrijf"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["time_local"], y=plot_df["debiet_in"], mode="lines", name="Instroom uit waterhoogte"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["time_local"], y=plot_df["debiet_pomp_P1_pos"], mode="markers", name="Pompdebiet P1"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["time_local"], y=plot_df["debiet_pomp_P2_pos"], mode="markers", name="Pompdebiet P2"),
        row=2,
        col=1,
    )

    if precip_df is not None and not precip_df.empty:
        fig.add_trace(
            go.Scatter(x=precip_df["time_local"], y=precip_df["neerslag_cum_dag"], mode="lines", name="Neerslag cumulatief"),
            row=3,
            col=1,
        )

    fig.update_yaxes(title_text="Bedrijf", range=[-0.05, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="m³/uur", row=2, col=1)
    fig.update_yaxes(title_text="mm/dag", row=3, col=1)
    fig.update_xaxes(title_text="Tijd", row=3, col=1)
    dragmode = {"Pan": "pan", "Zoom": "zoom", "Selecteer nieuwe periode": "select"}.get(graph_mode, "pan")
    fig.update_layout(
        height=820,
        hovermode="x unified",
        dragmode=dragmode,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 40, "r": 20, "t": 90, "b": 40},
        modebar_add=["pan2d", "zoom2d", "select2d", "lasso2d", "resetScale2d"],
    )
    return fig


def detz(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif is_datetime64_any_dtype(s):
            continue
        elif s.dtype == object:
            try:
                converted = pd.to_datetime(s, utc=True, errors="raise")
                out[col] = converted.dt.tz_convert("UTC").dt.tz_localize(None)
            except Exception:
                pass
    return out


def export_to_excel(prefix: str, period: Period, params: dict[str, float], frames: dict[str, pd.DataFrame], kpis: dict[str, Any]) -> bytes:
    """Schrijf invoer, resultaten, instellingen en KPI’s naar Excel (UTC)."""
    meta = pd.DataFrame(
        {
            "prefix": [prefix],
            "periode": [period.label],
            "periode_start_utc": [period.start_utc.tz_localize(None)],
            "periode_eind_utc": [period.end_utc.tz_localize(None)],
            **{key: [value] for key, value in params.items()},
        }
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter", engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}}) as writer:
        meta.to_excel(writer, index=False, sheet_name="meta")
        pd.DataFrame([kpis]).to_excel(writer, index=False, sheet_name="KPIs")
        for name, frame in frames.items():
            detz(frame).to_excel(writer, index=False, sheet_name=name[:31])
    return buffer.getvalue()



# -----------------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------------


def render_welcome_screen() -> None:
    """Toon een eenvoudige startpagina zolang nog geen API-key is ingevuld."""
    st.title("ABBA | Almere")
    st.subheader("Inzicht in het functioneren van rioolgemalen")
    st.write(
        "Analyseer pompgedrag, debieten en de invloed van neerslag op het rioolstelsel van de gemeente Almere."
    )
    st.markdown("---")
    st.markdown("**Aan de slag**")
    st.write("Voer links je Lizard API-key in om het dashboard te openen.")

    def card(title: str, description: str, svg: str) -> None:
        # Native containers avoid Markdown interpreting indented HTML as code.
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(description)
            # Static, local SVG; no user input or external resources.
            st.image("data:image/svg+xml;base64," + base64.b64encode(svg.strip().encode()).decode(), width="stretch")

    pump_svg = r"""
    <svg viewBox="0 0 150 55" width="300" height="110" xmlns="http://www.w3.org/2000/svg">
      <path d="M0 48 H10 V10 H22 V48 H38 V10 H50 V48 H58 V10 H70 V48 H100 V10 H114 V48 H130 V10 H140 V48 H150"
            fill="none" stroke="#00A3A0" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    </svg>
    """
    flow_svg = r"""
    <svg viewBox="0 0 150 55" width="300" height="110" xmlns="http://www.w3.org/2000/svg">
      <path d="M0 43 L10 30 L20 37 L30 15 L40 28 L50 18 L60 42 L70 28 L80 35 L90 10 L100 30 L110 22 L120 40 L130 15 L140 20 L150 29"
            fill="none" stroke="#00A3A0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    """
    rain_svg = r"""
    <svg viewBox="0 0 300 90" width="300" height="90" xmlns="http://www.w3.org/2000/svg">
      <path d="M5 80 H295" stroke="#bfcbd1" fill="none"/>
      <g fill="#5698d7" opacity=".65"><rect x="30" y="65" width="12" height="15"/><rect x="48" y="45" width="12" height="35"/><rect x="66" y="12" width="12" height="68"/><rect x="84" y="30" width="12" height="50"/><rect x="102" y="59" width="12" height="21"/></g>
      <path d="M5 75 L35 74 L65 73 L95 68 L120 53 L145 22 L165 15 L185 30 L210 51 L240 65 L270 72 L295 74" fill="none" stroke="#00A3A0" stroke-width="3" stroke-linejoin="round"/>
    </svg>
    """
    stats_svg = r"""
    <svg viewBox="0 0 300 90" width="300" height="90" xmlns="http://www.w3.org/2000/svg">
      <path d="M12 5 V80 H295" fill="none" stroke="#bfcbd1"/>
      <g fill="#00A3A0" opacity=".75"><circle cx="25" cy="70" r="3"/><circle cx="45" cy="58" r="3"/><circle cx="65" cy="67" r="3"/><circle cx="90" cy="44" r="3"/><circle cx="112" cy="55" r="3"/><circle cx="140" cy="35" r="3"/><circle cx="160" cy="48" r="3"/><circle cx="190" cy="24" r="3"/><circle cx="215" cy="35" r="3"/><circle cx="245" cy="10" r="3"/><circle cx="275" cy="20" r="3"/></g>
      <path d="M20 75 L285 9" fill="none" stroke="#00A3A0" stroke-width="2"/>
    </svg>
    """

    c1, c2 = st.columns(2)
    with c1:
        card("Pompbedrijf", "Draaiuren, schakelingen en pompdebieten.", pump_svg)
    with c2:
        card("ABBA-debietberekening", "Instroom en pompdebiet afgeleid uit waterhoogtemetingen.", flow_svg)
    c3, c4 = st.columns(2)
    with c3:
        card("Neerslaganalyse", "Inzicht in regenafhankelijke instroom en reactietijd.", rain_svg)
    with c4:
        card("Statistiek & export", "Correlatie, hydrologische indicatoren en Excel-export.", stats_svg)
    st.caption("Illustratieve grafieken · geen werkelijke meetgegevens")
    st.divider()
    st.caption("Ontwikkeld door Nelen & Schuurmans")


def shift_period(period: Period, fraction: float) -> None:
    duration = period.end_utc - period.start_utc
    shift = duration * fraction
    start = (period.start_utc + shift).tz_convert(EU_TZ)
    end = (period.end_utc + shift).tz_convert(EU_TZ)
    queue_period_update(
        start,
        end,
        f"Periode verschoven naar {start:%Y-%m-%d %H:%M} t/m {end:%Y-%m-%d %H:%M}",
    )

def render_sidebar() -> tuple[str, str, Period | None, str]:
    """Beheer authenticatie, gemaalselectie en begrensde periode."""
    with st.sidebar:
        st.header("Authenticatie")
        saved_token = st.session_state.get("__lizard_token__") or get_token_from_secrets()
        token = st.text_input("Lizard API key", value=saved_token, type="password").strip()
        st.session_state["__lizard_token__"] = token
        if not token:
            st.info("Voer een Lizard API key in om data op te halen.")
            return "", "", None, "Pan"

        st.header("Gemaal")
        pumps = list_pumpstations(token)
        if pumps.empty:
            prefix = st.text_input("Locatieprefix", value=st.session_state.get("__abba_prefix__", "115_8")).strip()
        else:
            selection_mode = st.radio("Selecteer op", ["naam", "code"], horizontal=True)
            if selection_mode == "naam":
                pumps_view = pumps.sort_values(["name", "code"], key=lambda s: s.str.casefold()).reset_index(drop=True)
                label_col = "label_name"
            else:
                pumps_view = pumps.sort_values(["code", "name"], key=lambda s: s.str.casefold()).reset_index(drop=True)
                label_col = "label_code"

            # Keep the canonical selection separate from widget identity. A
            # callback commits the new code before the next script run.
            labels = pumps_view.drop_duplicates("code").set_index("code")[label_col].to_dict()
            options = list(labels)
            widget_key = "__abba_pump_" + selection_mode
            current = st.session_state.get("__abba_prefix__")
            # Prefer Achillesstraat only when there is no valid saved selection.
            preferred = pumps_view.loc[
                pumps_view["name"].str.strip().str.casefold() == DEFAULT_PUMP_NAME.casefold(), "code"
            ]
            if preferred.empty:
                preferred = pumps_view.loc[
                    pumps_view["name"].str.contains(DEFAULT_PUMP_NAME, case=False, regex=False, na=False), "code"
                ]
            default_code = preferred.iloc[0] if not preferred.empty else options[0]
            st.session_state[widget_key] = current if current in labels else default_code

            def commit_pump():
                st.session_state["__abba_prefix__"] = st.session_state[widget_key]

            prefix = st.selectbox("Gemaal", options, key=widget_key,
                                  format_func=labels.__getitem__, on_change=commit_pump)
        st.session_state["__abba_prefix__"] = prefix

        st.header("Periode")
        ensure_period_state()
        period_toast = st.session_state.pop("__abba_period_toast__", None)
        if period_toast:
            st.toast(period_toast)
        if st.button("Terug naar afgelopen week"):
            set_last_week_period()
            st.rerun()

        c1, c2 = st.columns(2)
        with c1:
            start_date = st.date_input("Startdatum", key="__abba_start_date__")
            start_time = st.time_input("Starttijd", key="__abba_start_time__", step=timedelta(minutes=5))
        with c2:
            end_date = st.date_input("Einddatum", key="__abba_end_date__")
            end_time = st.time_input("Eindtijd", key="__abba_end_time__", step=timedelta(minutes=5))

        period = period_from_datetimes(start_date, start_time, end_date, end_time)
        if period.start_utc >= period.end_utc:
            st.error("Starttijd moet vóór eindtijd liggen.")
            st.stop()
        if period.end_utc - period.start_utc > pd.Timedelta(days=MAX_QUERY_DAYS):
            st.error(f"De maximale opvraagperiode is {MAX_QUERY_DAYS} dagen. Kies een kortere periode.")
            st.stop()

        st.header("Grafiek")
        graph_mode = "Pan"
        b1, b2 = st.columns(2)
        with b1:
            if st.button("← halve periode"):
                shift_period(period, -0.5)
            if st.button("← hele periode"):
                shift_period(period, -1.0)
        with b2:
            if st.button("halve periode →"):
                shift_period(period, 0.5)
            if st.button("hele periode →"):
                shift_period(period, 1.0)

    return token, prefix, period, graph_mode

def render_header(prefix: str, period: Period) -> None:
    """Toon de dashboardtitel zonder externe logo's, in lijn met het startscherm."""
    st.title(f"ABBA | Almere — gemaal {prefix}")
    st.caption(f"Periode {period.label} · nonequidistant waterhoogte → debiet · Versie {APP_VERSION}")


def render_rain_analysis(df_out, precip, period, has_p2, df_p1, df_p2):
    """Render optional analysis and return reproducible Excel tables."""
    st.header("Neerslag en instroom")
    with st.expander("Statistische analyse", expanded=False):
        st.caption("Verkennende analyse van geschatte instroom, niet van individuele pompcapaciteit. Geen extra API-opvragen.")
        if precip is None or precip.empty:
            st.info("Geen neerslaggegevens beschikbaar.")
            return {}
        if not st.checkbox("Neerslaganalyse uitvoeren", value=True):
            return {}
        c1,c2,c3 = st.columns(3)
        minutes = c1.selectbox("Aggregatie (minuten)", [15,30,60], index=2)
        lag_hours = c2.selectbox("Maximale vertraging (uur)", [6,12,24,48], index=2)
        unit = c3.selectbox("Eenheid raster (controleer bron)", ["mm/5 min", "mm/uur"])
        st.caption("Aanname: rasterwaarden beschrijven de voorafgaande vijf minuten. Controleer eenheid en tijdlabel bij Lizard. De bestaande neerslaggrafiek is ongewijzigd.")
        inflow = analysis_inflow(df_out, df_p1, df_p2, has_p2, BIT_INDEX_P1, BIT_INDEX_P2)
        bins = aggregate(period.start_utc, period.end_utc, inflow, precip, minutes, unit)
        lags = lag_correlations(bins, minutes, lag_hours)
        usable = lags.dropna(subset=['pearson'])
        st.caption(f"Volledige tijdvakken: {len(bins)} · geldige paren zonder vertraging: {int(lags.iloc[0]['n'])} · minimaal 24 paren en 5 natte tijdvakken per lag.")
        settings = pd.DataFrame([{'interval_min':minutes,'max_lag_uur':lag_hours,'raster_eenheid':unit,'raster_tijdlabel':'einde 5-min interval (aanname)','min_debiet_dekking':.8,'max_meetgat_min':30,'max_interpolatieafstand_min':60,'min_paren':24,'min_natte_bins':5}])
        frames = {'regen_instellingen':settings,'regen_tijdvakken':bins.reset_index(),'regen_correlatie':lags}
        if usable.empty:
            st.info("Onvoldoende variatie, neerslag of geldige meetparen. Kies een langere periode met regen; ontbrekende waarden worden niet als nul behandeld.")
            return frames
        best = usable.loc[usable.pearson.idxmax()]
        default_lag = int(best.lag_minutes) if best.pearson>0 else 0
        options = usable.lag_minutes.astype(int).tolist()
        selected = st.selectbox("Vertraging voor detailanalyse (minuten)", options, index=options.index(default_lag) if default_lag in options else 0)
        row = usable.loc[usable.lag_minutes==selected].iloc[0]
        pairs = pd.concat([bins.neerslag_mm.shift(selected//minutes),bins.instroom_m3h],axis=1).dropna()
        a,b = np.polyfit(pairs.neerslag_mm,pairs.instroom_m3h,1)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Pearson r",f"{row.pearson:.2f}")
        c2.metric("Spearman ρ",f"{row.spearman:.2f}")
        c3.metric("R²",f"{row.pearson**2:.2f}")
        c4.metric("Meetparen",int(row.n))
        st.caption(f"Hoogste Pearson r: {best.pearson:.2f} bij {best.lag_minutes/60:g} uur. Alleen verkennend: meerdere geteste vertragingen en autocorrelatie kunnen de score verhogen.")
        fig = go.Figure()
        for col,label in [('pearson','Pearson'),('spearman','Spearman')]:
            fig.add_scatter(x=lags.lag_minutes/60,y=lags[col],name=label,mode='lines+markers',customdata=lags.n,hovertemplate='%{x:.2f} uur · r=%{y:.2f} · n=%{customdata}<extra></extra>')
        fig.add_vline(x=selected/60,line_dash='dash')
        fig.update_layout(xaxis_title='Vertraging na regen (uur)',yaxis_title='Correlatie',yaxis_range=[-1,1],height=340)
        st.plotly_chart(fig,width="stretch")
        scatter=go.Figure(go.Scatter(x=pairs.neerslag_mm,y=pairs.instroom_m3h,mode='markers',name='Meetparen',marker={'opacity':.55}))
        x=np.array([pairs.neerslag_mm.min(),pairs.neerslag_mm.max()])
        scatter.add_scatter(x=x,y=a*x+b,mode='lines',name='Lineaire regressie')
        scatter.update_layout(xaxis_title=f'Neerslag (mm/{minutes} min)',yaxis_title='Geschatte instroom (m³/uur)',height=340)
        st.plotly_chart(scatter,width="stretch")
        indicators = regression_indicators(row.pearson, a, b, minutes)
        st.markdown(f"**{indicators['interpretatie']}** (Pearson r = {row.pearson:.2f}; vertraging {selected} min).")
        st.caption(f"Regressie: Q = {b:.2f} {a:+.2f} × neerslag (mm/{minutes} min). "
                   f"R² = {row.pearson**2:.2f}: aandeel verklaarde variatie binnen deze meetparen.")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Instroom bij 0 mm (regressie)", f"{b:.2f} m³/u")
        c2.metric("Verandering per mm", f"{a:+.2f} m³/u")
        area = indicators['effectief_oppervlak_m2']
        change = indicators['toename_bij_1_mm_pct']
        c3.metric("Indicatief effectief oppervlak", f"{area:,.0f} m²" if np.isfinite(area) else "—")
        c4.metric("Verandering bij 1 mm", f"{change:+.0f}%" if np.isfinite(change) else "—")
        if a > 0:
            st.write("Meer neerslag hangt in deze periode samen met een hogere geschatte instroom. Dit kan wijzen op regenafhankelijke afvoer.")
        elif a < 0:
            st.write("Meer neerslag hangt in deze periode samen met een lagere geschatte instroom; dit ondersteunt geen positieve regenrespons.")
        else:
            st.write("De regressie toont geen lineaire verandering van instroom met neerslag.")
        st.caption(f"Het oppervlak is een indicatie uit de regressiehelling × {minutes}/60 uur × 1000, geen vastgesteld aangesloten oppervlak. "
                   "De regressie is niet gecorrigeerd voor het dagelijkse droogweerpatroon. Samenhang is geen bewijs van een foutaansluiting. "
                   "Bij een zwakke relatie of weinig meetparen zijn de afgeleide indicatoren onzeker.")
        fig=make_subplots(specs=[[{'secondary_y':True}]])
        fig.add_bar(x=bins.index.tz_convert(EU_TZ),y=bins.neerslag_mm,name='Neerslag',secondary_y=True)
        fig.add_scatter(x=bins.index.tz_convert(EU_TZ),y=bins.instroom_m3h,name='Instroom',connectgaps=False,secondary_y=False)
        fig.update_yaxes(title_text='m³/uur',secondary_y=False)
        fig.update_yaxes(title_text=f'mm/{minutes} min',secondary_y=True)
        fig.update_layout(height=360,barmode='overlay')
        st.plotly_chart(fig,width="stretch")
        frames['regen_regressie']=pd.DataFrame([{'lag_min':selected,'pearson':row.pearson,'spearman':row.spearman,'r2':row.pearson**2,'n':row.n,'helling':a,'intercept':b,**indicators}])
        frames['regen_meetparen']=pairs.reset_index()
        return frames


def main() -> None:
    """Orkestreer selectie, API, ABBA, grafieken, neerslaganalyse en Excel-export."""
    token, prefix, period, graph_mode = render_sidebar()
    if not token or period is None:
        render_welcome_screen()
        return
    render_header(prefix, period)

    with st.spinner("Tijdseries ophalen…"):
        ts_all = list_timeseries_for_prefix(token, prefix)
    if ts_all.empty:
        st.warning(f"Geen tijdseries gevonden voor `{prefix}`.")
        st.stop()

    water_df = preferred_timeseries(ts_all, "water")
    p1_df = preferred_timeseries(ts_all, "p1")
    p2_df = preferred_timeseries(ts_all, "p2")

    st.subheader("Reeksen")
    col_w, col_p1, col_p2 = st.columns(3)
    with col_w:
        uuid_water = select_timeseries("Waterhoogte (bij voorkeur LT5)", water_df, key=f"water_{prefix}")
    with col_p1:
        uuid_p1 = select_timeseries("Pompstatus P1", p1_df, key=f"p1_{prefix}")
    with col_p2:
        uuid_p2 = select_timeseries("Pompstatus P2", p2_df, optional=True, key=f"p2_{prefix}",
                                     select_first_if_available=bool(not p2_df.empty and "P2" in str(p2_df.iloc[0]["location"]).upper()))

    if uuid_p2 and uuid_p2 == uuid_p1:
        st.error("Selecteer verschillende statusreeksen voor P1 en P2.")
        st.stop()
    if not uuid_water or not uuid_p1:
        st.info("Kies minstens een waterhoogtereeks en pompstatus P1.")
        st.stop()

    row_w = water_df.loc[water_df["uuid"] == uuid_water].iloc[0]
    loc_uuid_water = str(row_w.get("location_uuid", "") or "")

    with st.spinner("Inputdata ophalen…"):
        df_h = fetch_events(token, uuid_water, period.start_utc.isoformat(), period.end_utc.isoformat())
        df_p1 = fetch_events(token, uuid_p1, period.start_utc.isoformat(), period.end_utc.isoformat())
        df_p2 = fetch_events(token, uuid_p2, period.start_utc.isoformat(), period.end_utc.isoformat()) if uuid_p2 else pd.DataFrame()

    extra = get_lt5_metadata(token, prefix)
    st.subheader("ABBA-parameters")
    col_a, col_b, col_o = st.columns(3)
    with col_a:
        a_peil = st.number_input("A-peil (max) [m NAP]", value=as_float(extra.get("meetniveau_abba_a"), -6.10), step=0.01, format="%.2f")
    with col_b:
        b_peil = st.number_input("B-peil (min) [m NAP]", value=as_float(extra.get("meetniveau_abba_b"), -6.20), step=0.01, format="%.2f")
    with col_o:
        opp = st.number_input("Oppervlakte [m²]", value=as_float(extra.get("oppervlakte"), 0.0), min_value=0.0, step=0.001, format="%.3f")

    if opp <= 0 or a_peil <= b_peil:
        st.error("Oppervlakte moet positief zijn en A-peil moet hoger zijn dan B-peil.")
        st.stop()

    with st.sidebar:
        st.header("Debietfilter")
        apply_clip = st.checkbox("Debietlijn clippen", value=False)

    with st.spinner("ABBA berekenen…"):
        df_out = abba_berekenen_noneq(df_h, df_p1, df_p2, a_peil, b_peil, opp, period)
    if df_out.empty:
        st.warning("Geen resultaten. Controleer inputreeksen, periode en metadata.")
        st.stop()

    clip_bounds: tuple[float, float] | None = None
    if apply_clip:
        base_parts = [df_out["debiet_in"].dropna()]
        for col in ["debiet_pomp_P1", "debiet_pomp_P2"]:
            if col in df_out.columns:
                base_parts.append((-df_out[col]).where(df_out[col] < 0).dropna())
        base = pd.concat(base_parts).dropna() if base_parts else pd.Series(dtype=float)
        lo = float(base.quantile(0.05)) if not base.empty else 0.0
        hi = float(base.quantile(0.95)) if not base.empty else 100.0
        with st.sidebar:
            d_lo = st.number_input("Debietlijn min (m³/uur)", value=round(max(0.0, lo), 2))
            d_hi = st.number_input("Debietlijn max (m³/uur)", value=round(max(max(0.0, lo), hi), 2))
        if d_hi <= d_lo:
            st.sidebar.warning("Debietlijn max moet groter zijn dan min. Clippen is niet toegepast.")
        else:
            clip_bounds = (float(d_lo), float(d_hi))

    precip = None
    try:
        location_detail = get_location_detail(token, loc_uuid_water) if loc_uuid_water else {}
        coords = (location_detail.get("geometry") or {}).get("coordinates") if isinstance(location_detail.get("geometry"), dict) else None
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
            precip = fetch_precip_raster(token, lat, lon, period.start_utc.isoformat(), period.end_utc.isoformat())
    except Exception:
        precip = None
    if precip is None or precip.empty:
        st.warning("Geen neerslagdata beschikbaar; neerslaganalyse niet mogelijk.")

    plot_df, precip_df = prepare_plot_data(df_out, precip)
    if clip_bounds is not None:
        plot_df = apply_debiet_clip_for_plot(plot_df, *clip_bounds)
    kpis = calculate_kpis(df_out)

    st.markdown("---")
    k1, k2, k3 = st.columns(3)
    k1.metric("Totaal draaiuren (P1 + P2)", f"{kpis['total_hours']:.2f} uur")
    k2.metric("Totaal schakelingen (P1 + P2)", f"{kpis['total_switches']}")
    k3.metric("Debiet / draaiuren", f"{kpis['total_ratio']:.1f} m³/uur")

    fig = create_figure(plot_df, precip_df, graph_mode=graph_mode)
    st.plotly_chart(
        fig,
        width="stretch",
        config={"scrollZoom": True, "displaylogo": False},
        key="abba_plot",
    )

    with st.expander("Details P1/P2"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"pomp": "P1", "draaiuren": kpis["p1_hours"], "schakelingen": kpis["p1_switches"], "debiet_per_draaiuur_m3ph": kpis["p1_ratio"]},
                    {"pomp": "P2", "draaiuren": kpis["p2_hours"], "schakelingen": kpis["p2_switches"], "debiet_per_draaiuur_m3ph": kpis["p2_ratio"]},
                ]
            ).round(2),
            width="stretch",
            hide_index=True,
        )

    analysis_frames = render_rain_analysis(df_out, precip, period, bool(uuid_p2), df_p1, df_p2)

    export_kpis = {
        "prefix": prefix,
        "periode": period.label,
        "P1_draaiuren_uur": round(kpis["p1_hours"], 2),
        "P1_schakelingen": int(kpis["p1_switches"]),
        "P1_debiet_per_uur_m3ph": round(kpis["p1_ratio"], 1),
        "P2_draaiuren_uur": round(kpis["p2_hours"], 2),
        "P2_schakelingen": int(kpis["p2_switches"]),
        "P2_debiet_per_uur_m3ph": round(kpis["p2_ratio"], 1),
        "Totaal_draaiuren_uur": round(kpis["total_hours"], 2),
        "Totaal_schakelingen": int(kpis["total_switches"]),
        "Totaal_debiet_per_uur_m3ph": round(kpis["total_ratio"], 1),
    }
    def build_export():
        return export_to_excel(
            prefix,
            period,
            {"A_peil": a_peil, "B_peil": b_peil, "oppervlakte_m2": opp},
            {
                "input_waterhoogte": df_h,
                "input_status_p1": df_p1,
                "input_status_p2": df_p2,
                "output_reken": df_out,
                "output_plot": plot_df,
                "input_neerslag": precip if precip is not None else pd.DataFrame(),
                **analysis_frames,
            },
            export_kpis,
        )
    st.download_button(
        "⬇️ Exporteer naar Excel",
        data=build_export,
        on_click="ignore",
        file_name=f"abba_{prefix}_{pd.Timestamp.now(tz=EU_TZ).strftime('%Y%m%d_%H%M')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    main()
