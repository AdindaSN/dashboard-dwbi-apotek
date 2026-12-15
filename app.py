"""
Apotek Executive Analytics — Executive Business Intelligence Dashboard
Balanced Scorecard 5 KPI + Proyeksi Pendapatan Mingguan (Random Forest)

Jalankan:  streamlit run app.py
Dataset (satu folder dengan app.py):
    - vw_dataset_penjualan.csv
    - data_pendukung_stok_obat.json
"""

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ──────────────────────────────────────────────────────────────────────────────
# 0. KONFIGURASI HALAMAN
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Apotek Executive Analytics",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent if "__file__" in globals() else Path.cwd()
CSV_FILE = BASE_DIR / "vw_dataset_penjualan.csv"
JSON_FILE = BASE_DIR / "data_pendukung_stok_obat.json"

# Target KPI
T_OMZET = 30_000_000
T_LABA = 9_000_000
T_MARGIN = 30.0
T_STOK_MENIPIS = 0
T_EXPIRED = 0.0
T_FORECAST = 2_500_000

# Palet warna
TEAL = "#0F766E"
TEAL_SOFT = "#99D5CC"
ROSE = "#E11D48"
SLATE = "#64748B"
AMBER = "#D97706"
GRID = "#F1F5F9"

BULAN_ID = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
            "Agustus", "September", "Oktober", "November", "Desember"]
BULAN_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# ──────────────────────────────────────────────────────────────────────────────
# 1. CSS — TAMPILAN WEB APP (BUKAN DEFAULT STREAMLIT)
# ──────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root { color-scheme: light only; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', sans-serif !important;
    color-scheme: light only;
}
* { font-family: 'Inter', sans-serif; }

/* Sembunyikan elemen bawaan Streamlit */
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"], [data-testid="stHeader"], header, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], #MainMenu, footer,
[data-testid="stAppDeployButton"], .stDeployButton, [data-testid="stFooter"] {
    display: none !important;
}

/* Container utama */
.block-container {
    max-width: 1400px !important;
    padding: 1.2rem 1.5rem 3rem 1.5rem !important;
    margin: 0 auto !important;
}
[data-testid="stVerticalBlock"] { gap: 0.9rem; }

/* Kartu (container ber-border) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(15,23,42,0.05) !important;
    padding: 0.35rem 0.5rem !important;
}

/* Top bar */
.topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.05); padding: 14px 20px;
}
.brand { display: flex; align-items: center; gap: 14px; }
.logo {
    width: 40px; height: 40px; border-radius: 10px; background: linear-gradient(135deg, #0F766E, #14B8A6);
    color: #fff; font-weight: 800; font-size: 16px; display: flex; align-items: center; justify-content: center;
    letter-spacing: 0.5px;
}
.brand-title { font-size: 18px; font-weight: 700; color: #0F172A; line-height: 1.2; }
.brand-sub { font-size: 12.5px; color: #64748B; margin-top: 2px; }
.top-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.badge-date {
    background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; border-radius: 999px;
    padding: 6px 12px; font-size: 12.5px; font-weight: 500;
}
.score { border-radius: 999px; padding: 6px 14px; font-size: 13px; font-weight: 700; border: 1px solid; }
.score.good { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.score.mid  { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
.score.bad  { background: #FFF1F2; color: #BE123C; border-color: #FECDD3; }

/* Control bar */
.ctrl-stats { display: flex; gap: 12px; justify-content: flex-end; flex-wrap: wrap; padding-top: 4px; }
.stat-mini {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 8px 14px; min-width: 130px;
}
.stat-mini .l { font-size: 11px; color: #64748B; font-weight: 500; text-transform: uppercase; letter-spacing: .4px; }
.stat-mini .v { font-size: 18px; font-weight: 700; color: #0F172A; margin-top: 2px; }

/* Widget Streamlit */
label, [data-testid="stWidgetLabel"] p {
    font-size: 12px !important; font-weight: 600 !important; color: #475569 !important;
    text-transform: uppercase; letter-spacing: .4px;
}
div[data-baseweb="select"] > div {
    background: #FFFFFF !important; border-color: #E2E8F0 !important; border-radius: 8px !important;
    color: #0F172A !important;
}
div[data-baseweb="select"] input { color: #0F172A !important; }
span[data-baseweb="tag"] {
    background-color: #E6F4F1 !important; color: #0F766E !important; border-radius: 6px !important;
    font-weight: 600 !important;
}
span[data-baseweb="tag"] span, span[data-baseweb="tag"] svg { color: #0F766E !important; fill: #0F766E !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, div[data-baseweb="menu"] {
    background: #FFFFFF !important; color: #0F172A !important;
}
div[data-baseweb="popover"] li:hover { background: #E6F4F1 !important; }

/* Tombol download */
.stDownloadButton button {
    background: #0F766E !important; color: #FFFFFF !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important; padding: 0.5rem 1.1rem !important;
}
.stDownloadButton button:hover { background: #115E59 !important; }
.stDownloadButton button p { color: #FFFFFF !important; }

/* Judul section & kartu */
.sec-title { font-size: 15px; font-weight: 700; color: #0F172A; margin: 10px 0 0 2px; }
.sec-sub { font-size: 12.5px; color: #64748B; margin: 0 0 0 2px; }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; padding: 6px 6px 0 6px; }
.card-title { font-size: 14px; font-weight: 600; color: #0F172A; }
.card-sub { font-size: 12px; color: #64748B; margin-top: 2px; }
.tag {
    font-size: 10.5px; font-weight: 700; color: #475569; background: #F1F5F9; border: 1px solid #E2E8F0;
    border-radius: 6px; padding: 3px 8px; white-space: nowrap;
}

/* KPI cards */
.kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 1200px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 760px)  { .kpi-grid { grid-template-columns: repeat(1, minmax(0, 1fr)); } }
.kpi {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px 16px 14px 16px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.05); display: flex; flex-direction: column; gap: 6px;
}
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.kpi-label { font-size: 10.5px; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: .5px; }
.pill { font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; white-space: nowrap; }
.pill.ok  { background: #DCFCE7; color: #15803D; }
.pill.bad { background: #FFE4E6; color: #BE123C; }
.pill.mid { background: #FEF3C7; color: #B45309; }
.kpi-title { font-size: 13px; font-weight: 600; color: #334155; min-height: 34px; line-height: 1.3; }
.kpi-value { font-size: 26px; font-weight: 800; color: #0F172A; letter-spacing: -0.5px; line-height: 1.15; white-space: nowrap; }
.kpi-sub { font-size: 11.5px; color: #64748B; min-height: 30px; line-height: 1.35; }
.bar { height: 6px; background: #F1F5F9; border-radius: 999px; overflow: hidden; margin-top: 2px; }
.bar > div { height: 100%; border-radius: 999px; }
.bar > div.ok { background: #0F766E; }
.bar > div.bad { background: #E11D48; }
.kpi-foot { display: flex; justify-content: space-between; font-size: 11px; color: #64748B; }
.kpi-foot b { color: #0F172A; }

/* Tabel HTML */
.tbl-wrap { overflow-x: auto; padding: 2px 4px 6px 4px; }
table.tbl { width: 100%; border-collapse: collapse; font-size: 13px; }
table.tbl th {
    text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: .4px; color: #64748B;
    font-weight: 600; padding: 10px 12px; border-bottom: 1px solid #E2E8F0; background: #F8FAFC; white-space: nowrap;
}
table.tbl td { padding: 10px 12px; border-bottom: 1px solid #F1F5F9; color: #0F172A; vertical-align: middle; }
table.tbl tr:last-child td { border-bottom: none; }
table.tbl tr:hover td { background: #FAFCFD; }
table.tbl td.num, table.tbl th.num { text-align: right; }
table.tbl td.muted { color: #64748B; }

/* Metrik evaluasi */
.metric-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; padding: 4px 4px 8px 4px; }
.metric {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px;
}
.metric .l { font-size: 11px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: .4px; }
.metric .v { font-size: 20px; font-weight: 700; color: #0F172A; margin-top: 4px; }
.metric .d { font-size: 11px; color: #94A3B8; margin-top: 2px; }

/* Rekomendasi */
.rec { padding: 8px 8px 6px 8px; }
.rec-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
.rec-ico { width: 34px; height: 34px; border-radius: 9px; background: #E6F4F1; display: flex; align-items: center; justify-content: center; font-size: 17px; }
.rec-title { font-size: 14px; font-weight: 700; color: #0F172A; margin-bottom: 4px; }
.rec-text { font-size: 12.5px; color: #475569; line-height: 1.55; }

.footnote { font-size: 11.5px; color: #94A3B8; text-align: center; margin-top: 14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# 2. HELPER FORMAT & HTML
# ──────────────────────────────────────────────────────────────────────────────
def h(s: str) -> str:
    """Rapikan HTML multi-baris agar tidak dianggap code block oleh Markdown."""
    return "".join(line.strip() for line in s.splitlines())


def num(x: float, d: int = 0) -> str:
    """Format angka gaya Indonesia: 1.234.567,89"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def rp(x: float) -> str:
    return f"Rp {num(x)}"


def rp_short(x: float) -> str:
    a = abs(x)
    if a >= 1e9:
        return f"Rp {num(x / 1e9, 2)} M"
    if a >= 1e6:
        return f"Rp {num(x / 1e6, 2)} Jt"
    if a >= 1e3:
        return f"Rp {num(x / 1e3, 1)} Rb"
    return f"Rp {num(x)}"


def fmt_date(d: pd.Timestamp) -> str:
    return f"{d.day:02d} {BULAN_SHORT[d.month - 1]} {d.year}"


def esc(x) -> str:
    return html.escape(str(x))


def short_name(s: str, n: int = 30) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def card_head(title: str, sub: str = "", tag: str = "") -> str:
    tag_html = f'<span class="tag">{esc(tag)}</span>' if tag else ""
    sub_html = f'<div class="card-sub">{esc(sub)}</div>' if sub else ""
    return h(f"""
    <div class="card-head">
        <div><div class="card-title">{esc(title)}</div>{sub_html}</div>
        {tag_html}
    </div>""")


def pill(ok: bool, mid: bool = False) -> str:
    if ok:
        return '<span class="pill ok">✓ Tercapai</span>'
    if mid:
        return '<span class="pill mid">• Perhatian</span>'
    return '<span class="pill bad">✕ Belum Tercapai</span>'


def style_fig(fig: go.Figure, height: int = 330, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#0F172A"),
        margin=dict(l=8, r=8, t=30, b=8),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(font_family="Inter, sans-serif", bgcolor="#FFFFFF",
                        bordercolor="#E2E8F0", font_color="#0F172A"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#E2E8F0", tickfont=dict(size=11, color="#64748B"))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(size=11, color="#64748B"))
    return fig


PLOT_CONFIG = {"displayModeBar": False}


# ──────────────────────────────────────────────────────────────────────────────
# 3. PEMUATAN & PENGOLAHAN DATA
# ──────────────────────────────────────────────────────────────────────────────
def to_num(s: pd.Series) -> pd.Series:
    """Konversi kolom ke numerik; mendukung format 'Rp 1.500.000' / '1.500,50'."""
    if pd.api.types.is_numeric_dtype(s):
        return s
    t = s.astype(str).str.replace(r"(?i)rp|\s", "", regex=True)
    out = pd.to_numeric(t, errors="coerce")
    mask = out.isna()
    if mask.any():
        alt = pd.to_numeric(
            t[mask].str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        out.loc[mask] = alt
    return out


def parse_dates(s: pd.Series) -> pd.Series:
    a = pd.to_datetime(s, errors="coerce")
    if a.isna().mean() > 0.3:
        b = pd.to_datetime(s, errors="coerce", dayfirst=True)
        if b.isna().sum() < a.isna().sum():
            return b
    return a


@st.cache_data(show_spinner="Memuat dataset…")
def load_data(csv_path: str, json_path: str) -> pd.DataFrame:
    sales = pd.read_csv(csv_path, sep=None, engine="python")
    sales.columns = [str(c).strip().lower() for c in sales.columns]

    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        lst = next((v for v in raw.values() if isinstance(v, list)), None)
        stok = pd.DataFrame(lst) if lst is not None else pd.json_normalize(raw)
    else:
        stok = pd.DataFrame(raw)
    stok.columns = [str(c).strip().lower() for c in stok.columns]

    # Pembersihan tipe data
    sales["tanggal"] = parse_dates(sales["tanggal"])
    for c in ["jumlah", "total_penjualan", "laba"]:
        sales[c] = to_num(sales[c])
    sales = sales.dropna(subset=["tanggal", "total_penjualan"]).copy()
    sales["laba"] = sales["laba"].fillna(0)
    sales["jumlah"] = sales["jumlah"].fillna(0)
    sales["status_expired"] = sales["status_expired"].astype(str).str.strip()

    for c in ["stok_awal", "stok_akhir", "stok_minimum"]:
        if c in stok.columns:
            stok[c] = to_num(stok[c])

    # Left join berdasarkan kode_produk (str)
    sales["kode_produk"] = sales["kode_produk"].astype(str).str.strip()
    stok["kode_produk"] = stok["kode_produk"].astype(str).str.strip()
    stok = stok.drop_duplicates(subset="kode_produk")
    df = sales.merge(stok, on="kode_produk", how="left")

    df["status_stok"] = df["status_stok"].fillna("Tidak Ada Data")
    df["bulan"] = df["tanggal"].dt.to_period("M")
    return df.sort_values("tanggal").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# 4. MACHINE LEARNING — RANDOM FOREST (KPI 5)
# ──────────────────────────────────────────────────────────────────────────────
FEATURES = ["minggu_ke", "bulan_num", "jumlah_hari_aktif", "lag_1_minggu", "lag_2_minggu", "rolling_2_minggu"]


def build_weekly(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby(df["tanggal"].dt.normalize())["total_penjualan"].sum()
    wk = daily.resample("W-SUN").agg(["sum", "count"])
    wk.columns = ["pendapatan", "jumlah_hari_aktif"]
    wk = wk[wk["jumlah_hari_aktif"] >= 5].copy()  # hanya minggu penuh
    return wk


def make_features(wk: pd.DataFrame) -> pd.DataFrame:
    f = wk.copy()
    f["minggu_ke"] = f.index.isocalendar().week.astype(int).values
    f["bulan_num"] = f.index.month
    f["lag_1_minggu"] = f["pendapatan"].shift(1)
    f["lag_2_minggu"] = f["pendapatan"].shift(2)
    f["rolling_2_minggu"] = f["pendapatan"].shift(1).rolling(2).mean()
    return f.dropna()


@st.cache_data(show_spinner="Melatih model Random Forest…")
def run_forecast(wk: pd.DataFrame):
    feat = make_features(wk)
    n_test = 3
    if len(feat) < n_test + 3:
        return None

    train, test = feat.iloc[:-n_test], feat.iloc[-n_test:]

    # Evaluasi pada 3 minggu penuh terakhir
    m_eval = RandomForestRegressor(n_estimators=100, random_state=42)
    m_eval.fit(train[FEATURES], train["pendapatan"])
    pred = m_eval.predict(test[FEATURES])
    y = test["pendapatan"].values
    nz = y != 0
    metrics = {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAPE": float(np.mean(np.abs((y[nz] - pred[nz]) / y[nz])) * 100) if nz.any() else float("nan"),
        "R2": float(r2_score(y, pred)),
    }

    # Latih ulang pada seluruh data, prediksi rekursif W+1 dan W+2
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(feat[FEATURES], feat["pendapatan"])

    hist = list(wk["pendapatan"].values)
    last_date = wk.index[-1]
    hari_aktif = int(round(wk["jumlah_hari_aktif"].median()))
    forecasts = []
    for k in (1, 2):
        dt = last_date + pd.Timedelta(weeks=k)
        row = pd.DataFrame([{
            "minggu_ke": int(dt.isocalendar()[1]),
            "bulan_num": dt.month,
            "jumlah_hari_aktif": hari_aktif,
            "lag_1_minggu": hist[-1],
            "lag_2_minggu": hist[-2],
            "rolling_2_minggu": (hist[-1] + hist[-2]) / 2,
        }])
        yhat = float(model.predict(row[FEATURES])[0])
        forecasts.append((dt, yhat))
        hist.append(yhat)

    return {
        "forecasts": forecasts,
        "metrics": metrics,
        "test_dates": list(test.index),
        "test_pred": list(pred),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. MUAT DATA
# ──────────────────────────────────────────────────────────────────────────────
header_slot = st.empty()  # diisi setelah filter & KPI dihitung

try:
    data = load_data(str(CSV_FILE), str(JSON_FILE))
except FileNotFoundError as e:
    st.error(f"File dataset tidak ditemukan: {e.filename}. Letakkan file di folder yang sama dengan app.py.")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()

if data.empty:
    st.error("Dataset penjualan kosong atau seluruh tanggal tidak valid.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# 6. CONTROL & FILTER BAR
# ──────────────────────────────────────────────────────────────────────────────
periods = sorted(data["bulan"].unique())
period_labels = {p: f"{BULAN_ID[p.month - 1]} {p.year}" for p in periods}
label_to_period = {v: k for k, v in period_labels.items()}
batch_opts = sorted(data["status_expired"].unique())

with st.container(border=True):
    c1, c2, c3 = st.columns([1.5, 1.2, 1.6], gap="medium")
    with c1:
        sel_months = st.multiselect("Periode Bulan", list(period_labels.values()),
                                    default=list(period_labels.values()))
    with c2:
        sel_batch = st.multiselect("Status Batch", batch_opts, default=batch_opts)

    sel_periods = [label_to_period[m] for m in sel_months]
    df = data[data["bulan"].isin(sel_periods) & data["status_expired"].isin(sel_batch)].copy()

    with c3:
        if df.empty:
            tx, units, sku = 0, 0, 0
        else:
            tx = df["id_fakta"].nunique() if "id_fakta" in df.columns else len(df)
            units = df["jumlah"].sum()
            sku = df["kode_produk"].nunique()
        st.markdown(h(f"""
        <div class="ctrl-stats">
            <div class="stat-mini"><div class="l">Total Transaksi</div><div class="v">{num(tx)}</div></div>
            <div class="stat-mini"><div class="l">Total Unit Terjual</div><div class="v">{num(units)}</div></div>
            <div class="stat-mini"><div class="l">Jumlah SKU Aktif</div><div class="v">{num(sku)}</div></div>
        </div>"""), unsafe_allow_html=True)

if df.empty:
    header_slot.markdown(h("""
    <div class="topbar"><div class="brand"><div class="logo">BI</div>
    <div><div class="brand-title">Apotek Executive Analytics</div>
    <div class="brand-sub">Balanced Scorecard &amp; proyeksi pendapatan berbasis AI</div></div></div></div>"""),
                         unsafe_allow_html=True)
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih. Silakan pilih minimal satu periode dan satu status batch.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# 7. PERHITUNGAN 5 KPI
# ──────────────────────────────────────────────────────────────────────────────
total_omzet = float(df["total_penjualan"].sum())
total_laba = float(df["laba"].sum())
margin = (total_laba / total_omzet * 100) if total_omzet else 0.0

# KPI 3 — Top 10 produk laba tertinggi
prod_cols = ["kode_produk", "nama_produk", "status_stok", "stok_akhir", "stok_minimum", "lokasi_rak"]
for c in prod_cols:
    if c not in df.columns:
        df[c] = np.nan
top10 = (
    df.groupby(["kode_produk", "nama_produk"], as_index=False)
    .agg(laba=("laba", "sum"), omzet=("total_penjualan", "sum"), unit=("jumlah", "sum"),
         status_stok=("status_stok", "first"), stok_akhir=("stok_akhir", "first"),
         stok_minimum=("stok_minimum", "first"), lokasi_rak=("lokasi_rak", "first"))
    .sort_values("laba", ascending=False)
    .head(10)
    .reset_index(drop=True)
)
n_menipis = int((top10["status_stok"] == "Stok Menipis").sum())

# KPI 4 — Rasio batch expired
omzet_expired = float(df.loc[df["status_expired"] == "Expired", "total_penjualan"].sum())
rasio_expired = (omzet_expired / total_omzet * 100) if total_omzet else 0.0

# KPI 5 — Forecast
weekly = build_weekly(df)
fc = run_forecast(weekly) if len(weekly) >= 1 else None
if fc:
    fc_vals = [v for _, v in fc["forecasts"]]
    fc_avg = float(np.mean(fc_vals))
    ok5 = fc_avg >= T_FORECAST
else:
    fc_vals, fc_avg, ok5 = [], 0.0, False

ok1 = total_omzet >= T_OMZET and total_laba >= T_LABA
ok2 = margin >= T_MARGIN
ok3 = n_menipis <= T_STOK_MENIPIS
ok4 = rasio_expired <= T_EXPIRED

prog1 = min(total_omzet / T_OMZET, total_laba / T_LABA) * 100
prog2 = margin / T_MARGIN * 100
prog3 = (10 - n_menipis) / 10 * 100
prog4 = max(0.0, 100 - rasio_expired)
prog5 = (fc_avg / T_FORECAST * 100) if fc else 0.0

kpis = [
    dict(no=1, kat="Keuangan", judul="Total Omzet & Laba Kotor", ok=ok1,
         val=rp_short(total_omzet),
         sub=f"Laba {rp_short(total_laba)} · Omzet {rp(total_omzet)}",
         prog=prog1, target=f"Omzet ≥ {rp_short(T_OMZET)} & Laba ≥ {rp_short(T_LABA)}",
         real=f"{rp_short(total_omzet)} / {rp_short(total_laba)}"),
    dict(no=2, kat="Keuangan", judul="Margin Laba Bersih", ok=ok2,
         val=f"{num(margin, 2)}%",
         sub=f"Laba {rp(total_laba)} dari omzet {rp(total_omzet)}",
         prog=prog2, target=f"≥ {num(T_MARGIN, 2)}%", real=f"{num(margin, 2)}%"),
    dict(no=3, kat="Proses Internal", judul="Kesiapan Stok Top 10 Produk Laba", ok=ok3,
         val=f"{n_menipis} Produk",
         sub=f"{n_menipis} dari 10 produk laba tertinggi berstatus Stok Menipis",
         prog=prog3, target="0 Produk Stok Menipis", real=f"{n_menipis} Produk"),
    dict(no=4, kat="Proses Internal", judul="Rasio Penjualan Batch Expired", ok=ok4,
         val=f"{num(rasio_expired, 2)}%",
         sub=f"Omzet expired {rp(omzet_expired)}",
         prog=prog4, target="0,00%", real=f"{num(rasio_expired, 2)}%"),
    dict(no=5, kat="Prediktif", judul="Proyeksi Pendapatan Mingguan (AI)", ok=ok5,
         val=rp_short(fc_avg) if fc else "N/A",
         sub=(f"Rata-rata W+1 & W+2 · {rp(fc_avg)}/minggu" if fc else "Data minggu penuh belum cukup untuk model"),
         prog=prog5, target=f"≥ {rp_short(T_FORECAST)}/minggu",
         real=rp_short(fc_avg) if fc else "N/A"),
]
n_ok = sum(k["ok"] for k in kpis)

# ──────────────────────────────────────────────────────────────────────────────
# 8. TOP NAV HEADER (diisi setelah KPI dihitung)
# ──────────────────────────────────────────────────────────────────────────────
score_cls = "good" if n_ok >= 4 else ("mid" if n_ok >= 2 else "bad")
header_slot.markdown(h(f"""
<div class="topbar">
    <div class="brand">
        <div class="logo">BI</div>
        <div>
            <div class="brand-title">Apotek Executive Analytics</div>
            <div class="brand-sub">Balanced Scorecard 5 KPI · Penjualan, stok &amp; proyeksi pendapatan berbasis AI</div>
        </div>
    </div>
    <div class="top-right">
        <span class="badge-date">📅 {fmt_date(df['tanggal'].min())} – {fmt_date(df['tanggal'].max())}</span>
        <span class="score {score_cls}">{n_ok} / 5 KPI Tercapai</span>
    </div>
</div>"""), unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# 9. KARTU KPI (CUSTOM HTML)
# ──────────────────────────────────────────────────────────────────────────────
cards = ""
for k in kpis:
    cls = "ok" if k["ok"] else "bad"
    cards += h(f"""
    <div class="kpi">
        <div class="kpi-top">
            <span class="kpi-label">KPI {k['no']} · {esc(k['kat'])}</span>
            {pill(k['ok'])}
        </div>
        <div class="kpi-title">{esc(k['judul'])}</div>
        <div class="kpi-value">{esc(k['val'])}</div>
        <div class="kpi-sub">{esc(k['sub'])}</div>
        <div class="bar"><div class="{cls}" style="width:{max(2, min(100, k['prog'])):.1f}%"></div></div>
        <div class="kpi-foot"><span>Target {esc(k['target'])}</span><b>{min(k['prog'], 999):.0f}%</b></div>
    </div>""")
st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# 10. SECTION 1 — KINERJA KEUANGAN & INVENTORI (GRID 2×2)
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(h("""<div class="sec-title">Kinerja Keuangan &amp; Inventori</div>
<div class="sec-sub">Tren bulanan omzet, margin, kesiapan stok produk unggulan, dan komposisi batch.</div>"""),
            unsafe_allow_html=True)

monthly = (
    df.groupby("bulan")
    .agg(omzet=("total_penjualan", "sum"), laba=("laba", "sum"))
    .reset_index()
    .sort_values("bulan")
)
monthly["label"] = monthly["bulan"].apply(lambda p: f"{BULAN_SHORT[p.month - 1]} {p.year}")
monthly["margin"] = np.where(monthly["omzet"] > 0, monthly["laba"] / monthly["omzet"] * 100, 0)

g1, g2 = st.columns(2, gap="small")

# 1) Grouped bar — Omzet & Laba bulanan
with g1:
    with st.container(border=True):
        st.markdown(card_head("Tren Omzet & Laba Kotor Bulanan", "Dalam juta rupiah", "KPI 1"), unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_bar(x=monthly["label"], y=monthly["omzet"] / 1e6, name="Omzet", marker_color=TEAL,
                    customdata=monthly["omzet"], hovertemplate="%{x}<br>Omzet: Rp %{customdata:,.0f}<extra></extra>")
        fig.add_bar(x=monthly["label"], y=monthly["laba"] / 1e6, name="Laba Kotor", marker_color=TEAL_SOFT,
                    customdata=monthly["laba"], hovertemplate="%{x}<br>Laba: Rp %{customdata:,.0f}<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06)
        fig.update_yaxes(title_text="Juta Rp", title_font=dict(size=11, color="#94A3B8"))
        fig.add_hline(y=T_OMZET / 1e6, line_dash="dot", line_color=SLATE, line_width=1,
                      annotation_text="Target omzet bulanan", annotation_position="top left",
                      annotation_font=dict(size=10, color=SLATE))
        st.plotly_chart(style_fig(fig), use_container_width=True, config=PLOT_CONFIG)

# 2) Area line — Margin %
with g2:
    with st.container(border=True):
        st.markdown(card_head("Tren Margin Laba Bersih (%)", "Garis putus-putus = target 30%", "KPI 2"), unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["label"], y=monthly["margin"], mode="lines+markers", name="Margin %",
            line=dict(color=TEAL, width=3, shape="spline"), marker=dict(size=7, color=TEAL),
            fill="tozeroy", fillcolor="rgba(15,118,110,0.10)",
            hovertemplate="%{x}<br>Margin: %{y:.2f}%<extra></extra>"))
        fig.add_hline(y=T_MARGIN, line_dash="dash", line_color=ROSE, line_width=1.5,
                      annotation_text="Target 30%", annotation_position="top right",
                      annotation_font=dict(size=11, color=ROSE))
        ymax = max(monthly["margin"].max(), T_MARGIN) * 1.2
        fig.update_yaxes(range=[0, ymax], ticksuffix="%")
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True, config=PLOT_CONFIG)

g3, g4 = st.columns(2, gap="small")

# 3) Horizontal bar — Top 10 laba
STOK_COLOR = {"Aman": TEAL, "Stok Menipis": ROSE, "Tidak Ada Data": "#94A3B8"}
with g3:
    with st.container(border=True):
        st.markdown(card_head("Top 10 Produk Penyumbang Laba", "Warna menunjukkan status stok", "KPI 3"), unsafe_allow_html=True)
        t = top10.copy()
        t["nama_s"] = t["nama_produk"].apply(short_name)
        fig = go.Figure()
        for status in ["Aman", "Stok Menipis", "Tidak Ada Data"]:
            sub = t[t["status_stok"] == status]
            if sub.empty:
                continue
            fig.add_bar(
                y=sub["nama_s"], x=sub["laba"] / 1e6, orientation="h", name=status,
                marker_color=STOK_COLOR[status],
                text=[f"{num(v / 1e6, 2)} Jt" for v in sub["laba"]], textposition="outside",
                textfont=dict(size=10, color="#475569"), cliponaxis=False,
                customdata=np.stack([sub["laba"], sub["stok_akhir"].fillna(-1), sub["stok_minimum"].fillna(-1)], axis=-1),
                hovertemplate="%{y}<br>Laba: Rp %{customdata[0]:,.0f}<br>Stok akhir: %{customdata[1]:,.0f} "
                              "(min %{customdata[2]:,.0f})<extra></extra>")
        fig.update_layout(bargap=0.3)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=True, gridcolor=GRID, title_text="Juta Rp",
                         title_font=dict(size=11, color="#94A3B8"))
        fig = style_fig(fig, height=380)
        fig.update_yaxes(showgrid=False)
        fig.update_layout(margin=dict(l=8, r=40, t=30, b=8))
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

# 4) Donut — Komposisi omzet per status batch
BATCH_COLOR = {"Aktif": TEAL, "Expired": ROSE, "Non-Batch": "#94A3B8"}
with g4:
    with st.container(border=True):
        st.markdown(card_head("Komposisi Omzet per Status Batch", "Proporsi omzet berdasarkan status batch", "KPI 4"),
                    unsafe_allow_html=True)
        comp = df.groupby("status_expired", as_index=False)["total_penjualan"].sum()
        fig = go.Figure(go.Pie(
            labels=comp["status_expired"], values=comp["total_penjualan"], hole=0.70, sort=False,
            marker=dict(colors=[BATCH_COLOR.get(s, SLATE) for s in comp["status_expired"]],
                        line=dict(color="#FFFFFF", width=2)),
            textinfo="percent", textfont=dict(size=12, color="#FFFFFF"),
            hovertemplate="%{label}<br>Rp %{value:,.0f} (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<span style='font-size:12px;color:#64748B'>Total Omzet</span><br>"
                                f"<b style='font-size:22px'>{rp_short(total_omzet)}</b>",
                           x=0.5, y=0.5, showarrow=False, font=dict(family="Inter, sans-serif", color="#0F172A"))
        fig = style_fig(fig, height=380)
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5))
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

# ──────────────────────────────────────────────────────────────────────────────
# 11. SECTION 2 — PERAMALAN PENDAPATAN AI & EVALUASI MODEL
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(h("""<div class="sec-title">Peramalan Pendapatan AI &amp; Evaluasi Model</div>
<div class="sec-sub">Random Forest Regressor (100 pohon) dengan fitur kalender &amp; lag mingguan, prediksi rekursif 2 minggu ke depan.</div>"""),
            unsafe_allow_html=True)

s2a, s2b = st.columns([1.5, 1], gap="small")

with s2a:
    with st.container(border=True):
        st.markdown(card_head("Pendapatan Mingguan Aktual & Proyeksi", "Minggu penuh (≥ 5 hari aktif) · Juta rupiah",
                              "KPI 5"), unsafe_allow_html=True)
        if len(weekly) == 0:
            st.info("Tidak ada minggu penuh (≥ 5 hari aktif) pada rentang data terpilih.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=weekly.index, y=weekly["pendapatan"] / 1e6, mode="lines+markers", name="Aktual",
                line=dict(color=TEAL, width=3), marker=dict(size=6),
                customdata=weekly["pendapatan"],
                hovertemplate="Minggu s/d %{x|%d %b %Y}<br>Aktual: Rp %{customdata:,.0f}<extra></extra>"))
            if fc:
                fx = [weekly.index[-1]] + [d for d, _ in fc["forecasts"]]
                fy = [weekly["pendapatan"].iloc[-1]] + fc_vals
                fig.add_trace(go.Scatter(
                    x=fx, y=[v / 1e6 for v in fy], mode="lines+markers", name="Proyeksi W+1 & W+2",
                    line=dict(color=AMBER, width=3, dash="dash"),
                    marker=dict(size=9, symbol="diamond", color=AMBER),
                    customdata=fy,
                    hovertemplate="Minggu s/d %{x|%d %b %Y}<br>Proyeksi: Rp %{customdata:,.0f}<extra></extra>"))
            fig.add_hline(y=T_FORECAST / 1e6, line_dash="dot", line_color=ROSE, line_width=1.5,
                          annotation_text="Target Rp 2,5 Jt/minggu", annotation_position="top left",
                          annotation_font=dict(size=10.5, color=ROSE))
            fig.update_yaxes(title_text="Juta Rp", title_font=dict(size=11, color="#94A3B8"), rangemode="tozero")
            fig.update_xaxes(tickformat="%d %b %y")
            st.plotly_chart(style_fig(fig, height=400), use_container_width=True, config=PLOT_CONFIG)

with s2b:
    with st.container(border=True):
        st.markdown(card_head("Hasil Proyeksi", "Estimasi pendapatan 2 minggu ke depan"), unsafe_allow_html=True)
        if fc:
            rows = ""
            for i, (d, v) in enumerate(fc["forecasts"], start=1):
                ok = v >= T_FORECAST
                selisih = v - T_FORECAST
                sign = "+" if selisih >= 0 else "−"
                rows += h(f"""
                <tr>
                    <td><b>W+{i}</b></td>
                    <td class="muted">s/d {fmt_date(d)}</td>
                    <td class="num"><b>{rp(v)}</b></td>
                    <td class="num muted">{sign}{rp(abs(selisih))}</td>
                    <td>{pill(ok)}</td>
                </tr>""")
            st.markdown(h(f"""
            <div class="tbl-wrap"><table class="tbl">
            <thead><tr><th>Minggu</th><th>Periode</th><th class="num">Proyeksi</th><th class="num">vs Target</th><th>Status</th></tr></thead>
            <tbody>{rows}</tbody></table></div>"""), unsafe_allow_html=True)

            m = fc["metrics"]
            mape_txt = f"{num(m['MAPE'], 2)}%" if not np.isnan(m["MAPE"]) else "N/A"
            st.markdown(h(f"""
            <div class="metric-grid">
                <div class="metric"><div class="l">MAE</div><div class="v">{rp_short(m['MAE'])}</div><div class="d">Rata-rata selisih absolut</div></div>
                <div class="metric"><div class="l">RMSE</div><div class="v">{rp_short(m['RMSE'])}</div><div class="d">Akar rata-rata kuadrat error</div></div>
                <div class="metric"><div class="l">MAPE</div><div class="v">{mape_txt}</div><div class="d">Persentase error rata-rata</div></div>
                <div class="metric"><div class="l">R² Score</div><div class="v">{num(m['R2'], 3)}</div><div class="d">Uji pada 3 minggu terakhir</div></div>
            </div>"""), unsafe_allow_html=True)
        else:
            st.info("Model memerlukan minimal 6 minggu penuh (setelah pembentukan lag) untuk dilatih dan dievaluasi. "
                    "Perluas filter periode untuk mengaktifkan proyeksi.")

# ──────────────────────────────────────────────────────────────────────────────
# 12. SECTION 3 — DETAIL INVENTORI, REKOMENDASI & REKAP KPI
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(h("""<div class="sec-title">Detail Inventori Top 10, Rekomendasi Strategis &amp; Rekap KPI</div>
<div class="sec-sub">Ringkasan tindakan prioritas yang dihasilkan otomatis dari data terfilter.</div>"""),
            unsafe_allow_html=True)

# Tabel inventori Top 10
with st.container(border=True):
    st.markdown(card_head("Detail Inventori Top 10 Produk Laba Tertinggi", "Status stok & lokasi rak", "KPI 3"),
                unsafe_allow_html=True)
    rows = ""
    for i, r in top10.iterrows():
        status = r["status_stok"]
        if status == "Aman":
            badge = '<span class="pill ok">Aman</span>'
        elif status == "Stok Menipis":
            badge = '<span class="pill bad">Stok Menipis</span>'
        else:
            badge = f'<span class="pill mid">{esc(status)}</span>'
        sa = num(r["stok_akhir"]) if pd.notna(r["stok_akhir"]) else "–"
        sm = num(r["stok_minimum"]) if pd.notna(r["stok_minimum"]) else "–"
        rak = esc(r["lokasi_rak"]) if pd.notna(r["lokasi_rak"]) else "–"
        rows += h(f"""
        <tr>
            <td class="muted">{i + 1}</td>
            <td><b>{esc(r['nama_produk'])}</b><div class="card-sub">{esc(r['kode_produk'])}</div></td>
            <td class="num">{num(r['unit'])}</td>
            <td class="num">{rp(r['laba'])}</td>
            <td class="num">{sa}</td>
            <td class="num">{sm}</td>
            <td>{rak}</td>
            <td>{badge}</td>
        </tr>""")
    st.markdown(h(f"""
    <div class="tbl-wrap"><table class="tbl">
    <thead><tr><th>#</th><th>Produk</th><th class="num">Unit Terjual</th><th class="num">Total Laba</th>
    <th class="num">Stok Akhir</th><th class="num">Stok Min.</th><th>Lokasi Rak</th><th>Status Stok</th></tr></thead>
    <tbody>{rows}</tbody></table></div>"""), unsafe_allow_html=True)

# Rekomendasi strategis dinamis
prod_all = df.groupby("nama_produk", as_index=False).agg(omzet=("total_penjualan", "sum"), laba=("laba", "sum"))
prod_all["margin"] = np.where(prod_all["omzet"] > 0, prod_all["laba"] / prod_all["omzet"] * 100, np.nan)
base = prod_all[prod_all["omzet"] >= prod_all["omzet"].median()].dropna(subset=["margin"])
low_margin = base.loc[base["margin"].idxmin()] if not base.empty else None


def prio_pill(level: str) -> str:
    cls = {"Prioritas Tinggi": "bad", "Prioritas Sedang": "mid", "Prioritas Rendah": "ok"}[level]
    return f'<span class="pill {cls}">{level}</span>'


recs = []

# Rekomendasi 1 — Stok
if n_menipis > 0:
    names = top10.loc[top10["status_stok"] == "Stok Menipis", "nama_produk"].tolist()
    shown = ", ".join(short_name(n, 28) for n in names[:3]) + (f" dan {len(names) - 3} lainnya" if len(names) > 3 else "")
    recs.append(("📦", "Restock Produk Unggulan", "Prioritas Tinggi",
                 f"{n_menipis} dari 10 produk penyumbang laba tertinggi berstatus Stok Menipis ({shown}). "
                 f"Segera lakukan pemesanan ulang agar tidak kehilangan penjualan produk berlaba besar."))
else:
    recs.append(("📦", "Pertahankan Kesiapan Stok", "Prioritas Rendah",
                 "Seluruh Top 10 produk laba tertinggi berstatus Aman. Pertahankan siklus pemesanan ulang "
                 "dan pantau stok minimum secara berkala."))

# Rekomendasi 2 — Expired
if rasio_expired > 0:
    lvl = "Prioritas Tinggi" if rasio_expired > 5 else "Prioritas Sedang"
    recs.append(("⏳", "Tangani Penjualan Batch Expired", lvl,
                 f"Omzet dari batch expired mencapai {rp(omzet_expired)} ({num(rasio_expired, 2)}% dari total omzet; target 0%). "
                 f"Perketat pengecekan tanggal kedaluwarsa di kasir, terapkan prinsip FEFO, dan tarik batch yang melewati masa edar."))
else:
    recs.append(("⏳", "Kontrol Batch Terjaga", "Prioritas Rendah",
                 "Tidak ada omzet dari batch expired pada periode ini. Lanjutkan prosedur FEFO dan audit tanggal kedaluwarsa rutin."))

# Rekomendasi 3 — Margin / proyeksi
if not ok2:
    gap = T_MARGIN - margin
    lvl = "Prioritas Tinggi" if gap > 5 else "Prioritas Sedang"
    extra = (f" Produk dengan margin terendah di antara produk berpenjualan besar: {short_name(low_margin['nama_produk'], 32)} "
             f"({num(low_margin['margin'], 1)}%).") if low_margin is not None else ""
    recs.append(("📉", "Tingkatkan Margin Laba", lvl,
                 f"Margin saat ini {num(margin, 2)}%, di bawah target {num(T_MARGIN, 0)}% (selisih {num(gap, 2)} poin)."
                 f"{extra} Tinjau harga jual, negosiasi harga beli, dan dorong produk bermargin tinggi."))
elif fc and not ok5:
    recs.append(("📈", "Dorong Penjualan Mingguan", "Prioritas Sedang",
                 f"Rata-rata proyeksi {rp(fc_avg)}/minggu masih di bawah target {rp(T_FORECAST)}. "
                 f"Pertimbangkan promosi bundling atau program loyalitas pada produk unggulan."))
else:
    recs.append(("📈", "Pertahankan Momentum Kinerja", "Prioritas Rendah",
                 f"Margin {num(margin, 2)}% memenuhi target dan proyeksi pendapatan mingguan berada di jalur target. "
                 f"Fokus pada konsistensi layanan dan ketersediaan produk."))

r_cols = st.columns(3, gap="small")
for col, (ico, title, lvl, text) in zip(r_cols, recs):
    with col:
        with st.container(border=True):
            st.markdown(h(f"""
            <div class="rec">
                <div class="rec-top"><div class="rec-ico">{ico}</div>{prio_pill(lvl)}</div>
                <div class="rec-title">{esc(title)}</div>
                <div class="rec-text">{esc(text)}</div>
            </div>"""), unsafe_allow_html=True)

# Rekap KPI
with st.container(border=True):
    st.markdown(card_head("Rekapitulasi 5 KPI Balanced Scorecard", f"{n_ok} dari 5 KPI tercapai pada filter aktif"),
                unsafe_allow_html=True)
    rows = ""
    csv_rows = []
    for k in kpis:
        rows += h(f"""
        <tr>
            <td class="muted">KPI {k['no']}</td>
            <td class="muted">{esc(k['kat'])}</td>
            <td><b>{esc(k['judul'])}</b></td>
            <td>{esc(k['target'])}</td>
            <td><b>{esc(k['real'])}</b></td>
            <td class="num">{min(k['prog'], 999):.0f}%</td>
            <td>{pill(k['ok'])}</td>
        </tr>""")
        csv_rows.append({
            "KPI": f"KPI {k['no']}", "Perspektif": k["kat"], "Indikator": k["judul"],
            "Target": k["target"], "Realisasi": k["real"],
            "Pencapaian (%)": round(min(k["prog"], 999), 1),
            "Status": "TERCAPAI" if k["ok"] else "BELUM TERCAPAI",
        })
    st.markdown(h(f"""
    <div class="tbl-wrap"><table class="tbl">
    <thead><tr><th>Kode</th><th>Perspektif</th><th>Indikator</th><th>Target</th><th>Realisasi</th>
    <th class="num">Pencapaian</th><th>Status</th></tr></thead>
    <tbody>{rows}</tbody></table></div>"""), unsafe_allow_html=True)

    rekap_df = pd.DataFrame(csv_rows)
    st.download_button(
        "⬇ Unduh Rekap KPI (.csv)",
        data=rekap_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="rekap_kpi_balanced_scorecard.csv",
        mime="text/csv",
    )

st.markdown('<div class="footnote">Apotek Executive Analytics · Data diperbarui sesuai berkas sumber · '
            'Model: RandomForestRegressor (n_estimators=100, random_state=42)</div>', unsafe_allow_html=True)
