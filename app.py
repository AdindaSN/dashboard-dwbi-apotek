import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Apotek BI Suite | Executive Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 2. CLEAN EXECUTIVE THEME & SIDEBAR NAVIGATION CSS
# ==============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Global Canvas & Typography */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #0F172A !important;
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #F4F7FA !important;
        }
        [data-testid="stHeader"] {
            background-color: rgba(244, 247, 250, 0.85) !important;
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 1.8rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            max-width: 1440px;
        }

        /* Sidebar Styling (Clean White SaaS Sidebar) */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.2rem;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 1.1rem;
        }
        .sidebar-logo {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, #0F766E, #0D9488);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.95rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(15, 118, 110, 0.25);
        }
        .sidebar-brand-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 1px;
        }
        .sidebar-section-label {
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8 !important;
            margin-top: 1rem;
            margin-bottom: 0.45rem;
        }
        .sidebar-divider {
            border-top: 1px solid #E2E8F0;
            margin: 1rem 0 0.8rem 0;
        }

        /* Sidebar Navigation Buttons */
        [data-testid="stSidebar"] .stButton {
            margin-bottom: 0.25rem;
        }
        [data-testid="stSidebar"] .stButton button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.55rem 0.85rem !important;
            border-radius: 8px !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
            transition: all 0.15s ease !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] .stButton button p {
            font-size: 0.85rem !important;
            margin: 0 !important;
        }
        /* Inactive Menu Item */
        [data-testid="stSidebar"] button[kind="secondary"],
        [data-testid="stSidebar"] button[data-testid="baseButton-secondary"],
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: transparent !important;
            color: #475569 !important;
            border: 1px solid transparent !important;
        }
        [data-testid="stSidebar"] button[kind="secondary"]:hover,
        [data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        /* Active Menu Item */
        [data-testid="stSidebar"] button[kind="primary"],
        [data-testid="stSidebar"] button[data-testid="baseButton-primary"],
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background-color: #F0FDFA !important;
            color: #0F766E !important;
            border: 1px solid #CCFBF1 !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebar"] button[kind="primary"] p,
        [data-testid="stSidebar"] button[data-testid="baseButton-primary"] p,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
            color: #0F766E !important;
            font-weight: 600 !important;
        }

        /* Sidebar Dataset Stat Box */
        .sidebar-stat-box {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
            margin-top: 0.7rem;
        }
        .sidebar-stat-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.77rem;
            padding: 0.22rem 0;
            color: #64748B;
        }
        .sidebar-stat-val {
            font-weight: 600;
            color: #0F172A;
        }

        /* Clean Multiselect Overrides */
        [data-baseweb="select"] > div {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            color: #0F172A !important;
        }
        [data-baseweb="tag"] {
            background-color: #E0F2FE !important;
            color: #0369A1 !important;
            border: 1px solid #BAE6FD !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
        }
        [data-baseweb="tag"] span { color: #0369A1 !important; }
        [data-baseweb="tag"] svg { fill: #0369A1 !important; }
        [data-baseweb="popover"], ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        li[role="option"] { color: #0F172A !important; }
        li[role="option"]:hover { background-color: #F1F5F9 !important; }

        /* Top Executive Page Header */
        .exec-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 1rem;
            padding-bottom: 1.1rem;
            margin-bottom: 1.3rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .exec-kicker {
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #0F766E;
            margin-bottom: 4px;
        }
        .exec-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }
        .exec-subtitle {
            font-size: 0.85rem;
            color: #64748B;
            margin-top: 4px;
        }
        .header-meta-group {
            display: flex;
            gap: 0.55rem;
            flex-wrap: wrap;
        }
        .header-pill {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.4rem 0.78rem;
            font-size: 0.77rem;
            color: #475569;
            font-weight: 500;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .header-pill strong { color: #0F172A; }

        /* KPI Cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.07);
        }
        .kpi-top-ok { border-top: 3px solid #059669; }
        .kpi-top-no { border-top: 3px solid #DC2626; }
        .kpi-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 6px;
            margin-bottom: 0.6rem;
        }
        .kpi-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .kpi-value {
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.77rem;
            color: #475569;
            margin-bottom: 0.65rem;
        }
        .kpi-footer {
            border-top: 1px solid #F1F5F9;
            padding-top: 0.5rem;
            font-size: 0.73rem;
            color: #64748B;
        }
        .pill-ok {
            background-color: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.67rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .pill-no {
            background-color: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.67rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Executive Alert Strip */
        .alert-strip {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            font-size: 0.83rem;
            color: #78350F;
            margin-bottom: 1.1rem;
            line-height: 1.5;
        }
        .alert-strip strong { color: #92400E; }

        /* Chart & Section Cards */
        .chart-card-header { margin-bottom: 0.35rem; }
        .chart-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0;
        }
        .chart-desc {
            font-size: 0.77rem;
            color: #64748B;
            margin-top: 2px;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
            padding: 1.15rem 1.25rem !important;
        }

        /* Eval Metric Grid */
        .eval-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.65rem;
            margin-top: 0.6rem;
        }
        .eval-box {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.7rem 0.85rem;
        }
        .eval-label {
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .eval-val {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 2px;
        }

        /* Executive HTML Tables */
        .bi-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
            margin-top: 0.4rem;
        }
        .bi-table thead th {
            text-align: left;
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            background-color: #F8FAFC;
            padding: 0.65rem 0.8rem;
            border-top: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
        }
        .bi-table tbody td {
            padding: 0.65rem 0.8rem;
            border-bottom: 1px solid #F1F5F9;
            color: #1E293B;
            vertical-align: middle;
        }
        .bi-table tbody tr:hover { background-color: #F8FAFC; }
        .text-right { text-align: right !important; }
        .font-mono { font-variant-numeric: tabular-nums; font-weight: 600; }

        /* Recommendation Cards */
        .rec-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .rec-tag {
            display: inline-block;
            font-size: 0.67rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 3px 9px;
            border-radius: 6px;
            margin-bottom: 0.6rem;
        }
        .rec-tag-high { background-color: #FEF2F2; color: #991B1B; }
        .rec-tag-med  { background-color: #FFFBEB; color: #92400E; }
        .rec-tag-opt  { background-color: #ECFDF5; color: #065F46; }
        .rec-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.5rem 0;
        }
        .rec-body {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.55;
            margin: 0;
            padding-left: 1.1rem;
        }
        .rec-body li { margin-bottom: 0.35rem; }

        /* Download Button */
        .stDownloadButton button {
            background-color: #0F766E !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 0.82rem !important;
            padding: 0.45rem 1rem !important;
        }
        .stDownloadButton button:hover {
            background-color: #115E59 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 3. HELPER FORMATTER & LOAD DATA
# ==============================================================================
def fmt_rp(val: float) -> str:
    return f"Rp {val:,.0f}".replace(",", ".")


def fmt_rp_short(val: float) -> str:
    if abs(val) >= 1_000_000_000:
        return f"Rp {val / 1_000_000_000:.2f} M".replace(".", ",")
    if abs(val) >= 1_000_000:
        return f"Rp {val / 1_000_000:.2f} Jt".replace(".", ",")
    if abs(val) >= 1_000:
        return f"Rp {val / 1_000:.0f} Rb".replace(".", ",")
    return fmt_rp(val)


def status_pill(status: str) -> str:
    if status == "TERCAPAI":
        return '<span class="pill-ok">✓ Tercapai</span>'
    return '<span class="pill-no">✕ Belum Tercapai</span>'


def stock_pill(status: str) -> str:
    if status == "Aman":
        return '<span class="pill-ok">Aman</span>'
    return '<span class="pill-no">Stok Menipis</span>'


@st.cache_data
def load_data():
    df_transaksi = pd.read_csv("vw_dataset_penjualan.csv", sep=None, engine="python")
    with open("data_pendukung_stok_obat.json", "r", encoding="utf-8") as f:
        df_stok = pd.DataFrame(json.load(f))

    df_transaksi["kode_produk"] = df_transaksi["kode_produk"].astype(str)
    df_stok["kode_produk"] = df_stok["kode_produk"].astype(str)

    df = pd.merge(
        df_transaksi,
        df_stok[["kode_produk", "stok_awal", "stok_akhir", "stok_minimum", "status_stok", "lokasi_rak"]],
        on="kode_produk",
        how="left",
    )
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["bulan"] = df["tanggal"].dt.to_period("M").astype(str)
    df["minggu_mulai"] = df["tanggal"].dt.to_period("W-SUN").apply(lambda r: r.start_time)
    return df, df_stok


try:
    df_raw, df_stok_raw = load_data()
except Exception as e:
    st.error(
        f"Gagal memuat dataset: {e}. Pastikan 'vw_dataset_penjualan.csv' dan "
        "'data_pendukung_stok_obat.json' berada di direktori yang sama dengan app.py."
    )
    st.stop()


# ==============================================================================
# 4. SIDEBAR: BRAND + NAVIGASI HALAMAN + FILTER GLOBAL
# ==============================================================================
if "active_page" not in st.session_state:
    st.session_state.active_page = "overview"

NAV_ITEMS = [
    ("overview", "Executive Overview"),
    ("finance_stock", "Keuangan & Inventori"),
    ("forecast", "Proyeksi Pendapatan AI"),
    ("recommendations", "Rekomendasi & Rekap KPI"),
]

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">BI</div>
            <div>
                <div class="sidebar-brand-title">Apotek BI Suite</div>
                <div class="sidebar-brand-sub">DWBI Analytics · Kelompok 6</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Menu Navigasi</div>', unsafe_allow_html=True)
    for page_key, page_label in NAV_ITEMS:
        is_active = st.session_state.active_page == page_key
        if st.button(
            page_label,
            key=f"nav_{page_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_page = page_key
            st.rerun()

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label" style="margin-top:0;">Filter Periode</div>', unsafe_allow_html=True)
    bulan_list = sorted(df_raw["bulan"].unique())
    selected_bulan = st.multiselect(
        "Bulan Transaksi",
        options=bulan_list,
        default=bulan_list,
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section-label">Filter Status Batch</div>', unsafe_allow_html=True)
    status_batch_list = sorted(df_raw["status_expired"].dropna().unique())
    selected_batch = st.multiselect(
        "Status Batch",
        options=status_batch_list,
        default=status_batch_list,
        label_visibility="collapsed",
    )

df = df_raw[
    (df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))
].copy()

if df.empty:
    st.warning("Tidak ada data transaksi untuk kombinasi filter yang dipilih. Pilih minimal satu bulan dan status batch di sidebar.")
    st.stop()

with st.sidebar:
    tgl_min = df["tanggal"].min().strftime("%d %b %Y")
    tgl_max = df["tanggal"].max().strftime("%d %b %Y")
    st.markdown(
        f"""
        <div class="sidebar-stat-box">
            <div class="sidebar-section-label" style="margin-top:0;margin-bottom:0.35rem;">Dataset Aktif</div>
            <div class="sidebar-stat-row"><span>Periode</span><span class="sidebar-stat-val">{tgl_min} – {tgl_max}</span></div>
            <div class="sidebar-stat-row"><span>Transaksi</span><span class="sidebar-stat-val">{len(df):,} baris</span></div>
            <div class="sidebar-stat-row"><span>Unit Terjual</span><span class="sidebar-stat-val">{int(df['jumlah'].sum()):,} unit</span></div>
            <div class="sidebar-stat-row"><span>SKU Aktif</span><span class="sidebar-stat-val">{df['kode_produk'].nunique():,} produk</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 5. PERHITUNGAN 5 KPI & MODEL PREDIKTIF (RANDOM FOREST)
# ==============================================================================
target_omzet = 30_000_000
target_laba = 9_000_000
total_omzet = float(df["total_penjualan"].sum())
total_laba = float(df["laba"].sum())
status_kpi1 = "TERCAPAI" if (total_omzet >= target_omzet and total_laba >= target_laba) else "TIDAK TERCAPAI"

target_margin = 30.00
margin_laba = (total_laba / total_omzet) * 100 if total_omzet > 0 else 0.0
status_kpi2 = "TERCAPAI" if margin_laba >= target_margin else "TIDAK TERCAPAI"

top10_produk = (
    df.groupby(["nama_produk", "status_stok", "lokasi_rak"], dropna=False)
    .agg(
        total_unit=("jumlah", "sum"),
        total_omzet=("total_penjualan", "sum"),
        total_laba=("laba", "sum"),
        stok_akhir=("stok_akhir", "first"),
        stok_minimum=("stok_minimum", "first"),
    )
    .reset_index()
    .sort_values(by="total_laba", ascending=False)
    .head(10)
)
top10_menipis = top10_produk[top10_produk["status_stok"] == "Stok Menipis"]
status_kpi3 = "TERCAPAI" if len(top10_menipis) == 0 else "TIDAK TERCAPAI"

kpi_batch = (
    df.groupby("status_expired")
    .agg(
        jumlah_transaksi=("id_fakta", "count"),
        total_unit=("jumlah", "sum"),
        total_omzet=("total_penjualan", "sum"),
    )
    .reset_index()
)
kpi_batch["persentase_omzet"] = (kpi_batch["total_omzet"] / total_omzet) * 100
exp_row = kpi_batch[kpi_batch["status_expired"] == "Expired"]
realisasi_expired_pct = float(exp_row["persentase_omzet"].values[0]) if not exp_row.empty else 0.0
realisasi_expired_rp = float(exp_row["total_omzet"].values[0]) if not exp_row.empty else 0.0
status_kpi4 = "TERCAPAI" if realisasi_expired_pct == 0 else "TIDAK TERCAPAI"

# Model Prediktif Mingguan (KPI 5)
weekly_df = (
    df_raw.groupby("minggu_mulai")
    .agg(
        total_pendapatan=("total_penjualan", "sum"),
        total_laba=("laba", "sum"),
        jumlah_hari_aktif=("tanggal", "nunique"),
    )
    .reset_index()
    .sort_values("minggu_mulai")
    .reset_index(drop=True)
)
weekly_full = weekly_df[weekly_df["jumlah_hari_aktif"] >= 5].copy().reset_index(drop=True)
weekly_full["minggu_ke"] = np.arange(1, len(weekly_full) + 1)
weekly_full["bulan_num"] = weekly_full["minggu_mulai"].dt.month
weekly_full["lag_1_minggu"] = weekly_full["total_pendapatan"].shift(1)
weekly_full["lag_2_minggu"] = weekly_full["total_pendapatan"].shift(2)
weekly_full["rolling_2_minggu"] = weekly_full["total_pendapatan"].rolling(2).mean()
df_model = weekly_full.dropna().reset_index(drop=True)
fitur = ["minggu_ke", "bulan_num", "jumlah_hari_aktif", "lag_1_minggu", "lag_2_minggu", "rolling_2_minggu"]

split = len(df_model) - 3
X_train, X_test = df_model[fitur].iloc[:split], df_model[fitur].iloc[split:]
y_train, y_test = df_model["total_pendapatan"].iloc[:split], df_model["total_pendapatan"].iloc[split:]

rf_eval = RandomForestRegressor(n_estimators=100, random_state=42)
rf_eval.fit(X_train, y_train)
y_pred_test = rf_eval.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
r2 = r2_score(y_test, y_pred_test)

eval_table = pd.DataFrame(
    {
        "Minggu": df_model["minggu_mulai"].iloc[split:].dt.strftime("%d %b %Y"),
        "Aktual": y_test.values,
        "Prediksi": y_pred_test,
        "Selisih": np.abs(y_test.values - y_pred_test),
    }
)

full_rf = RandomForestRegressor(n_estimators=100, random_state=42)
full_rf.fit(df_model[fitur], df_model["total_pendapatan"])

target_mingguan = 2_500_000
history = weekly_full[["minggu_mulai", "minggu_ke", "total_pendapatan"]].copy()
prediksi_list = []
for step in range(1, 3):
    next_w = history["minggu_mulai"].max() + pd.Timedelta(days=7)
    next_k = history["minggu_ke"].max() + 1
    X_next = pd.DataFrame(
        [
            {
                "minggu_ke": next_k,
                "bulan_num": next_w.month,
                "jumlah_hari_aktif": 7,
                "lag_1_minggu": history["total_pendapatan"].iloc[-1],
                "lag_2_minggu": history["total_pendapatan"].iloc[-2],
                "rolling_2_minggu": history["total_pendapatan"].iloc[-2:].mean(),
            }
        ]
    )
    pred_rev = float(full_rf.predict(X_next)[0])
    prediksi_list.append(
        {
            "Horizon": f"Minggu +{step}",
            "Periode": f"{next_w.strftime('%d %b')} – {(next_w + pd.Timedelta(days=6)).strftime('%d %b %Y')}",
            "Awal_Minggu": next_w,
            "Prediksi_Pendapatan": pred_rev,
            "Target_Mingguan": target_mingguan,
            "Status": "TERCAPAI" if pred_rev >= target_mingguan else "TIDAK TERCAPAI",
        }
    )
    history = pd.concat(
        [history, pd.DataFrame({"minggu_mulai": [next_w], "minggu_ke": [next_k], "total_pendapatan": [pred_rev]})],
        ignore_index=True,
    )

df_pred = pd.DataFrame(prediksi_list)
status_kpi5 = "TERCAPAI" if (df_pred["Prediksi_Pendapatan"] >= target_mingguan).all() else "TIDAK TERCAPAI"
tercapai_count = sum(
    s == "TERCAPAI" for s in [status_kpi1, status_kpi2, status_kpi3, status_kpi4, status_kpi5]
)

monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100

PLOTLY_CFG = {"displayModeBar": False}
BASE_LAYOUT = dict(
    font=dict(family="Inter, sans-serif", color="#334155", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
)


# ==============================================================================
# 6. KOMPONEN REUSABLE (HEADER, KPI ROW, CHARTS)
# ==============================================================================
def render_page_header(kicker: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="exec-header">
            <div>
                <div class="exec-kicker">{kicker}</div>
                <h1 class="exec-title">{title}</h1>
                <div class="exec-subtitle">{subtitle}</div>
            </div>
            <div class="header-meta-group">
                <div class="header-pill">Periode: <strong>{len(selected_bulan)} Bulan</strong></div>
                <div class="header-pill">Skor KPI: <strong>{tercapai_count} / 5 Tercapai</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards():
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    cards_data = [
        (k1, "KPI 1 · Omzet & Laba", fmt_rp_short(total_omzet), f"Laba: {fmt_rp_short(total_laba)}", "Target ≥ Rp 30 Jt", status_kpi1),
        (k2, "KPI 2 · Margin Laba", f"{margin_laba:.2f}%".replace(".", ","), f"Selisih {margin_laba - target_margin:+.2f}% dr target".replace(".", ","), "Target ≥ 30,00%", status_kpi2),
        (k3, "KPI 3 · Stok Top 10", f"{len(top10_menipis)} Produk", "Berstatus stok menipis", "Target: 0 Produk", status_kpi3),
        (k4, "KPI 4 · Batch Expired", f"{realisasi_expired_pct:.2f}%".replace(".", ","), f"Nilai: {fmt_rp(realisasi_expired_rp)}", "Target: 0,00%", status_kpi4),
        (k5, "KPI 5 · Proyeksi W+1", fmt_rp_short(df_pred["Prediksi_Pendapatan"].iloc[0]), f"W+2: {fmt_rp_short(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Target ≥ Rp 2,5 Jt/mgg", status_kpi5),
    ]
    for col, label, val, sub, target_txt, stat in cards_data:
        top_cls = "kpi-top-ok" if stat == "TERCAPAI" else "kpi-top-no"
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {top_cls}">
                    <div>
                        <div class="kpi-head">
                            <span class="kpi-label">{label}</span>
                            {status_pill(stat)}
                        </div>
                        <div class="kpi-value">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    <div class="kpi-footer">{target_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def chart_omzet_laba(height=310):
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly_kpi["bulan"], y=monthly_kpi["total_penjualan"],
            name="Total Omzet", marker_color="#0F766E",
            hovertemplate="<b>%{x}</b><br>Omzet: Rp %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=monthly_kpi["bulan"], y=monthly_kpi["laba"],
            name="Laba Kotor", marker_color="#38BDF8",
            hovertemplate="<b>%{x}</b><br>Laba: Rp %{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT, barmode="group", bargap=0.28, bargroupgap=0.08, height=height,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
    )
    return fig


def chart_margin(height=310):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly_kpi["bulan"], y=monthly_kpi["margin_pct"],
            mode="lines+markers+text", name="Margin Laba",
            text=[f"{v:.1f}%" for v in monthly_kpi["margin_pct"]],
            textposition="top center", textfont=dict(size=11, color="#0F172A"),
            line=dict(color="#2563EB", width=3),
            marker=dict(size=8, color="#FFFFFF", line=dict(color="#2563EB", width=2.5)),
            fill="tozeroy", fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate="<b>%{x}</b><br>Margin: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=target_margin, line_dash="dash", line_color="#DC2626", line_width=1.5,
        annotation_text="Target 30%", annotation_position="bottom right", annotation_font_color="#DC2626",
    )
    y_top = max(float(monthly_kpi["margin_pct"].max()) + 10, 42)
    fig.update_layout(
        **BASE_LAYOUT, height=height, margin=dict(l=10, r=10, t=35, b=10), showlegend=False,
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, ticksuffix="%", range=[0, y_top]),
    )
    return fig


def chart_top10(height=360):
    top10_plot = top10_produk.sort_values("total_laba", ascending=True)
    fig = px.bar(
        top10_plot, x="total_laba", y="nama_produk", color="status_stok", orientation="h",
        color_discrete_map={"Aman": "#0F766E", "Stok Menipis": "#E11D48"},
        custom_data=["total_unit", "stok_akhir", "lokasi_rak"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>Total Laba: Rp %{x:,.0f}<br>Terjual: %{customdata[0]} unit"
            "<br>Sisa Stok: %{customdata[1]} unit<br>Lokasi: %{customdata[2]}<extra></extra>"
        )
    )
    fig.update_layout(
        **BASE_LAYOUT, height=height, margin=dict(l=10, r=15, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
        yaxis=dict(showgrid=False, title=None),
    )
    return fig


def chart_batch_donut(height=310):
    fig = px.pie(
        kpi_batch, values="total_omzet", names="status_expired", hole=0.62,
        color="status_expired",
        color_discrete_map={"Aktif": "#059669", "Non-Batch": "#0284C7", "Expired": "#E11D48"},
    )
    fig.update_traces(
        textposition="outside", textinfo="percent",
        hovertemplate="<b>%{label}</b><br>Omzet: Rp %{value:,.0f}<br>Proporsi: %{percent}<extra></extra>",
    )
    fig.update_layout(
        **BASE_LAYOUT, height=height, margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5, title=None),
        annotations=[
            dict(
                text=f"<b>{fmt_rp_short(total_omzet)}</b><br><span style='font-size:11px;color:#64748B'>Total Omzet</span>",
                x=0.5, y=0.5, font_size=14, showarrow=False,
            )
        ],
    )
    return fig


# ==============================================================================
# 7. ROUTING HALAMAN BERDASARKAN MENU SIDEBAR
# ==============================================================================
page = st.session_state.active_page

# ------------------------------------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# ------------------------------------------------------------------------------
if page == "overview":
    render_page_header(
        "Balanced Scorecard · Executive Overview",
        "Ringkasan Kinerja Penjualan & Inventori Apotek",
        "Pemantauan terpadu 5 KPI perspektif Keuangan, Proses Internal, dan Proyeksi AI",
    )

    render_kpi_cards()
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Alert strip jika ada KPI belum tercapai
    if status_kpi3 != "TERCAPAI" or status_kpi4 != "TERCAPAI":
        risk_name = top10_menipis.iloc[0]["nama_produk"] if not top10_menipis.empty else "-"
        st.markdown(
            f"""
            <div class="alert-strip">
                <strong>Perhatian Eksekutif:</strong> Terdapat <strong>2 KPI Proses Internal</strong> yang memerlukan tindakan segera —
                produk laba tertinggi <strong>{risk_name}</strong> berstatus <em>Stok Menipis</em> (KPI 3), serta masih tercatat
                <strong>{realisasi_expired_pct:.2f}% ({fmt_rp(realisasi_expired_rp)})</strong> omzet dari batch <em>Expired</em> (KPI 4).
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns([1.45, 1], gap="medium")
    with c_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Tren Omzet & Laba Kotor Bulanan</div>
                    <div class="chart-desc">Ringkasan kinerja pendapatan dan profitabilitas per bulan (KPI 1)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_omzet_laba(320), use_container_width=True, config=PLOTLY_CFG)

    with c_right:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Komposisi Omzet per Status Batch</div>
                    <div class="chart-desc">Proporsi penjualan batch aktif, non-batch, dan expired (KPI 4)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_batch_donut(320), use_container_width=True, config=PLOTLY_CFG)


# ------------------------------------------------------------------------------
# PAGE 2: KEUANGAN & INVENTORI (KPI 1–4 DETAIL)
# ------------------------------------------------------------------------------
elif page == "finance_stock":
    render_page_header(
        "Perspektif Keuangan & Proses Internal",
        "Analisis Detail Keuangan & Kesiapan Inventori",
        "Evaluasi mendalam tren omzet, margin profitabilitas, stok Top 10 produk, dan kualitas batch",
    )

    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Tren Omzet & Laba Kotor Bulanan (KPI 1)</div>
                    <div class="chart-desc">Perbandingan pendapatan kotor dan laba bersih operasional tiap periode</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_omzet_laba(300), use_container_width=True, config=PLOTLY_CFG)

    with r1_c2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Konsistensi Margin Laba Bersih (KPI 2)</div>
                    <div class="chart-desc">Pergerakan rasio margin terhadap ambang batas target 30,00%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_margin(300), use_container_width=True, config=PLOTLY_CFG)

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2 = st.columns([1.45, 1], gap="medium")
    with r2_c1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Top 10 Produk Penyumbang Laba & Status Stok (KPI 3)</div>
                    <div class="chart-desc">Pemetaan kontributor laba utama terhadap kesiapan stok pada rak apotek</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_top10(355), use_container_width=True, config=PLOTLY_CFG)

    with r2_c2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Proporsi Omzet per Status Batch (KPI 4)</div>
                    <div class="chart-desc">Identifikasi kebocoran transaksi pada batch kedaluwarsa</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_batch_donut(355), use_container_width=True, config=PLOTLY_CFG)

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            """
            <div class="chart-card-header">
                <div class="chart-title">Rincian Inventori Top 10 Produk Penyumbang Laba</div>
                <div class="chart-desc">Detail sisa stok, lokasi rak, dan kontribusi laba untuk prioritas restock</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        rows_html = ""
        for _, row in top10_produk.iterrows():
            stok_val = "-" if pd.isna(row["stok_akhir"]) else f"{int(row['stok_akhir'])} unit"
            rows_html += (
                f"<tr>"
                f"<td><strong>{row['nama_produk']}</strong></td>"
                f"<td>{row['lokasi_rak']}</td>"
                f"<td class='text-right font-mono'>{int(row['total_unit'])}</td>"
                f"<td class='text-right font-mono'>{fmt_rp(row['total_laba'])}</td>"
                f"<td class='text-right font-mono'>{stok_val}</td>"
                f"<td class='text-right'>{stock_pill(str(row['status_stok']))}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <table class="bi-table">
                <thead>
                    <tr>
                        <th>Nama Produk</th>
                        <th>Lokasi Rak</th>
                        <th class="text-right">Terjual</th>
                        <th class="text-right">Total Laba</th>
                        <th class="text-right">Stok Akhir</th>
                        <th class="text-right">Status Stok</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# PAGE 3: PROYEKSI PENDAPATAN AI (KPI 5)
# ------------------------------------------------------------------------------
elif page == "forecast":
    render_page_header(
        "Data Mining Prediktif · Random Forest Regressor",
        "Proyeksi Pendapatan Mingguan (KPI 5)",
        "Peramalan pendapatan 2 minggu ke depan berbasis fitur lag deret waktu dan validasi model",
    )

    p_left, p_right = st.columns([1.55, 1], gap="medium")
    with p_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Tren Pendapatan Aktual & Proyeksi W+1 – W+2</div>
                    <div class="chart-desc">Menggunakan agregasi minggu penuh (≥ 5 hari transaksi aktif) dengan target Rp 2,5 Jt/minggu</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig5 = go.Figure()
            fig5.add_trace(
                go.Scatter(
                    x=weekly_full["minggu_mulai"], y=weekly_full["total_pendapatan"],
                    mode="lines+markers", name="Aktual Mingguan",
                    line=dict(color="#0F766E", width=2.8), marker=dict(size=7, color="#0F766E"),
                    hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>",
                )
            )
            fig5.add_trace(
                go.Scatter(
                    x=[weekly_full["minggu_mulai"].iloc[-1]] + list(df_pred["Awal_Minggu"]),
                    y=[weekly_full["total_pendapatan"].iloc[-1]] + list(df_pred["Prediksi_Pendapatan"]),
                    mode="lines+markers", name="Proyeksi W+1 & W+2",
                    line=dict(color="#2563EB", width=2.8, dash="dash"),
                    marker=dict(symbol="diamond", size=9, color="#2563EB"),
                    hovertemplate="<b>%{x|%d %b %Y}</b><br>Proyeksi: Rp %{y:,.0f}<extra></extra>",
                )
            )
            fig5.add_hline(
                y=target_mingguan, line_dash="dot", line_color="#059669", line_width=1.6,
                annotation_text="Target Rp 2,5 Jt/minggu", annotation_position="bottom right", annotation_font_color="#059669",
            )
            fig5.update_layout(
                **BASE_LAYOUT, height=390, margin=dict(l=10, r=15, t=35, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
                xaxis=dict(showgrid=False, title=None),
                yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
            )
            st.plotly_chart(fig5, use_container_width=True, config=PLOTLY_CFG)

    with p_right:
        with st.container(border=True):
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Hasil Proyeksi 2 Minggu Ke Depan</div>
                    <div class="chart-desc">Status pencapaian terhadap target pendapatan mingguan</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            pred_rows_html = ""
            for _, row in df_pred.iterrows():
                pred_rows_html += (
                    f"<tr>"
                    f"<td><strong>{row['Horizon']}</strong><br><span style='font-size:0.73rem;color:#64748B'>{row['Periode']}</span></td>"
                    f"<td class='text-right font-mono'>{fmt_rp(row['Prediksi_Pendapatan'])}</td>"
                    f"<td class='text-right'>{status_pill(row['Status'])}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <table class="bi-table">
                    <thead><tr><th>Periode</th><th class="text-right">Prediksi</th><th class="text-right">Status</th></tr></thead>
                    <tbody>{pred_rows_html}</tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Metrik Evaluasi Model</div>
                    <div class="chart-desc">Validasi pada holdout test set (3 minggu penuh terakhir)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="eval-grid">
                    <div class="eval-box"><div class="eval-label">MAE</div><div class="eval-val">{fmt_rp(mae)}</div></div>
                    <div class="eval-box"><div class="eval-label">RMSE</div><div class="eval-val">{fmt_rp(rmse)}</div></div>
                    <div class="eval-box"><div class="eval-label">MAPE</div><div class="eval-val">{mape:.2f}%</div></div>
                    <div class="eval-box"><div class="eval-label">R² Score</div><div class="eval-val">{r2:.4f}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            """
            <div class="chart-card-header">
                <div class="chart-title">Perbandingan Aktual vs Prediksi (Test Set 3 Minggu Terakhir)</div>
                <div class="chart-desc">Evaluasi selisih absolut prediksi model Random Forest terhadap pendapatan aktual</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        eval_rows_html = ""
        for _, row in eval_table.iterrows():
            eval_rows_html += (
                f"<tr>"
                f"<td><strong>{row['Minggu']}</strong></td>"
                f"<td class='text-right font-mono'>{fmt_rp(row['Aktual'])}</td>"
                f"<td class='text-right font-mono'>{fmt_rp(row['Prediksi'])}</td>"
                f"<td class='text-right font-mono' style='color:#64748B'>{fmt_rp(row['Selisih'])}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <table class="bi-table">
                <thead>
                    <tr>
                        <th>Awal Minggu</th>
                        <th class="text-right">Pendapatan Aktual</th>
                        <th class="text-right">Prediksi Model</th>
                        <th class="text-right">Selisih Error</th>
                    </tr>
                </thead>
                <tbody>{eval_rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# PAGE 4: REKOMENDASI EKSEKUTIF & REKAPITULASI 5 KPI
# ------------------------------------------------------------------------------
elif page == "recommendations":
    render_page_header(
        "Executive Decision Support · Bab 7",
        "Rekomendasi Strategis & Rekapitulasi 5 KPI",
        "Rencana tindak lanjut operasional dan ringkasan evaluasi Balanced Scorecard",
    )

    if not top10_menipis.empty:
        top_risk = top10_menipis.iloc[0]
        rec1_item = (
            f"Segera lakukan <i>reorder</i> prioritas untuk <strong>{top_risk['nama_produk']}</strong> "
            f"(kontributor laba {fmt_rp(top_risk['total_laba'])}, sisa stok {int(top_risk['stok_akhir'])} unit di <i>{top_risk['lokasi_rak']}</i>)."
        )
    else:
        rec1_item = "Seluruh Top 10 produk penyumbang laba pada filter aktif saat ini berada pada status stok <strong>Aman</strong>."

    rec1, rec2, rec3 = st.columns(3, gap="medium")
    with rec1:
        st.markdown(
            f"""
            <div class="rec-card">
                <span class="rec-tag rec-tag-high">Prioritas Tinggi · KPI 3</span>
                <div class="rec-title">Restock Prioritas Produk Laba Tertinggi</div>
                <ul class="rec-body">
                    <li>{rec1_item}</li>
                    <li>Aktifkan notifikasi otomatis (<i>reorder point alert</i>) saat <code>stok_akhir &le; stok_minimum</code> untuk mencegah <i>lost sales</i>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with rec2:
        st.markdown(
            f"""
            <div class="rec-card">
                <span class="rec-tag rec-tag-med">Audit Operasional · KPI 4</span>
                <div class="rec-title">Eliminasi Penjualan Batch Expired (FEFO)</div>
                <ul class="rec-body">
                    <li>Tercatat <strong>{realisasi_expired_pct:.2f}% omzet ({fmt_rp(realisasi_expired_rp)})</strong> berasal dari batch berstatus <i>Expired</i>.</li>
                    <li>Terapkan rotasi <strong>FEFO (First Expired, First Out)</strong> dengan peringatan dini 90 hari sebelum kedaluwarsa serta blokir transaksi POS otomatis.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with rec3:
        st.markdown(
            f"""
            <div class="rec-card">
                <span class="rec-tag rec-tag-opt">Pertumbuhan · KPI 1, 2 & 5</span>
                <div class="rec-title">Optimalisasi Kas & Pengadaan Mingguan</div>
                <ul class="rec-body">
                    <li>Margin laba tercatat sehat di <strong>{margin_laba:.2f}%</strong> dengan proyeksi <strong>{fmt_rp_short(df_pred['Prediksi_Pendapatan'].min())} – {fmt_rp_short(df_pred['Prediksi_Pendapatan'].max())}/minggu</strong>.</li>
                    <li>Alokasikan anggaran pengadaan mingguan secara proporsional pada produk <i>fast-moving</i> bermargin tinggi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    ringkasan_kpi = pd.DataFrame(
        [
            {"Kode": "KPI 1", "Perspektif BSC": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet {fmt_rp(total_omzet)} | Laba {fmt_rp(total_laba)}", "Status": status_kpi1},
            {"Kode": "KPI 2", "Perspektif BSC": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30,00%", "Realisasi": f"{margin_laba:.2f}%".replace(".", ","), "Status": status_kpi2},
            {"Kode": "KPI 3", "Perspektif BSC": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Top 10 Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Top 10 Stok Menipis", "Status": status_kpi3},
            {"Kode": "KPI 4", "Perspektif BSC": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0,00% (Zero Expired Sales)", "Realisasi": f"{realisasi_expired_pct:.2f}% ({fmt_rp(realisasi_expired_rp)})".replace(".", ",", 1), "Status": status_kpi4},
            {"Kode": "KPI 5", "Perspektif BSC": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[0])} | W+2: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Status": status_kpi5},
        ]
    )

    with st.container(border=True):
        h_left, h_right = st.columns([3, 1])
        with h_left:
            st.markdown(
                """
                <div class="chart-card-header">
                    <div class="chart-title">Tabel Rekapitulasi Evaluasi 5 KPI Balanced Scorecard</div>
                    <div class="chart-desc">Ringkasan capaian aktual terhadap target strategis untuk pelaporan eksekutif</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h_right:
            st.download_button(
                label="Unduh Rekap KPI (.csv)",
                data=ringkasan_kpi.to_csv(index=False).encode("utf-8"),
                file_name="rekapitulasi_5_kpi_apotek.csv",
                mime="text/csv",
                use_container_width=True,
            )

        kpi_rows_html = ""
        for _, row in ringkasan_kpi.iterrows():
            kpi_rows_html += (
                f"<tr>"
                f"<td><strong>{row['Kode']}</strong></td>"
                f"<td>{row['Perspektif BSC']}</td>"
                f"<td>{row['Indikator']}</td>"
                f"<td>{row['Target']}</td>"
                f"<td class='font-mono'>{row['Realisasi']}</td>"
                f"<td class='text-right'>{status_pill(row['Status'])}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <table class="bi-table">
                <thead>
                    <tr>
                        <th>Kode</th>
                        <th>Perspektif BSC</th>
                        <th>Indikator Kinerja</th>
                        <th>Target</th>
                        <th>Realisasi</th>
                        <th class="text-right">Status</th>
                    </tr>
                </thead>
                <tbody>{kpi_rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
