import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Konfigurasi Halaman Dashboard
st.set_page_config(
    page_title="Dashboard Executive DWBI - Apotek",
    page_icon="💊",
    layout="wide"
)

# Custom CSS untuk kartu KPI dan badge status
st.markdown("""
<style>
    .kpi-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #1f77b4;
        margin-bottom: 10px;
    }
    .badge-ok {
        background-color: #d4edda;
        color: #155724;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-no {
        background-color: #f8d7da;
        color: #721c24;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df_transaksi = pd.read_csv("vw_dataset_penjualan.csv", sep=None, engine="python")
    with open("data_pendukung_stok_obat.json", "r") as f:
        df_stok = pd.DataFrame(json.load(f))

    df_transaksi["kode_produk"] = df_transaksi["kode_produk"].astype(str)
    df_stok["kode_produk"] = df_stok["kode_produk"].astype(str)

    df = pd.merge(
        df_transaksi,
        df_stok[["kode_produk", "stok_awal", "stok_akhir", "stok_minimum", "status_stok", "lokasi_rak"]],
        on="kode_produk",
        how="left"
    )
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["bulan"] = df["tanggal"].dt.to_period("M").astype(str)
    df["minggu_mulai"] = df["tanggal"].dt.to_period("W-SUN").apply(lambda r: r.start_time)
    return df, df_stok

try:
    df_raw, df_stok_raw = load_data()
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}. Pastikan 'vw_dataset_penjualan.csv' dan 'data_pendukung_stok_obat.json' berada di folder yang sama dengan app.py.")
    st.stop()

# Sidebar Filter
st.sidebar.header("Filter Dashboard")
bulan_list = sorted(df_raw["bulan"].unique())
selected_bulan = st.sidebar.multiselect("Pilih Bulan Transaksi:", bulan_list, default=bulan_list)

status_batch_list = sorted(df_raw["status_expired"].dropna().unique())
selected_batch = st.sidebar.multiselect("Filter Status Batch:", status_batch_list, default=status_batch_list)

df = df_raw[(df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))].copy()

if df.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih.")
    st.stop()

# Header Utama
st.title("💊 Executive Dashboard — Data Warehouse & Business Intelligence Apotek")
st.caption("Perspektif Balanced Scorecard: Keuangan & Proses Internal | Evaluasi 5 KPI Deskriptif & Prediktif")

# Perhitungan 5 KPI
target_omzet = 30_000_000
target_laba = 9_000_000
total_omzet = df["total_penjualan"].sum()
total_laba = df["laba"].sum()
status_kpi1 = "TERCAPAI" if (total_omzet >= target_omzet and total_laba >= target_laba) else "TIDAK TERCAPAI"

target_margin = 30.00
margin_laba = (total_laba / total_omzet) * 100 if total_omzet > 0 else 0
status_kpi2 = "TERCAPAI" if margin_laba >= target_margin else "TIDAK TERCAPAI"

top10_produk = df.groupby(["nama_produk", "status_stok", "lokasi_rak"]).agg(
    total_unit=("jumlah", "sum"),
    total_omzet=("total_penjualan", "sum"),
    total_laba=("laba", "sum"),
    stok_akhir=("stok_akhir", "first")
).reset_index().sort_values(by="total_laba", ascending=False).head(10)
top10_menipis = top10_produk[top10_produk["status_stok"] == "Stok Menipis"]
status_kpi3 = "TERCAPAI" if len(top10_menipis) == 0 else "TIDAK TERCAPAI"

kpi_batch = df.groupby("status_expired").agg(
    jumlah_transaksi=("id_fakta", "count"),
    total_unit=("jumlah", "sum"),
    total_omzet=("total_penjualan", "sum")
).reset_index()
kpi_batch["persentase_omzet"] = (kpi_batch["total_omzet"] / total_omzet) * 100
exp_row = kpi_batch[kpi_batch["status_expired"] == "Expired"]
realisasi_expired_pct = exp_row["persentase_omzet"].values[0] if not exp_row.empty else 0.0
realisasi_expired_rp = exp_row["total_omzet"].values[0] if not exp_row.empty else 0.0
status_kpi4 = "TERCAPAI" if realisasi_expired_pct == 0 else "TIDAK TERCAPAI"

# Model Prediktif (KPI 5) menggunakan data penuh agar deret waktu utuh
weekly_df = df_raw.groupby("minggu_mulai").agg(
    total_pendapatan=("total_penjualan", "sum"),
    total_laba=("laba", "sum"),
    jumlah_hari_aktif=("tanggal", "nunique")
).reset_index().sort_values("minggu_mulai").reset_index(drop=True)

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

full_rf = RandomForestRegressor(n_estimators=100, random_state=42)
full_rf.fit(df_model[fitur], df_model["total_pendapatan"])

target_mingguan = 2_500_000
history = weekly_full[["minggu_mulai", "minggu_ke", "total_pendapatan"]].copy()
prediksi_list = []
for step in range(1, 3):
    next_w = history["minggu_mulai"].max() + pd.Timedelta(days=7)
    next_k = history["minggu_ke"].max() + 1
    X_next = pd.DataFrame([{
        "minggu_ke": next_k,
        "bulan_num": next_w.month,
        "jumlah_hari_aktif": 7,
        "lag_1_minggu": history["total_pendapatan"].iloc[-1],
        "lag_2_minggu": history["total_pendapatan"].iloc[-2],
        "rolling_2_minggu": history["total_pendapatan"].iloc[-2:].mean()
    }])
    pred_rev = full_rf.predict(X_next)[0]
    prediksi_list.append({
        "Horizon": f"Minggu +{step}",
        "Periode": f"{next_w.strftime('%Y-%m-%d')} s.d. {(next_w + pd.Timedelta(days=6)).strftime('%Y-%m-%d')}",
        "Awal_Minggu": next_w,
        "Prediksi_Pendapatan": pred_rev,
        "Target_Mingguan": target_mingguan,
        "Status": "TERCAPAI" if pred_rev >= target_mingguan else "TIDAK TERCAPAI"
    })
    history = pd.concat([history, pd.DataFrame({"minggu_mulai": [next_w], "minggu_ke": [next_k], "total_pendapatan": [pred_rev]})], ignore_index=True)

df_pred = pd.DataFrame(prediksi_list)
status_kpi5 = "TERCAPAI" if (df_pred["Prediksi_Pendapatan"] >= target_mingguan).all() else "TIDAK TERCAPAI"

# Baris Kartu Ringkasan 5 KPI
st.subheader("Ringkasan Status Pencapaian 5 KPI")
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric("KPI 1: Total Omzet", f"Rp {total_omzet:,.0f}", f"Laba: Rp {total_laba:,.0f}")
    badge = "badge-ok" if status_kpi1 == "TERCAPAI" else "badge-no"
    st.markdown(f'<span class="{badge}">{status_kpi1}</span> (Target ≥ Rp 30 Jt)', unsafe_allow_html=True)

with c2:
    st.metric("KPI 2: Margin Laba Bersih", f"{margin_laba:.2f}%", f"{margin_laba - target_margin:+.2f}% vs Target")
    badge = "badge-ok" if status_kpi2 == "TERCAPAI" else "badge-no"
    st.markdown(f'<span class="{badge}">{status_kpi2}</span> (Target ≥ 30%)', unsafe_allow_html=True)

with c3:
    st.metric("KPI 3: Top 10 Stok Menipis", f"{len(top10_menipis)} Produk", "Dari 10 Produk Terlaris")
    badge = "badge-ok" if status_kpi3 == "TERCAPAI" else "badge-no"
    st.markdown(f'<span class="{badge}">{status_kpi3}</span> (Target: 0 Produk)', unsafe_allow_html=True)

with c4:
    st.metric("KPI 4: Rasio Batch Expired", f"{realisasi_expired_pct:.2f}%", f"Rp {realisasi_expired_rp:,.0f}")
    badge = "badge-ok" if status_kpi4 == "TERCAPAI" else "badge-no"
    st.markdown(f'<span class="{badge}">{status_kpi4}</span> (Target: 0.00%)', unsafe_allow_html=True)

with c5:
    st.metric("KPI 5: Proyeksi W+1", f"Rp {df_pred['Prediksi_Pendapatan'].iloc[0]:,.0f}", f"W+2: Rp {df_pred['Prediksi_Pendapatan'].iloc[1]:,.0f}")
    badge = "badge-ok" if status_kpi5 == "TERCAPAI" else "badge-no"
    st.markdown(f'<span class="{badge}">{status_kpi5}</span> (Target ≥ Rp 2.5 Jt)', unsafe_allow_html=True)

st.divider()

# Visualisasi KPI 1 & KPI 2
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("KPI 1: Tren Omzet & Laba Kotor Bulanan")
    monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=monthly_kpi["bulan"], y=monthly_kpi["total_penjualan"], name="Total Omzet (Rp)", marker_color="#1f77b4"))
    fig1.add_trace(go.Bar(x=monthly_kpi["bulan"], y=monthly_kpi["laba"], name="Laba Kotor (Rp)", marker_color="#2ca02c"))
    fig1.update_layout(barmode="group", height=360, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="Rupiah (Rp)")
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    st.subheader("KPI 2: Tren Persentase Margin Laba (%)")
    monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100
    fig2 = px.line(monthly_kpi, x="bulan", y="margin_pct", markers=True, labels={"bulan": "Bulan", "margin_pct": "Margin Laba (%)"})
    fig2.update_traces(line_color="#ff7f0e", line_width=3)
    fig2.add_hline(y=target_margin, line_dash="dash", line_color="red", annotation_text="Target 30%")
    fig2.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20), yaxis_range=[0, max(monthly_kpi["margin_pct"].max() + 10, 40)])
    st.plotly_chart(fig2, use_container_width=True)

# Visualisasi KPI 3 & KPI 4
col_left2, col_right2 = st.columns([1.4, 1])

with col_left2:
    st.subheader("KPI 3: Top 10 Produk Penyumbang Laba & Status Stok")
    fig3 = px.bar(
        top10_produk.sort_values("total_laba", ascending=True),
        x="total_laba",
        y="nama_produk",
        color="status_stok",
        orientation="h",
        color_discrete_map={"Aman": "#2ca02c", "Stok Menipis": "#d62728"},
        hover_data=["total_unit", "total_omzet", "stok_akhir", "lokasi_rak"],
        labels={"total_laba": "Total Laba (Rp)", "nama_produk": "Nama Produk", "status_stok": "Status Stok"}
    )
    fig3.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig3, use_container_width=True)

with col_right2:
    st.subheader("KPI 4: Proporsi Omzet per Status Batch")
    fig4 = px.pie(
        kpi_batch,
        values="total_omzet",
        names="status_expired",
        hole=0.4,
        color="status_expired",
        color_discrete_map={"Aktif": "#2ca02c", "Non-Batch": "#1f77b4", "Expired": "#d62728"}
    )
    fig4.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# Bagian KPI 5: Prediksi Pendapatan Mingguan (Random Forest)
st.subheader("KPI 5 (Prediktif): Proyeksi Pendapatan Mingguan — Random Forest Regressor")
p_col1, p_col2 = st.columns([1.5, 1])

with p_col1:
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=weekly_full["minggu_mulai"], y=weekly_full["total_pendapatan"],
        mode="lines+markers", name="Pendapatan Aktual (Minggu Penuh)", line=dict(color="#1f77b4", width=2.5)
    ))
    fig5.add_trace(go.Scatter(
        x=[weekly_full["minggu_mulai"].iloc[-1]] + list(df_pred["Awal_Minggu"]),
        y=[weekly_full["total_pendapatan"].iloc[-1]] + list(df_pred["Prediksi_Pendapatan"]),
        mode="lines+markers", name="Proyeksi Random Forest (W+1 & W+2)",
        line=dict(color="#d62728", width=2.5, dash="dash"), marker=dict(symbol="square", size=9)
    ))
    fig5.add_hline(y=target_mingguan, line_dash="dot", line_color="green", annotation_text="Target Mingguan Rp 2,5 Jt")
    fig5.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="Total Pendapatan (Rp)", xaxis_title="Awal Minggu")
    st.plotly_chart(fig5, use_container_width=True)

with p_col2:
    st.markdown("**Hasil Proyeksi 2 Minggu Ke Depan**")
    st.dataframe(
        df_pred[["Horizon", "Periode", "Prediksi_Pendapatan", "Status"]].style.format({"Prediksi_Pendapatan": "Rp {:,.0f}"}),
        use_container_width=True,
        hide_index=True
    )
    st.markdown("**Metrik Evaluasi Model (Test Set 3 Minggu Terakhir)**")
    m1, m2 = st.columns(2)
    m1.metric("MAE", f"Rp {mae:,.0f}")
    m1.metric("MAPE", f"{mape:.2f}%")
    m2.metric("RMSE", f"Rp {rmse:,.0f}")
    m2.metric("R² Score", f"{r2:.4f}")

st.divider()

# Rekomendasi Eksekutif & Tabel Status KPI
st.subheader("Rekomendasi Strategis untuk Tim Eksekutif Apotek")
rec1, rec2, rec3 = st.columns(3)

with rec1:
    st.info("""
    **1. Restock Prioritas Produk Laba Tertinggi (KPI 3)**
    - Segera lakukan pemesanan ulang (*reorder*) untuk **ETAWALIN** (penyumbang laba terbesar Rp 959.026) yang saat ini berstatus **Stok Menipis** (sisa 1 unit di *Rak C1 - Vitamin & Suplemen*).
    - Tetapkan *automated alert* ketika `stok_akhir <= stok_minimum`.
    """)

with rec2:
    st.warning("""
    **2. Eliminasi Penjualan Batch Expired — FEFO (KPI 4)**
    - Masih terdapat **7,38% omzet (Rp 2.499.500)** berasal dari batch berstatus *Expired*.
    - Terapkan sistem rotasi stok **FEFO (*First Expired, First Out*)** dan blokir otomatis transaksi POS untuk item yang melewati tanggal kedaluwarsa.
    """)

with rec3:
    st.success("""
    **3. Optimalisasi Kas & Pengadaan Mingguan (KPI 1, 2 & 5)**
    - Dengan margin kotor sehat (**31,39%**) dan proyeksi omzet **Rp 2,85 Jt – Rp 3,21 Jt/minggu**, alokasikan anggaran belanja stok mingguan secara proporsional pada produk *fast-moving* bermargin tinggi.
    """)

with st.expander("Lihat Tabel Rekapitulasi Lengkap Status 5 KPI (Untuk Bab 7 Laporan)"):
    ringkasan_kpi = pd.DataFrame([
        {"No": "KPI 1", "Perspektif BSC": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet Rp {total_omzet:,.0f} | Laba Rp {total_laba:,.0f}", "Status": status_kpi1},
        {"No": "KPI 2", "Perspektif BSC": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30.00%", "Realisasi": f"{margin_laba:.2f}%", "Status": status_kpi2},
        {"No": "KPI 3", "Perspektif BSC": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Top 10 Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Top 10 Stok Menipis", "Status": status_kpi3},
        {"No": "KPI 4", "Perspektif BSC": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0.00% (Zero Expired Sales)", "Realisasi": f"{realisasi_expired_pct:.2f}% (Rp {realisasi_expired_rp:,.0f})", "Status": status_kpi4},
        {"No": "KPI 5", "Perspektif BSC": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: Rp {df_pred['Prediksi_Pendapatan'].iloc[0]:,.0f} | W+2: Rp {df_pred['Prediksi_Pendapatan'].iloc[1]:,.0f}", "Status": status_kpi5},
    ])
    st.dataframe(ringkasan_kpi, use_container_width=True, hide_index=True)
