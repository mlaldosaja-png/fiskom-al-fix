import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ======================================================
# KONFIGURASI HALAMAN
# ======================================================
st.set_page_config(page_title="Dashboard Analisis Nilai Siswa", layout="wide")
st.title("🎓 Dashboard Analisis Hasil Belajar Siswa")
st.markdown("Dashboard interaktif lengkap untuk analisis performa siswa")

# ======================================================
# SIDEBAR - UPLOAD FILE
# ======================================================
st.sidebar.header("📂 Upload Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload file Excel (.xlsx)",
    type=["xlsx"]
)

@st.cache_data
def load_data(file):
    if file is not None:
        df = pd.read_excel(file)
    else:
        df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
    return df

df = load_data(uploaded_file)

if uploaded_file is not None:
    st.success("File berhasil diupload ✅")
else:
    st.info("Menggunakan file default 📊")

# ======================================================
# PREPROCESSING
# ======================================================
if df.columns[0].lower() in ["nama", "nama_siswa"]:
    nama_col = df.columns[0]
    df_numeric = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
else:
    nama_col = None
    df_numeric = df.apply(pd.to_numeric, errors="coerce")

df["Total Nilai"] = df_numeric.sum(axis=1)
df["Rata-rata"] = df_numeric.mean(axis=1)

# ======================================================
# SIDEBAR FILTER
# ======================================================
st.sidebar.header("⚙️ Filter Data")

min_nilai = st.sidebar.slider(
    "Filter Minimum Total Nilai",
    min_value=int(df["Total Nilai"].min()),
    max_value=int(df["Total Nilai"].max()),
    value=int(df["Total Nilai"].min()),
    step=1
)

cluster_k = st.sidebar.selectbox("Jumlah Cluster", [2,3,4], index=1)

filtered_df = df[df["Total Nilai"] >= min_nilai]

# ======================================================
# KPI
# ======================================================
st.header("📊 Key Performance Indicator")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Jumlah Siswa", len(filtered_df))
col2.metric("Rata-rata Kelas", f"{filtered_df['Total Nilai'].mean():.2f}")
col3.metric("Nilai Tertinggi", filtered_df["Total Nilai"].max())
col4.metric("Nilai Terendah", filtered_df["Total Nilai"].min())

st.markdown("""
**Interpretasi:**
- Rata-rata kelas menunjukkan performa umum siswa.
- Nilai tertinggi & terendah menunjukkan rentang distribusi nilai.
""")

st.divider()

# ======================================================
# DISTRIBUSI NILAI
# ======================================================
st.header("📈 Distribusi Total Nilai")

fig1, ax1 = plt.subplots()
ax1.hist(filtered_df["Total Nilai"], bins=10)
ax1.set_xlabel("Total Nilai")
ax1.set_ylabel("Frekuensi")
st.pyplot(fig1)

st.markdown("Grafik ini menunjukkan sebaran nilai siswa setelah filter diterapkan.")

st.divider()

# ======================================================
# ANALISIS PER SOAL
# ======================================================
st.header("📚 Analisis Tingkat Kesulitan Soal")

mean_per_soal = df_numeric.mean()

fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.bar(mean_per_soal.index, mean_per_soal.values)
ax2.set_ylabel("Rata-rata Skor")
ax2.set_xticklabels(mean_per_soal.index, rotation=90)
st.pyplot(fig2)

soal_sulit = mean_per_soal.idxmin()
soal_mudah = mean_per_soal.idxmax()

st.success(f"Soal paling sulit: {soal_sulit}")
st.success(f"Soal paling mudah: {soal_mudah}")

st.markdown("""
Soal dengan rata-rata rendah berarti tingkat kesulitan tinggi.
""")

st.divider()

# ======================================================
# HEATMAP KORELASI
# ======================================================
st.header("🔗 Korelasi Antar Soal")

corr = df_numeric.corr()

fig3, ax3 = plt.subplots(figsize=(6,5))
im = ax3.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im)
ax3.set_xticks(range(len(corr.columns)))
ax3.set_yticks(range(len(corr.columns)))
ax3.set_xticklabels(corr.columns, rotation=90)
ax3.set_yticklabels(corr.columns)

st.pyplot(fig3)

st.markdown("""
Korelasi mendekati 1 menunjukkan kedua soal mengukur kompetensi yang sama.
""")

st.divider()

# ======================================================
# REGRESI LINEAR
# ======================================================
st.header("📈 Analisis Regresi Linear")

X = sm.add_constant(df_numeric)
y = df["Total Nilai"]

model = sm.OLS(y, X, missing="drop").fit()
coef = model.params[1:]

fig4, ax4 = plt.subplots(figsize=(10,4))
ax4.bar(coef.index, coef.values)
ax4.axhline(0, linestyle="--")
ax4.set_xticklabels(coef.index, rotation=90)

st.pyplot(fig4)

st.info(f"Nilai R² Model: {model.rsquared:.3f}")

st.markdown("""
Koefisien besar menunjukkan soal sangat berkontribusi terhadap total nilai.
""")

st.divider()

# ======================================================
# CLUSTERING SISWA
# ======================================================
st.header("🎯 Segmentasi Performa Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_numeric.fillna(df_numeric.mean()))

kmeans = KMeans(n_clusters=cluster_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_mean = df.groupby("Cluster")["Total Nilai"].mean().sort_values(ascending=False)

fig5, ax5 = plt.subplots()
ax5.bar(cluster_mean.index.astype(str), cluster_mean.values)
ax5.set_xlabel("Cluster")
ax5.set_ylabel("Rata-rata Total Nilai")

st.pyplot(fig5)

st.markdown("""
Clustering membagi siswa berdasarkan pola jawaban.
Cluster dengan rata-rata tertinggi adalah kelompok performa terbaik.
""")

st.divider()

# ======================================================
# TOP 5 SISWA
# ======================================================
st.header("🏆 Top 5 Siswa")

top5 = filtered_df.sort_values("Total Nilai", ascending=False).head(5)
st.dataframe(top5)

st.success("Dashboard Profesional Siap Digunakan 🚀")