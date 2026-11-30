import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from kmodes.kprototypes import KPrototypes

st.set_page_config(page_title="Segmentasi Pelanggan Telco", layout="wide")
st.title("Segmentasi Pelanggan Telco dengan K-Prototypes")

NUMERIK = ["tenure", "MonthlyCharges", "TotalCharges"]


# ---------- fungsi ----------
@st.cache_data
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df.drop(columns=["customerID", "Churn"], errors="ignore")


def idx_kategorik(df: pd.DataFrame):
    return [i for i, c in enumerate(df.columns) if c not in NUMERIK]


@st.cache_data(show_spinner=False)
def hitung_elbow(df: pd.DataFrame, k_min: int, k_max: int):
    kat = idx_kategorik(df)
    costs = []
    for k in range(k_min, k_max + 1):
        m = KPrototypes(n_clusters=k, init="Cao", random_state=42)
        m.fit(df, categorical=kat)
        costs.append(m.cost_)
    return costs


@st.cache_resource(show_spinner=False)
def fit_model(df: pd.DataFrame, k: int):
    kat = idx_kategorik(df)
    m = KPrototypes(n_clusters=k, init="Cao", random_state=42)
    labels = m.fit_predict(df, categorical=kat)
    return m, labels


# ---------- sidebar ----------
with st.sidebar:
    st.header("Pengaturan")
    file = st.file_uploader("Upload CSV Telco Customer Churn", type="csv")
    k_final = st.slider("Jumlah cluster (model final)", 2, 8, 3)
    k_min, k_max = st.slider("Rentang k untuk elbow", 2, 10, (2, 8))

if file is None:
    st.info("Upload file `WA_Fn-UseC_-Telco-Customer-Churn.csv` di sidebar untuk mulai.")
    st.stop()

raw = pd.read_csv(file)
df = preprocess(raw)

# ---------- data ----------
st.subheader("1. Data")
c1, c2 = st.columns(2)
c1.write("Data mentah (5 baris pertama)")
c1.dataframe(raw.head(), use_container_width=True)
c2.write("Missing value per kolom (data mentah)")
c2.dataframe(raw.isna().sum().rename("jumlah").to_frame(), use_container_width=True, height=215)
st.caption(
    "Preprocessing: `TotalCharges` diubah ke numerik (kosong diisi 0), "
    "kolom `customerID` dan `Churn` dibuang."
)

# ---------- elbow ----------
st.subheader("2. Elbow Method")
if st.button("Hitung elbow (butuh beberapa menit)"):
    with st.spinner("Menghitung cost tiap k..."):
        costs = hitung_elbow(df, k_min, k_max)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(k_min, k_max + 1), costs, marker="o")
    ax.set_xlabel("Jumlah Cluster")
    ax.set_ylabel("Cost")
    st.pyplot(fig)

# ---------- model final ----------
st.subheader(f"3. Model Final (k = {k_final})")
with st.spinner("Melatih model..."):
    model, labels = fit_model(df, k_final)
hasil = df.copy()
hasil["Cluster"] = labels

st.write("Centroid (numerik + kategorik)")
st.dataframe(pd.DataFrame(model.cluster_centroids_, columns=df.columns), use_container_width=True)

c1, c2 = st.columns(2)
c1.write("Rata-rata variabel numerik per cluster")
c1.dataframe(hasil.groupby("Cluster")[NUMERIK].mean().round(2), use_container_width=True)
c2.write("Jumlah anggota per cluster")
c2.dataframe(hasil["Cluster"].value_counts().sort_index().rename("jumlah"), use_container_width=True)

# ---------- visualisasi ----------
st.subheader("4. Visualisasi")
c1, c2 = st.columns(2)

fig1, ax1 = plt.subplots(figsize=(6, 4))
sns.scatterplot(x="tenure", y="MonthlyCharges", hue="Cluster", palette="tab10", data=hasil, ax=ax1)
ax1.set_title("Tenure vs MonthlyCharges")
c1.pyplot(fig1)

fig2, ax2 = plt.subplots(figsize=(6, 4))
sns.countplot(x="Contract", hue="Cluster", palette="tab10", data=hasil, ax=ax2)
ax2.set_title("Contract per Cluster")
c2.pyplot(fig2)

# ---------- interpretasi ----------
if k_final == 3:
    st.subheader("5. Interpretasi (k = 3)")
    st.markdown(
        """
- **Cluster 0 – pelanggan setia (±1.255):** langganan paling lama (±64 bulan), tagihan terbesar (±98/bulan), layanan hampir lengkap, kontrak 2 tahun.
- **Cluster 1 – pelanggan baru & hemat (±4.176):** ±18 bulan, tagihan terkecil (±50/bulan), sedikit layanan tambahan, kontrak bulanan. Kelompok terbesar.
- **Cluster 2 – pelanggan menengah (±1.612):** ±44 bulan, tagihan ±78/bulan, layanan cukup banyak, kontrak masih bulanan.

Semakin lama langganan dan semakin panjang kontrak, semakin besar tagihan dan semakin banyak layanan yang diambil.
        """
    )
    st.caption("Interpretasi ini berdasarkan hasil notebook; urutan label cluster bisa berbeda jika data/versi library berbeda.")

st.download_button(
    "Download hasil cluster (CSV)",
    hasil.to_csv(index=False).encode("utf-8"),
    "hasil_cluster.csv",
    "text/csv",
)
