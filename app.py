"""
Dashboard Prediksi Popularitas Anime - Kelompok 1
Mereplikasi alur analisis notebook: cleaning -> EDA -> split & target encoding
(anti data leakage) -> regresi linear -> evaluasi -> proyeksi genre 2027 -> simulasi.
Jalankan dengan: streamlit run app.py
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

sns.set_style("whitegrid")

st.set_page_config(
    page_title="Prediksi Popularitas Anime",
    page_icon="🎌",
    layout="wide",
)

FEATURE_COLS = ["is_TV", "num_episodes", "year", "studio_avg_users", "franchise_avg_users"]

# ---------------------------------------------------------------------------
# Helper functions (cached so re-runs on the same data/file are instant)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_clean(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    raw_rows = df.shape[0]

    # 1. Hapus kolom dengan missing value ekstrem
    for col in ["demographics", "end_date", "alt_title_en"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 2. Imputasi kolom kategorikal/teks
    for kol in ["studios", "themes", "related_anime", "genres"]:
        if kol in df.columns:
            df[kol] = df[kol].fillna("Unknown")
    if "synopsis" in df.columns:
        df["synopsis"] = df["synopsis"].fillna("")

    # 3. Buang baris dengan missing value kecil pada kolom penting
    subset = [c for c in ["start_date", "alt_title_jp", "image_url"] if c in df.columns]
    df = df.dropna(subset=subset)

    # 4. Ekstrak tahun rilis
    df["year"] = pd.to_datetime(df["start_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    # 5. Buang outlier jumlah episode
    df = df[(df["num_episodes"] > 0) & (df["num_episodes"] <= 150)]
    df = df.reset_index(drop=True)

    df["log_list_users"] = np.log1p(df["num_list_users"])
    df["is_TV"] = (df["media_type"] == "TV").astype(int)

    df.attrs["raw_rows"] = raw_rows
    return df


@st.cache_resource(show_spinner=False)
def train_pipeline(df: pd.DataFrame, test_size: float, random_state: int):
    feature_base = ["is_TV", "num_episodes", "year", "studios", "franchise_id"]
    X = df[feature_base].copy()
    y = df["log_list_users"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    global_mean = y_train.mean()
    studio_mean = y_train.groupby(X_train["studios"]).mean()
    franchise_mean = y_train.groupby(X_train["franchise_id"]).mean()

    def apply_encoding(X_part):
        out = X_part.copy()
        out["studio_avg_users"] = out["studios"].map(studio_mean).fillna(global_mean)
        out["franchise_avg_users"] = out["franchise_id"].map(franchise_mean).fillna(global_mean)
        return out

    X_train_enc = apply_encoding(X_train)[FEATURE_COLS]
    X_test_enc = apply_encoding(X_test)[FEATURE_COLS]

    model = LinearRegression()
    model.fit(X_train_enc, y_train)
    pred_test = model.predict(X_test_enc)

    r2 = r2_score(y_test, pred_test)
    mae = mean_absolute_error(y_test, pred_test)
    coef = pd.Series(model.coef_, index=FEATURE_COLS).sort_values(key=abs, ascending=False)

    encoders = {
        "global_mean": global_mean,
        "studio_mean": studio_mean,
        "franchise_mean": franchise_mean,
        "apply_encoding": apply_encoding,
    }

    return {
        "model": model,
        "encoders": encoders,
        "y_test": y_test,
        "pred_test": pred_test,
        "r2": r2,
        "mae": mae,
        "coef": coef,
        "n_train": len(X_train_enc),
        "n_test": len(X_test_enc),
    }


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar - data & model settings
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Pengaturan")
uploaded = st.sidebar.file_uploader("Upload anime_data.csv (opsional)", type=["csv"])

test_size = st.sidebar.slider("Proporsi data uji (test size)", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)
min_genre_sample = st.sidebar.number_input(
    "Ambang minimum sampel per genre (proyeksi 2027)", value=500, step=50, min_value=0
)
exclude_genres = st.sidebar.multiselect(
    "Genre yang dikecualikan dari tampilan proyeksi (konteks akademis)",
    options=["Hentai", "Ecchi", "Erotica"],
    default=["Hentai"],
    help="Sesuai catatan notebook: dikecualikan karena kepatutan tampilan presentasi, "
    "bukan karena akurasi model.",
)

import os
if os.path.exists("anime_data.csv"):
    template_df = pd.read_csv("anime_data.csv", nrows=0)
    st.sidebar.download_button(
        "⬇️ Unduh Template CSV Kosong",
        data=to_csv_bytes(template_df),
        file_name="template_anime_data.csv",
        mime="text/csv",
        help="Gunakan template ini jika ingin mengisi data anime kamu sendiri."
    )

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dashboard ini mereplikasi notebook Kelompok 1: cleaning → EDA → split & target "
    "encoding tanpa data leakage → regresi linear → evaluasi → proyeksi 2027."
)

st.title("🎌 Prediksi Popularitas Anime Menggunakan Regresi Linear")
st.caption("Kelompok 1 — Dashboard interaktif")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    file_source = "unggahan user"
else:
    if os.path.exists("anime_data.csv"):
        with open("anime_data.csv", "rb") as f:
            file_bytes = f.read()
        file_source = "dataset default"
        st.info("ℹ️ Sedang menggunakan dataset default (`anime_data.csv`). Kamu juga bisa mengunggah dataset milikmu sendiri lewat sidebar.")
    else:
        st.info(
            "⬅️ Upload file **anime_data.csv** di sidebar untuk memulai. "
            "Dashboard ini menjalankan ulang seluruh pipeline notebook (cleaning, EDA, "
            "training, dan proyeksi) di atas data yang kamu upload."
        )
        st.stop()

with st.spinner(f"Membersihkan data ({file_source})..."):
    df = load_and_clean(file_bytes)

with st.spinner("Melatih model (split + target encoding + regresi linear)..."):
    result = train_pipeline(df, test_size=test_size, random_state=random_state)

model = result["model"]
encoders = result["encoders"]

tabs = st.tabs(
    [
        "📋 Data & Cleaning",
        "📊 EDA",
        "🧮 Model & Evaluasi",
        "🔮 Proyeksi Genre 2027",
        "🧪 Simulasi Judul Baru",
        "⬇️ Unduh Hasil",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1 - Data & Cleaning
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Ringkasan pembersihan data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris mentah", f"{df.attrs.get('raw_rows', df.shape[0]):,}")
    c2.metric("Baris setelah cleaning", f"{df.shape[0]:,}")
    c3.metric("Sisa missing value", f"{int(df.isna().sum().sum())}")

    st.markdown(
        """
        **Langkah cleaning yang dijalankan (identik dengan notebook):**
        1. Hapus kolom `demographics`, `end_date`, `alt_title_en` (missing >50%).
        2. Imputasi `studios`, `themes`, `related_anime`, `genres` → `'Unknown'`; `synopsis` → string kosong.
        3. Drop baris dengan missing pada `start_date`, `alt_title_jp`, `image_url`.
        4. Ekstrak `year` dari `start_date`.
        5. Buang anime dengan `num_episodes` 0 atau > 150 (outlier).
        """
    )
    st.dataframe(df.head(20), use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 2 - EDA
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Distribusi target (log jumlah pengguna)")
    fig1, ax1 = plt.subplots(figsize=(9, 4))
    sns.histplot(df["log_list_users"], bins=30, kde=True, color="steelblue", ax=ax1)
    ax1.set_xlabel("log(1 + num_list_users)")
    ax1.set_ylabel("Frekuensi")
    st.pyplot(fig1)

    st.subheader("Korelasi antar variabel numerik (sebelum target encoding)")
    kolom_numerik = [
        c
        for c in ["log_list_users", "is_TV", "num_episodes", "year", "mean", "rank", "popularity", "num_scoring_users"]
        if c in df.columns
    ]
    korelasi = df[kolom_numerik].corr()
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    sns.heatmap(korelasi, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax2)
    st.pyplot(fig2)

# ---------------------------------------------------------------------------
# Tab 3 - Model & Evaluasi
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Performa model pada data uji")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² (test)", f"{result['r2']:.4f}", f"{result['r2']*100:.2f}%")
    m2.metric("MAE (skala log)", f"{result['mae']:.4f}")
    m3.metric("Data latih", f"{result['n_train']:,}")
    m4.metric("Data uji", f"{result['n_test']:,}")

    st.subheader("Koefisien model")
    st.dataframe(result["coef"].rename("koefisien").to_frame(), use_container_width=True)

    st.subheader("Aktual vs Prediksi (skala log)")
    fig3, ax3 = plt.subplots(figsize=(7, 6))
    ax3.scatter(result["y_test"], result["pred_test"], alpha=0.4, color="seagreen", label="Prediksi vs Aktual")
    lims = [result["y_test"].min(), result["y_test"].max()]
    ax3.plot(lims, lims, "r--", lw=2, label="Garis Prediksi Sempurna")
    ax3.set_xlabel("Nilai Aktual (log_list_users)")
    ax3.set_ylabel("Nilai Prediksi")
    ax3.legend()
    st.pyplot(fig3)

    with st.expander("ℹ️ Catatan metodologi (anti data leakage)"):
        st.markdown(
            """
            `studio_avg_users` dan `franchise_avg_users` adalah target encoding yang dihitung
            **hanya dari data train**, lalu di-*map* ke data test/seluruh data. Kategori yang
            tidak muncul di train diisi rata-rata global (dari train). Ini mencegah model
            "mengintip" jawaban dari data test.
            """
        )

# ---------------------------------------------------------------------------
# Tab 4 - Proyeksi Genre 2027
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Proyeksi genre paling diminati tahun 2027")

    df_encoded = encoders["apply_encoding"](df)
    df_encoded["genres_list"] = df_encoded["genres"].str.split("|")
    df_exploded = df_encoded.explode("genres_list")

    genre_stats = (
        df_exploded.groupby("genres_list")
        .agg(
            {
                "is_TV": "mean",
                "num_episodes": "mean",
                "studio_avg_users": "mean",
                "franchise_avg_users": "mean",
                "num_list_users": "count",
            }
        )
        .rename(columns={"num_list_users": "total_sampel_anime"})
    )
    genre_stats = genre_stats[genre_stats["total_sampel_anime"] > min_genre_sample].copy()

    X_2027 = genre_stats[["is_TV", "num_episodes", "studio_avg_users", "franchise_avg_users"]].copy()
    X_2027["year"] = 2027
    X_2027 = X_2027[FEATURE_COLS]

    genre_stats["prediksi_log"] = model.predict(X_2027)
    genre_stats["prediksi_penonton_2027"] = np.expm1(genre_stats["prediksi_log"]).astype(int)

    hasil_akhir = genre_stats.sort_values("prediksi_penonton_2027", ascending=False)[
        ["total_sampel_anime", "prediksi_penonton_2027"]
    ]
    hasil_akhir = hasil_akhir.drop(index=exclude_genres, errors="ignore")

    st.caption(
        "Genre dikeluarkan bila sampel ≤ ambang, dan genre yang dipilih di sidebar "
        "dikecualikan dari tampilan (bukan dari perhitungan model)."
    )

    top_n = st.slider("Tampilkan top-N genre", 5, min(30, len(hasil_akhir)), min(10, len(hasil_akhir)))
    st.dataframe(hasil_akhir.head(top_n), use_container_width=True)

    fig4, ax4 = plt.subplots(figsize=(9, max(3, 0.35 * top_n)))
    top_plot = hasil_akhir.head(top_n).sort_values("prediksi_penonton_2027")
    ax4.barh(top_plot.index, top_plot["prediksi_penonton_2027"], color="mediumpurple")
    ax4.set_xlabel("Prediksi jumlah penonton 2027")
    st.pyplot(fig4)

# ---------------------------------------------------------------------------
# Tab 5 - Simulasi judul baru
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Simulasi prediksi untuk judul anime hipotetis")
    st.caption(
        "Input di bawah bersifat ilustratif untuk menunjukkan cara kerja model — "
        "bukan prediksi pasti masa depan."
    )

    with st.form("simulasi_form"):
        col1, col2 = st.columns(2)
        with col1:
            judul = st.text_input("Judul anime", value="Cyber Odyssey 2027")
            is_tv = st.selectbox("Format", ["TV Series", "Non-TV (Movie/OVA/dll)"])
            num_episodes = st.number_input("Jumlah episode", min_value=1, max_value=150, value=12)
        with col2:
            studio_rep = st.slider(
                "Reputasi studio (skala log_list_users)", 0.0, 16.0, 10.0, 0.5,
                help="Semakin tinggi = studio dengan basis penggemar/rata-rata popularitas historis lebih besar."
            )
            franchise_rep = st.slider(
                "Reputasi franchise (skala log_list_users)", 0.0, 16.0, 10.0, 0.5
            )
            tahun = st.number_input("Tahun rilis", min_value=2024, max_value=2035, value=2027)

        submitted = st.form_submit_button("Prediksi")

    if submitted:
        X_custom = pd.DataFrame(
            [[1 if is_tv == "TV Series" else 0, num_episodes, tahun, studio_rep, franchise_rep]],
            columns=FEATURE_COLS,
        )
        pred_log = model.predict(X_custom)[0]
        pred_users = int(np.expm1(pred_log))
        st.success(f"**{judul}** → prediksi jumlah penonton: **{pred_users:,}**")

# ---------------------------------------------------------------------------
# Tab 6 - Unduh hasil
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Unduh hasil untuk laporan/dashboard")
    df_full = encoders["apply_encoding"](df)
    df_full["Prediksi_Log"] = model.predict(df_full[FEATURE_COLS])
    df_full["Prediksi_Penonton"] = np.expm1(df_full["Prediksi_Log"]).astype(int)

    st.download_button(
        "⬇️ Unduh data_master_anime_dashboard.csv",
        data=to_csv_bytes(df_full),
        file_name="data_master_anime_dashboard.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.caption(
        "Catatan: mapping `studio_mean`/`franchise_mean` dipakai ulang secara konsisten "
        "dari data train yang sama seperti saat training, sehingga tidak membuat encoding "
        "baru dari seluruh data (menghindari data leakage)."
    )
