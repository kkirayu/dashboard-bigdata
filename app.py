import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# Konfigurasi Halaman
st.set_page_config(page_title="Dashboard Prediksi Anime", layout="wide")

# Load Data & Model
df = pd.read_csv('anime_data.csv')
df['year'] = pd.to_datetime(df['start_date'], format='mixed', utc=True).dt.year
model = joblib.load('model_regresi.pkl')

st.title("📊 Dashboard Analisis & Prediksi Anime 2027")

# --- 1. Ringkasan Data ---
st.header("Ringkasan Data")
if st.checkbox("Tampilkan Data Mentah"):
    st.write(df.head())

# --- 2. Visualisasi (Minimal 3) ---
st.header("Analisis Visual")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribusi Penonton")
    fig1, ax1 = plt.subplots()
    sns.histplot(df['num_list_users'], bins=30, ax=ax1)
    st.pyplot(fig1)

with col2:
    st.subheader("Heatmap Korelasi")
    fig2, ax2 = plt.subplots()
    sns.heatmap(df[['num_episodes', 'year', 'num_list_users']].corr(), annot=True, ax=ax2)
    st.pyplot(fig2)

st.subheader("Hubungan Episode vs Penonton")
fig3, ax3 = plt.subplots()
sns.scatterplot(data=df, x='num_episodes', y='num_list_users', ax=ax3)
st.pyplot(fig3)

# --- 3. Hasil Prediksi Interaktif ---
st.header("Prediksi Penonton Baru")
st.write("Masukkan parameter untuk memprediksi jumlah penonton:")

# Input User
episodes = st.slider("Jumlah Episode", 1, 150, 12)
year = st.number_input("Tahun", 2027)
franchise_avg_users = st.number_input("Rata-rata Penonton Franchise (franchise_avg_users)", value=50000)
studio_avg_users = st.number_input("Rata-rata Penonton Studio (studio_avg_users)", value=50000)

if st.button("Prediksi Sekarang"):
    # (Lakukan preprocessing yang sama seperti di notebook)
    input_data = pd.DataFrame({
        'is_TV': [1], 
        'num_episodes': [episodes], 
        'year': [year],
        'franchise_avg_users': [franchise_avg_users],
        'studio_avg_users': [studio_avg_users]
    })
    hasil = model.predict(input_data)
    st.success(f"Prediksi jumlah penonton: {int(hasil[0])}")