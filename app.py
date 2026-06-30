import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Konfigurasi Halaman Utama
st.set_page_config(
    page_title="Aplikasi Prediksi Churn Pelanggan",
    page_icon="",
    layout="wide"
)

# 2. Fungsi untuk Memuat Model Terbaik
@st.cache_resource
def load_model():
    # Memuat file model_churn_diva.pkl yang berada satu folder dengan app.py
    return joblib.load('model_churn_diva.pkl')

model = load_model()

# 3. Header & Informasi Aplikasi
st.title("Customer Churn Prediction Dashboard")
st.markdown("""
Aplikasi web interaktif ini digunakan untuk memprediksi apakah seorang pelanggan berpotensi berhenti menggunakan layanan (**Churn**) atau tetap setia (**Retention**).
""")

st.hr()

# 4. Pembagian Layout Form Input menggunakan Kolom
st.subheader(" Input Data Aktivitas & Demografi Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### **Profil Demografi & Akun**")
    gender = st.selectbox("Jenis Kelamin (gender)", ["Male", "Female"])
    age = st.number_input("Usia (age)", min_value=1, max_value=100, value=35)
    country = st.selectbox("Negara (country)", ["Germany", "France", "Spain", "India", "USA"])
    city = st.text_input("Kota (city)", "Berlin")
    subscription_type = st.selectbox("Tipe Langganan (subscription_type)", ["Monthly", "Annual", "Quarterly"])
    is_premium_user = st.selectbox("Pengguna Premium? (is_premium_user)", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")

with col2:
    st.markdown("### **Aktivitas & Penggunaan**")
    total_visits = st.number_input("Total Kunjungan (total_visits)", min_value=0, value=15)
    avg_session_time = st.number_input("Rata-rata Durasi Sesi dalam menit (avg_session_time)", min_value=0.0, value=8.5)
    pages_per_session = st.number_input("Halaman per Sesi (pages_per_session)", min_value=0.0, value=4.2)
    email_open_rate = st.slider("Email Open Rate", 0.0, 1.0, 0.5)
    email_click_rate = st.slider("Email Click Rate", 0.0, 1.0, 0.2)
    device_type = st.selectbox("Jenis Perangkat (device_type)", ["Desktop", "Mobile", "Tablet"])

with col3:
    st.markdown("### **Transaksi & Kepuasan**")
    total_spent = st.number_input("Total Pengeluaran (total_spent)", min_value=0.0, value=500.0)
    avg_order_value = st.number_input("Rata-rata Nilai Pesanan (avg_order_value)", min_value=0.0, value=50.0)
    discount_used = st.selectbox("Pernah Menggunakan Diskon? (discount_used)", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
    support_tickets = st.number_input("Jumlah Tiket Bantuan (support_tickets)", min_value=0, value=1)
    refund_requested = st.selectbox("Pernah Mengajukan Refund? (refund_requested)", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
    delivery_delay_days = st.number_input("Hari Keterlambatan Pengiriman (delivery_delay_days)", min_value=0, value=2)
    satisfaction_score = st.slider("Skor Kepuasan (satisfaction_score)", 1.0, 5.0, 4.0)
    nps_score = st.slider("NPS Score", 0, 10, 8)
    marketing_spend_per_user = st.number_input("Biaya Pemasaran per User (marketing_spend_per_user)", min_value=0.0, value=15.0)
    lifetime_value = st.number_input("Lifetime Value (lifetime_value)", min_value=0.0, value=1200.0)
    last_3_month_purchase_freq = st.number_input("Frekuensi Pembelian 3 Bulan Terakhir (last_3_month_purchase_freq)", min_value=0, value=5)
    acquisition_channel = st.selectbox("Saluran Akuisisi (acquisition_channel)", ["Organic", "Referral", "Paid Ads", "Social Media"])
    payment_method = st.selectbox("Metode Pembayaran (payment_method)", ["Credit Card", "PayPal", "Bank Transfer", "E-Wallet"])

st.hr()

# 5. Proses Prediksi Saat Tombol Ditekan
if st.button(" Prediksi Status Churn Pelanggan", type="primary"):
    
    # Membuat DataFrame input dengan nama kolom huruf kecil (lowercase) agar cocok dengan dataset asli Anda
    input_data = pd.DataFrame([{
        'gender': gender,
        'age': age,
        'country': country,
        'city': city,
        'acquisition_channel': acquisition_channel,
        'device_type': device_type,
        'subscription_type': subscription_type,
        'is_premium_user': is_premium_user,
        'total_visits': total_visits,
        'avg_session_time': avg_session_time,
        'pages_per_session': pages_per_session,
        'email_open_rate': email_open_rate,
        'email_click_rate': email_click_rate,
        'total_spent': total_spent,
        'avg_order_value': avg_order_value,
        'discount_used': discount_used,
        'support_tickets': support_tickets,
        'refund_requested': refund_requested,
        'delivery_delay_days': delivery_delay_days,
        'payment_method': payment_method,
        'satisfaction_score': satisfaction_score,
        'nps_score': nps_score,
        'marketing_spend_per_user': marketing_spend_per_user,
        'lifetime_value': lifetime_value,
        'last_3_month_purchase_freq': last_3_month_purchase_freq
    }])
    
    try:
        # Melakukan prediksi dari model pkl Anda
        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)
        
        st.subheader("Hasil Analisis Prediksi")
        
        if prediction[0] == 1:
            st.error(f" **Pelanggan Berpotensi CHURN (Berhenti Berlangganan)**")
            st.markdown(f"**Probabilitas Churn:** `{prediction_proba[0][1] * 100:.2f}%`")
            st.warning(" **Rekomendasi:** Hubungi pelanggan melalui email/telepon untuk memberikan diskon loyalitas khusus sebelum mereka benar-benar pergi.")
        else:
            st.success(f"**Pelanggan Cenderung RETENTION (Tetap Setia)**")
            st.markdown(f"**Probabilitas Setia:** `{prediction_proba[0][0] * 100:.2f}%`")
            st.info("**Rekomendasi:** Jaga terus hubungan baik, tawarkan program rewards, atau fitur premium baru.")
            
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses data: {e}")
        st.info("Catatan: Harap pastikan tipe data dan nama variabel input Anda telah sesuai dengan konfigurasi awal pada Jupyter Notebook.")