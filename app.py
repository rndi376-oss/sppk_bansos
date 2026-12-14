import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="SPPK Bansos - Decision Tree", layout="wide")
st.title("SPPK Kelayakan Penerima Bantuan Sosial (Decision Tree)")
st.write("Sistem klasifikasi kelayakan penerima bantuan sosial berbasis web menggunakan algoritma Decision Tree.")

df = pd.read_csv("Dataset_bansos.csv")
X = df[["penghasilan_juta", "tanggungan", "kondisi_rumah_layak"]]
y = df["status_bansos"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
model.fit(X_train, y_train)

akurasi = accuracy_score(y_test, model.predict(X_test))

menu = st.sidebar.radio("Menu Navigasi", [
    "1. Seleksi Kelayakan Warga",
    "2. Seleksi Massal (Upload CSV)",
    "3. Visualisasi Pohon & Evaluasi"
])

if menu == "1. Seleksi Kelayakan Warga":
    st.subheader("Form Input Data Calon Penerima")
    col1, col2, col3 = st.columns(3)

    with col1:
        penghasilan = st.number_input("Penghasilan per Bulan (Juta Rp)", min_value=0.0, max_value=50.0, value=1.2, step=0.1)
    with col2:
        tanggungan = st.number_input("Jumlah Tanggungan Keluarga", min_value=0, max_value=15, value=3, step=1)
    with col3:
        rumah_label = st.selectbox("Kondisi Rumah", ["Tidak Layak Huni", "Layak Huni"])
        rumah = 0 if rumah_label == "Tidak Layak Huni" else 1

    if st.button("Proses Kelayakan"):
        data_baru = pd.DataFrame([[penghasilan, tanggungan, rumah]], columns=X.columns)
        hasil = model.predict(data_baru)[0]
        keyakinan = model.predict_proba(data_baru).max() * 100

        st.divider()
        if hasil == "Layak":
            st.success(f"Keputusan: **LAYAK MENERIMA BANSOS** (Keyakinan model: {keyakinan:.1f}%)")
        else:
            st.error(f"Keputusan: **TIDAK LAYAK MENERIMA BANSOS** (Keyakinan model: {keyakinan:.1f}%)")

elif menu == "2. Seleksi Massal (Upload CSV)":
    st.subheader("Prediksi Massal Banyak Calon Penerima")
    st.caption("Format CSV wajib memiliki kolom: penghasilan_juta, tanggungan, kondisi_rumah_layak (0=Tidak Layak, 1=Layak)")
    file_upload = st.file_uploader("Unggah file CSV data warga", type=["csv"])

    if file_upload is not None:
        df_uji = pd.read_csv(file_upload)
        fitur_uji = df_uji[["penghasilan_juta", "tanggungan", "kondisi_rumah_layak"]]
        df_uji["Hasil_Prediksi"] = model.predict(fitur_uji)
        st.dataframe(df_uji, use_container_width=True)

        csv_hasil = df_uji.to_csv(index=False).encode("utf-8")
        st.download_button("Unduh Hasil Seleksi (.csv)", data=csv_hasil, file_name="hasil_seleksi_bansos.csv", mime="text/csv")

elif menu == "3. Visualisasi Pohon & Evaluasi":
    st.subheader("Evaluasi Model & Struktur Decision Tree")
    st.metric("Akurasi Pengujian Model", f"{akurasi * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True, rounded=True, ax=ax)
    st.pyplot(fig)

    st.subheader("Aturan Keputusan (If-Then Rules)")
    st.code(export_text(model, feature_names=list(X.columns)))