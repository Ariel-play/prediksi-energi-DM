import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Beban Pemanasan", page_icon="🏠", layout="centered")

MODEL_PATH = "model_energi_pipeline.pkl"
METRIK = {"MAE": 2.1697, "RMSE": 3.0445, "R²": 0.9111}
# Kombinasi (kekompakan, luas dinding, luas atap, tinggi) yang ada di dataset
BENTUK = [
    (0.98, 294.0, 110.25, 7.0), (0.90, 318.5, 122.5, 7.0), (0.86, 294.0, 147.0, 7.0),
    (0.82, 318.5, 147.0, 7.0), (0.79, 343.0, 147.0, 7.0), (0.76, 416.5, 122.5, 7.0),
    (0.74, 245.0, 220.5, 3.5), (0.71, 269.5, 220.5, 3.5), (0.69, 294.0, 220.5, 3.5),
    (0.66, 318.5, 220.5, 3.5), (0.64, 343.0, 220.5, 3.5), (0.62, 367.5, 220.5, 3.5),
]
ORIENTASI = {2: "Utara", 3: "Timur", 4: "Selatan", 5: "Barat"}


@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🏠 Prediksi Beban Pemanasan Bangunan")
st.write("Masukkan karakteristik bangunan untuk memperkirakan kebutuhan energi pemanasan.")

x1 = st.number_input("Kekompakan relatif", 0.0, 1.0, 0.74, step=0.01)
x3 = st.number_input("Luas dinding (m²)", 0.0, 1000.0, 245.0, step=0.5)
x4 = st.number_input("Luas atap (m²)", 0.0, 1000.0, 220.5, step=0.25)
x7 = st.number_input("Rasio luas kaca", 0.0, 1.0, 0.10, step=0.05)
x5 = st.radio("Tinggi bangunan (m)", [3.5, 7.0], horizontal=True)
x6 = st.selectbox("Orientasi", list(ORIENTASI), format_func=ORIENTASI.get)

if st.button("Prediksi"):
    if x1 == 0 or x3 == 0 or x4 == 0:
        st.error("Kekompakan, luas dinding, dan luas atap harus lebih dari 0.")
    else:
        if not (0.62 <= x1 <= 0.98 and 245 <= x3 <= 416.5
                and 110.25 <= x4 <= 220.5 and x7 <= 0.4):
            st.warning("Ada nilai di luar rentang data latih. Prediksi kurang andal.")
        elif (round(x1, 2), x3, x4, x5) not in BENTUK:
            st.warning("Kombinasi bentuk bangunan ini tidak ada di data latih. Prediksi kurang andal.")
        try:
            data = pd.DataFrame([{"X1": x1, "X3": x3, "X4": x4, "X7": x7, "X5": x5, "X6": x6}])
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            if hasil < 0:
                st.warning("Model menghasilkan nilai negatif, ditampilkan sebagai 0.")
                hasil = 0.0
            st.metric("Prediksi beban pemanasan", f"{hasil:.2f} kWh/m²")

            st.subheader("Perbandingan dengan rata-rata dataset")
            st.bar_chart(pd.DataFrame(
                {"kWh/m²": [hasil, 22.31]},
                index=["Bangunan Anda", "Rata-rata dataset"],
            ))

            st.subheader("Pengaruh luas kaca")
            rasio = [0.0, 0.1, 0.25, 0.4]
            simulasi = pd.concat([data] * len(rasio), ignore_index=True)
            simulasi["X7"] = rasio
            st.line_chart(pd.DataFrame(
                {"Rasio luas kaca": rasio,
                 "Beban pemanasan": model.predict(simulasi).clip(0)}
            ), x="Rasio luas kaca", y="Beban pemanasan")

st.divider()
st.subheader("Informasi Model")
st.write("Algoritma: Regresi Linear Berganda (StandardScaler dan OneHotEncoder dalam pipeline). "
         "Dataset: ENB2012 Energy Efficiency, 768 baris, data latih 80%.")
for kolom, (nama, nilai) in zip(st.columns(3), METRIK.items()):
    kolom.metric(nama, nilai)
