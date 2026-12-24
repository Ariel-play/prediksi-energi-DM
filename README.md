# Prediksi Beban Pemanasan Bangunan

Aplikasi Streamlit untuk memperkirakan beban pemanasan (heating load) bangunan.

## Cara menjalankan
    pip install -r requirements.txt
    python -m streamlit run app.py

Untuk melatih ulang model: pip install openpyxl, lalu python latih_model.py

## Model
- Algoritma: Regresi Linear Berganda dalam satu pipeline (StandardScaler + OneHotEncoder)
- Dataset: ENB2012 Energy Efficiency (768 baris)
- Fitur: kekompakan relatif, luas dinding, luas atap, rasio luas kaca, tinggi bangunan, orientasi
- Target: beban pemanasan (Y1)
- Evaluasi data uji (20%): MAE 2.1697, RMSE 3.0445, R2 0.9111
