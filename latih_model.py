import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_excel("ENB2012_data.xlsx").dropna(how="all")
numerik = ["X1", "X3", "X4", "X7"]   # kekompakan, luas dinding, luas atap, luas kaca
kategori = ["X5", "X6"]              # tinggi bangunan, orientasi
X = df[numerik + kategori]
y = df["Y1"]                         # beban pemanasan (heating load)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ("praproses", ColumnTransformer([
        ("num", StandardScaler(), numerik),
        ("kat", OneHotEncoder(handle_unknown="ignore"), kategori),
    ])),
    ("model", LinearRegression()),
])
pipeline.fit(X_train, y_train)

p = pipeline.predict(X_test)
print("Jumlah data:", len(df))
print("MAE :", round(mean_absolute_error(y_test, p), 4))
print("RMSE:", round(mean_squared_error(y_test, p) ** 0.5, 4))
print("R2  :", round(r2_score(y_test, p), 4))

joblib.dump(pipeline, "model_energi_pipeline.pkl")

with open("requirements.txt", "w") as f:
    f.write(f"streamlit\npandas=={pd.__version__}\n"
            f"scikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\n")
print("scikit-learn:", sklearn.__version__, "| pandas:", pd.__version__, "| joblib:", joblib.__version__)
