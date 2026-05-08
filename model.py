import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# ===============================
# Load dataset
# ===============================
data = pd.read_csv("data/dataset_prediksi_tangkapan_ikan_karangsong.csv")

# ===============================
# Encoding data kategorikal
# ===============================
le_alat = LabelEncoder()
le_periode = LabelEncoder()

data["jenis_alat_tangkap"] = (
    data["jenis_alat_tangkap"]
    .str.lower()
    .str.strip()
    .str.replace(" ", "_")
)

data["periode_melaut"] = (
    data["periode_melaut"]
    .str.lower()
    .str.strip()
    .str.replace(" ", "_")
)

data["jenis_alat_tangkap"] = le_alat.fit_transform(data["jenis_alat_tangkap"])
data["periode_melaut"] = le_periode.fit_transform(data["periode_melaut"])


# ===============================
# Fitur (X) dan Target (y)
# ===============================
X = data[
    [
        "jumlah_kapal",
        "lama_melaut_jam",
        "jenis_alat_tangkap",
        "periode_melaut",
        "jumlah_nelayan"
    ]
]

y = data["hasil_tangkapan_kg"]

# ===============================
# Training model
# ===============================
model = LinearRegression()
model.fit(X, y)

# ===============================
# Simpan model
# ===============================
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/linear_regression.pkl")

# ===============================
# Simpan encoder
# ===============================
joblib.dump(le_alat, "model/encoder_alat.pkl")
joblib.dump(le_periode, "model/encoder_periode.pkl")

print("✅ Model berhasil dilatih dan disimpan!")