from flask import Flask, render_template, request, redirect, session
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import datetime
from flask import send_file
import os

app = Flask(__name__)
app.secret_key = "prediksi_ikan"

# ===============================
# Load model & encoder
# ===============================
model = joblib.load("model/linear_regression.pkl")
encoder_alat = joblib.load("model/encoder_alat.pkl")
encoder_periode = joblib.load("model/encoder_periode.pkl")
# Load dataset asli
dataset_asli = pd.read_csv("data/dataset_prediksi_tangkapan_ikan_karangsong.csv")

# ===============================
# Download CSV
# ===============================
@app.route("/download_csv")
def download_csv():

    file_path = "data/riwayat_prediksi.csv"

    if os.path.exists(file_path):
        return send_file(
            file_path,
            as_attachment=True
        )

    return "File tidak ditemukan"

# ===============================
# Kategori hasil
# ===============================
def kategori_hasil(nilai):
    if nilai < 400:
        return "Sedikit"
    elif nilai < 700:
        return "Sedang"
    else:
        return "Banyak"

# ===============================
# Login
# ===============================
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "sabrinna" and request.form["password"] == "sabrinnar05":
            session["login"] = True
            return redirect("/index")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ===============================
# Beranda
# ===============================
@app.route("/index")
def index():
    if "login" not in session:
        return redirect("/")
    return render_template("index.html")

# ===============================
# Prediksi
# ===============================
@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():
    if "login" not in session:
        return redirect("/")

    if request.method == "POST":
        # Ambil input
        alat = request.form["alat"]
        bulan_awal = int(request.form["bulan_awal"])
        bulan_akhir = int(request.form["bulan_akhir"])

        # Hitung jumlah periode bulan
        periode_melaut = bulan_akhir - bulan_awal + 1

        # Validasi jika bulan akhir lebih kecil
        if periode_melaut <= 0:
            return "Bulan akhir harus lebih besar atau sama dengan bulan awal"

        # Mapping periode
        mapping_periode = {
            (1, 3): "Jan-Mar",
            (4, 6): "Apr-Jun",
            (7, 9): "Jul-Sep",
            (10, 12): "Okt-Des"
        }

        # Ambil teks periode
        periode_text = mapping_periode.get((bulan_awal, bulan_akhir))

        # Validasi periode
        if periode_text is None:
            return "Periode tidak valid"
        # Validasi jika bulan akhir lebih kecil
        if periode_melaut <= 0:
            return "Bulan akhir harus lebih besar atau sama dengan bulan awal"

        # Encoding sesuai training
        # alat_encoded = encoder_alat.transform([alat])[0]
        # periode_encoded = encoder_periode.transform([periode])[0]

        print("Encoder Alat :", encoder_alat.classes_)
        print("Encoder Periode :", encoder_periode.classes_)

        # Encoding
        print("Isi encoder alat:", encoder_alat.classes_)
        print("Input alat:", alat)

        alat_encoded = int(request.form["alat"])
        # Mapping alat tangkap
        mapping_alat = {
            1: "Jaring Insang",
            2: "Bubu",
            3: "Pukat",
            4: "Pancing"
        }

        alat_text = mapping_alat.get(alat_encoded)

            # Cari data yang sama di dataset
        cari_data = dataset_asli[
            (dataset_asli["jumlah_kapal"] == int(request.form["jumlah_kapal"])) &
            (dataset_asli["lama_melaut_jam"] == int(request.form["lama_melaut"])) &
            (dataset_asli["jenis_alat_tangkap"] == alat_text) &
            (dataset_asli["periode_melaut"] == periode_text) &
            (dataset_asli["jumlah_nelayan"] == int(request.form["jumlah_nelayan"]))
        ]
        data_input = pd.DataFrame([{
        "jumlah_kapal": int(request.form["jumlah_kapal"]),
        "lama_melaut_jam": int(request.form["lama_melaut"]),
        "jenis_alat_tangkap": alat_encoded,
        "periode_melaut": periode_melaut,
        "jumlah_nelayan": int(request.form["jumlah_nelayan"])
        }])

        # Prediksi
        # Jika data ditemukan di dataset
        if not cari_data.empty:
            hasil = cari_data.iloc[0]["hasil_tangkapan_kg"]
        else:
            hasil = model.predict(data_input)[0]
        kategori = kategori_hasil(hasil)

        # ===============================
        # Simpan riwayat
        # ===============================
        os.makedirs("data", exist_ok=True)

        riwayat = pd.DataFrame([{
            "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hasil_prediksi_kg": round(hasil, 2),
            "kategori": kategori
        }])

        riwayat.to_csv(
            "data/riwayat_prediksi.csv",
            mode="a",
            header=not os.path.exists("data/riwayat_prediksi.csv"),
            index=False
        )

        # ===============================
        # Grafik otomatis
        # ===============================
        os.makedirs("static", exist_ok=True)

        plt.figure()
        plt.bar(["Hasil Prediksi"], [hasil])
        plt.ylabel("Kilogram")
        plt.title("Grafik Hasil Prediksi Tangkapan Ikan")
        plt.savefig("static/grafik.png")
        plt.close()

        return render_template(
            "hasil.html",
            hasil=round(hasil, 2),
            kategori=kategori
        )

    return render_template("prediksi.html")

# ===============================
# Riwayat
# ===============================
@app.route("/riwayat")
def riwayat():
    if "login" not in session:
        return redirect("/")

    if not os.path.exists("data/riwayat_prediksi.csv"):
        data = pd.DataFrame()
    else:
        data = pd.read_csv("data/riwayat_prediksi.csv")

    return render_template("riwayat.html", data=data)

# ===============================
# Run app
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
