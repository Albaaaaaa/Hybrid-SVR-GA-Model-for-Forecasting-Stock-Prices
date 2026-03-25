import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error 
from preprocessing import load_data, denormalize_y
import warnings
from sklearn.exceptions import ConvergenceWarning
import random
import os

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# === Parameter umum ===
DATA_PATH = "data/Data.csv"
LAG = 1  # Diubah dari 3 ke 1 untuk OHLC
N_PERCOBAAN = 3  # berapa kali diulang tiap pasangan epsilon

# === Ambil iterasi terbaik dari file hasil_uji_iterasi.csv ===
iterasi_file = "output/hasil_uji_iterasi.csv"
if os.path.exists(iterasi_file):
    df_iter = pd.read_csv(iterasi_file)
    if "Rata-rata RMSE" in df_iter.columns:
        best_row = df_iter.loc[df_iter["Rata-rata RMSE"].idxmin()]  # Minimize RMSE
    else:
        best_row = df_iter.loc[df_iter["RMSE"].idxmin()]  # Minimize RMSE
    ITERASI = int(best_row["Iterasi"] if "Iterasi" in best_row else best_row["Jumlah Iterasi SVR"])
    print(f">>> Iterasi terbaik dari hasil_uji_iterasi.csv = {ITERASI}")
else:
    ITERASI = 900  # fallback default jika file tidak ada
    print(f">>> File {iterasi_file} tidak ditemukan, pakai default ITERASI = {ITERASI}")

# === Load data ===
X_train, y_train, X_test, y_test, _, scaler_y = load_data(DATA_PATH, lag=LAG)

# === Daftar pasangan epsilon yang diuji ===
epsilon_pairs = [
    (0.0001, 0.001),
    (0.0001, 0.01),
    (0.0001, 0.1),
    (0.001, 0.01),
    (0.001, 0.1),
    (0.001, 1.0)
]

# === Fungsi evaluasi ===
def evaluate_svr(C, epsilon, gamma, max_iter):
    model = SVR(C=C, epsilon=epsilon, gamma=gamma, max_iter=max_iter, kernel="rbf")
    model.fit(X_train, y_train.ravel())

    y_pred = model.predict(X_test)

    # Denormalisasi
    y_test_denorm = denormalize_y(y_test, scaler_y).ravel()
    y_pred_denorm = denormalize_y(y_pred, scaler_y).ravel()

    # Hitung metrik
    rmse_val = np.sqrt(mean_squared_error(y_test_denorm, y_pred_denorm))
    mae_val = mean_absolute_error(y_test_denorm, y_pred_denorm)
    # Perhitungan MAPE inline
    mape_val = np.mean(np.abs((y_test_denorm - y_pred_denorm) / np.where(y_test_denorm == 0, 1e-8, y_test_denorm))) * 100

    return rmse_val, mae_val, mape_val

# === Simpan hasil ===
results = []

for min_eps, max_eps in epsilon_pairs:
    row = {"Min Epsilon": min_eps, "Max Epsilon": max_eps}
    rmse_values, mae_values, mape_values = [], [], []

    print(f"\n>>> Uji Epsilon range: {min_eps} - {max_eps} (Iterasi={ITERASI})")
    for i in range(N_PERCOBAAN):
        epsilon = np.random.uniform(min_eps, max_eps)
        C = random.uniform(100, 500)
        gamma = random.uniform(0.00001, 1.0)

        rmse_val, mae_val, mape_val = evaluate_svr(C, epsilon, gamma, ITERASI)

        rmse_values.append(rmse_val)
        mae_values.append(mae_val)
        mape_values.append(mape_val)

        print(f"Percobaan {i+1}: ε={epsilon:.6f}, C={C:.3f}, γ={gamma:.6f}")
        print(f"  RMSE={rmse_val:.6f}, MAE={mae_val:.6f}, MAPE={mape_val:.2f}%")

        row[f"ε Percobaan-{i+1}"] = epsilon
        row[f"RMSE Percobaan-{i+1}"] = rmse_val
        row[f"MAE Percobaan-{i+1}"] = mae_val
        row[f"MAPE Percobaan-{i+1}"] = mape_val

    row["Rata-rata RMSE"] = np.mean(rmse_values)
    row["Rata-rata MAE"] = np.mean(mae_values)
    row["Rata-rata MAPE"] = np.mean(mape_values)
    results.append(row)

# === Konversi ke DataFrame dan simpan ke CSV ===
df = pd.DataFrame(results)
print("\n=== Hasil Pengujian Batas Parameter ε ===")
print(df)

os.makedirs("output", exist_ok=True)
df.to_csv("output/hasil_uji_epsilon.csv", index=False)
print("\n>> Hasil disimpan ke file: output/hasil_uji_epsilon.csv")