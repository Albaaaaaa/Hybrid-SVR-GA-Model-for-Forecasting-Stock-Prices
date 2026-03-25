import numpy as np
import pandas as pd
import warnings
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error 
from sklearn.exceptions import ConvergenceWarning
from preprocessing import load_data, denormalize_y
import os

# === Ignore warning biar output rapi ===
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# === Parameter umum ===
DATA_PATH = "data/Data.csv"
LAG = 1  # Diubah dari 3 ke 1 untuk OHLC
N_PERCOBAAN = 3  # setiap iterasi diuji beberapa kali

# Tetapkan parameter SVR yang lain (fix)
C_FIXED = 300
EPSILON_FIXED = 0.001
GAMMA_FIXED = 0.01

# === Load data ===
X_train, y_train, X_test, y_test, _, scaler_y = load_data(DATA_PATH, lag=LAG)

# === Daftar jumlah iterasi yang diuji ===
iterasi_list = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

# === Fungsi evaluasi ===
def evaluate_svr(C, epsilon, gamma, max_iter):
    model = SVR(C=C, epsilon=epsilon, gamma=gamma, max_iter=max_iter)
    model.fit(X_train, y_train.ravel())
    y_pred = model.predict(X_test)

    # Denormalisasi ke harga saham asli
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

for max_iter in iterasi_list:
    row = {"Jumlah Iterasi SVR": max_iter}
    rmse_values, mae_values, mape_values = [], [], []

    print(f"\n>>> Uji Iterasi = {max_iter}")
    for i in range(N_PERCOBAAN):
        rmse_val, mae_val, mape_val = evaluate_svr(C_FIXED, EPSILON_FIXED, GAMMA_FIXED, max_iter)
        rmse_values.append(rmse_val)
        mae_values.append(mae_val)
        mape_values.append(mape_val)

        print(f"Percobaan {i+1}: Iterasi={max_iter}, RMSE={rmse_val:.6f}, MAE={mae_val:.6f}, MAPE={mape_val:.2f}%")
        row[f"RMSE Percobaan-{i+1}"] = rmse_val
        row[f"MAE Percobaan-{i+1}"] = mae_val
        row[f"MAPE Percobaan-{i+1}"] = mape_val

    row["Rata-rata RMSE"] = np.mean(rmse_values)
    row["Rata-rata MAE"] = np.mean(mae_values)
    row["Rata-rata MAPE"] = np.mean(mape_values)
    results.append(row)

# === Konversi ke DataFrame dan simpan ke CSV ===
df = pd.DataFrame(results)
print("\n=== Hasil Uji Coba Jumlah Iterasi SVR ===")
print(df)

os.makedirs("output", exist_ok=True)
df.to_csv("output/hasil_uji_iterasi.csv", index=False)
print("\n>> Hasil disimpan ke file: output/hasil_uji_iterasi.csv")