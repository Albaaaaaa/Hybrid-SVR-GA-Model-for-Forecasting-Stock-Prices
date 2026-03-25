import numpy as np
import pandas as pd
import warnings
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error 
from sklearn.exceptions import ConvergenceWarning
from preprocessing import load_data, denormalize_y
import os

# === Ignore warning agar output rapi ===
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# === Parameter umum ===
DATA_PATH = "data/Data.csv"
LAG = 1  # Diubah dari 3 ke 1 untuk OHLC
N_PERCOBAAN = 3  # berapa kali ulangan tiap rentang C

# === Ambil iterasi terbaik dari hasil_uji_iterasi.csv ===
iterasi_file = "output/hasil_uji_iterasi.csv"
if os.path.exists(iterasi_file):
    df_iter = pd.read_csv(iterasi_file)
    rmse_col = "Rata-rata RMSE" if "Rata-rata RMSE" in df_iter.columns else "RMSE"
    iter_col = "Iterasi" if "Iterasi" in df_iter.columns else "Jumlah Iterasi SVR"
    best_row = df_iter.loc[df_iter[rmse_col].idxmin()]  # Minimize RMSE
    ITERASI = int(best_row[iter_col])
    print(f">>> Iterasi terbaik dari hasil_uji_iterasi.csv = {ITERASI}")
else:
    ITERASI = 900
    print(f">>> File {iterasi_file} tidak ditemukan, pakai default ITERASI = {ITERASI}")

# === Ambil epsilon terbaik dari hasil_uji_epsilon.csv ===
epsilon_file = "output/hasil_uji_epsilon.csv"
if os.path.exists(epsilon_file):
    df_eps = pd.read_csv(epsilon_file)
    rmse_col = "Rata-rata RMSE" if "Rata-rata RMSE" in df_eps.columns else "RMSE"
    eps_col = "Epsilon" if "Epsilon" in df_eps.columns else "Min Epsilon"
    best_row = df_eps.loc[df_eps[rmse_col].idxmin()]  # Minimize RMSE
    EPSILON_FIXED = float(best_row[eps_col])
    print(f">>> Epsilon terbaik dari hasil_uji_epsilon.csv = {EPSILON_FIXED}")
else:
    EPSILON_FIXED = 0.001
    print(f">>> File {epsilon_file} tidak ditemukan, pakai default EPSILON = {EPSILON_FIXED}")

# === Ambil gamma terbaik dari hasil_uji_gamma.csv ===
gamma_file = "output/hasil_uji_gamma.csv"
if os.path.exists(gamma_file):
    df_gamma = pd.read_csv(gamma_file)
    rmse_col = "Rata-rata RMSE" if "Rata-rata RMSE" in df_gamma.columns else "RMSE"
    gamma_col = "Gamma" if "Gamma" in df_gamma.columns else "Min Gamma"
    best_row = df_gamma.loc[df_gamma[rmse_col].idxmin()]  # Minimize RMSE
    GAMMA_FIXED = float(best_row[gamma_col])
    print(f">>> Gamma terbaik dari hasil_uji_gamma.csv = {GAMMA_FIXED}")
else:
    GAMMA_FIXED = 0.01
    print(f">>> File {gamma_file} tidak ditemukan, pakai default GAMMA = {GAMMA_FIXED}")

# === Load data ===
X_train, y_train, X_test, y_test, _, scaler_y = load_data(DATA_PATH, lag=LAG)

# === Rentang C yang diuji ===
c_values = [100, 200, 300, 400, 500]

# Buat semua kombinasi pasangan min–max
c_pairs = []
for i in range(len(c_values)):
    for j in range(i + 1, len(c_values)):
        c_pairs.append((c_values[i], c_values[j]))

# === Fungsi evaluasi ===
def evaluate_svr(C, epsilon, gamma, max_iter):
    model = SVR(C=C, epsilon=epsilon, gamma=gamma, max_iter=max_iter, kernel="rbf")
    model.fit(X_train, y_train.ravel())

    y_pred = model.predict(X_test)

    # Denormalisasi hasil
    y_test_denorm = denormalize_y(y_test, scaler_y).ravel()
    y_pred_denorm = denormalize_y(y_pred, scaler_y).ravel()

    rmse_val = np.sqrt(mean_squared_error(y_test_denorm, y_pred_denorm))
    mae_val = mean_absolute_error(y_test_denorm, y_pred_denorm)
    # Perhitungan MAPE inline
    mape_val = np.mean(np.abs((y_test_denorm - y_pred_denorm) / np.where(y_test_denorm == 0, 1e-8, y_test_denorm))) * 100

    return rmse_val, mae_val, mape_val

# === Simpan hasil ===
results = []

for min_c, max_c in c_pairs:
    row = {"Min C": min_c, "Max C": max_c}
    rmse_values, mae_values, mape_values = [], [], []

    print(f"\n>>> Uji C range: {min_c} - {max_c} (Iterasi={ITERASI}, Epsilon={EPSILON_FIXED}, Gamma={GAMMA_FIXED})")
    for i in range(N_PERCOBAAN):
        # pilih C random dari rentang
        C = np.random.uniform(min_c, max_c)

        rmse_val, mae_val, mape_val = evaluate_svr(C, EPSILON_FIXED, GAMMA_FIXED, ITERASI)
        rmse_values.append(rmse_val)
        mae_values.append(mae_val)
        mape_values.append(mape_val)

        print(f"Percobaan {i+1}: C={C:.3f}, ε={EPSILON_FIXED}, γ={GAMMA_FIXED}")
        print(f"  RMSE={rmse_val:.6f}, MAE={mae_val:.6f}, MAPE={mape_val:.2f}%")

        row[f"C Percobaan-{i+1}"] = C
        row[f"RMSE Percobaan-{i+1}"] = rmse_val
        row[f"MAE Percobaan-{i+1}"] = mae_val
        row[f"MAPE Percobaan-{i+1}"] = mape_val

    row["Rata-rata RMSE"] = np.mean(rmse_values)
    row["Rata-rata MAE"] = np.mean(mae_values)
    row["Rata-rata MAPE"] = np.mean(mape_values)
    results.append(row)

# === Konversi ke DataFrame dan simpan ke CSV ===
df = pd.DataFrame(results)
print("\n=== Hasil Pengujian Batas Parameter C ===")
print(df)

os.makedirs("output", exist_ok=True)
df.to_csv("output/hasil_uji_c.csv", index=False)
print("\n>> Hasil disimpan ke file: output/hasil_uji_c.csv")