import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning

from preprocessing import load_data, denormalize_y
from svr_model import train_svr 

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# === Parameter umum ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "Data.csv")
LAG = 1
BOUNDS = [
    (50, 600),       # C - diperluas untuk eksplorasi lebih baik (dari 100-500 ke 50-600)
    (0.00001, 1.5),  # epsilon - diperluas sedikit untuk eksplorasi (dari 0.0001-1.0 ke 0.00001-1.5)
    (0.000001, 1.5)  # gamma - diperluas untuk eksplorasi lebih baik (dari 0.00001-1.0 ke 0.000001-1.5)
]

os.makedirs("output", exist_ok=True)

# Fungsi ambil parameter terbaik dari file CSV
def load_best_params(file_path, default_iter=100):
    if not os.path.exists(file_path):
        print(f"File {file_path} tidak ditemukan. Pakai default parameter.")
        return {"C": 1.0, "epsilon": 0.1, "gamma": 0.1, "iterasi": default_iter}

    df = pd.read_csv(file_path)
    row = df.iloc[0]
    return {
        "C": float(row.get("C Terbaik", 1.0)),
        "epsilon": float(row.get("Epsilon Terbaik", 0.1)),
        "gamma": float(row.get("Gamma Terbaik", 0.1)),
        "iterasi": int(row.get("Iterasi Terbaik", default_iter))
    }

# === 1. Load data ===
X_train, y_train, X_test, y_test, scaler_X, scaler_y = load_data(DATA_PATH, lag=LAG)

X_full = np.vstack((X_train, X_test))
y_full = np.concatenate((y_train, y_test))

# === 2. Info jumlah data ===
total_data = len(y_full)
print(f"\nTotal jumlah data : {total_data}")
print(f"Jumlah data latih : {len(X_train)}")
print(f"Jumlah data uji   : {len(X_test)}")

# Simpan info jumlah data
pd.DataFrame({
    "Total Data": [total_data],
    "Data Latih": [len(X_train)],
    "Data Uji": [len(X_test)]
}).to_csv("output/info_jumlah_data.csv", index=False)

# === 2. SVR Best Params (summary_best_params.csv) ===
best_params_svr = load_best_params("output/summary_best_params.csv")
print("\n=== PARAMETER SVR BEST PARAMS ===")
print(f"C: {best_params_svr['C']:.6f}")
print(f"Epsilon: {best_params_svr['epsilon']:.6f}")
print(f"Gamma: {best_params_svr['gamma']:.6f}")
model_svr, pred_svr_scaled, metrics_svr_scaled, metrics_svr_real, _ = train_svr(
    X_train, y_train, X_test, y_test,
    C=best_params_svr["C"],
    epsilon=best_params_svr["epsilon"],
    gamma=best_params_svr["gamma"],
    scaler_y=scaler_y
)
print("\n=== HASIL EVALUASI SVR (Best Params) ===")
print(f"RMSE: {metrics_svr_real['RMSE']:.2f}, MAE: {metrics_svr_real['MAE']:.2f}, MAPE: {metrics_svr_real['MAPE']:.2f}%")

# === 3. SVR + GA Best Params (summary_best_params_ga.csv) ===
best_params_ga = load_best_params("output/summary_best_params_ga.csv")
print("\n=== PARAMETER SVR + GA BEST PARAMS (DARI CSV) ===")
print(f"C: {best_params_ga['C']:.6f}")
print(f"Epsilon: {best_params_ga['epsilon']:.6f}")
print(f"Gamma: {best_params_ga['gamma']:.6f}")

# Validasi dan clamp parameter agar dalam batas wajar (sesuai bounds GA baru)
C_ga = np.clip(best_params_ga["C"], 50, 600)
epsilon_ga = np.clip(best_params_ga["epsilon"], 0.00001, 1.5)
gamma_ga = np.clip(best_params_ga["gamma"], 0.000001, 1.5)

if C_ga != best_params_ga["C"] or epsilon_ga != best_params_ga["epsilon"] or gamma_ga != best_params_ga["gamma"]:
    print("Peringatan: Parameter di-clamp karena di luar batas wajar!")
    print(f"   C: {best_params_ga['C']:.6f} -> {C_ga:.6f}")
    print(f"   Epsilon: {best_params_ga['epsilon']:.6f} -> {epsilon_ga:.6f}")
    print(f"   Gamma: {best_params_ga['gamma']:.6f} -> {gamma_ga:.6f}")

print("\n=== PARAMETER YANG DIGUNAKAN (SETELAH VALIDASI) ===")
print(f"C: {C_ga:.6f}")
print(f"Epsilon: {epsilon_ga:.6f}")
print(f"Gamma: {gamma_ga:.6f}")

model_ga, pred_ga_scaled, metrics_ga_scaled, metrics_ga_real, _ = train_svr(
    X_train, y_train, X_test, y_test,
    C=C_ga,
    epsilon=epsilon_ga,
    gamma=gamma_ga,
    scaler_y=scaler_y
)
print("\n=== HASIL EVALUASI SVR + GA (Best Params) ===")
print(f"RMSE: {metrics_ga_real['RMSE']:.2f}, MAE: {metrics_ga_real['MAE']:.2f}, MAPE: {metrics_ga_real['MAPE']:.2f}%")

# Debug: Tampilkan beberapa sampel prediksi untuk melihat masalah
y_test_real_debug = denormalize_y(y_test.reshape(-1, 1), scaler_y).flatten()
pred_ga_real_debug = denormalize_y(pred_ga_scaled.reshape(-1, 1), scaler_y).flatten()
print("\n=== DEBUG: 5 Sampel Prediksi SVR + GA ===")
for i in range(min(5, len(y_test_real_debug))):
    print(f"Sampel {i+1}: Actual={y_test_real_debug[i]:.2f}, Predicted={pred_ga_real_debug[i]:.2f}, Error={abs(y_test_real_debug[i]-pred_ga_real_debug[i]):.2f}")

# === 4. Simpan hasil prediksi ===
def simpan_hasil(nama, y_true, y_pred_scaled, scaler_y):
    # Denormalisasi hasil
    actual = denormalize_y(y_true.reshape(-1, 1), scaler_y).flatten()
    predicted = denormalize_y(y_pred_scaled.reshape(-1, 1), scaler_y).flatten()

    # Bulatkan ke integer
    actual = [int(round(val)) for val in actual]
    predicted = [int(round(val)) for val in predicted]

    # Simpan ke CSV
    df = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })
    df.to_csv(f"output/hasil_data_uji_{nama}.csv", index=False)

simpan_hasil("svr_best", y_test, pred_svr_scaled, scaler_y)
simpan_hasil("ga_best", y_test, pred_ga_scaled, scaler_y)

# === 5. Tabel Perbandingan (Real Scale) ===
comparison_df = pd.DataFrame({
    "Model": ["SVR Best Params", "SVR + GA Best Params"],
    "RMSE (Real)": [metrics_svr_real["RMSE"], metrics_ga_real["RMSE"]],
    "MAE (Real)": [metrics_svr_real["MAE"], metrics_ga_real["MAE"]],
    "MAPE (Real)": [metrics_svr_real["MAPE"], metrics_ga_real["MAPE"]]
})
print("\n=== PERBANDINGAN MODEL (Skala Real) ===")
print(comparison_df)
comparison_df.to_csv("output/perbandingan_svr_ga.csv", index=False)

# Tentukan yang terbaik
best_model = comparison_df.loc[comparison_df["RMSE (Real)"].idxmin()]
print(f"\nModel terbaik berdasarkan RMSE Real: {best_model['Model']}")

# === 8. Plot hasil prediksi ===
y_test_real = denormalize_y(y_test.reshape(-1, 1), scaler_y).flatten()
pred_svr = denormalize_y(pred_svr_scaled.reshape(-1, 1), scaler_y).flatten()
pred_ga = denormalize_y(pred_ga_scaled.reshape(-1, 1), scaler_y).flatten()

plt.figure(figsize=(12, 6))
plt.plot(y_test_real, label="Actual", color="blue")
plt.plot(pred_svr, label=f"SVR Best (RMSE={metrics_svr_real['RMSE']:.2f})", linestyle="--", color="red")
plt.plot(pred_ga, label=f"SVR+GA Best (RMSE={metrics_ga_real['RMSE']:.2f})", linestyle="--", color="green")
plt.title("Perbandingan Prediksi: SVR Best vs SVR+GA Best (Real Scale)")
plt.xlabel("Data Points (Test Set)")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("output/perbandingan_semua_model.png")
plt.close()

# Untuk testing manual dari terminal
if __name__ == "__main__":
    print("Script main.py dijalankan. Proses akan berjalan secara otomatis.")
