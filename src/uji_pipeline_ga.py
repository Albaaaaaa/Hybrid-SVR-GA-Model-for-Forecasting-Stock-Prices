import subprocess
import pandas as pd
import numpy as np
import os 
from preprocessing import load_data
from ga_optimization import genetic_algorithm

def get_best_value(csv_path, key_options, value_options):
    """Ambil nilai parameter terbaik dari file CSV berdasarkan RMSE terendah"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File {csv_path} tidak ditemukan. Pastikan script pengujian sudah dijalankan.")

    df = pd.read_csv(csv_path)

    # cari kolom RMSE yang tersedia (minimize RMSE = pilih yang terkecil)
    rmse_col = None
    for col in key_options:
        if col in df.columns:
            rmse_col = col
            break
    if rmse_col is None:
        raise KeyError(f"Tidak ditemukan kolom RMSE di {csv_path}. Kolom yang tersedia: {df.columns.tolist()}")

    # cari kolom parameter yang tersedia
    value_col = None
    for col in value_options:
        if col in df.columns:
            value_col = col
            break
    if value_col is None:
        raise KeyError(f"Tidak ditemukan kolom parameter di {csv_path}. Kolom yang tersedia: {df.columns.tolist()}")

    best_row = df.loc[df[rmse_col].idxmin()]  # Minimize RMSE
    return best_row[value_col]

# === Parameter umum ===
DATA_PATH = "data/Data.csv"
LAG = 1
BOUNDS = [
    (50, 600),       # C - diperluas untuk eksplorasi lebih baik (dari 100-500 ke 50-600)
    (0.00001, 1.5),  # epsilon - diperluas sedikit untuk eksplorasi (dari 0.0001-1.0 ke 0.00001-1.5)
    (0.000001, 1.5)  # gamma - diperluas untuk eksplorasi lebih baik (dari 0.00001-1.0 ke 0.000001-1.5)
]

os.makedirs("output", exist_ok=True)

print("="*60)
print("PIPELINE PENGUJIAN PARAMETER GENETIC ALGORITHM")
print("="*60)

# === 1. Jalankan uji Population Size ===
print("\n[1/5] Menjalankan uji Population Size GA...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_population_size_ga.py")], check=True)
best_pop_size = int(get_best_value("output/hasil_uji_population_size_ga.csv",
                                   key_options=["RMSE Rata-rata", "RMSE"],
                                   value_options=["Population_Size"]))
print(f">>> Population Size terbaik = {best_pop_size}")

# === 2. Jalankan uji Generations (pakai population size terbaik) ===
print("\n[2/5] Menjalankan uji Generations GA...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_generations_ga.py")], check=True)
best_generations = int(get_best_value("output/hasil_uji_generations_ga.csv",
                                     key_options=["RMSE Rata-rata", "RMSE"],
                                     value_options=["Generations"]))
print(f">>> Generations terbaik = {best_generations}")

# === 3. Jalankan uji Crossover Rate (pakai pop size & generations terbaik) ===
print("\n[3/5] Menjalankan uji Crossover Rate GA...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_crossover_rate_ga.py")], check=True)
best_crossover = float(get_best_value("output/hasil_uji_crossover_rate_ga.csv",
                                      key_options=["RMSE Rata-rata", "RMSE"],
                                      value_options=["Crossover_Rate"]))
print(f">>> Crossover Rate terbaik = {best_crossover}")

# === 4. Jalankan uji Mutation Rate (pakai semua parameter sebelumnya terbaik) ===
print("\n[4/5] Menjalankan uji Mutation Rate GA...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_mutation_rate_ga.py")], check=True)
best_mutation = float(get_best_value("output/hasil_uji_mutation_rate_ga.csv",
                                     key_options=["RMSE Rata-rata", "RMSE"],
                                     value_options=["Mutation_Rate"]))
print(f">>> Mutation Rate terbaik = {best_mutation}")

# === 5. Jalankan uji Selection Rate (pakai semua parameter sebelumnya terbaik) ===
print("\n[5/5] Menjalankan uji Selection Rate GA...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_selection_rate_ga.py")], check=True)
best_selection = float(get_best_value("output/hasil_uji_selection_rate_ga.csv",
                                      key_options=["RMSE Rata-rata", "RMSE"],
                                      value_options=["Selection_Rate"]))
print(f">>> Selection Rate terbaik = {best_selection}")

# === 6. Final Optimasi dengan semua parameter GA terbaik ===
print("\n" + "="*60)
print("FINAL OPTIMASI DENGAN PARAMETER TERBAIK")
print("="*60)
print(f"Population Size: {best_pop_size}")
print(f"Generations: {best_generations}")
print(f"Crossover Rate: {best_crossover}")
print(f"Mutation Rate: {best_mutation}")
print(f"Selection Rate: {best_selection}")

# Load data
X_train, y_train, X_test, y_test, scaler_X, scaler_y = load_data(DATA_PATH, lag=LAG)

# Load SVR Best Params untuk warm start (jika ada)
warm_start_params = None
svr_best_file = "output/summary_best_params.csv"
if os.path.exists(svr_best_file):
    try:
        df_svr = pd.read_csv(svr_best_file)
        row_svr = df_svr.iloc[0]
        warm_start_params = [
            float(row_svr.get("C Terbaik", 400.0)),
            float(row_svr.get("Epsilon Terbaik", 0.0001)),
            float(row_svr.get("Gamma Terbaik", 0.00001))
        ]
        print(f">>> Warm start dengan SVR Best Params: C={warm_start_params[0]:.4f}, epsilon={warm_start_params[1]:.6f}, gamma={warm_start_params[2]:.6f}")
    except Exception as e:
        print(f">>> Warning: Tidak bisa load SVR Best Params untuk warm start: {e}")

# Final optimasi (dengan warm start jika ada)
final_params, final_metrics, _, _ = genetic_algorithm(
    X_train, y_train, X_test, y_test, BOUNDS,
    scaler_y=scaler_y,
    population_size=best_pop_size,
    n_generations=best_generations,
    crossover_rate=best_crossover,
    mutation_rate=best_mutation,
    selection_rate=best_selection,
    seed=999,
    warm_start_params=warm_start_params
)

C_opt, epsilon_opt, gamma_opt = final_params
best_rmse = final_metrics["RMSE"]
best_mae = final_metrics["MAE"]
best_mape = final_metrics["MAPE"]

# === 7. Simpan Summary Parameter Terbaik GA ===
df_summary = pd.DataFrame([{
    "C Terbaik": C_opt,
    "Epsilon Terbaik": epsilon_opt,
    "Gamma Terbaik": gamma_opt,
    "Population_Size Terbaik": best_pop_size,
    "Generations Terbaik": best_generations,
    "Crossover_Rate Terbaik": best_crossover,
    "Mutation_Rate Terbaik": best_mutation,
    "Selection_Rate Terbaik": best_selection
}])
df_summary.to_csv("output/summary_best_params_ga.csv", index=False)

print("\n" + "="*60)
print("SUMMARY PARAMETER TERBAIK GA")
print("="*60)
print(f"\nParameter SVR Terbaik:")
print(f"   C = {C_opt:.4f}")
print(f"   Epsilon = {epsilon_opt:.4f}")
print(f"   Gamma = {gamma_opt:.4f}")

print(f"\nParameter GA Terbaik:")
print(f"   Population Size = {best_pop_size}")
print(f"   Generations = {best_generations}")
print(f"   Crossover Rate = {best_crossover}")
print(f"   Mutation Rate = {best_mutation}")
print(f"   Selection Rate = {best_selection}")

print(f"\n📈 Hasil Evaluasi:")
print(f"   RMSE = {best_rmse:.4f}")
print(f"   MAE = {best_mae:.4f}")
print(f"   MAPE = {best_mape:.2f}%")

print(f"\nSummary berhasil disimpan ke: output/summary_best_params_ga.csv")
print("="*60)
