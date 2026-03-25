import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ga_optimization import genetic_algorithm 
from preprocessing import load_data
from sklearn.exceptions import ConvergenceWarning
import os 

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# === Parameter umum ===
DATA_PATH = "data/Data.csv"
LAG = 1  # Diubah dari 3 ke 1 untuk OHLC

# Ambil data + scaler_y untuk denormalisasi
X_train, y_train, X_test, y_test, scaler_X, scaler_y = load_data(DATA_PATH, lag=LAG)

# Bound parameter untuk SVR (disesuaikan dengan range uji manual)
BOUNDS = [
    (50, 600),       # C - diperluas untuk eksplorasi lebih baik
    (0.00001, 1.5),  # epsilon - diperluas untuk eksplorasi
    (0.000001, 1.5)  # gamma - diperluas untuk eksplorasi lebih baik
]

# Daftar generasi yang diuji (ditingkatkan untuk convergence yang lebih baik)
generations_list = [30, 50, 100, 150]  # Meningkatkan range untuk hasil yang lebih baik
results = []

os.makedirs("output", exist_ok=True)

print("\n=== UJI GENERATIONS GA ===")

# Gunakan population size default jika tidak ada file hasil uji population size
POPULATION_SIZE_FIXED = 50  # Default
population_file = "output/hasil_uji_population_size_ga.csv"
if os.path.exists(population_file):
    df_pop = pd.read_csv(population_file)
    rmse_col = "RMSE Rata-rata" if "RMSE Rata-rata" in df_pop.columns else "RMSE"
    best_row_pop = df_pop.loc[df_pop[rmse_col].idxmin()]  # Minimize RMSE
    POPULATION_SIZE_FIXED = int(best_row_pop["Population_Size"])
    print(f">>> Menggunakan Population Size terbaik: {POPULATION_SIZE_FIXED}")

for n_gen in generations_list:
    print(f"\n>>> Uji Generations = {n_gen}")
    rmses, maes, mapes = [], [], []
    
    for trial in range(1):  # 1 kali percobaan (dipercepat untuk testing)
        print(f"  Percobaan {trial+1}/1 ...")
        _, best_metrics, _, _ = genetic_algorithm(
            X_train, y_train, X_test, y_test, BOUNDS,
            scaler_y=scaler_y,
            population_size=POPULATION_SIZE_FIXED,  # Menggunakan population size terbaik
            n_generations=n_gen,  # Parameter yang diuji
            crossover_rate=0.8,  # Fixed
            mutation_rate=0.1,  # Fixed
            selection_rate=0.5,  # Fixed
            seed=42+trial
        )
        rmses.append(best_metrics["RMSE"])
        maes.append(best_metrics["MAE"])
        mapes.append(best_metrics["MAPE"])

    results.append({
        "Generations": n_gen,
        "RMSE Percobaan-1": rmses[0],
        "RMSE Rata-rata": np.mean(rmses),
        "MAE Percobaan-1": maes[0],
        "MAE Rata-rata": np.mean(maes),
        "MAPE Percobaan-1": mapes[0],
        "MAPE Rata-rata": np.mean(mapes)
    })

# Simpan hasil ke CSV
df = pd.DataFrame(results)
df.to_csv("output/hasil_uji_generations_ga.csv", index=False)

print("\n=== Hasil Uji Generations GA (1 Percobaan) ===")
print(df)

# === Grafik Parameter Terbaik ===
# Plot: Generations vs RMSE
plt.figure(figsize=(10, 6))
plt.plot(df["Generations"], df["RMSE Rata-rata"], marker="s", color="red", linewidth=2, markersize=8)
plt.xlabel("Jumlah Generations", fontsize=12)
plt.ylabel("RMSE Rata-rata", fontsize=12)
plt.title("Pengujian Generations GA - RMSE", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/grafik_generations_rmse.png", dpi=300, bbox_inches="tight")
plt.close()

# Tentukan parameter terbaik (berdasarkan RMSE terendah)
best_row = df.loc[df["RMSE Rata-rata"].idxmin()]
best_gen = best_row["Generations"]
print(f"\nGenerations terbaik: {best_gen} (RMSE: {best_row['RMSE Rata-rata']:.4f}, MAE: {best_row['MAE Rata-rata']:.4f}, MAPE: {best_row['MAPE Rata-rata']:.2f}%)")

