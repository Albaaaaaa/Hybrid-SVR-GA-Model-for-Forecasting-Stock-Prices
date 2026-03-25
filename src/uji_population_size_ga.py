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

# Uji beberapa jumlah populasi (population_size) - ditingkatkan untuk hasil yang lebih baik
population_list = [30, 50, 70, 100]
results = []

os.makedirs("output", exist_ok=True)

print("\n=== UJI POPULATION SIZE GA ===")

for pop_size_val in population_list:
    print(f"\n>>> Uji Population Size = {pop_size_val}")
    rmses, maes, mapes = [], [], []
    
    for trial in range(1):  # 1 kali percobaan (dipercepat untuk testing)
        print(f"  Percobaan {trial+1}/1 ...")
        _, best_metrics, _, _ = genetic_algorithm(
            X_train, y_train, X_test, y_test, BOUNDS,
            scaler_y=scaler_y,
            population_size=pop_size_val,  # Parameter yang diuji
            n_generations=30,  # Fixed generasi (dipercepat untuk testing)
            crossover_rate=0.8,  # Fixed
            mutation_rate=0.1,  # Fixed
            selection_rate=0.5,  # Fixed
            seed=42+trial
        )
        rmses.append(best_metrics["RMSE"])
        maes.append(best_metrics["MAE"])
        mapes.append(best_metrics["MAPE"])

    results.append({
        "Population_Size": pop_size_val,
        "RMSE Percobaan-1": rmses[0],
        "RMSE Rata-rata": np.mean(rmses),
        "MAE Percobaan-1": maes[0],
        "MAE Rata-rata": np.mean(maes),
        "MAPE Percobaan-1": mapes[0],
        "MAPE Rata-rata": np.mean(mapes)
    })

# Simpan hasil ke CSV
df = pd.DataFrame(results)
df.to_csv("output/hasil_uji_population_size_ga.csv", index=False)

print("\n=== Hasil Uji Population Size GA (3 Percobaan) ===")
print(df)

# === Grafik Parameter Terbaik ===
# Plot: Population Size vs RMSE
plt.figure(figsize=(10, 6))
plt.plot(df["Population_Size"], df["RMSE Rata-rata"], marker="s", color="red", linewidth=2, markersize=8)
plt.xlabel("Population Size", fontsize=12)
plt.ylabel("RMSE Rata-rata", fontsize=12)
plt.title("Pengujian Population Size GA - RMSE", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/grafik_population_size_rmse.png", dpi=300, bbox_inches="tight")
plt.close()

# Tentukan parameter terbaik (berdasarkan RMSE terendah)
best_row = df.loc[df["RMSE Rata-rata"].idxmin()]
best_pop_size = best_row["Population_Size"]
print(f"\nPopulation Size terbaik: {best_pop_size} (RMSE: {best_row['RMSE Rata-rata']:.4f}, MAE: {best_row['MAE Rata-rata']:.4f}, MAPE: {best_row['MAPE Rata-rata']:.2f}%)")

