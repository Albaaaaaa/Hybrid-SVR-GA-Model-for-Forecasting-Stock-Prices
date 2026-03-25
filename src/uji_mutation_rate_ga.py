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

# Daftar mutation_rate yang diuji
mutation_rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]
results = []

os.makedirs("output", exist_ok=True)

print("\n=== UJI MUTATION RATE GA ===")

# Gunakan parameter terbaik dari file sebelumnya
POPULATION_SIZE_FIXED = 50  # Default
N_GENERATIONS_FIXED = 100  # Default
CROSSOVER_RATE_FIXED = 0.8  # Default

# Ambil population size terbaik
population_file = "output/hasil_uji_population_size_ga.csv"
if os.path.exists(population_file):
    df_pop = pd.read_csv(population_file)
    rmse_col = "RMSE Rata-rata" if "RMSE Rata-rata" in df_pop.columns else "RMSE"
    best_row_pop = df_pop.loc[df_pop[rmse_col].idxmin()]  # Minimize RMSE
    POPULATION_SIZE_FIXED = int(best_row_pop["Population_Size"])
    print(f">>> Menggunakan Population Size terbaik: {POPULATION_SIZE_FIXED}")

# Ambil generations terbaik
generations_file = "output/hasil_uji_generations_ga.csv"
if os.path.exists(generations_file):
    df_gen = pd.read_csv(generations_file)
    rmse_col = "RMSE Rata-rata" if "RMSE Rata-rata" in df_gen.columns else "RMSE"
    best_row_gen = df_gen.loc[df_gen[rmse_col].idxmin()]  # Minimize RMSE
    N_GENERATIONS_FIXED = int(best_row_gen["Generations"])
    print(f">>> Menggunakan Generations terbaik: {N_GENERATIONS_FIXED}")

# Ambil crossover rate terbaik
crossover_file = "output/hasil_uji_crossover_rate_ga.csv"
if os.path.exists(crossover_file):
    df_cross = pd.read_csv(crossover_file)
    rmse_col = "RMSE Rata-rata" if "RMSE Rata-rata" in df_cross.columns else "RMSE"
    best_row_cross = df_cross.loc[df_cross[rmse_col].idxmin()]  # Minimize RMSE
    CROSSOVER_RATE_FIXED = float(best_row_cross["Crossover_Rate"])
    print(f">>> Menggunakan Crossover Rate terbaik: {CROSSOVER_RATE_FIXED}")

for mutation_rate in mutation_rates:
    print(f"\n>>> Uji Mutation Rate = {mutation_rate}")
    rmses, maes, mapes = [], [], []
    
    for trial in range(1):  # 1 kali percobaan (dipercepat untuk testing)
        print(f"  Percobaan {trial+1}/1 ...")
        _, best_metrics, _, _ = genetic_algorithm(
            X_train, y_train, X_test, y_test, BOUNDS,
            scaler_y=scaler_y,
            population_size=POPULATION_SIZE_FIXED,
            n_generations=N_GENERATIONS_FIXED,
            crossover_rate=CROSSOVER_RATE_FIXED,
            mutation_rate=mutation_rate,  # Parameter yang diuji
            selection_rate=0.5,  # Fixed
            seed=42+trial
        )
        rmses.append(best_metrics["RMSE"])
        maes.append(best_metrics["MAE"])
        mapes.append(best_metrics["MAPE"])

    results.append({
        "Mutation_Rate": mutation_rate,
        "RMSE Percobaan-1": rmses[0],
        "RMSE Rata-rata": np.mean(rmses),
        "MAE Percobaan-1": maes[0],
        "MAE Rata-rata": np.mean(maes),
        "MAPE Percobaan-1": mapes[0],
        "MAPE Rata-rata": np.mean(mapes)
    })

# Simpan hasil ke CSV
df = pd.DataFrame(results)
df.to_csv("output/hasil_uji_mutation_rate_ga.csv", index=False)

print("\n=== Hasil Uji Mutation Rate GA (3 Percobaan) ===")
print(df)

# === Grafik Parameter Terbaik ===
# Plot: Mutation Rate vs RMSE
plt.figure(figsize=(10, 6))
plt.plot(df["Mutation_Rate"], df["RMSE Rata-rata"], marker="s", color="red", linewidth=2, markersize=8)
plt.xlabel("Mutation Rate", fontsize=12)
plt.ylabel("RMSE Rata-rata", fontsize=12)
plt.title("Pengujian Mutation Rate GA - RMSE", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/grafik_mutation_rate_rmse.png", dpi=300, bbox_inches="tight")
plt.close()

# Tentukan parameter terbaik (berdasarkan RMSE terendah)
best_row = df.loc[df["RMSE Rata-rata"].idxmin()]
best_mutation = best_row["Mutation_Rate"]
print(f"\nMutation Rate terbaik: {best_mutation} (RMSE: {best_row['RMSE Rata-rata']:.4f}, MAE: {best_row['MAE Rata-rata']:.4f}, MAPE: {best_row['MAPE Rata-rata']:.2f}%)")

