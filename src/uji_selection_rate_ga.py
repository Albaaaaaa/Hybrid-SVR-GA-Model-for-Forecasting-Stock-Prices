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

# Daftar selection_rate yang diuji
selection_rates = [0.3, 0.4, 0.5, 0.6, 0.7]
results = []

os.makedirs("output", exist_ok=True)

print("\n=== UJI SELECTION RATE GA ===")

# Gunakan parameter terbaik dari file sebelumnya
POPULATION_SIZE_FIXED = 50  # Default
N_GENERATIONS_FIXED = 100  # Default
CROSSOVER_RATE_FIXED = 0.8  # Default
MUTATION_RATE_FIXED = 0.1  # Default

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

# Ambil mutation rate terbaik
mutation_file = "output/hasil_uji_mutation_rate_ga.csv"
if os.path.exists(mutation_file):
    df_mut = pd.read_csv(mutation_file)
    rmse_col = "RMSE Rata-rata" if "RMSE Rata-rata" in df_mut.columns else "RMSE"
    best_row_mut = df_mut.loc[df_mut[rmse_col].idxmin()]  # Minimize RMSE
    MUTATION_RATE_FIXED = float(best_row_mut["Mutation_Rate"])
    print(f">>> Menggunakan Mutation Rate terbaik: {MUTATION_RATE_FIXED}")

for selection_rate in selection_rates:
    print(f"\n>>> Uji Selection Rate = {selection_rate}")
    rmses, maes, mapes = [], [], []
    
    for trial in range(1):  # 1 kali percobaan (dipercepat untuk testing)
        print(f"  Percobaan {trial+1}/1 ...")
        _, best_metrics, _, _ = genetic_algorithm(
            X_train, y_train, X_test, y_test, BOUNDS,
            scaler_y=scaler_y,
            population_size=POPULATION_SIZE_FIXED,
            n_generations=N_GENERATIONS_FIXED,
            crossover_rate=CROSSOVER_RATE_FIXED,
            mutation_rate=MUTATION_RATE_FIXED,
            selection_rate=selection_rate,  # Parameter yang diuji
            seed=42+trial
        )
        rmses.append(best_metrics["RMSE"])
        maes.append(best_metrics["MAE"])
        mapes.append(best_metrics["MAPE"])

    results.append({
        "Selection_Rate": selection_rate,
        "RMSE Percobaan-1": rmses[0],
        "RMSE Rata-rata": np.mean(rmses),
        "MAE Percobaan-1": maes[0],
        "MAE Rata-rata": np.mean(maes),
        "MAPE Percobaan-1": mapes[0],
        "MAPE Rata-rata": np.mean(mapes)
    })

# Simpan hasil ke CSV
df = pd.DataFrame(results)
df.to_csv("output/hasil_uji_selection_rate_ga.csv", index=False)

print("\n=== Hasil Uji Selection Rate GA (3 Percobaan) ===")
print(df)

# === Grafik Parameter Terbaik ===
# Plot: Selection Rate vs RMSE
plt.figure(figsize=(10, 6))
plt.plot(df["Selection_Rate"], df["RMSE Rata-rata"], marker="s", color="red", linewidth=2, markersize=8)
plt.xlabel("Selection Rate", fontsize=12)
plt.ylabel("RMSE Rata-rata", fontsize=12)
plt.title("Pengujian Selection Rate GA - RMSE", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/grafik_selection_rate_rmse.png", dpi=300, bbox_inches="tight")
plt.close()

# Tentukan parameter terbaik (berdasarkan RMSE terendah)
best_row = df.loc[df["RMSE Rata-rata"].idxmin()]
best_selection = best_row["Selection_Rate"]
print(f"\nSelection Rate terbaik: {best_selection} (RMSE: {best_row['RMSE Rata-rata']:.4f}, MAE: {best_row['MAE Rata-rata']:.4f}, MAPE: {best_row['MAPE Rata-rata']:.2f}%)")

