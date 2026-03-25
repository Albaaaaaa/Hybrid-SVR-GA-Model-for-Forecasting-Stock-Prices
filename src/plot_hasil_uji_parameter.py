"""
Script untuk membuat plot hasil pengujian parameter SVR dan GA
Digunakan untuk laporan skripsi bab 3
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# Set style untuk plot yang lebih rapi
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')
        
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

os.makedirs("output", exist_ok=True)

# ============================================================================
# 1. PLOT PENGUJIAN ITERASI SVR
# ============================================================================
def plot_uji_iterasi_svr():
    """Plot hasil pengujian iterasi SVR"""
    try:
        df = pd.read_csv("output/hasil_uji_iterasi.csv")
        
        # Ambil kolom yang diperlukan
        iterasi = df["Jumlah Iterasi SVR"]
        rmse = df["Rata-rata RMSE"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterasi, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Jumlah Iterasi", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("PENGUJIAN ITERASI SVR", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        plt.tight_layout()
        plt.savefig("output/plot_uji_iterasi_svr.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji iterasi SVR berhasil dibuat: output/plot_uji_iterasi_svr.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_iterasi.csv tidak ditemukan")

# ============================================================================
# 2. PLOT PENGUJIAN POPULATION SIZE GA
# ============================================================================
def plot_uji_population_size_ga():
    """Plot hasil pengujian Population Size GA"""
    try:
        df = pd.read_csv("output/hasil_uji_population_size_ga.csv")
        
        pop_size = df["Population_Size"]
        rmse = df["RMSE Rata-rata"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(pop_size, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Population Size", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("Pengujian Population Size GA - RMSE", fontsize=13, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        
        plt.tight_layout()
        plt.savefig("output/plot_uji_population_size_ga.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji Population Size GA berhasil dibuat: output/plot_uji_population_size_ga.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_population_size_ga.csv tidak ditemukan")

# ============================================================================
# 3. PLOT PENGUJIAN GENERATIONS GA
# ============================================================================
def plot_uji_generations_ga():
    """Plot hasil pengujian Generations GA"""
    try:
        df = pd.read_csv("output/hasil_uji_generations_ga.csv")
        
        generations = df["Generations"]
        rmse = df["RMSE Rata-rata"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(generations, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Jumlah Generations", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("Pengujian Generations GA - RMSE", fontsize=13, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        
        plt.tight_layout()
        plt.savefig("output/plot_uji_generations_ga.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji Generations GA berhasil dibuat: output/plot_uji_generations_ga.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_generations_ga.csv tidak ditemukan")

# ============================================================================
# 4. PLOT PENGUJIAN CROSSOVER RATE GA
# ============================================================================
def plot_uji_crossover_rate_ga():
    """Plot hasil pengujian Crossover Rate GA"""
    try:
        df = pd.read_csv("output/hasil_uji_crossover_rate_ga.csv")
        
        crossover_rate = df["Crossover_Rate"]
        rmse = df["RMSE Rata-rata"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(crossover_rate, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Crossover Rate", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("Pengujian Crossover Rate GA - RMSE", fontsize=13, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        
        plt.tight_layout()
        plt.savefig("output/plot_uji_crossover_rate_ga.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji Crossover Rate GA berhasil dibuat: output/plot_uji_crossover_rate_ga.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_crossover_rate_ga.csv tidak ditemukan")

# ============================================================================
# 5. PLOT PENGUJIAN MUTATION RATE GA
# ============================================================================
def plot_uji_mutation_rate_ga():
    """Plot hasil pengujian Mutation Rate GA"""
    try:
        df = pd.read_csv("output/hasil_uji_mutation_rate_ga.csv")
        
        mutation_rate = df["Mutation_Rate"]
        rmse = df["RMSE Rata-rata"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(mutation_rate, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Mutation Rate", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("Pengujian Mutation Rate GA - RMSE", fontsize=13, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        
        plt.tight_layout()
        plt.savefig("output/plot_uji_mutation_rate_ga.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji Mutation Rate GA berhasil dibuat: output/plot_uji_mutation_rate_ga.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_mutation_rate_ga.csv tidak ditemukan")

# ============================================================================
# 6. PLOT PENGUJIAN SELECTION RATE GA
# ============================================================================
def plot_uji_selection_rate_ga():
    """Plot hasil pengujian Selection Rate GA"""
    try:
        df = pd.read_csv("output/hasil_uji_selection_rate_ga.csv")
        
        selection_rate = df["Selection_Rate"]
        rmse = df["RMSE Rata-rata"]
        
        plt.figure(figsize=(10, 6))
        plt.plot(selection_rate, rmse, marker="o", linewidth=2, markersize=8, color="black", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5)
        plt.xlabel("Selection Rate", fontsize=12, fontweight="bold")
        plt.ylabel("Rata-rata RMSE", fontsize=12, fontweight="bold")
        plt.title("Pengujian Selection Rate GA - RMSE", fontsize=13, fontweight="bold")
        plt.grid(True, alpha=0.3, linestyle="--", color="gray")
        
        plt.tight_layout()
        plt.savefig("output/plot_uji_selection_rate_ga.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(">>> Plot uji Selection Rate GA berhasil dibuat: output/plot_uji_selection_rate_ga.png")
    except FileNotFoundError:
        print(">>> WARNING: File output/hasil_uji_selection_rate_ga.csv tidak ditemukan")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("MEMBUAT PLOT HASIL PENGUJIAN PARAMETER")
    print("=" * 60)
    
    # Plot SVR
    print("\n[1] Membuat plot uji Iterasi SVR...")
    plot_uji_iterasi_svr()
    
    # Plot GA
    print("\n[2] Membuat plot uji Population Size GA...")
    plot_uji_population_size_ga()
    
    print("\n[3] Membuat plot uji Generations GA...")
    plot_uji_generations_ga()
    
    print("\n[4] Membuat plot uji Crossover Rate GA...")
    plot_uji_crossover_rate_ga()
    
    print("\n[5] Membuat plot uji Mutation Rate GA...")
    plot_uji_mutation_rate_ga()
    
    print("\n[6] Membuat plot uji Selection Rate GA...")
    plot_uji_selection_rate_ga()
    
    print("\n" + "=" * 60)
    print("SEMUA PLOT BERHASIL DIBUAT!")
    print("=" * 60)
    print("\nFile plot tersimpan di folder 'output/' dengan format:")
    print("- plot_uji_iterasi_svr.png")
    print("- plot_uji_population_size_ga.png")
    print("- plot_uji_generations_ga.png")
    print("- plot_uji_crossover_rate_ga.png")
    print("- plot_uji_mutation_rate_ga.png")
    print("- plot_uji_selection_rate_ga.png")

