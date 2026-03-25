import subprocess
import pandas as pd
import os 

def get_best_value(csv_path, key_options, value_options):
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

# === Jalankan uji iterasi dulu ===
print("Menjalankan uji iterasi SVR...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_iterasi_svr.py")], check=True)
best_iter = int(get_best_value("output/hasil_uji_iterasi.csv",
                               key_options=["Rata-rata RMSE", "RMSE"],
                               value_options=["Iterasi", "Jumlah Iterasi SVR"]))
print(f">>> Iterasi terbaik = {best_iter}")

# === Jalankan uji epsilon (pakai iterasi terbaik) ===
print("\nMenjalankan uji epsilon SVR...")
subprocess.run(["python", os.path.join(os.path.dirname(__file__), "uji_epsilon_svr.py")], check=True)
best_eps = float(get_best_value("output/hasil_uji_epsilon.csv",
                                key_options=["Rata-rata RMSE", "RMSE"],
                                value_options=["Epsilon", "Min Epsilon"]))
print(f">>> Epsilon terbaik = {best_eps}")

# === Jalankan uji gamma ===
print("\nMenjalankan uji gamma SVR...")
# Sama seperti epsilon, script uji_gamma_svr.py membaca dari file
subprocess.run([
    "python", os.path.join(os.path.dirname(__file__), "uji_gamma_svr.py")
], check=True)
best_gamma = float(get_best_value("output/hasil_uji_gamma.csv",
                                  key_options=["Rata-rata RMSE", "RMSE"],
                                  value_options=["Gamma", "Min Gamma"]))
print(f">>> Gamma terbaik = {best_gamma}")

# === Jalankan uji C ===
print("\nMenjalankan uji C SVR...")
subprocess.run([
    "python", os.path.join(os.path.dirname(__file__), "uji_c_svr.py")
], check=True)
best_c = int(get_best_value("output/hasil_uji_c.csv",
                            key_options=["Rata-rata RMSE", "RMSE"],
                            value_options=["C", "Min C"]))
print(f">>> C terbaik = {best_c}")

# === Summary ===
summary = {
    "Iterasi Terbaik": best_iter,
    "Epsilon Terbaik": best_eps,
    "Gamma Terbaik": best_gamma,
    "C Terbaik": best_c
}
pd.DataFrame([summary]).to_csv("output/summary_best_params.csv", index=False)
print("\n=== Summary Parameter Terbaik SVR ===")
print(summary)