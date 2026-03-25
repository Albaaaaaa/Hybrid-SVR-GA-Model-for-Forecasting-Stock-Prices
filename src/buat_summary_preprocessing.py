import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

os.makedirs("output", exist_ok=True)

# ============================================================================
# 1. SUMMARY DATA SETELAH TRANSFORMASI (RAW)
# ============================================================================
def buat_summary_raw():
    """Membuat summary data setelah transformasi (5 sampel awal dan akhir)"""
    try:
        train_raw = pd.read_csv("output/train_raw.csv")
        test_raw = pd.read_csv("output/test_raw.csv")
        
        # Gabungkan untuk melihat keseluruhan
        all_raw = pd.concat([train_raw, test_raw], ignore_index=True)
        
        # Ambil 5 sampel awal dan akhir
        # Buat separator dengan jumlah kolom yang sesuai
        separator_data = [["..." for _ in range(len(all_raw.columns))]]
        separator_df = pd.DataFrame(separator_data, columns=all_raw.columns)
        
        summary = pd.concat([
            all_raw.head(5),
            separator_df,  # Separator
            all_raw.tail(5)
        ], ignore_index=True)
        
        # Simpan summary
        summary.to_csv("output/summary_data_transformasi.csv", index=False)
        print(">>> Summary data transformasi berhasil dibuat: output/summary_data_transformasi.csv")
        print(f"   Total data: {len(all_raw)} baris")
        print(f"   Kolom: {', '.join(all_raw.columns.tolist())}")
        
    except FileNotFoundError as e:
        print(f">>> WARNING: File tidak ditemukan - {e}")

# ============================================================================
# 2. SUMMARY DATA SETELAH LAG FEATURE
# ============================================================================
def buat_summary_lag():
    """Membuat summary data setelah lag feature (5 sampel awal dan akhir)"""
    try:
        train_lag = pd.read_csv("output/train_lag.csv")
        test_lag = pd.read_csv("output/test_lag.csv")
        
        # Gabungkan untuk melihat keseluruhan
        all_lag = pd.concat([train_lag, test_lag], ignore_index=True)
        
        # Ambil 5 sampel awal dan akhir
        # Buat separator dengan jumlah kolom yang sesuai
        separator_data = [["..." for _ in range(len(all_lag.columns))]]
        separator_df = pd.DataFrame(separator_data, columns=all_lag.columns)
        
        summary = pd.concat([
            all_lag.head(5),
            separator_df,  # Separator
            all_lag.tail(5)
        ], ignore_index=True)
        
        # Simpan summary
        summary.to_csv("output/summary_data_lag_feature.csv", index=False)
        print(">>> Summary data lag feature berhasil dibuat: output/summary_data_lag_feature.csv")
        print(f"   Total data: {len(all_lag)} baris")
        print(f"   Fitur X: Open(t-1), High(t-1), Low(t-1), Close(t-1)")
        print(f"   Target Y: Close(t)")
        
    except FileNotFoundError as e:
        print(f">>> WARNING: File tidak ditemukan - {e}")

# ============================================================================
# 3. SUMMARY DATA SETELAH NORMALISASI
# ============================================================================
def buat_summary_normalisasi():
    """Membuat summary data setelah normalisasi (5 sampel awal dan akhir)"""
    try:
        # 1. Load data scaled (fitur X yang sudah dinormalisasi dengan MinMaxScaler)
        train_scaled_X = pd.read_csv("output/train_scaled.csv")
        test_scaled_X = pd.read_csv("output/test_scaled.csv")
        
        # 2. Load data lag untuk mendapatkan Target raw
        train_lag = pd.read_csv("output/train_lag.csv")
        test_lag = pd.read_csv("output/test_lag.csv")
        
        y_train_raw = train_lag["Target"].values
        y_test_raw = test_lag["Target"].values
        
        # 3. Normalisasi Target menggunakan MinMaxScaler (sesuai dengan preprocessing.py)
        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
        y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()
        
        # 4. Gabungkan fitur X dengan Target yang sudah dinormalisasi
        train_scaled = train_scaled_X.copy()
        train_scaled["Target"] = y_train_scaled
        
        test_scaled = test_scaled_X.copy()
        test_scaled["Target"] = y_test_scaled
        
        # 5. Gabungkan untuk melihat keseluruhan
        all_scaled = pd.concat([train_scaled, test_scaled], ignore_index=True)
        
        # 6. Ambil 5 sampel awal dan akhir
        # Buat separator dengan jumlah kolom yang sesuai
        separator_data = [["..." for _ in range(len(all_scaled.columns))]]
        separator_df = pd.DataFrame(separator_data, columns=all_scaled.columns)
        
        summary = pd.concat([
            all_scaled.head(5),
            separator_df,  # Separator
            all_scaled.tail(5)
        ], ignore_index=True)
        
        # 7. Simpan summary
        summary.to_csv("output/summary_data_normalisasi.csv", index=False)
        print(">>> Summary data normalisasi berhasil dibuat: output/summary_data_normalisasi.csv")
        print(f"   Total data: {len(all_scaled)} baris")
        print(f"   Fitur X (normalized): Open(t-1), High(t-1), Low(t-1), Close(t-1)")
        print(f"   Target Y (normalized): Close(t)")
        print(f"   Menggunakan MinMaxScaler (nilai 0-1)")
        
    except FileNotFoundError as e:
        print(f">>> WARNING: File tidak ditemukan - {e}")

# ============================================================================
# 4. RINGKASAN LENGKAP PREPROCESSING
# ============================================================================
def buat_ringkasan_preprocessing():
    """Membuat ringkasan lengkap semua tahapan preprocessing"""
    try:
        # Load semua data
        train_raw = pd.read_csv("output/train_raw.csv")
        test_raw = pd.read_csv("output/test_raw.csv")
        train_lag = pd.read_csv("output/train_lag.csv")
        test_lag = pd.read_csv("output/test_lag.csv")
        train_scaled = pd.read_csv("output/train_scaled.csv")
        test_scaled = pd.read_csv("output/test_scaled.csv")
        
        # Buat ringkasan
        ringkasan = {
            "Tahapan": [
                "1. Data Transformasi (Raw)",
                "2. Data Lag Feature",
                "3. Data Normalisasi",
            ],
            "Jumlah Data Train": [
                len(train_raw),
                len(train_lag),
                len(train_scaled)
            ],
            "Jumlah Data Test": [
                len(test_raw),
                len(test_lag),
                len(test_scaled)
            ],
            "Total Data": [
                len(train_raw) + len(test_raw),
                len(train_lag) + len(test_lag),
                len(train_scaled) + len(test_scaled)
            ],
            "Jumlah Fitur": [
                f"{len(train_raw.columns)} kolom (OHLC + Volume + Perubahan%)",
                "4 fitur (Open, High, Low, Close dari t-1) + 1 target",
                "4 fitur (normalized)"
            ],
            "Keterangan": [
                "Data setelah transformasi format dan cleaning",
                "Data dengan lag feature untuk time series (lag=1)",
                "Data setelah normalisasi menggunakan MinMaxScaler"
            ]
        }
        
        df_ringkasan = pd.DataFrame(ringkasan)
        df_ringkasan.to_csv("output/ringkasan_preprocessing.csv", index=False)
        print("\n>>> Ringkasan preprocessing berhasil dibuat: output/ringkasan_preprocessing.csv")
        
        return df_ringkasan
        
    except FileNotFoundError as e:
        print(f">>> WARNING: File tidak ditemukan - {e}")
        return None

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("MEMBUAT SUMMARY HASIL PREPROCESSING")
    print("=" * 60)
    
    print("\n[1] Membuat summary data transformasi...")
    buat_summary_raw()
    
    print("\n[2] Membuat summary data lag feature...")
    buat_summary_lag()
    
    print("\n[3] Membuat summary data normalisasi...")
    buat_summary_normalisasi()
    
    print("\n[4] Membuat ringkasan lengkap preprocessing...")
    ringkasan = buat_ringkasan_preprocessing()
    
    print("\n" + "=" * 60)
    print("SEMUA SUMMARY BERHASIL DIBUAT!")
    print("=" * 60)
    print("\nFile summary tersimpan di folder 'output/' dengan format:")
    print("- summary_data_transformasi.csv (5 sampel awal & akhir data transformasi)")
    print("- summary_data_lag_feature.csv (5 sampel awal & akhir data lag feature)")
    print("- summary_data_normalisasi.csv (5 sampel awal & akhir data normalisasi)")
    print("- ringkasan_preprocessing.csv (ringkasan lengkap semua tahapan)")
    
    if ringkasan is not None:
        print("\n=== RINGKASAN PREPROCESSING ===")
        print(ringkasan.to_string(index=False))

