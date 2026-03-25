import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

def load_data(file_path, lag=1, test_size=0.2, output_dir="output"):
    # Load data OHLC dan membuat fitur lag
    print("="*60)
    print("PREPROCESSING DATA")
    print("="*60)
    
    # ==========================================
    # 1. LOAD DATA
    # ==========================================
    print("\n[1] LOAD DATA")
    print("-" * 60)
    df = pd.read_csv(file_path, sep=",")
    
    # Rapikan nama kolom (hilangkan spasi di awal/akhir)
    df.columns = df.columns.str.strip()
    
    print(f"Jumlah baris: {len(df)}")
    print(f"Jumlah kolom: {len(df.columns)}")
    print(f"\n5 Sampel Data Awal:")
    print(df.head(5))
    print(f"\n5 Sampel Data Akhir:")
    print(df.tail(5))
    
    # ==========================================
    # 2. DATA CLEANING - Cek Missing Value
    # ==========================================
    print("\n[2] DATA CLEANING")
    print("-" * 60)
    print("\nCEK MISSING VALUE SEBELUM CLEANING")
    missing_before = df.isnull().sum()
    print(missing_before)
    print(f"dtype: {missing_before.dtype}")
    
    # Simpan info missing value sebelum cleaning ke CSV
    missing_before_df = pd.DataFrame({
        "Kolom": missing_before.index,
        "Jumlah Missing": missing_before.values
    })
    missing_before_df.to_csv(os.path.join(output_dir, "missing_value_sebelum_cleaning.csv"), index=False)
    print(f"\nInfo missing value sebelum cleaning disimpan: missing_value_sebelum_cleaning.csv")

    # Cek duplikat
    n_duplikat = df.duplicated().sum()
    print(f"\nJumlah baris duplikat sebelum cleaning: {n_duplikat}")
    
    # Identifikasi kolom OHLC
    kolom_ohlc = ["Pembukaan", "Tertinggi", "Terendah", "Terakhir"]
    print(f"\nFitur harga OHLC: {len(kolom_ohlc)} kolom")
    print(f"  - {', '.join(kolom_ohlc)}")
    
    # Hapus baris dengan missing value di kolom OHLC
    df_clean = df.dropna(subset=kolom_ohlc).reset_index(drop=True)
    
    print(f"\nJumlah baris setelah cleaning: {len(df_clean)}")
    print(f"Jumlah kolom setelah cleaning: {len(df_clean.columns)}")
    
    print("\nCEK MISSING VALUE SETELAH CLEANING")
    missing_after = df_clean[kolom_ohlc].isnull().sum()
    print(missing_after)
    print(f"dtype: {missing_after.dtype}")
    
    # Simpan info missing value setelah cleaning ke CSV
    missing_after_df = pd.DataFrame({
        "Kolom": missing_after.index,
        "Jumlah Missing": missing_after.values
    })
    missing_after_df.to_csv(os.path.join(output_dir, "missing_value_setelah_cleaning.csv"), index=False)
    print(f"\n>>> Info missing value setelah cleaning disimpan: missing_value_setelah_cleaning.csv")
    
    # Simpan data setelah cleaning (sebelum transformasi) - beberapa sampel saja
    df_clean_sample = pd.concat([df_clean.head(5), df_clean.tail(5)], ignore_index=True)
    df_clean_sample.to_csv(os.path.join(output_dir, "data_setelah_cleaning.csv"), index=False)
    print(f">>> Data setelah cleaning (10 sampel) disimpan: data_setelah_cleaning.csv")

    # ==========================================
    # 3. TRANSFORMASI DATA
    # ==========================================
    print("\n[3] TRANSFORMASI DATA")
    print("-" * 60)
    
    # 3.1. Transformasi Tanggal
    if "Tanggal" in df_clean.columns:
        # Konversi format tanggal dari "11/9/2025" ke "2025-09-11"
        df_clean["Tanggal"] = pd.to_datetime(df_clean["Tanggal"], format="%d/%m/%Y", errors="coerce")
        # Format ulang ke string YYYY-MM-DD
        df_clean["Tanggal"] = df_clean["Tanggal"].dt.strftime("%Y-%m-%d")
    elif "date" in df_clean.columns:
        df_clean["date"] = pd.to_datetime(df_clean["date"], format="%m/%d/%Y", errors="coerce")
        df_clean["date"] = df_clean["date"].dt.strftime("%Y-%m-%d")
    
    # 3.2. Transformasi Harga OHLC (kalikan 1000 hanya jika nilai < 10)
    # Contoh: 1.42 → 1420, 1.435 → 1435, 1.52 → 1520
    # Jika nilai >= 10, tidak perlu dikalikan (sudah dalam format rupiah penuh)
    for kolom in kolom_ohlc:
        if df_clean[kolom].dtype == object:
            # Bersihkan koma sebagai pemisah ribuan
            df_clean[kolom] = df_clean[kolom].astype(str).str.replace(",", "")
        
        # Konversi ke float
        df_clean[kolom] = pd.to_numeric(df_clean[kolom], errors="coerce")
        
        # Kalikan 1000 hanya jika nilai < 10 (representasi ribuan dari sumber data)
        df_clean[kolom] = df_clean[kolom].apply(lambda x: x * 1000 if pd.notna(x) and x < 10 else x)
        df_clean[kolom] = df_clean[kolom].astype(int)
    
    # 3.3. Transformasi Volume (jika ada kolom Volume/Vol.)
    # Contoh: "161,96M" → 161960000
    volume_col = None
    for col in ["Vol.", "Volume", "Vol"]:
        if col in df_clean.columns:
            volume_col = col
            break
    
    if volume_col:
        def parse_volume(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).replace('"', "").strip()
            # Ganti koma dengan titik untuk desimal (format Indonesia)
            val_str = val_str.replace(",", ".")
            if val_str.endswith("M"):
                # Million: kalikan 1,000,000
                # Contoh: "161.96M" → 161.96 * 1000000 = 161960000
                num = float(val_str[:-1])
                return int(num * 1000000)
            elif val_str.endswith("K"):
                # Thousand: kalikan 1,000
                num = float(val_str[:-1])
                return int(num * 1000)
            else:
                return pd.to_numeric(val_str, errors="coerce")
        
        df_clean[volume_col] = df_clean[volume_col].apply(parse_volume)
    
    # 3.4. Transformasi Perubahan % (jika ada)
    # Contoh: "-3,42%" → -3.42
    perubahan_col = None
    for col in ["Perubahan%", "Perubahan %", "Change %"]:
        if col in df_clean.columns:
            perubahan_col = col
            break
    
    if perubahan_col:
        def parse_perubahan(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).replace(",", ".").replace("%", "").replace('"', "").strip()
            return pd.to_numeric(val_str, errors="coerce")
        
        df_clean[perubahan_col] = df_clean[perubahan_col].apply(parse_perubahan)
    
    print("Transformasi selesai:")
    print("\n5 Sampel Data Setelah Transformasi:")
    print(df_clean.head(5))
    
    # Simpan data setelah transformasi (sebelum split) - beberapa sampel saja
    df_transformasi_sample = pd.concat([df_clean.head(5), df_clean.tail(5)], ignore_index=True)
    df_transformasi_sample.to_csv(os.path.join(output_dir, "data_setelah_transformasi.csv"), index=False)
    print(f"\nData setelah transformasi (10 sampel) disimpan: data_setelah_transformasi.csv")

    # ==========================================
    # 4. DATA SELECTION - Sort berdasarkan waktu
    # ==========================================
    print("\n[4] DATA SELECTION")
    print("-" * 60)
    
    # Sort berdasarkan tanggal (dari terlama ke terbaru)
    if "Tanggal" in df_clean.columns:
        df_clean["Tanggal_temp"] = pd.to_datetime(df_clean["Tanggal"])
        df_clean = df_clean.sort_values("Tanggal_temp").drop(columns=["Tanggal_temp"])
        df_clean = df_clean.reset_index(drop=True)
        print("Data diurutkan berdasarkan kolom 'Tanggal'")
    elif "date" in df_clean.columns:
        df_clean["date_temp"] = pd.to_datetime(df_clean["date"])
        df_clean = df_clean.sort_values("date_temp").drop(columns=["date_temp"])
        df_clean = df_clean.reset_index(drop=True)
        print("Data diurutkan berdasarkan kolom 'date'")
    
    # Simpan data setelah selection (sorted) - beberapa sampel saja
    df_selection_sample = pd.concat([df_clean.head(5), df_clean.tail(5)], ignore_index=True)
    df_selection_sample.to_csv(os.path.join(output_dir, "data_setelah_selection.csv"), index=False)
    print(f"Data setelah selection/sorting (10 sampel) disimpan: data_setelah_selection.csv")
    
    # Ambil kolom OHLC saja untuk pemodelan
    df_ohlc = df_clean[kolom_ohlc].copy()

    # ==========================================
    # 5. PEMBENTUKAN DATA TIME SERIES DAN LAG FEATURE
    # ==========================================
    print("\n[5] PEMBENTUKAN DATA TIME SERIES DAN LAG FEATURE")
    print("-" * 60)
    
    # Split train & test (sebelum lag feature, untuk menjaga urutan waktu)
    split_idx = int(len(df_ohlc) * (1 - test_size))
    train_ohlc = df_ohlc[:split_idx].reset_index(drop=True)  # 80% pertama
    test_ohlc = df_ohlc[split_idx:].reset_index(drop=True)   # 20% terakhir
    
    print(f"Split data: {len(train_ohlc)} train ({len(train_ohlc)/len(df_ohlc)*100:.1f}%) | {len(test_ohlc)} test ({len(test_ohlc)/len(df_ohlc)*100:.1f}%)")
    
    # === Simpan data OHLC mentah train & test ===
    os.makedirs(output_dir, exist_ok=True)
    train_ohlc.to_csv(os.path.join(output_dir, "train_raw.csv"), index=False)
    test_ohlc.to_csv(os.path.join(output_dir, "test_raw.csv"), index=False)
    print(f"Data raw disimpan: train_raw.csv ({len(train_ohlc)} baris), test_raw.csv ({len(test_ohlc)} baris)")

    # Buat fitur lag dari OHLC
    # X: [Open(t-1), High(t-1), Low(t-1), Close(t-1)]
    # Y: Close(t)
    def create_lag_ohlc(data_ohlc, lag):
        """
        Membuat fitur lag dari OHLC.
        
        X: [Open(t-1), High(t-1), Low(t-1), Close(t-1)]
        Y: Close(t)
        """
        X, y = [], []
        
        # Mulai dari index=lag karena butuh data sebelumnya
        for i in range(lag, len(data_ohlc)):
            # X = OHLC dari periode t-1 (4 fitur)
            X.append([
                data_ohlc.iloc[i-1]["Pembukaan"],   # Open(t-1)
                data_ohlc.iloc[i-1]["Tertinggi"],   # High(t-1)
                data_ohlc.iloc[i-1]["Terendah"],    # Low(t-1)
                data_ohlc.iloc[i-1]["Terakhir"]     # Close(t-1)
            ])
            
            # Y = Close dari periode t (target)
            y.append(data_ohlc.iloc[i]["Terakhir"])  # Close(t)
        
        return np.array(X), np.array(y)
    
    def create_lag_ohlc_with_train_lag(train_ohlc, test_ohlc, lag):
        """
        Membuat lag feature untuk test data dengan menggunakan train terakhir sebagai lag.
        Data test pertama menggunakan data train terakhir sebagai lag feature.
        
        X: [Open(t-1), High(t-1), Low(t-1), Close(t-1)]
        Y: Close(t)
        """
        X, y = [], []
        
        # Data test pertama menggunakan train terakhir sebagai lag
        if len(train_ohlc) > 0 and len(test_ohlc) > 0:
            X.append([
                train_ohlc.iloc[-1]["Pembukaan"],   # Open(t-1) dari train terakhir
                train_ohlc.iloc[-1]["Tertinggi"],   # High(t-1) dari train terakhir
                train_ohlc.iloc[-1]["Terendah"],    # Low(t-1) dari train terakhir
                train_ohlc.iloc[-1]["Terakhir"]     # Close(t-1) dari train terakhir
            ])
            y.append(test_ohlc.iloc[0]["Terakhir"])  # Close(t) dari test pertama
        
        # Data test selanjutnya menggunakan test sebelumnya sebagai lag
        for i in range(1, len(test_ohlc)):
            X.append([
                test_ohlc.iloc[i-1]["Pembukaan"],   # Open(t-1)
                test_ohlc.iloc[i-1]["Tertinggi"],   # High(t-1)
                test_ohlc.iloc[i-1]["Terendah"],    # Low(t-1)
                test_ohlc.iloc[i-1]["Terakhir"]     # Close(t-1)
            ])
            y.append(test_ohlc.iloc[i]["Terakhir"])  # Close(t)
        
        return np.array(X), np.array(y)

    # Buat lag feature untuk train & test
    X_train_raw, y_train_raw = create_lag_ohlc(train_ohlc, lag=lag)
    X_test_raw, y_test_raw = create_lag_ohlc_with_train_lag(train_ohlc, test_ohlc, lag=lag)
    
    print(f"Lag feature (lag={lag}) dibuat:")
    print(f"  Train: {len(X_train_raw)} sampel (X shape: {X_train_raw.shape}, y shape: {y_train_raw.shape})")
    print(f"  Test: {len(X_test_raw)} sampel (X shape: {X_test_raw.shape}, y shape: {y_test_raw.shape})")
    print(f"  Fitur X: Open(t-1), High(t-1), Low(t-1), Close(t-1)")
    print(f"  Target Y: Close(t)")

    # === Simpan hasil lag (tanpa normalisasi, lengkap dengan target) ===
    train_lag_df = pd.DataFrame(
        X_train_raw, 
        columns=["Open(t-1)", "High(t-1)", "Low(t-1)", "Close(t-1)"]
    )
    train_lag_df["Target"] = y_train_raw
    train_lag_df.to_csv(os.path.join(output_dir, "train_lag.csv"), index=False)

    test_lag_df = pd.DataFrame(
        X_test_raw,
        columns=["Open(t-1)", "High(t-1)", "Low(t-1)", "Close(t-1)"]
    )
    test_lag_df["Target"] = y_test_raw
    test_lag_df.to_csv(os.path.join(output_dir, "test_lag.csv"), index=False)
    print(f"Data lag disimpan: train_lag.csv, test_lag.csv")

    # ==========================================
    # 6. NORMALISASI
    # ==========================================
    print("\n[6] NORMALISASI")
    print("-" * 60)
    
    # Normalisasi setelah lag
    scaler_X = MinMaxScaler()
    X_train_scaled = scaler_X.fit_transform(X_train_raw)
    X_test_scaled = scaler_X.transform(X_test_raw)

    scaler_y = MinMaxScaler()
    y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()
    
    print("Normalisasi menggunakan MinMaxScaler selesai")

    # === Simpan hasil normalisasi === 
    pd.DataFrame(
        X_train_scaled,
        columns=["Open(t-1)", "High(t-1)", "Low(t-1)", "Close(t-1)"]
    ).to_csv(os.path.join(output_dir, "train_scaled.csv"), index=False)
    
    pd.DataFrame(
        X_test_scaled,
        columns=["Open(t-1)", "High(t-1)", "Low(t-1)", "Close(t-1)"]
    ).to_csv(os.path.join(output_dir, "test_scaled.csv"), index=False)
    print(f"Data scaled disimpan: train_scaled.csv, test_scaled.csv")
    
    print("\n" + "="*60)
    print("PREPROCESSING SELESAI")
    print("="*60)

    return X_train_scaled, y_train_scaled, X_test_scaled, y_test_scaled, scaler_X, scaler_y


# === Fungsi Denormalisasi Target ===
def denormalize_y(y_scaled, scaler_y):
    # Denormalisasi hasil prediksi ke nilai asli
    y_scaled = np.array(y_scaled).reshape(-1, 1)
    return scaler_y.inverse_transform(y_scaled)