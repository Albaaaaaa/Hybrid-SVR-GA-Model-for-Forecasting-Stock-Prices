import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("MENAMBAHKAN KOLOM TARGET KE DATA NORMALISASI")
print("=" * 60)

# 1. Load data lag untuk mendapatkan Target raw
print("\n[1] Membaca data lag feature...")
train_lag = pd.read_csv("output/train_lag.csv")
test_lag = pd.read_csv("output/test_lag.csv")

y_train_raw = train_lag["Target"].values
y_test_raw = test_lag["Target"].values

print(f"   Train raw: {len(y_train_raw)} sampel")
print(f"   Test raw: {len(y_test_raw)} sampel")

# 2. Normalisasi Target (sama seperti di preprocessing.py)
print("\n[2] Menormalisasi Target...")
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()

print(f"   Target train normalized: mean={y_train_scaled.mean():.4f}, std={y_train_scaled.std():.4f}")
print(f"   Target test normalized: mean={y_test_scaled.mean():.4f}, std={y_test_scaled.std():.4f}")

# 3. Load data scaled yang sudah ada
print("\n[3] Membaca data yang sudah dinormalisasi...")
train_scaled = pd.read_csv("output/train_scaled.csv")
test_scaled = pd.read_csv("output/test_scaled.csv")

print(f"   Train scaled: {len(train_scaled)} baris, {len(train_scaled.columns)} kolom")
print(f"   Test scaled: {len(test_scaled)} baris, {len(test_scaled.columns)} kolom")

# 4. Tambahkan kolom Target
print("\n[4] Menambahkan kolom Target...")
train_scaled["Target"] = y_train_scaled
test_scaled["Target"] = y_test_scaled

print(f"   Train scaled sekarang: {len(train_scaled.columns)} kolom")
print(f"   Test scaled sekarang: {len(test_scaled.columns)} kolom")

# 5. Simpan ulang
print("\n[5] Menyimpan file yang sudah diperbarui...")
train_scaled.to_csv("output/train_scaled.csv", index=False)
test_scaled.to_csv("output/test_scaled.csv", index=False)
print("   ✓ train_scaled.csv diperbarui")
print("   ✓ test_scaled.csv diperbarui")

# 6. Update summary normalisasi
print("\n[6] Memperbarui summary normalisasi...")
all_scaled = pd.concat([train_scaled, test_scaled], ignore_index=True)

separator_data = [["..." for _ in range(len(all_scaled.columns))]]
separator_df = pd.DataFrame(separator_data, columns=all_scaled.columns)

summary = pd.concat([
    all_scaled.head(5),
    separator_df,
    all_scaled.tail(5)
], ignore_index=True)

summary.to_csv("output/summary_data_normalisasi.csv", index=False)
print("   ✓ summary_data_normalisasi.csv diperbarui")
print(f"\n   Total data: {len(all_scaled)} baris")
print(f"   Kolom: {', '.join(all_scaled.columns.tolist())}")

print("\n" + "=" * 60)
print("SELESAI! Target berhasil ditambahkan ke data normalisasi")
print("=" * 60)