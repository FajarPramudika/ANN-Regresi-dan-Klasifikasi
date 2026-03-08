# 1. Import Library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

print(f'TensorFlow version: {tf.__version__}')

# 2. Load dan Eksplorasi Dataset
df = pd.read_csv('electric_vehicles_spec_2025.csv.csv')

print(f'Jumlah data: {df.shape[0]} baris, {df.shape[1]} kolom')
print(f'\nKolom dataset:\n{df.columns.tolist()}')
df.head()
df.info()
df.describe()

# 3. Preprocessing Data
feature_columns = [
    'top_speed_kmh',
    'battery_capacity_kWh',
    'torque_nm',
    'efficiency_wh_per_km',
    'acceleration_0_100_s',
    'fast_charging_power_kw_dc',
    'length_mm',
    'width_mm',
    'height_mm',
    'seats'
]

target_column = 'range_km'

# Ambil data fitur dan target
data = df[feature_columns + [target_column]].copy()

# Drop missing values
data = data.dropna()

# Pisahkan fitur (X) dan target (y)
X = data[feature_columns].values
y = data[target_column].values

# Split data menjadi Train (70%), Test (15%), dan Evaluasi/Validasi (15%)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_test, X_eval, y_test, y_eval = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Normalisasi/Standarisasi fitur menggunakan StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_eval_scaled = scaler.transform(X_eval)

# 4. Bangun Arsitektur Model ANN
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),   # Hidden layer 1
    Dropout(0.2),
    Dense(32, activation='relu'),                                           # Hidden layer 2
    Dropout(0.2),
    Dense(16, activation='relu'),                                           # Hidden layer 3
    Dense(1)                                                                # Output layer (regresi)
])

# Compile model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae', 'mape']
)
model.summary()

# 5. Training Model
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train_scaled, y_train,
    epochs=200,
    batch_size=16,
    validation_data=(X_test_scaled, y_test),
    callbacks=[early_stop],
    verbose=1
)

# 6. Evaluasi & Visualisasi Error
# Prediksi data evaluasi
y_pred = model.predict(X_eval_scaled).flatten()
residuals = y_eval - y_pred

# Ringkasan statistik error
print('\nRINGKASAN STATISTIK ERROR (Data Evaluasi):')
print(f'  Error rata-rata      : {residuals.mean():.2f} km')
print(f'  Error std deviasi    : {residuals.std():.2f} km')
print(f'  Error minimum        : {residuals.min():.2f} km')
print(f'  Error maksimum       : {residuals.max():.2f} km')
print(f'  Error absolut rata2  : {np.abs(residuals).mean():.2f} km')
print(f'  Error Percentage rata2  : {mean_absolute_percentage_error(y_eval, y_pred)*100:.2f} %')