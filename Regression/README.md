# ⚡ Prediksi Jarak Tempuh Kendaraan Listrik (EV Range Prediction) dengan Artificial Neural Network

---

## 1. Executive Summary

Proyek ini mengimplementasikan model **Artificial Neural Network (ANN)** berbasis regresi untuk memprediksi **jarak tempuh maksimal (*range*)** kendaraan listrik (EV) dalam satuan kilometer. Berbeda dengan pendekatan sebelumnya yang menggunakan 10 fitur spesifikasi teknis, model versi terbaru ini telah **disederhanakan secara strategis menjadi hanya 2 fitur utama**: `battery_capacity_kWh` dan `efficiency_wh_per_km`.

Penyederhanaan ini didasarkan pada analisis korelasi fisika dasar: jarak tempuh EV secara fundamental ditentukan oleh **berapa banyak energi yang tersimpan** (kapasitas baterai) dan **seberapa efisien energi tersebut digunakan per kilometer** (efisiensi konsumsi daya). Kedua fitur ini merepresentasikan hubungan sebab-akibat yang paling langsung dan signifikan terhadap variabel target `range_km`.

**Dampak Bisnis & Teknis:**

- **Smart Range Estimator** — Model minimalis ini berpotensi menjadi komponen estimasi daya jelajah yang efisien dan mudah di-*deploy* karena hanya membutuhkan dua parameter input. Meskipun lebih sederhana, model tetap mempertahankan akurasi tinggi (R² Score ~0.92) berkat pemilihan fitur yang tepat secara domain knowledge.
- **Mengurangi *Range Anxiety*** — Dengan MAPE ~5.5%, model memberikan estimasi jarak tempuh yang sangat mendekati nilai aktual, membantu konsumen dan *fleet manager* merencanakan perjalanan dengan lebih percaya diri.
- **Akselerasi R&D Manufaktur** — Dengan hanya dua input parameter, tim engineering OEM dapat menggunakan model ini sebagai *rapid prototyping tool* untuk mensimulasikan dampak perubahan kapasitas baterai atau efisiensi powertrain terhadap estimasi jarak tempuh secara real-time.
- **Interactive Prediction** — Model menyertakan fitur prediksi interaktif di mana pengguna dapat memasukkan input manual untuk memprediksi jarak tempuh kendaraan listrik, meningkatkan aksesibilitas dan kegunaan praktis bagi stakeholder non-teknis.

---

## 2. Justifikasi Pemilihan Library

Setiap library yang digunakan dipilih secara sengaja berdasarkan kesesuaian teknis dengan karakteristik problem domain. Berikut analisis komparatifnya:

### 2.1 TensorFlow/Keras — *Framework Neural Network*

| Kriteria | TensorFlow/Keras | PyTorch | Scikit-learn (`MLPRegressor`) |
|---|---|---|---|
| **Fleksibilitas arsitektur** | ✅ Sangat fleksibel (custom layer, callback, regularisasi) | ✅ Sangat fleksibel | ❌ Terbatas pada konfigurasi dasar |
| **Callback & monitoring** | ✅ `EarlyStopping`, `ModelCheckpoint`, TensorBoard | ⚠️ Perlu implementasi manual | ❌ Hanya `early_stopping` dasar |
| **Kemudahan prototyping** | ✅ `Sequential API` sangat intuitif | ⚠️ Lebih verbose (perlu definisi `forward()`) | ✅ Sangat ringkas |
| **Production readiness** | ✅ TF Serving, TF Lite, SavedModel | ⚠️ Perlu TorchServe/ONNX | ❌ Terbatas pada `joblib`/`pickle` |
| **Ekosistem deployment** | ✅ Mobile, edge, cloud-native | ⚠️ Sedang berkembang | ❌ Tidak dirancang untuk deployment skala besar |

**Keputusan:** TensorFlow/Keras dipilih karena menawarkan keseimbangan optimal antara *ease-of-use* (via `Sequential API`) dan *production-grade capability*. Fitur bawaan seperti `EarlyStopping` dengan `restore_best_weights` dan dukungan metrik multi-output (`mae`, `mape`) sangat krusial untuk pipeline ini. `MLPRegressor` dari scikit-learn tidak mendukung granularitas kontrol arsitektur (Dropout per-layer, callback monitoring `val_loss`) yang dibutuhkan. PyTorch, meskipun setara secara kapabilitas, membutuhkan boilerplate yang lebih banyak untuk training loop yang setara.

### 2.2 Pandas — *Data Manipulation*

Pandas merupakan standar *de facto* untuk manipulasi data tabular di ekosistem Python data science. Pada proyek ini, Pandas digunakan untuk:

- **`pd.read_csv()`** — Parsing dataset CSV dengan inferensi tipe data otomatis.
- **`.dropna()`** — Penanganan *missing values* secara deklaratif dalam satu baris kode.
- **`.copy()`** — Isolasi *DataFrame* kerja agar mutasi tidak berdampak pada data asli (*defensive programming*).
- **`.info()` & `.describe()`** — Inspeksi cepat terhadap distribusi statistik dan integritas tipe data.

Alternatif seperti **Polars** atau operasi NumPy murni memang menawarkan kecepatan lebih tinggi, namun pada skala dataset ini (~478 baris × 3 kolom relevan), *overhead* Pandas tidak signifikan, sementara readability dan kompatibilitas ekosistemnya (langsung kompatibel dengan scikit-learn dan Matplotlib) memberikan keuntungan produktivitas yang lebih besar.

### 2.3 StandardScaler — *Mengapa Normalisasi Mutlak Diperlukan?*

Normalisasi bukan opsional pada kasus ini, melainkan **prasyarat matematis**. Berikut alasannya:

**Masalah skala fitur yang heterogen:**

| Fitur | Contoh Nilai | Orde Magnitudo |
|---|---|---|
| `battery_capacity_kWh` | 75 | 10¹ |
| `efficiency_wh_per_km` | 156 | 10² |

Meskipun hanya menggunakan 2 fitur, perbedaan skala tetap signifikan. Tanpa normalisasi, fitur `efficiency_wh_per_km` yang berskala lebih besar akan **mendominasi perhitungan gradien** selama backpropagation, menyebabkan:

1. **Gradien yang tidak seimbang** — Bobot yang terkait fitur berskala kecil akan di-update sangat lambat karena kontribusi gradiennya tenggelam.
2. **Konvergensi lambat atau divergen** — Optimizer Adam memang memiliki *adaptive learning rate*, namun titik awal yang tidak seimbang tetap memperlambat konvergensi.
3. **Loss landscape yang elongated** — Permukaan error menjadi berbentuk elipsoid sempit, sehingga gradient descent bergerak *zig-zag* alih-alih langsung menuju minimum.

**`StandardScaler` (Z-Score Normalization)** mentransformasi setiap fitur menjadi distribusi dengan **μ = 0** dan **σ = 1** menggunakan rumus:

```
z = (x - μ) / σ
```

Ini dipilih dibandingkan `MinMaxScaler` karena StandardScaler **lebih robust terhadap outlier** — nilai ekstrem hanya menggeser distribusi, bukan menekan seluruh range ke interval [0, 1] yang sempit.

> **⚠️ Penting:** `scaler.fit_transform()` hanya dipanggil pada **training set**. Data test dan evaluasi hanya di-`transform()` menggunakan parameter (μ, σ) dari training set. Ini mencegah **data leakage** — informasi dari data uji tidak boleh bocor ke tahap pelatihan.

---

## 3. Alur Pra-pemrosesan Data (Data Pipeline)

Berikut adalah alur pipeline data end-to-end yang diimplementasikan dalam proyek ini:

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐     ┌──────────────────┐
│  Load CSV File  │ ──▶ │  Feature Select  │ ──▶ │  Drop Missing     │ ──▶ │  Train/Test/Eval │
│  (478 baris,    │     │  (2 fitur + 1    │     │  Values (.dropna) │     │  Split           │
│   22 kolom)     │     │   target)        │     │  (478→478 baris)  │     │  70% / 15% / 15% │
└─────────────────┘     └──────────────────┘     └───────────────────┘     └──────────────────┘
                                                                                     │
                                                                                     ▼
                                                                          ┌──────────────────┐
                                                                          │  StandardScaler  │
                                                                          │  (fit on train)  │
                                                                          └──────────────────┘
```

### 3.1 Tahap 1 — Pemuatan & Seleksi Fitur

Dataset dimuat dari file `electric_vehicles_spec_2025.csv.csv` yang berisi 478 observasi dan 22 kolom. Dari 22 kolom tersebut, **hanya 2 fitur numerik** yang dipilih secara manual berdasarkan relevansi domain:

```python
feature_columns = [
    'battery_capacity_kWh',       # Kapasitas baterai
    'efficiency_wh_per_km',       # Efisiensi konsumsi daya
]
target_column = 'range_km'
```

**Alasan penyederhanaan dari 10 fitur menjadi 2 fitur:**

Dari perspektif fisika, jarak tempuh kendaraan listrik secara fundamental ditentukan oleh dua faktor primer:
1. **`battery_capacity_kWh`** — Menentukan *total energi* yang tersedia. Semakin besar kapasitas baterai, semakin banyak energi yang dapat digunakan.
2. **`efficiency_wh_per_km`** — Menentukan *laju konsumsi energi*. Semakin rendah konsumsi per kilometer, semakin jauh kendaraan dapat melaju.

Secara teoritis, `range_km ≈ battery_capacity_kWh × 1000 / efficiency_wh_per_km`. Kedua fitur ini memiliki korelasi paling signifikan dan langsung terhadap target dibandingkan fitur-fitur lainnya (dimensi bodi, akselerasi, jumlah tempat duduk, dll.) yang hanya memiliki hubungan tidak langsung. Dengan memilih fitur yang memiliki *causal relationship* terkuat, model mampu menangkap pola esensial tanpa *noise* dari fitur yang kurang relevan, yang justru dapat menyebabkan *overfitting* pada dataset berskala kecil (478 baris).

### 3.2 Tahap 2 — Pembersihan Data (*Missing Value Handling*)

```python
data = data.dropna()
```

Pada dataset yang sudah difilter (hanya 2 fitur + target), **tidak terdapat missing values** (478 baris tetap utuh). Ini merupakan keuntungan dari pemilihan fitur yang cermat — kedua fitur yang terpilih (`battery_capacity_kWh` dan `efficiency_wh_per_km`) memiliki data lengkap dalam dataset asli, tidak seperti fitur lain (misalnya `number_of_cells` yang hanya memiliki 276 observasi dari 478).

### 3.3 Tahap 3 — Pembagian Data Tiga Partisi (Train / Test / Eval)

```python
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3)
X_test, X_eval, y_test, y_eval   = train_test_split(X_temp, y_temp, test_size=0.5)
```

Data dibagi menjadi **tiga partisi** alih-alih dua, dengan rasio **70:15:15**:

| Partisi | Proporsi | Sampel | Fungsi |
|---|---|---|---|
| **Training Set** | 70% | 334 | Digunakan untuk pembelajaran bobot (*weight optimization*) melalui backpropagation. |
| **Test Set** | 15% | 72 | Digunakan sebagai `validation_data` saat training untuk memantau `val_loss` dan sebagai dasar keputusan `EarlyStopping`. |
| **Evaluation Set** | 15% | 72 | Data yang **sepenuhnya tidak terlihat** oleh model selama pelatihan. Digunakan untuk evaluasi akhir yang *unbiased*. |

**Mengapa tiga partisi, bukan dua?**

Jika hanya menggunakan train/test split, maka data test yang digunakan untuk `EarlyStopping` secara tidak langsung **mempengaruhi proses pelatihan** (melalui keputusan kapan berhenti). Ini berarti metrik evaluasi pada data tersebut mengandung **bias optimistik**. Set evaluasi ketiga yang sepenuhnya independen memberikan estimasi performa generalisasi model yang **benar-benar objektif**.

### 3.4 Tahap 4 — Standarisasi Fitur

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Hitung μ & σ dari training set, lalu transformasi
X_test_scaled  = scaler.transform(X_test)        # Transformasi menggunakan μ & σ dari training set
X_eval_scaled  = scaler.transform(X_eval)        # Transformasi menggunakan μ & σ dari training set
```

Perhatikan bahwa `fit_transform()` hanya dipanggil pada `X_train`. Ini adalah praktek standar untuk mencegah **data leakage** ke dalam pipeline pelatihan.

---

## 4. Deep Dive: Arsitektur Jaringan Saraf Tiruan

### 4.1 Topologi Jaringan — *Funneling Architecture*

Model dibangun menggunakan **`Sequential API`** dari TensorFlow/Keras. Arsitektur ini dipilih karena kemudahan dan kejelasannya untuk model feedforward linear.

```
Input Layer (2 fitur)
        │
        ▼
┌──────────────────────┐
│  Dense(64, ReLU)     │  ← Ekstraksi fitur tingkat tinggi
│  Dropout(0.2)        │  ← Regularisasi
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Dense(32, ReLU)     │  ← Kompresi representasi
│  Dropout(0.2)        │  ← Regularisasi
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Dense(16, ReLU)     │  ← Abstraksi akhir
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Dense(1, Linear)    │  ← Output: prediksi range_km
└──────────────────────┘
```

**Total Parameter:** 2,817 (11.00 KB) — seluruhnya bersifat *trainable*.

| Layer | Output Shape | Param # |
|---|---|---|
| Dense (64 neuron, ReLU) | (None, 64) | 192 |
| Dropout (0.2) | (None, 64) | 0 |
| Dense (32 neuron, ReLU) | (None, 32) | 2,080 |
| Dropout (0.2) | (None, 32) | 0 |
| Dense (16 neuron, ReLU) | (None, 16) | 528 |
| Dense (1 neuron, Linear) | (None, 1) | 17 |

**Mengapa arsitektur *funneling* (menyempit)?**

Arsitektur **64 → 32 → 16** secara progresif mereduksi dimensi representasi internal. Meskipun input hanya memiliki 2 fitur, jaringan membutuhkan kapasitas yang cukup pada layer pertama (64 neuron) untuk menangkap interaksi non-linear antara `battery_capacity_kWh` dan `efficiency_wh_per_km` — dua variabel yang secara fisika langsung menentukan jarak tempuh. Layer berikutnya melakukan **kompresi dan abstraksi** untuk menghasilkan representasi yang paling ringkas sebelum output.

### 4.2 Fungsi Aktivasi — ReLU vs Linear

#### ReLU (*Rectified Linear Unit*) pada Hidden Layers

```
f(x) = max(0, x)
```

**Alasan pemilihan ReLU:**

- **Mengatasi *Vanishing Gradient*** — ReLU mempertahankan gradien konstan (= 1) untuk semua input positif, memungkinkan sinyal gradien mengalir tanpa atenuasi.
- **Komputasi efisien** — Operasi `max(0, x)` jauh lebih ringan dibandingkan eksponensial pada sigmoid/tanh.
- **Sparsity representasi** — Neuron dengan input negatif menghasilkan output = 0, menghasilkan representasi *sparse* yang meningkatkan generalisasi.

#### Linear (Identitas) pada Output Layer

```
f(x) = x
```

Pada masalah **regresi**, output layer harus mampu menghasilkan **nilai kontinu tanpa batasan rentang**. Fungsi aktivasi linear memastikan output menjadi transformasi affine murni: `output = W·h + b`.

### 4.3 Dropout — Mekanisme Regularisasi

```python
Dropout(0.2)
```

Dropout bekerja dengan **mematikan secara acak 20% neuron** pada setiap batch training, setara dengan melatih **ensemble dari sub-network** yang berbeda pada setiap iterasi:

- **Mencegah *co-adaptation*** — Memaksa setiap neuron belajar fitur yang berguna secara independen.
- **Efek regularisasi implisit** — Rata-rata prediksi dari banyak sub-network menghasilkan model yang lebih *robust*.
- **Nilai 0.2 (20%)** — Merupakan nilai konservatif yang menyeimbangkan antara regularisasi dan preservasi kapasitas model. Nilai terlalu tinggi (misal 0.5) berisiko *underfitting* pada dataset berukuran kecil (~478 baris).

> **Catatan:** Dropout diterapkan pada hidden layer pertama dan kedua, namun **tidak** pada hidden layer ketiga (Dense(16)), memberikan layer terakhir kebebasan penuh untuk menghasilkan representasi final yang koheren sebelum output.

---

## 5. Strategi Pelatihan & Evaluasi

### 5.1 Optimizer: Adam (*Adaptive Moment Estimation*)

```python
optimizer='adam'
```

Adam menggabungkan **Momentum** dan **RMSProp** untuk menyesuaikan *learning rate* secara individual per parameter, menghasilkan konvergensi yang stabil tanpa perlu *hyperparameter tuning* intensif.

### 5.2 Loss Function: MSE (*Mean Squared Error*)

```python
loss='mse'
```

MSE memberikan **penalti kuadratik** terhadap error. Dalam konteks prediksi jarak tempuh EV, **error besar jauh lebih berbahaya** (misalnya memprediksi 500 km padahal aktual hanya 300 km), sehingga MSE merupakan pilihan loss function yang tepat.

### 5.3 Training Configuration

```python
history = model.fit(
    X_train_scaled, y_train,
    epochs=200,
    batch_size=16,
    validation_data=(X_test_scaled, y_test),
    callbacks=[early_stop],
    verbose=1
)
```

### 5.4 EarlyStopping — *Guardian Against Overfitting*

```python
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True,
    verbose=1
)
```

| Parameter | Nilai | Justifikasi |
|---|---|---|
| `monitor` | `val_loss` | Memantau loss pada validation set sebagai indikator generalisasi. |
| `patience` | `30` | Toleransi 30 epoch tanpa perbaikan `val_loss` sebelum training dihentikan. |
| `restore_best_weights` | `True` | Bobot model di-*rollback* ke kondisi terbaik setelah training berhenti. |

**Hasil Training:** Training berhenti pada **epoch 195** (dari maksimal 200), dengan bobot terbaik di-restore dari **epoch 165**.

---

## 6. Training Performance

Selama proses training, model menunjukkan konvergensi yang sehat dengan karakteristik berikut:

- **Loss (MSE):** Training loss dan validation loss menurun secara konsisten dari epoch awal (~166,000) hingga konvergen di sekitar ~1,000-1,100 pada epoch terakhir. Gap antara training dan validation loss yang kecil mengindikasikan model tidak terlalu *overfit*.
- **MAE:** Metrik MAE menurun dari ~394 km pada epoch pertama hingga ~24-25 km pada epoch terakhir.
- **MAPE:** MAPE menurun dari ~99% pada epoch pertama hingga ~6-7% pada epoch terakhir.

---

## 7. Metrik Evaluasi — Hasil Evaluasi Model

Model dievaluasi pada **Evaluation Set** (72 sampel) yang sepenuhnya tidak terlihat selama training:

| Metrik | Eval Set | Test Set | Interpretasi |
|---|---|---|---|
| **MAE** (Mean Absolute Error) | 21.79 km | 24.50 km | Rata-rata deviasi absolut prediksi dari nilai aktual |
| **MAPE** (Mean Absolute Percentage Error) | 5.50% | 6.37% | Rata-rata error sebagai persentase dari nilai aktual |
| **MSE** (Mean Squared Error) | 808.84 km² | 1,014.32 km² | Penalti kuadratik terhadap error |
| **RMSE** (Root Mean Squared Error) | 28.44 km | 31.85 km | Akar dari MSE, dalam satuan target |
| **R² Score** | 0.9216 | 0.9058 | Proporsi variansi yang dijelaskan oleh model |

**Cara membaca metrik secara kontekstual:**

| Skenario | Range Aktual | MAE ~22 km | MAPE ~5.5% | Penilaian |
|---|---|---|---|---|
| City EV (komuter) | 200 km | Error ± 22 km | ~11% | Cukup signifikan, perlu perhatian |
| Mid-range EV | 400 km | Error ± 22 km | ~5.5% | Akurat dan andal |
| Long-range EV | 600 km | Error ± 22 km | ~3.7% | Sangat akurat |

---

## 8. Ringkasan Statistik Error (Evaluation Set)

```
RINGKASAN STATISTIK ERROR (Data Evaluasi):
  Error rata-rata      : 3.22 km
  Error std deviasi    : 28.26 km
  Error minimum        : -72.27 km
  Error maksimum       : 78.84 km
  Error absolut rata2  : 21.79 km
  Error Percentage rata2  : 5.50 %
```

Nilai **error rata-rata mendekati 0** (3.22 km) mengindikasikan model tidak memiliki bias sistematis — ia tidak secara konsisten *over-predict* maupun *under-predict* jarak tempuh.

---

## 9. Fitur Unggulan: Interactive Prediction

Model menyertakan fitur **Interactive Prediction** yang memungkinkan pengguna memasukkan input manual untuk memprediksi jarak tempuh kendaraan listrik secara real-time. Fitur ini dirancang untuk meningkatkan aksesibilitas bagi stakeholder non-teknis.

**Alur kerja:**
1. Pengguna diminta memasukkan nilai untuk 2 fitur:
   - `battery_capacity_kWh` — Kapasitas baterai (kWh)
   - `efficiency_wh_per_km` — Efisiensi konsumsi daya (Wh/km)
2. Input di-*scale* menggunakan `StandardScaler` yang sama (dengan parameter μ dan σ dari training set).
3. Model melakukan prediksi dan menampilkan **estimasi range dalam kilometer**.

**Contoh output:**

```
=======================================================
   PREDIKSI RANGE: 400.28 km
=======================================================
```

Fitur ini memungkinkan tim engineering dan stakeholder bisnis untuk dengan cepat mensimulasikan dampak perubahan spesifikasi kendaraan terhadap estimasi jarak tempuh, tanpa memerlukan pengetahuan mendalam tentang machine learning.

---

## 10. Kesimpulan: Validitas Model dengan 2 Fitur

Model ANN yang hanya menggunakan 2 fitur (`battery_capacity_kWh` dan `efficiency_wh_per_km`) menunjukkan validitas yang tinggi berdasarkan beberapa argumen kuat:

1. **R² Score > 0.90** — Model mampu menjelaskan lebih dari 90% variansi dalam data jarak tempuh. Ini menunjukkan bahwa dua fitur yang dipilih sudah menangkap sebagian besar informasi yang dibutuhkan untuk prediksi.

2. **Fondasi Fisika yang Kuat** — Secara teoritis, jarak tempuh EV memang ditentukan terutama oleh kapasitas baterai dan efisiensi konsumsi daya. Fitur-fitur lain (dimensi bodi, akselerasi, dll.) hanya mempengaruhi jarak tempuh *secara tidak langsung* melalui dampaknya terhadap efisiensi.

3. **Bias Mendekati Nol** — Error rata-rata sebesar 3.22 km menunjukkan model tidak memiliki bias sistematis, artinya prediksi tersebar merata di sekitar nilai aktual.

4. **Overfitting Minimal** — Gap kecil antara performa pada training set dan evaluation set mengindikasikan model memiliki kemampuan generalisasi yang baik, bukan hanya menghafal data training.

5. **Prinsip Parsimoni (Occam's Razor)** — Model yang lebih sederhana dengan performa setara lebih diprioritaskan karena: lebih mudah diinterpretasi, lebih cepat dilatih, lebih mudah di-deploy, dan lebih robust terhadap overfitting pada dataset berskala kecil.

---

## 11. Panduan Eksekusi (How to Run)

### Prasyarat

- Python 3.8+
- Dataset `electric_vehicles_spec_2025.csv.csv` ditempatkan satu direktori dengan notebook

### Instalasi Dependensi

```bash
# Buat virtual environment (opsional namun direkomendasikan)
python -m venv env

# Aktivasi — Windows
.\env\Scripts\activate
# Aktivasi — macOS/Linux
source env/bin/activate

# Install dependencies
pip install numpy pandas matplotlib tensorflow scikit-learn
```

### Menjalankan Notebook

Buka file `regresi.ipynb` menggunakan Jupyter Notebook atau JupyterLab, kemudian jalankan seluruh cell secara berurutan.

### Struktur Output

Notebook akan menampilkan:
1. Versi TensorFlow yang aktif
2. Informasi dimensi dataset (478 baris × 22 kolom awal → 2 fitur + 1 target)
3. Summary arsitektur model (2,817 parameter total)
4. Progress training per epoch (loss, MAE, MAPE pada train & validation)
5. Visualisasi training performance (Loss, MAE, MAPE vs Epoch)
6. Hasil evaluasi model (MAE, MAPE, MSE, RMSE, R² Score)
7. Perbandingan visual Aktual vs Prediksi (Scatter Plot & Bar Chart)
8. Ringkasan statistik error (residual analysis)
9. Interactive Prediction — input manual untuk prediksi jarak tempuh

---

## 12. Tech Stack & Versi

| Library | Fungsi | Versi Minimum |
|---|---|---|
| `tensorflow` | Framework deep learning (model building, training, inference) | 2.10+ |
| `numpy` | Operasi numerik array dan vektor | 1.21+ |
| `pandas` | Manipulasi dan eksplorasi data tabular | 1.3+ |
| `matplotlib` | Visualisasi data dan grafik | 3.4+ |
| `scikit-learn` | Preprocessing (scaler), splitting, metrik evaluasi | 1.0+ |

---

> **Catatan Akhir:** Dokumentasi ini ditulis untuk memberikan transparansi penuh terhadap keputusan desain pada setiap tahap pipeline ML. Pemilihan 2 fitur utama (`battery_capacity_kWh` dan `efficiency_wh_per_km`) didasarkan pada *domain knowledge* fisika kendaraan listrik, di mana kedua variabel ini memiliki korelasi paling signifikan dan langsung terhadap jarak tempuh. Pendekatan minimalis ini terbukti valid secara empiris (R² > 0.90, MAPE < 6%) sekaligus menjaga model tetap interpretable, efisien, dan mudah di-deploy.