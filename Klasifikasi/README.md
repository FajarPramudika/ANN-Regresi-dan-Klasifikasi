# 🧠 Klasifikasi Tingkat Emisi CO2 Kendaraan Menggunakan Artificial Neural Network (ANN)

> _Dokumentasi teknis proyek klasifikasi tingkat emisi CO2 kendaraan ke dalam tiga kategori (**Low**, **Medium**, **High**) menggunakan arsitektur **Multilayer Perceptron (MLP)** dari pustaka Scikit-Learn, berbasis dataset tabuler `CO2 Emissions.csv`._

---

## Daftar Isi

1. [Ringkasan Proyek](#1-ringkasan-proyek)
2. [Arsitektur Algoritma (Deep Dive)](#2-arsitektur-algoritma-deep-dive)
3. [Rasionalisasi Alur Kerja (Pipeline Justification)](#3-rasionalisasi-alur-kerja-pipeline-justification)
4. [Justifikasi Pemilihan Library (Tech Stack Rationale)](#4-justifikasi-pemilihan-library-tech-stack-rationale)
5. [Struktur Dataset](#5-struktur-dataset)
6. [Alur Pipeline End-to-End](#6-alur-pipeline-end-to-end)
7. [Hasil Evaluasi Model](#7-hasil-evaluasi-model)
8. [Cara Menjalankan](#8-cara-menjalankan)

---

## 1. Ringkasan Proyek

Proyek ini bertujuan mengklasifikasikan tingkat emisi karbon dioksida (CO2) kendaraan bermotor ke dalam **tiga kelas diskret** — `Low`, `Medium`, dan `High` — berdasarkan atribut teknis kendaraan seperti ukuran mesin, jumlah silinder, konsumsi bahan bakar, merek, dan kelas kendaraan.

**Tantangan inti** yang dihadapi:
- Variabel target asli (`CO2 Emissions(g/km)`) bersifat **kontinu** (regresi), sehingga perlu ditransformasi menjadi kategori diskret agar dapat dimodelkan sebagai **masalah klasifikasi multi-kelas**.
- Dataset memiliki kolom kategoris dengan **kardinalitas tinggi** (kolom `Model`) yang harus ditangani secara hati-hati untuk menghindari *overfitting*.
- Fitur numerik memiliki skala yang sangat bervariasi, sehingga **normalisasi** menjadi prasyarat krusial sebelum melatih jaringan saraf.

**Pendekatan solusi**: Membangun *feedforward neural network* sederhana namun efektif menggunakan `MLPClassifier` dari Scikit-Learn, dengan arsitektur dua *hidden layer* `(64, 32)`, fungsi aktivasi **ReLU**, dan *optimizer* **Adam**.

---

## 2. Arsitektur Algoritma (Deep Dive)

### 2.1 Mengapa Multilayer Perceptron (MLP)?

MLP adalah bentuk paling fundamental dari *Artificial Neural Network* (ANN). Arsitektur ini cocok untuk data **tabuler/terstruktur** karena:

- **Kemampuan memodelkan non-linearitas**: Tidak seperti Logistic Regression atau SVM linear, MLP dapat menangkap hubungan non-linear antara fitur dan target melalui kombinasi *hidden layer* dan fungsi aktivasi non-linear.
- **Fleksibilitas arsitektur**: Jumlah *layer* dan *neuron* dapat disesuaikan dengan kompleksitas masalah tanpa perlu mendesain arsitektur konvolusional (CNN) atau sekuensial (RNN) yang lebih rumit.
- **Efisiensi pada data berskala menengah**: Untuk dataset dengan ~1.361 sampel dan 13 fitur (pasca-encoding), MLP memberikan keseimbangan optimal antara kapasitas model dan risiko *overfitting*.

### 2.2 Mengapa Konfigurasi Hidden Layer `(64, 32)`?

Konfigurasi `hidden_layer_sizes=(64, 32)` mengimplementasikan arsitektur *bottleneck* (piramida menyempit) dengan pertimbangan berikut:

| Layer | Neuron | Fungsi |
|-------|--------|--------|
| Input | 13 | Menerima fitur pasca-encoding (numerik + OHE) |
| Hidden 1 | 64 | **Ekspansi representasi**: Mempelajari kombinasi fitur tingkat rendah (*low-level feature interactions*). Jumlah 64 neuron memberikan kapasitas yang cukup untuk menangkap pola interaksi antar-fitur tanpa berlebihan. |
| Hidden 2 | 32 | **Kompresi abstraksi**: Menyaring dan memadatkan representasi dari layer sebelumnya menjadi fitur tingkat tinggi (*high-level abstractions*) yang lebih diskriminatif terhadap kelas target. |
| Output | 3 | Probabilitas untuk setiap kelas: `Low`, `Medium`, `High` (melalui fungsi *softmax* internal) |

**Rasionalisasi arsitektur piramida**:
- Desain **semakin menyempit** (64 → 32) memaksa jaringan untuk melakukan *information bottleneck* — mengekstraksi hanya fitur paling relevan dari layer sebelumnya.
- Dengan hanya 1.361 sampel dan 13 fitur input, arsitektur dua layer ini **cukup ekspresif** tanpa *overfitting*. Menambah layer lebih dalam (misalnya 3–4 layer) justru berisiko menyebabkan model menghafal *noise* dalam data pelatihan.
- Rasio `input → hidden1` sebesar `13 → 64` (~5x ekspansi) memungkinkan jaringan mempelajari beragam kombinasi fitur secara paralel di layer pertama.

### 2.3 Mengapa Fungsi Aktivasi ReLU (*Rectified Linear Unit*)?

```
f(x) = max(0, x)
```

ReLU dipilih sebagai fungsi aktivasi untuk *hidden layer* berdasarkan alasan berikut:

- **Mitigasi *Vanishing Gradient Problem***: Fungsi aktivasi klasik seperti `sigmoid` dan `tanh` menghasilkan gradien yang menyusut secara eksponensial saat jaringan semakin dalam. ReLU mempertahankan gradien bernilai `1` untuk semua input positif, sehingga propagasi balik (*backpropagation*) tetap efektif.
- **Efisiensi komputasi**: ReLU hanyalah operasi `max(0, x)` — sangat ringan dibandingkan `sigmoid` ($\sigma(x) = \frac{1}{1 + e^{-x}}$) yang membutuhkan komputasi eksponensial.
- **Sparsity alami**: ReLU menghasilkan output `0` untuk semua input negatif, menciptakan representasi *sparse* (jarang) yang secara empiris membantu generalisasi pada data tabuler.
- **Standar de facto**: Sejak makalah Glorot et al., 2011, ReLU telah menjadi fungsi aktivasi standar untuk *hidden layer* pada arsitektur *feedforward*, termasuk dalam konteks data tabuler.

### 2.4 Mengapa *Optimizer* Adam?

**Adam** (*Adaptive Moment Estimation*) adalah *optimizer* berbasis gradien stokastik yang menggabungkan keunggulan dua metode:
- **Momentum** (menggunakan *exponentially decaying average* dari gradien masa lalu → parameter $\beta_1 = 0.9$)
- **RMSProp** (menggunakan *exponentially decaying average* dari kuadrat gradien → parameter $\beta_2 = 0.999$)

**Keunggulan Adam untuk dataset tabuler berskala menengah ini**:
- **Adaptif per-parameter**: Setiap bobot (*weight*) memiliki *learning rate* yang disesuaikan secara otomatis, sangat berguna ketika fitur memiliki skala/distribusi yang berbeda-beda (meskipun sudah dinormalisasi).
- **Konvergensi cepat**: Pada dataset ~1.088 sampel pelatihan, Adam biasanya mencapai lembah *loss* minimum dalam ratusan iterasi — jauh lebih cepat dibandingkan SGD (*Stochastic Gradient Descent*) vanilla.
- **Robustness terhadap *hyperparameter***: Adam relatif toleran terhadap pemilihan *learning rate* awal (default `0.001`), menjadikannya pilihan yang aman untuk purwarupa cepat (*rapid prototyping*).
- **Rekomendasi default Scikit-Learn**: Dokumentasi resmi `MLPClassifier` secara eksplisit menyatakan bahwa Adam bekerja sangat baik pada dataset berukuran menengah hingga besar.

---

## 3. Rasionalisasi Alur Kerja (Pipeline Justification)

### 3.1 Mengapa *Quantile Binning* (`pd.qcut`) untuk Diskritisasi Target?

Masalah asli adalah **regresi** (memprediksi nilai kontinu emisi CO2). Untuk mengubahnya menjadi klasifikasi, kita perlu mendiskritisasi variabel target ke dalam bin/kategori. Ada dua pendekatan umum:

| Metode | Cara Kerja | Kelemahan |
|--------|-----------|-----------|
| `pd.cut` (*Equal-width binning*) | Membagi rentang nilai menjadi interval **berukuran sama** | Sangat rentan terhadap **ketidakseimbangan kelas** (*class imbalance*). Jika distribusi emisi *right-skewed*, kelas `High` bisa memiliki sangat sedikit sampel. |
| `pd.qcut` (*Quantile binning*) | Membagi data berdasarkan **kuantil**, sehingga setiap bin memiliki **jumlah sampel yang kira-kira sama** | Batas antar-kelas tidak equidistant secara numerik. |

**Pilihan: `pd.qcut` dengan `q=3`**

```python
df['Emission_Class'] = pd.qcut(df['CO2 Emissions(g/km)'], q=3, labels=['Low', 'Medium', 'High'])
```

**Alasan utama**:
- **Keseimbangan kelas terjaga**: Ketiga kelas (`Low`, `Medium`, `High`) mendapatkan proporsi sampel yang **hampir merata** (~33% masing-masing). Ini kritis karena:
  - Model neural network sangat sensitif terhadap *class imbalance* — kelas mayoritas cenderung mendominasi pembaruan gradien.
  - Metrik evaluasi seperti *accuracy* menjadi bermakna hanya ketika distribusi kelas seimbang.
  - Tidak perlu teknik tambahan seperti *oversampling* (SMOTE) atau *class weighting* yang menambah kompleksitas pipeline.
- **Semantik label tetap intuitif**: Meskipun batas numerik tiap kelas ditentukan secara kuantil (bukan ambang batas yang *human-defined*), label `Low`/`Medium`/`High` tetap bermakna secara kontekstual.
- **Stabilitas pelatihan**: Distribusi kelas yang merata mempercepat konvergensi *optimizer* karena setiap *mini-batch* memiliki representasi yang seimbang dari ketiga kelas.

### 3.2 Mengapa Kolom `Model` Di-*drop*? — Bahaya *High Cardinality*

```python
X = df.drop(columns=['CO2 Emissions(g/km)', 'Emission_Class', 'Model'])
```

Kolom `Model` (nama model kendaraan, misalnya: `A4`, `A4 QUATTRO`, `A5 CABRIOLET QUATTRO`, dll.) memiliki **kardinalitas sangat tinggi** — ratusan nilai unik dalam dataset yang hanya berisi 1.361 baris.

**Jika kolom `Model` di-*One-Hot Encode* (OHE), akan terjadi masalah serius**:

1. ***Curse of Dimensionality*** (*Kutukan Dimensi*):
   - OHE pada kolom dengan ratusan kategori unik akan menghasilkan **ratusan kolom biner tambahan**, menggelembungkan matriks fitur dari ~13 kolom menjadi 200+ kolom.
   - Pada dataset dengan hanya 1.361 sampel, rasio `jumlah fitur / jumlah sampel` menjadi sangat besar, menyebabkan model kesulitan mempelajari pola yang bermakna.

2. ***Overfitting***:
   - Banyak model kendaraan yang hanya muncul **1–2 kali** dalam dataset. Fitur biner untuk model-model langka ini pada dasarnya menjadi *identifier* unik untuk sampel tertentu — bukan fitur yang dapat digeneralisasi.
   - Neural network akan "menghafal" keanehan spesifik dari data pelatihan alih-alih mempelajari hubungan umum antara spesifikasi kendaraan dan emisi CO2.

3. **Sparse matrix yang tidak efisien**:
   - Matriks fitur pasca-OHE akan didominasi oleh nilai `0` (*sparse*), membuat komputasi matriks lebih lambat dan membutuhkan lebih banyak memori.

4. **Redundansi informasi**:
   - Informasi yang dikandung kolom `Model` sebagian besar **sudah tercakup** oleh kombinasi kolom lain (`Make`, `Vehicle Class`, `Engine Size`, `Cylinders`). Misalnya, mengetahui bahwa merek adalah `AUDI`, kelas kendaraan `COMPACT`, ukuran mesin `2.0L`, dan silinder `4` sudah cukup informatif tanpa perlu mengetahui bahwa modelnya adalah `A4`.

### 3.3 Mengapa `StandardScaler` Sangat Krusial untuk Neural Network?

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

`StandardScaler` mentransformasi setiap fitur sehingga memiliki **mean = 0** dan **standar deviasi = 1** (Z-score normalization):

$$z = \frac{x - \mu}{\sigma}$$

**Mengapa ini krusial sebelum melatih neural network?**

1. **Stabilitas Gradien dan Konvergensi**:
   - Neural network dilatih menggunakan *gradient descent*. Jika fitur memiliki skala yang sangat berbeda (misalnya `Engine Size: 1.0–8.0` vs. `CO2 Emissions: 100–500`), gradien akan didominasi oleh fitur berskala besar. Ini menyebabkan *optimizer* "melompat-lompat" (*oscillate*) di lanskap *loss* alih-alih konvergen secara mulus.
   - Setelah normalisasi, semua fitur berkontribusi **secara proporsional** terhadap pembaruan gradien, mempercepat konvergensi secara signifikan.

2. **Inisialisasi Bobot yang Efektif**:
   - Bobot awal neural network biasanya diinisialisasi dari distribusi seragam atau normal berskala kecil (misalnya, metode *Glorot/Xavier initialization*). Jika fitur input memiliki skala besar, output dari neuron pertama juga berskala besar, menyebabkan saturasi (untuk `sigmoid`/`tanh`) atau eksplosif (untuk `ReLU`). Normalisasi menjaga agar output layer pertama tetap dalam rentang yang wajar.

3. **Fungsi Aktivasi ReLU**:
   - Meskipun ReLU tidak "jenuh" (*saturate*) seperti `sigmoid`, input bernilai negatif besar akan membuat neuron "mati" secara permanen (*dying ReLU*). Normalisasi memastikan distribusi input ke setiap neuron tersebar merata di sekitar nol, meminimalkan risiko ini.

4. **Regularisasi Implisit**:
   - Regularisasi L2 (default `alpha=0.0001` di `MLPClassifier`) memberikan penalti terhadap bobot besar. Jika fitur tidak dinormalisasi, fitur berskala besar membutuhkan bobot kecil (dan sebaliknya), menyebabkan regularisasi bekerja secara **tidak merata** antar-fitur.

5. **Pentingnya `fit` hanya pada data Training**:
   - `fit_transform()` digunakan **hanya** pada `X_train`, kemudian `transform()` diterapkan pada `X_test` menggunakan parameter (*mean* dan *std*) yang sama. Ini mencegah **data leakage** — situasi di mana informasi dari data uji "bocor" ke proses pelatihan melalui statistik normalisasi.

---

## 4. Justifikasi Pemilihan Library (Tech Stack Rationale)

### 4.1 Mengapa Scikit-Learn (`MLPClassifier`) dan Bukan TensorFlow/PyTorch?

| Kriteria | Scikit-Learn (`MLPClassifier`) | TensorFlow / PyTorch |
|----------|-------------------------------|---------------------|
| **Kompleksitas kode** | ≤10 baris untuk model lengkap | 30–100+ baris (definisi model, *training loop*, *loss function*, *optimizer*) |
| **Kurva pembelajaran** | Rendah — API konsisten (`fit`/`predict`) | Tinggi — perlu memahami *computational graph*, *tensor operations*, GPU setup |
| **Overhead infrastruktur** | Minimal — berjalan murni di CPU | Signifikan — sering membutuhkan GPU, CUDA, cuDNN |
| **Cocok untuk data tabuler** | ✅ Sangat cocok untuk dataset <100K sampel | Overkill; benefit GPU baru terasa pada dataset >100K+ |
| **Kecepatan prototipe** | ✅ Sangat cepat iterasi eksperimen | Lebih lambat karena *boilerplate code* |
| **Kustomisasi arsitektur** | Terbatas (hanya *fully-connected*) | Sangat fleksibel (CNN, RNN, Transformer, dll.) |
| **Integrasi pipeline** | ✅ Terintegrasi sempurna dengan `Pipeline`, `GridSearchCV`, `cross_val_score` | Memerlukan *wrapper* tambahan (misalnya `scikeras`) |

**Kesimpulan**: Untuk dataset tabuler berskala menengah (~1.361 sampel, 13 fitur), `MLPClassifier` dari Scikit-Learn adalah pilihan **paling pragmatis dan efisien**. Menggunakan TensorFlow atau PyTorch untuk kasus ini ibarat **"menggunakan meriam untuk membunuh nyamuk"** — menambah kompleksitas kode dan infrastruktur tanpa manfaat kinerja yang signifikan.

Framework deep learning baru menjadi esensial ketika:
- Dataset berukuran sangat besar (>100K sampel).
- Arsitektur model bersifat kustom dan kompleks (CNN untuk citra, LSTM/Transformer untuk teks/sekuens).
- Dibutuhkan akselerasi GPU/TPU.
- Diperlukan fitur khusus seperti *transfer learning*, *mixed precision*, atau *distributed training*.

### 4.2 Peran Pustaka Pendukung

| Pustaka | Peran dalam Pipeline |
|---------|----------------------|
| **`pandas`** | **Manipulasi data tabuler**: Membaca CSV (`pd.read_csv`), inspeksi data (`df.info()`, `df.isnull().sum()`), diskritisasi target (`pd.qcut`), penghapusan kolom (`df.drop`), *One-Hot Encoding* (`pd.get_dummies`), dan pembuatan DataFrame hasil prediksi. Pandas adalah "tulang punggung" seluruh tahap *data wrangling*. |
| **`numpy`** | **Operasi array numerik**: Menyediakan `ndarray` sebagai struktur data fundamental yang menjadi input untuk semua algoritma Scikit-Learn. Semua transformasi (`StandardScaler`, OHE) menghasilkan array NumPy. |
| **`matplotlib`** | **Visualisasi dasar**: Menyediakan kanvas (`plt.figure`, `plt.plot`) untuk menggambar *loss curve* konvergensi pelatihan model dan berbagai chart lainnya. Berfungsi sebagai *backend* rendering untuk Seaborn. |
| **`seaborn`** | **Visualisasi statistik tingkat tinggi**: Digunakan untuk membuat *countplot* distribusi kelas emisi dan *heatmap confusion matrix* dengan palet warna yang informatif (`cmap='Blues'`, `palette='viridis'`). Seaborn mengabstraksi kode Matplotlib yang kompleks menjadi API deklaratif yang ringkas. |
| **`sklearn.model_selection.train_test_split`** | Membagi dataset menjadi set pelatihan (80%) dan pengujian (20%) dengan parameter `stratify=y` untuk menjaga proporsi kelas tetap seimbang di kedua set. |
| **`sklearn.preprocessing.StandardScaler`** | Normalisasi Z-score pada fitur numerik (lihat Bagian 3.3). |
| **`sklearn.neural_network.MLPClassifier`** | Implementasi *Multilayer Perceptron* untuk klasifikasi (lihat Bagian 2). |
| **`sklearn.metrics`** | Menyediakan metrik evaluasi: `accuracy_score` (akurasi global), `classification_report` (precision / recall / F1-score per kelas), dan `confusion_matrix` (matriks kebingungan). |

---

## 5. Struktur Dataset

**Sumber**: `CO2 Emissions.csv`

| Kolom | Tipe Data | Deskripsi |
|-------|----------|-----------|
| `Make` | `str` | Merek kendaraan (contoh: AUDI, BMW) |
| `Model` | `str` | Nama model kendaraan (**di-drop karena high cardinality**) |
| `Vehicle Class` | `str` | Kelas kendaraan (COMPACT, SUV, dll.) |
| `Engine Size(L)` | `float64` | Ukuran mesin dalam liter |
| `Cylinders` | `int64` | Jumlah silinder mesin |
| `Fuel Consumption(mpg)` | `int64` | Konsumsi bahan bakar (mil per galon) |
| `CO2 Emissions(g/km)` | `int64` | Emisi CO2 dalam gram per kilometer (**variabel target asli**) |

- **Jumlah sampel**: 1.361 entri
- **Missing values**: 0 (tidak ada nilai kosong)
- **Fitur pasca-encoding**: 13 kolom (setelah OHE pada `Make` dan `Vehicle Class` dengan `drop_first=True`)

---

## 6. Alur Pipeline End-to-End

```
1. Load Dataset
   └── pd.read_csv('CO2 Emissions.csv')

2. Exploratory Data Analysis (EDA)
   ├── df.info()          → tipe data & non-null count
   └── df.isnull().sum()  → verifikasi 0 missing values

3. Diskritisasi Target (Quantile Binning)
   └── pd.qcut(df['CO2 Emissions(g/km)'], q=3, labels=['Low','Medium','High'])
       → Kolom baru: Emission_Class

4. Feature Engineering & Preprocessing
   ├── Drop kolom: 'CO2 Emissions(g/km)', 'Emission_Class', 'Model'
   ├── One-Hot Encoding: 'Make', 'Vehicle Class' (drop_first=True)
   └── Shape hasil: (1361, 13)

5. Data Splitting
   └── train_test_split(test_size=0.2, random_state=42, stratify=y)
       ├── Training: (1088, 13)
       └── Testing:  (273, 13)

6. Feature Scaling
   ├── StandardScaler.fit_transform(X_train)
   └── StandardScaler.transform(X_test)

7. Model Training
   └── MLPClassifier(
           hidden_layer_sizes=(64, 32),
           activation='relu',
           solver='adam',
           max_iter=500,
           random_state=42
       ).fit(X_train, y_train)

8. Evaluasi & Visualisasi
   ├── Loss Curve (Training Error vs. Iterasi)
   ├── Accuracy Score
   ├── Classification Report (Precision / Recall / F1)
   ├── Confusion Matrix Heatmap
   └── Perbandingan Distribusi Aktual vs. Prediksi

9. Ekspor Hasil
   └── CO2_Emissions_Klasifikasi.csv
```

---

## 7. Hasil Evaluasi Model

### 7.1 Akurasi Keseluruhan

| Metrik | Nilai |
|--------|-------|
| **Accuracy** | **0.9524** (95.24%) |

### 7.2 Classification Report (Per Kelas)

| Kelas | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **High** | 0.98 | 0.97 | 0.97 | 90 |
| **Low** | 0.95 | 0.97 | 0.96 | 94 |
| **Medium** | 0.93 | 0.92 | 0.93 | 89 |
| *Macro Avg* | 0.95 | 0.95 | 0.95 | 273 |
| *Weighted Avg* | 0.95 | 0.95 | 0.95 | 273 |

**Interpretasi**:
- Kelas `High` paling mudah diklasifikasikan (F1 = 0.97), kemungkinan karena kendaraan beremisi tinggi memiliki karakteristik yang sangat distingtif (mesin besar, banyak silinder, konsumsi bahan bakar tinggi).
- Kelas `Medium` memiliki performa terendah (F1 = 0.93) namun masih sangat baik. Hal ini wajar karena kendaraan beremisi menengah memiliki karakteristik yang **tumpang tindih** dengan kelas `Low` dan `High` di area perbatasan (*decision boundary*).
- **Macro average = Weighted average** mengkonfirmasi bahwa distribusi kelas yang seimbang (berkat `pd.qcut`) membuat setiap kelas berkontribusi secara proporsional terhadap metrik agregat.

---

## 8. Cara Menjalankan

### Prasyarat

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Eksekusi

1. Pastikan file `CO2 Emissions.csv` berada di direktori yang sama dengan notebook.
2. Buka `klasifikasi.ipynb` menggunakan Jupyter Notebook/Lab atau VS Code.
3. Jalankan seluruh sel secara berurutan (*Run All*).
4. Output yang dihasilkan:
   - Visualisasi distribusi kelas emisi CO2.
   - Kurva konvergensi *loss* model ANN.
   - *Confusion Matrix* dan *Classification Report*.
   - Perbandingan distribusi kelas aktual vs. prediksi.
   - File CSV hasil: `CO2_Emissions_Klasifikasi.csv`.

---

> _Dokumentasi ini disusun sebagai referensi teknis mendalam yang menjelaskan setiap keputusan desain dalam pipeline Machine Learning — mulai dari transformasi data, arsitektur model, hingga pemilihan pustaka. Pendekatan yang digunakan merepresentasikan praktik standar industri untuk pemodelan data tabuler berskala menengah, di mana efisiensi, interpretabilitas, dan kecepatan iterasi menjadi prioritas utama di atas kompleksitas arsitektural._