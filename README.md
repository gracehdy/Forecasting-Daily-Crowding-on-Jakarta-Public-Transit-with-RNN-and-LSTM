# Forecasting Daily Crowding on Jakarta Public Transit with RNN and LSTM

Proyek ini menerapkan **Simple Recurrent Neural Network (SimpleRNN)** dan **Long Short-Term Memory (LSTM)** untuk memprediksi rata-rata tingkat kepadatan penumpang transportasi publik Indonesia pada hari berikutnya.

> **Tujuan:** memperkirakan *passenger load factor* harian berdasarkan data tujuh hari sebelumnya, lalu membandingkan performa RNN dan LSTM dengan model baseline sederhana.

## 1. Introduction

Transportasi publik seperti KRL Commuter Line, TransJakarta, MRT, LRT, dan Whoosh digunakan oleh masyarakat untuk perjalanan sehari-hari. Kepadatan pada jam sibuk dapat mengurangi kenyamanan perjalanan dan membuat perencanaan waktu menjadi lebih sulit.

Data perjalanan memiliki urutan waktu. Karena itu, pendekatan *time-series forecasting* dapat digunakan untuk mempelajari pola dari hari-hari sebelumnya.

Dalam proyek ini digunakan dua jenis jaringan saraf berulang:

- **SimpleRNN:** memproses urutan data dengan meneruskan *hidden state* dari satu langkah waktu ke langkah berikutnya. Model ini relatif sederhana, tetapi dapat kesulitan mempelajari dependensi jangka panjang karena masalah *vanishing gradient*.
- **LSTM:** menggunakan *cell state* serta gerbang *forget*, *input*, dan *output* untuk mengatur informasi yang dipertahankan atau diperbarui. Mekanisme ini dirancang untuk membantu mempelajari dependensi yang lebih panjang.

Kedua model dilatih dan dievaluasi pada data serta skema pembagian waktu yang sama.

## 2. Case Description

### Problem

Kepadatan transportasi publik dapat berubah dari hari ke hari. Proyek ini membingkai masalah tersebut sebagai prediksi tingkat kepadatan untuk satu hari ke depan.

### Research question

**Seberapa baik SimpleRNN dan LSTM memprediksi rata-rata passenger load factor harian berdasarkan statistik tujuh hari sebelumnya?**

### Prediction target

Target prediksi adalah `passenger_load_factor_pct`, yang diringkas menjadi rata-rata harian.

*Passenger load factor* merupakan persentase tingkat keterisian penumpang dibandingkan kapasitas yang dirancang. Nilai di atas 100% menunjukkan jumlah penumpang melampaui kapasitas rencana.

### Problem type

- Supervised learning
- Multivariate time-series regression
- One-step-ahead forecasting
- Input window: 7 hari
- Output: 1 nilai prediksi load factor untuk hari berikutnya

### Potential benefit

Perkiraan kepadatan dapat menjadi informasi pendukung bagi penumpang dan pengelola layanan dalam memahami pola kepadatan. Model pada proyek ini masih merupakan demonstrasi akademik dan **belum menjadi sistem rekomendasi perjalanan atau sistem operasional real-time**.

## 3. Data Description

### Dataset

Nama file: `indonesia_transportasi_publik_whoosh_krl_enriched.csv`

Dataset berisi catatan perjalanan transportasi publik Indonesia, termasuk KRL, TransJakarta, MRT, LRT, dan Whoosh.

| Informasi | Nilai |
|---|---:|
| Jumlah baris | 10.000 perjalanan |
| Jumlah kolom | 26 |
| Rentang tanggal | 5 Januari 2026 – 29 September 2026 |
| Jumlah tanggal harian | 268 hari |
| Rata-rata catatan perjalanan per hari | sekitar 37 |

Setiap baris merepresentasikan **satu perjalanan**, bukan satu penumpang dan bukan total penumpang harian seluruh jaringan transportasi.

> **Catatan sumber data:** dokumentasi yang menyertai file ini tidak menetapkan tautan penerbit atau provenance independen dataset. Karena itu, dataset diperlakukan sebagai dataset yang disediakan untuk proyek ini; jangan menyebutnya sebagai data resmi operator tanpa verifikasi sumber.

### Features used

Data perjalanan dikelompokkan berdasarkan `travel_date`, lalu dihitung rata-rata harian untuk variabel berikut:

| Kolom fitur | Keterangan |
|---|---|
| `load` | Rata-rata `passenger_load_factor_pct`; juga menjadi target prediksi |
| `delay` | Rata-rata keterlambatan perjalanan dalam menit |
| `crowd` | Rata-rata `crowding_discomfort_score` |
| `weekend_next` | Indikator apakah hari setelah tanggal pada baris tersebut merupakan akhir pekan |

Variabel `weekend_next` memanfaatkan informasi kalender yang sudah diketahui. Dalam sliding window, nilai pada hari terakhir input menunjukkan apakah hari target berikutnya merupakan akhir pekan.

Kolom lain seperti tarif, stasiun asal/tujuan, metode pembayaran, dan teks alasan perjalanan tidak digunakan dalam model ini.

### Data preparation

1. Membaca CSV dan mengubah `travel_date` menjadi indeks tanggal.
2. Mengelompokkan data perjalanan menjadi statistik harian.
3. Membagi data secara kronologis:
   - 70% training
   - 15% validation
   - 15% testing
4. Melakukan standardisasi fitur menggunakan mean dan standard deviation dari data training saja.
5. Membentuk *sliding window* sepanjang tujuh hari. Setiap sampel memiliki bentuk `(7 hari, 4 fitur)` dan target berupa load factor hari berikutnya.

## 4. Performance Analysis

### Evaluation metrics

Model dievaluasi pada bagian test yang berisi tanggal paling akhir dalam dataset.

| Metric | Interpretasi | Arah yang lebih baik |
|---|---|---|
| MAE | Rata-rata selisih absolut prediksi dan nilai aktual | Lebih rendah |
| RMSE | Akar rata-rata kuadrat kesalahan; lebih sensitif terhadap kesalahan besar | Lebih rendah |
| R² | Mengukur proporsi variasi target yang dijelaskan model | Lebih tinggi |

MAE dan RMSE dilaporkan dalam **poin persentase load factor**, setelah prediksi dikembalikan ke skala aslinya.

### Baseline comparison

Dua baseline digunakan agar model neural network dibandingkan dengan pendekatan sederhana:

1. **Naive (yesterday):** prediksi load factor besok sama dengan load factor hari ini.
2. **Weekday/weekend mean:** prediksi menggunakan rata-rata load factor training untuk kelompok hari kerja atau akhir pekan.

### Results

Jalankan notebook di Google Colab untuk menghasilkan angka evaluasi. Isi tabel berikut berdasarkan output aktual dari bagian *Test-set comparison* pada notebook.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive (yesterday) | 8.53 | 11.36 | -0.61 |
| Weekday/weekend mean | 4.25 | **5.42** | **0.63** |
| SimpleRNN | **4.42** | 5.69 | 0.60 |
| LSTM | 4.49 | 5.70 | 0.60 |

**Jangan mengisi tabel dengan angka perkiraan.** Gunakan nilai yang benar-benar dihasilkan saat notebook dijalankan.

### Observed training results

- SimpleRNN: 38 epochs completed; best validation loss = 0.458.
- LSTM: 52 epochs completed; best validation loss = 0.390.
- SimpleRNN model parameters: 1,217 trainable parameters.
- LSTM model parameters: 4,769 trainable parameters.

The validation losses are measured on standardized targets and are not the same as the test-set MAE/RMSE values, which are reported in load-factor percentage points.

### Discussion and limitations

- **Best overall model:** the weekday/weekend mean baseline achieved the lowest test MAE (4.25) and RMSE (5.42), and the highest R² (0.63). It outperformed both recurrent neural networks on this test set.
- **SimpleRNN:** achieved MAE 4.42, RMSE 5.69, and R² 0.60. It performed much better than the naive baseline, but did not outperform the weekday/weekend mean baseline.
- **LSTM:** achieved MAE 4.49, RMSE 5.70, and R² 0.60. It was slightly behind SimpleRNN and also did not outperform the weekday/weekend mean baseline.
- **Naive baseline:** had the weakest performance (MAE 8.53, RMSE 11.36, R² -0.61), showing that simply copying the previous day's load factor is not a reliable strategy for this test period.
- **RNN vs. LSTM:** the LSTM's additional gates did not provide an advantage in this experiment. The seven-day input window and relatively small training set (180 windows) may not provide enough long-range temporal information to benefit from the LSTM architecture.
- **Learning curves:** SimpleRNN ran for 38 epochs and reached a best validation loss of 0.458. LSTM ran for 52 epochs and reached a best validation loss of 0.390. These are scaled validation losses, so they should not be directly compared with MAE or RMSE in load-factor percentage points.
- **Limitations:** the test set contains 41 daily samples, and each daily aggregate is based on a varying number of sampled trips (about 37 trips per day on average). Sampling variation may affect the daily averages. Each neural network was trained once, so results may vary with a different random seed.
- **Interpretation:** for this dataset and experimental setup, the simple weekday/weekend pattern was more predictive than the recurrent models. This does not prove that RNN or LSTM are generally unsuitable; it indicates that these implementations did not add predictive value beyond this baseline in the current experiment.
- Dataset tidak boleh dianggap sebagai pengukuran lengkap jumlah penumpang aktual seluruh layanan transportasi publik.

## 5. Coding

### Tools and libraries

- Python
- Google Colab
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### Model architecture

Kedua model menggunakan input dan jumlah unit yang sebanding:

**SimpleRNN**

```text
Input (7 days × 4 features)
        ↓
SimpleRNN (32 units)
        ↓
Dense (1)
        ↓
Next-day load factor prediction
```

**LSTM**

```text
Input (7 days × 4 features)
        ↓
LSTM (32 units)
        ↓
Dense (1)
        ↓
Next-day load factor prediction
```

### Training configuration

| Parameter | Pengaturan |
|---|---|
| Input window | 7 hari |
| Jumlah fitur | 4 |
| Recurrent units | 32 |
| Optimizer | Adam |
| Loss function | Mean Squared Error (MSE) |
| Batch size | 16 |
| Maximum epochs | 100 |
| Early stopping patience | 20 epochs |
| Random seed | 42 |

Early stopping memantau validation loss dan mengembalikan bobot terbaik untuk mengurangi risiko overfitting.

### Run in Google Colab

1. Buka notebook melalui tautan berikut:
   **[Open Google Colab Notebook](https://colab.research.google.com/drive/17u_t2AZS-Te7cass-8IsDyUtXvBMHD3v)**
2. Upload file `indonesia_transportasi_publik_whoosh_krl_enriched.csv` ke sesi Colab.
3. Pastikan nama file sama dengan nama yang digunakan pada variabel `DATA_PATH` di notebook.
4. Jalankan seluruh cell dari atas ke bawah.
5. Periksa output pembagian data, ringkasan model, learning curves, tabel metrik, dan grafik prediksi.
6. Salin nilai MAE, RMSE, dan R² aktual ke tabel Results pada README ini.

Notebook membaca dataset dari:

```python
DATA_PATH = "/content/indonesia_transportasi_publik_whoosh_krl_enriched.csv"
```

### Run locally (optional)

Pasang dependensi berikut di lingkungan Python:

```bash
pip install numpy pandas matplotlib tensorflow scikit-learn
```

Letakkan file Python dan CSV pada lokasi yang sesuai, lalu sesuaikan `DATA_PATH` pada kode. File Python yang tersedia merupakan ekspor script dari Google Colab; notebook Colab tetap menjadi tempat utama untuk menjalankan demonstrasi.

## Project structure

Struktur repository GitHub yang disarankan:

```text
rnn-lstm-public-transport-forecast/
├── README.md
├── GSLC_DL_SESSION9_2802478400_FINAL2.py
└── indonesia_transportasi_publik_whoosh_krl_enriched.csv
```

Jika mengunduh notebook dari Google Colab dalam format `.ipynb`, file tersebut juga dapat ditambahkan ke repository, misalnya:

```text
├── GSLC_DL_SESSION9_2802478400_FINAL2.ipynb
```

## Conclusion

This project applied SimpleRNN and LSTM models to forecast the next day's average passenger load factor for Indonesian public transport using the previous seven days of daily statistics. The models were evaluated with MAE, RMSE, and R² and compared against naive and weekday/weekend mean baselines.

On the test set, the **weekday/weekend mean baseline performed best** (MAE 4.25, RMSE 5.42, R² 0.63). SimpleRNN achieved MAE 4.42, RMSE 5.69, and R² 0.60, while LSTM achieved MAE 4.49, RMSE 5.70, and R² 0.60. Both recurrent models clearly improved on the naive baseline, but neither outperformed the weekday/weekend mean baseline. SimpleRNN was marginally better than LSTM in this run.

Therefore, the main finding is that the weekday-versus-weekend pattern captured most of the predictable signal in this dataset. The recurrent networks learned useful patterns, but did not demonstrate an improvement over the simpler baseline under the current data and seven-day-window setup.

Possible improvements include using a longer time history, obtaining verified official ridership data, forecasting separately for each transit mode, adding holiday and weather information, testing GRU or stacked LSTM architectures, and repeating experiments with multiple random seeds.

---

## Author

Tambahkan nama, NIM, kelas, dan mata kuliah di bagian ini sebelum mengumpulkan tugas.
