# 🚀 Praktikum & Tugas: Parameter-Efficient Fine-Tuning (PEFT) dengan LoRA pada IndoBERT

Repositori ini berisi materi praktikum lanjutan dan lembar tugas untuk mata kuliah **Natural Language Processing (NLP) / Kecerdasan Buatan** dengan fokus pada teknik **Low-Rank Adaptation (LoRA)** menggunakan *foundation model* bahasa Indonesia **`indobenchmark/indobert-base-p1`**.

Terdapat dua notebook Google Colab yang saling melengkapi di dalam repositori ini:
1. **Notebook Praktikum Lanjutan (Klasifikasi Sentimen Bahasa Indonesia)** — Berisi implementasi lengkap beserta hasil eksperimen empiris, evaluasi *confusion matrix*, uji generalisasi kalimat sulit, hingga penyimpanan *adapter* LoRA.
2. **Notebook Tugas Praktikum (Deteksi SMS Spam)** — Berisi *starter code* (`# TODO`) bagi mahasiswa untuk melatih model klasifikasi `Ham (Normal)` vs `Spam` serta membandingkan performa *Baseline*, *LoRA Fine-Tuning*, dan *Full Fine-Tuning*.

---

## 📁 Struktur Repositori

```text
├── Praktikum_Lanjutan_LoRA_IndoBERT_Sentimen.ipynb   # Notebook Praktikum (Klasifikasi Sentimen)
├── Tugas_Praktikum_LoRA_SMS_Spam.ipynb               # Notebook Tugas Mahasiswa (Deteksi SMS Spam)
└── README.md                                         # Dokumentasi Repositori
```

---

## 1️⃣ Ringkasan Notebook 1: Praktikum Lanjutan LoRA (Klasifikasi Sentimen)

Notebook ini menggunakan dataset ulasan produk/layanan bahasa Indonesia seimbang (`200` sampel: `160` *train*, `40` *validation*) dengan label `Negatif (0)` dan `Positif (1)`.

### Cakupan Eksperimen:
1. **Visualisasi Kurva Konvergensi (Variasi Epoch `2`, `5`, `12`):** Membandingkan penurunan `Training Loss`, `Validation Loss`, dan peningkatan `Validation Accuracy` per epoch.
2. **Tuning Hyperparameter LoRA (`r`, `lora_alpha`, `target_modules`):** Menguji pengaruh kapasitas matriks *low-rank* dan pilihan lapisan *attention/projection* terhadap jumlah parameter terlatih dan akurasi.
3. **Evaluasi Mendalam:** *Classification Report* dan *Confusion Matrix* pada model terbaik.
4. **Uji Generalisasi Kalimat Sulit:** Menguji prediksi model pada kalimat baru di luar pola dasar (kalimat campuran, negasi ganda, dan sarkasme).
5. **Penyimpanan & Pemuatan Ulang Adapter (`save_pretrained` & `PeftModel`):** Membuktikan efisiensi ukuran penyimpanan LoRA dibandingkan *base model*.

### 📊 Ringkasan Hasil Eksperimen Hyperparameter LoRA (`train_size = 160`, `epochs = 5`)

| Rank (`r`) | `lora_alpha` | `target_modules` | Trainable Params | Persentase (%) | Val Accuracy | Val F1 | Val Loss | Waktu Latih (detik) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `8` | `query, value` | `148,994` | `0.1196%` | `0.8750` | `0.8649` | `0.5312` | `15.55` |
| `8` | `16` | `query, value` | `296,450` | `0.2377%` | `1.0000` | `1.0000` | `0.2912` | `16.65` |
| `16` | `32` | `query, value` | `591,362` | `0.4730%` | `1.0000` | `1.0000` | `0.1146` | `15.60` |
| `8` | `16` | `query, key, value, dense` | `1,340,930` | `1.0661%` | `1.0000` | `1.0000` | `0.0041` | `17.97` |

### 💾 Efisiensi Penyimpanan Adapter
* **Ukuran Base Model (`indobenchmark/indobert-base-p1`):** `~498 MB`
* **Ukuran Folder Adapter LoRA + Tokenizer (`./indobert_lora_sentiment_adapter`):** **`5.82 MB`**

---

## 2️⃣ Ringkasan Notebook 2: Tugas Praktikum LoRA (Deteksi SMS Spam)

Notebook tugas menggunakan dataset **SMS Spam Bahasa Indonesia** seimbang (`400` sampel: `200` `Ham (Normal)`, `200` `Spam`) yang dibagi menjadi `80%` data latih dan `20%` data validasi.

### Rincian Tugas & Bobot Penilaian:
| Bagian | Deskripsi Tugas | Bobot |
| :--- | :--- | :---: |
| **Tugas 1** | Melengkapi fungsi `train_lora_sms()` (`LoraConfig`, `get_peft_model`, dan pencatatan waktu eksekusi). | **25%** |
| **Tugas 2** | **Eksperimen 1:** Variasi jumlah data *training* (`[40, 80, 160, 320]`) pada `5` epoch & visualisasi grafik. | **20%** |
| **Tugas 3** | **Eksperimen 2:** Variasi jumlah epoch (`[2, 5, 12]`) pada `train_size = 160` & deteksi *overfitting*. | **25%** |
| **Tugas 4** | **Eksperimen 3:** Perbandingan **Tanpa Fine-Tuning (Baseline)**, **LoRA Fine-Tuning (PEFT)**, dan **Full Fine-Tuning**. | **15%** |
| **Tugas 5** | Menjawab lembar analisis & kesimpulan berdasarkan tabel metrik serta grafik yang dihasilkan. | **15%** |

---

## 🚀 Cara Menjalankan di Google Colab

1. Unduh file `.ipynb` yang ingin dijalankan dari repositori ini.
2. Buka [Google Colab](https://colab.research.google.com/), pilih **File** $\rightarrow$ **Upload notebook**, lalu unggah file `.ipynb`.
3. Aktifkan GPU gratis agar proses pelatihan berjalan cepat:
   * Klik **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ **T4 GPU** $\rightarrow$ **Save**.
4. Jalankan sel kode secara berurutan dari atas ke bawah.
5. *(Khusus Tugas Praktikum)*: Isi identitas mahasiswa di sel paling atas, lengkapi bagian bertanda `# TODO`, jawab pertanyaan analisis pada **Tugas 5**, lalu simpan notebook beserta seluruh *output*-nya.

---

## 🛠️ Teknologi & Pustaka Utama

* **Python 3.10+** & **Google Colaboratory (T4 GPU)**
* [**PyTorch**](https://pytorch.org/) — *Framework Deep Learning*
* [**Hugging Face Transformers**](https://huggingface.co/docs/transformers) — Memuat `indobenchmark/indobert-base-p1` dan `Trainer`
* [**Hugging Face PEFT**](https://huggingface.co/docs/peft) — Implementasi `LoraConfig`, `get_peft_model`, dan `PeftModel`
* [**Hugging Face Datasets**](https://huggingface.co/docs/datasets) — Pengolahan dan tokenisasi dataset
* [**Scikit-learn**](https://scikit-learn.org/) — Pembagian data (*stratified split*), metrik evaluasi (`accuracy`, `f1`, `precision`, `recall`), dan *Confusion Matrix*
* [**Pandas**](https://pandas.pydata.org/) & [**Matplotlib**](https://matplotlib.org/) — Tabulasi dan visualisasi grafik