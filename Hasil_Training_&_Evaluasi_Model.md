# Ringkasan Hasil Training & Evaluasi Model

> **Konteks Dataset & Evaluasi:**  
> * **Dataset bersih:** **12.103** ulasan berbahasa Indonesia dari **116** film unik (hasil penyaringan *Medallion* dari 44.636 ulasan dan 179 film awal).  
> * **Distribusi kelas:** **Negatif** ($\le 2,0$): `2.230` (`18,4%`) · **Netral** ($2,5\text{--}3,5$): `5.239` (`43,3%`) · **Positif** ($\ge 4,0$): `4.634` (`38,3%`).  
> * **Skema evaluasi:** *StratifiedGroupKFold* **5 lipatan** (**grup = film**, sehingga film uji tidak pernah terlihat saat *training*), prediksi *out-of-fold* (OOF) dari *epoch* terakhir, metrik utama **Macro-F1**, dan *paired bootstrap* per film (1.000 iterasi, **CI 95%**).  
> * **Konfigurasi pelatihan:** 5 *epoch*, *batch size* 32, optimizer AdamW (`LR = 2e-5` untuk *encoder* teks), `max_length = 192`, dengan pembobotan kelas (*class weights*).

---

## 1. Perbandingan Utama Model Teks & *Ensemble*

| Model | Macro-F1 | Selisih vs. IndoBERT (CI 95%) | Keterangan |
| :--- | :---: | :---: | :--- |
| **TF-IDF n-gram karakter** (baseline ala fastText) | `0,526` | `-0,031` `[-0,042; -0,019]` | Baseline non-transformer |
| **IndoBERT** | `0,557` (`0,5571`) | Pembanding utama teks | *Backbone* bahasa Indonesia umum |
| **XLM-R** | `0,589` | `+0,031` `[0,021; 0,043]` | Setara IndoBERTweet, unggul atas IndoBERT |
| **IndoBERTweet** | `0,589` (`0,5889`) | `+0,032` `[0,022; 0,042]` | Kuat pada gaya bahasa informal/media sosial |
| **Ensemble `IndoBERTweet + XLM-R` (Model Akhir)** | **`0,603`** (`0,6031`) | **`+0,0141` vs. IndoBERTweet `[0,0073; 0,0208]`** | **Performa tertinggi; CI tidak mencakup nol** |

### Catatan Hasil Teks & *Ensemble*
* **F1 per kelas pada model akhir (`ENS_IBT+XLMR`):**
  * **Negatif:** `0,554`
  * **Netral:** `0,580`
  * **Positif:** `0,675`
* **Perbandingan antar model teks:** `IndoBERTweet` dan `XLM-R` berada pada tingkat performa yang setara (selisih `+0,0005`, CI mencakup nol) dan keduanya mengungguli `IndoBERT`.
* **Kombinasi 3 model tidak lebih baik:** Menambahkan `IndoBERT` ke dalam *ensemble* (`IndoBERT + IndoBERTweet + XLM-R`) menurunkan Macro-F1 menjadi `0,599` (dibanding `0,603` pada *ensemble* dua model).

---

## 2. Perbandingan Multimodal: Apakah Poster Membantu?

| Model / Skenario | Macro-F1 | Perbandingan / Catatan |
| :--- | :---: | :--- |
| **Poster saja (ResNet50)** | `0,386` | AUC *dalam film* = **`0,5006`** ($\approx$ tebakan acak) |
| **Teks saja (IndoBERT)** | `0,557` | Acuan pembanding teks |
| **Early fusion + ResNet50 (`E1`)** | `0,541` | **`-0,0155` vs. IndoBERT `[-0,027; -0,004]`** (di bawah teks saja) |
| **Early fusion + ViT-B/16 (`E2`)** | `0,550` | `-0,0074` vs. IndoBERT `[-0,018; +0,004]` |
| **Kontrol poster tertukar (`C2`)** | `0,528` | `E1 - C2 = +0,0136` `[0,0051; 0,0233]` |
| **Late fusion (teks + poster)** | `0,557` | Selisih $\approx 0$ dibanding teks saja |

### Kesimpulan Evaluasi Modalitas Poster
* **Poster tidak menambah kinerja** pada evaluasi berbasis pemisahan per film (*group split*).
* Meskipun poster asli (`E1`) lebih baik daripada poster yang sengaja ditukar antarfilm (`C2`, `+0,0136`), kinerjanya tetap lebih rendah dibandingkan model teks saja (`-0,0155`).
* **Penyebab struktural:** Sekitar **36,8% varians rating terjadi antarfilm**, dan seluruh ulasan pada satu film berbagi satu poster yang sama (116 poster unik untuk 12.103 ulasan). Akibatnya, poster tidak mampu membedakan ulasan positif dan negatif **di dalam film yang sama** (AUC *dalam film* `0,5006`).

---

## 3. Percobaan Tambahan B: *Multi-Task* Rating 10 Level (`IndoBERTweet_MT`)

* **Desain eksperimen:** `IndoBERTweet` dilatih secara *multi-task* dengan **3 logit kelas sentimen + *loss* pembantu rating 10 level bintang** menggunakan *fold* dan label sentimen yang identik (*apple-to-apple*). Prediksi sentimen tetap diambil dari keluaran 3 kelas (`argmax`), bukan dari kepala rating.
* **Status:** **Hasil negatif — tidak dipakai sebagai model akhir** (penambahan variasi percobaan dihentikan setelah ini agar tidak memilih kombinasi yang kebetulan unggul).

### Hasil OOF Sentimen 3-Kelas (`IndoBERTweet_MT`)
* **Macro-F1:** **`0,5386`**
  * Selisih **`-0,065`** vs. `ENS_IBT+XLMR` (`0,6031`)
  * Selisih **`-0,050`** vs. `IndoBERTweet` (`0,5889`)
  * Selisih **`-0,019`** vs. `IndoBERT` (`0,5571`)
* **Accuracy:** **`0,5655`**
* **Perbandingan F1 per kelas (`IndoBERTweet_MT` vs. `IndoBERTweet`):**
  * **Netral:** **`0,6108`** (naik dari `0,5708`)
  * **Positif:** **`0,5419`** (turun tajam dari `0,6531`)
  * **Negatif:** **`0,4631`** (turun dari `0,5429`)

### Hasil OOF Tugas Pembantu Rating 10 Level
* **Akurasi 10 level:** `0,2621` (`26,2%`)
* **MAE level:** `1,4593` level ($\pm 0,73$ bintang)
* **RMSE level:** `1,8954` level ($\pm 0,95$ bintang)

### Analisis Pola Percobaan B
* Terjadi pola **regresi ke rata-rata** (menebak ke arah tengah): F1 kelas `Netral` naik, sementara F1 `Positif` dan `Negatif` turun.
* Karena representasi *encoder* dibagi dengan target rating 10 level yang berderau, batas pemisah antar kelas bergeser ke tengah—memperkuat temuan bahwa kualitas label menjadi batas utama performa.

---

## 4. Analisis Galat & Kesimpulan Akhir Eksperimen

1. **Batas utama ada pada derau label (kelas Netral):**
   * Kesalahan prediksi dengan tingkat keyakinan tertinggi ($p \approx 0,99$) seluruhnya berlabel **Netral** (rating $2,5\text{--}3,5$), padahal isi teks ulasannya jelas bernada negatif.
   * Pemetaan langsung dari rating bintang ke 3 kelas mencampur sebagian ulasan negatif ke kelas Netral, yang menjadi faktor utama Macro-F1 tertahan di kisaran `0,603`.
2. **Keputusan model akhir & aplikasi (`app.py`):**
   * **Model utama:** **`Ensemble IndoBERTweet + XLM-R`** (`Macro-F1 = 0,6031`, CI selisih terhadap `IndoBERTweet` `[0,0073; 0,0208]`).
   * **Model pembanding di UI:** Model teks tunggal (`IndoBERT`, `IndoBERTweet`, `XLM-R`) dan *early fusion* teks + poster (`early_indobert_resnet50`) tetap disediakan di *Streamlit* (`app.py`) untuk demonstrasi perbandingan langsung.
3. **Prioritas lanjutan (setelah presentasi):**
   * **Audit label manual 200 sampel oleh dua anotator** (tanpa GPU), penambahan jumlah film/poster unik (termasuk 32 film yang posternya belum tersedia), validasi filter bahasa, serta penyusunan laporan Bab III–V.