# Laporan Pelatihan Model Klasifikasi Satwa Kampus

**Proyek:** SatwaLens — Klasifikasi Gambar Satwa Kampus dengan Transfer Learning
**Model:** MobileNetV2 (TensorFlow / Keras)
**Tanggal:** November–Desember 2026
**Lokasi data:** `data_science/satwa7/` · **Model akhir:** `data_science/satwa7_model.h5`

---

## 1. Ringkasan untuk Pembaca Umum

Kami melatih program untuk mengenali jenis satwa dari foto. Karena foto satwa kampus jumlahnya sedikit, kami tidak melatih jaringan dari nol, melainkan memakai **MobileNetV2**, model yang sudah "pintar melihat" dari 1,2 juta foto ImageNet, lalu kami ajari khusus mengenali 8 kelompok satwa.

Hasil utama:

- **Akurasi validasi 89% (174 dari 195 foto yang tidak ikut dilatih pada tahap evaluasi).**
- Model akhir mengenali **8 kelas**: angsa, ayam, burung air, iguana, merak, merpati, rusa, dan ular.
- Model dipakai lewat aplikasi web Flask: foto diunggah, model menjawab jenis satwa, keyakinan, nama latin, habitat, dan cara berkembang biak.
- Pada 78 foto kampus berlabel, model cocok pada 68 foto (87%). **Angka ini bersifat in-sample** karena foto kampus kemudian ikut ditambahkan ke data latih atas saran dosen (lihat bagian 8 — ini penting untuk kejujuran metrik).

---

## 2. Tujuan

1. Membangun pipeline AI/Big Data: pengumpulan data → pra-pemrosesan → pelatihan → evaluasi → deploy web.
2. Mengklasifikasikan foto satwa yang diambil di lingkungan kampus.
3. Memahami batas kemampuan model: kapan prediksi andal, kapan tidak, dan mengapa.

---

## 3. Dataset

### 3.1 Sumber

- **Data latih utama:** foto publik Kaggle (gabungan dua sumber), dipilih folder yang sesuai dengan satwa kampus.
- **Data uji/lapangan:** foto HP satwa di kampus (format HEIC/JPG), dikonversi ke JPEG. Awalnya dipisahkan sepenuhnya sebagai data uji; atas saran dosen, sebagian kemudian ikut ditambahkan ke data latih.

### 3.2 Jumlah data akhir per kelas

Dataset akhir `satwa7/` berisi **1.178 foto**, 8 kelas:

| Kelas | Jumlah foto | Keterangan sumber |
|---|---:|---|
| angsa | 105 | goose + foto kampus |
| ayam | 113 | hen/kalkun + foto kampus |
| burung_air | 430 | bebek, angsa-hutan, coot, egret, bittern, drake, merganser + foto kampus |
| iguana | 101 | common iguana + foto kampus |
| merak | 108 | peacock + foto kampus |
| merpati | 70 | pigeon + foto kampus |
| rusa | 87 | deer + foto kampus |
| ular | 164 | berbagai jenis snake + foto kampus |
| **Total** | **1.178** | |

Data tidak seimbang (kelas terkecil 70, terbesar 430), sehingga dipakai `class_weight` agar kelas minoritas tidak kalah.

### 3.3 Pra-pemrosesan

- Semua gambar diubah ke **224 × 224 piksel, 3 kanal warna (RGB)**.
- Normalisasi memakai `preprocess_input` bawaan MobileNetV2 (skala piksel sesuai yang diharapkan model ImageNet).
- HEIC dikonversi ke JPEG dengan `pillow-heif` + Pillow sebelum diproses.
- Augmentasi data pada data latih: pembalikan horizontal acak, rotasi ±10%, dan perbesaran/pengecilan acak 10%. Tujuannya memperbanyak variasi tanpa menambah foto baru dan mengurangi overfitting.

---

## 4. Metodologi

### 4.1 Transfer Learning dengan MobileNetV2

MobileNetV2 adalah jaringan CNN ringan yang memakai *depthwise separable convolution* dan *inverted residual bottleneck*, sehingga cocok di laptop CPU tanpa GPU.

Arsitektur kepala klasifikasi yang kami latih:

```
Input gambar 224×224×3
   → MobileNetV2 (backbone pretrained ImageNet)
   → Global Average Pooling
   → Dropout 0,2
   → Dense(8, activation = softmax)
```

- **Global Average Pooling:** merangkum fitur spasial menjadi satu vektor.
- **Dropout 0,2:** mematikan sebagian neuron secara acak saat latih untuk mencegah hafalan berlebih.
- **Dense 8 + softmax:** menghasilkan 8 probabilitas kelas yang dijumlahkan menjadi 1.

### 4.2 Dua tahap pelatihan

**Tahap A — Beku (frozen backbone).**

- Seluruh lapisan MobileNetV2 dibekukan (`trainable = False`, pemanggilan `base(inputs, training=False)`).
- Hanya kepala klasifikasi yang dilatih.
- Optimizer Adam, learning rate 1e-4, 15 epoch, batch 16.
- `class_weight = balanced` untuk menangani ketidakseimbangan kelas.
- Seed acak 42 agar pembagian data dan hasil dapat direproduksi.
- Pembagian data: 80% latih / 20% validasi (`validation_split=0.2`, seed 42).

Jumlah parameter pada tahap ini: sekitar **2.268.232 total**, tetapi hanya **10.248 parameter kepala yang dilatih**; sisanya tetap dari ImageNet.

> Catatan teknis: `training=False` penting. Jika backbone ikut bergerak dengan BatchNorm dalam mode latih pada CPU/data kecil, statistik normalisasi dapat bergeser dan model collapse (semua foto ditebak satu kelas). Ini pernah terjadi pada percobaan fine-tune penuh dan menjadi alasan backbone dibekukan pada tahap awal.

**Tahap B — Penyesuaian lanjutan (fine-tune terbatas).**

Setelah foto kampus ditambahkan, dilakukan dua putaran fine-tune terbatas:

1. FT2: 40 lapisan atas MobileNetV2 dibuka, semua lapisan BatchNorm tetap dibekukan, learning rate 1e-5, 6 epoch. Parameter yang dilatih sekitar 1.673.608.
2. FT3: menambah 200 foto bebek (`drake`, `red-breasted merganser`) untuk memperkuat kelas `burung_air`, lalu 8 epoch dengan pengaturan sama. Total data 1.178 foto.

Fine-tune dilakukan dengan learning rate sangat kecil agar fitur dasar yang sudah bagus tidak rusak.

### 4.3 Lingkungan

- Python 3.14, TensorFlow/Keras, NumPy, scikit-learn, Pillow, pillow-heif, Flask, matplotlib.
- Dibatasi 2 thread CPU (`TF_NUM_INTRAOP_THREADS=2`) agar laptop tidak lag saat pelatihan.

---

## 5. Hasil dan Evaluasi

### 5.1 Akurasi validasi utama (angka yang dapat dipertanggungjawabkan)

Pada tahap evaluasi dengan 20% data ditahan (195 foto validasi yang tidak dipakai untuk memperbarui bobot kepala), model mencapai **akurasi 89% (174/195)**.

Rincian per kelas:

| Kelas | Benar / total validasi |
|---|---:|
| angsa | 25/25 |
| ayam | 20/23 |
| burung_air | 24/37 |
| iguana | 24/24 |
| merak | 21/21 |
| merpati | 13/16 |
| rusa | 22/22 |
| ular | 25/27 |
| **Total** | **174/195 = 89%** |

Kelas `burung_air` paling sulit karena merupakan kelompok campuran (bebek, angsa-hutan, coot, egret, bittern) yang beberapa jenisnya mirip satu sama lain dan mirip angsa.

![Kurva akurasi dan loss fine-tune FT3](../training_curves.png)

*Gambar 1. Kurva akurasi dan loss latih fine-tune FT3 (8 epoch). Ini data latih in-sample, bukan kurva validasi; akurasi generalisasi utama tetap 89% holdout.*

![Recall validasi per kelas](../validasi_per_kelas.png)

*Gambar 2. Recall validasi holdout per kelas (174/195 = 89%). Garis biru putus-putus adalah rata-rata 89%; batang merah menandakan kelas di bawah 75% (burung_air 65%).*

Model biner pendukung (angsa vs bukan angsa) juga dibuat sebagai baseline dan mencapai akurasi validasi sekitar 88%.

### 5.2 Evaluasi foto kampus

Pada 78 foto kampus berlabel yang diuji dengan model akhir:

- **68 foto benar, 10 salah (87%).**
- 5 foto non-hewan (kolam kosong, papan nama, puyuh di luar daftar kelas) tidak dihitung.

Kelas yang paling kuat pada foto kampus: angsa 5/5, ayam + kalkun 13/13, iguana 1/1. Kelas yang masih lemah: `burung_air` 6/10 dan ular 2/4.

Setelah penambahan 200 foto bebek dan fine-tune (FT3), uji khusus 6 foto itik: 3 benar sebagai `burung_air`, 3 masih tertukar (2 ke angsa, 1 ke ayam). Fine-tune juga memperbaiki beberapa foto yang sebelumnya salah, misalnya `ular2` naik menjadi ular 90% dan sejumlah foto rusa menjadi rusa 99%, tanpa merusak kelas lain (regresi aman).

### 5.3 Bentuk kesalahan yang tersisa

1. **Foto terlalu jauh atau kamuflase.** Contoh: `ular.jpg` lama terbaca sebagai merak dengan keyakinan tinggi; model umum ImageNet saja membaca foto itu sebagai "dam/bendungan", menandakan objek memang tidak terlihat jelas. `rusa.jpg` lama juga menampilkan rusa yang sangat jauh. Ini batas visibilitas, bukan sekadar kurang data.
2. **Kemiripan halus antar jenis unggas air.** Bebek/itik dan angsa sama-sama unggas air; pada foto tertentu keduanya sulit dibedakan bahkan secara visual.
3. **Domain shift.** Data latih didominasi foto studio/Kaggle (latar bersih, objek dekat), sedangkan foto kampus diambil dengan HP di kondisi lapangan (latar ramai, jarak jauh, pencahayaan beragam). Perbedaan distribusi ini menurunkan akurasi di dunia nyata — masalah umum dalam computer vision.

---

## 6. Aplikasi Deploy

Model akhir dipakai lewat aplikasi web Flask (`wkwk/web_app.py`):

- Unggah JPG atau HEIC (HEIC dikonversi otomatis).
- Output: kelas, persentase keyakinan, probabilitas seluruh kelas, nama latin, habitat, dan cara berkembang biak.
- Habitat seluruhnya ditetapkan ke **Taman Unesa Lidah Wetan**.
- Nama latin yang dikoreksi dari sumber resmi kawasan: rusa `Rusa timorensis (Cervus timorensis)` dan merak `Pavo muticus` (merak hijau). `burung_air` memakai label kelompok `Aves (Anatidae/Rallidae/Ardeidae)` karena datanya memang gabungan beberapa famili.
- Pratinjau gambar dapat diklik untuk lightbox dan ditutup dengan tombol silang.

Menjalankan web:

```bash
cd /mnt/430356562D272084/new-era-git/data_science/wkwk
../.venv/bin/flask --app web_app run --host 0.0.0.0 --port 5000
```

Buka `http://127.0.0.1:5000`.

---

## 7. File Reproduksi

| File | Fungsi |
|---|---|
| `wkwk/train_satwa.py` | Pelatihan model multi-kelas (frozen + class weight + augmentasi + seed 42) |
| `wkwk/test_angsa.py` | Pelatihan model biner angsa vs bukan |
| `wkwk/web_app.py` | Aplikasi web Flask + info satwa + konversi HEIC |
| `wkwk/eval_kampus.py` | Evaluasi foto di `heic_jpg/` dan pembaruan CSV |
| `wkwk/TUTORIAL.md` | Penjelasan lengkap dari nol, tabel teknis, dan FAQ dosen |
| `hasil_eval_semua.csv` | Hasil evaluasi 78 foto kampus |
| `hasil_uji_kampus.csv` | Hasil uji per foto dari `eval_kampus.py` |
| `satwa7_model.h5` | Model akhir (FT3) |

---

## 8. Catatan Penting Soal Kejujuran Metrik (Disarankan Disampaikan ke Dosen)

Ada tiga angka dengan arti yang berbeda, dan tidak boleh disamakan:

1. **89% (174/195) — akurasi validasi holdout.** Pada tahap evaluasi, 195 foto ditahan dan tidak dipakai memperbarui bobot kepala. Ini angka generalisasi yang paling dapat dipertanggungjawabkan untuk pipeline dan arsitektur. Pengukuran ini dilakukan pada dataset 978 foto sebelum penambahan 200 foto bebek dan fine-tune akhir; model final memakai seluruh 1.178 foto.
2. **87% (68/78) — evaluasi foto kampus, bersifat in-sample.** Awalnya foto kampus adalah data uji murni. Atas saran dosen, sebagian besar foto kampus kemudian ikut ditambahkan ke data latih. Karena itu angka 87% adalah cek konsistensi pada data yang juga dipelajari model, **bukan** akurasi uji buta.
3. **97,6% — akurasi latih epoch terakhir fine-tune.** Ini angka in-sample pada batch latih (dengan augmentasi), dan tidak boleh dikutip sebagai akurasi uji.

**Konsekuensi metodologis:** karena foto kampus kini ikut training dan fine-tune akhir memakai seluruh data, saat ini belum ada test set kampus yang benar-benar terpisah untuk model final. Jika dosen menginginkan angka uji yang sepenuhnya bebas bias, langkah yang disarankan:

- Sisakan 15–20% foto kampus sebagai test set yang tidak pernah masuk training, atau ambil foto kampus baru yang tidak dipakai sama sekali, lalu jalankan `eval_kampus.py` pada data itu.
- Angka dari test set terpisah inilah yang paling tepat dikutip sebagai akurasi lapangan akhir.

Menunjukkan pemisahan ini justru memperlihatkan pemahaman yang benar tentang validasi model dan menghindari klaim akurasi yang terlalu optimistis.

---

## 9. Kesimpulan

Pipeline SatwaLens berjalan lengkap dari data hingga web demo. Transfer learning MobileNetV2 efektif untuk data kecil dan dapat dijalankan di CPU. Model mencapai akurasi validasi 89%, kuat pada kelas yang fotonya jelas, dan masih menghadapi kesalahan wajar pada foto jauh, kamuflase, serta kemiripan antar unggas air. Keterbatasan utama bukan hanya model, tetapi kualitas foto dan ketiadaan test set kampus yang sepenuhnya terpisah setelah foto kampus ikut dilatih.

---

## Glosarium Singkat

- **CNN (Convolutional Neural Network):** jenis jaringan saraf untuk gambar yang mengenali pola dari tepi, tekstur, hingga bentuk.
- **Transfer learning:** memakai model yang sudah dilatih pada data besar (ImageNet) lalu menyesuaikannya untuk tugas baru.
- **Epoch:** satu putaran pelatihan melewati seluruh data latih.
- **Batch:** kelompok kecil gambar yang diproses bersama (di sini 16).
- **Validasi:** data yang ditahan dari pelatihan untuk mengukur generalisasi.
- **Overfitting:** model hafal data latih tetapi lemah pada data baru; dikurangi dengan augmentasi, dropout, dan pembekuan backbone.
- **Class weight:** bobot lebih besar untuk kelas yang fotonya lebih sedikit agar tidak bias ke kelas mayoritas.
- **Fine-tuning:** membuka sebagian lapisan model pretrained dengan learning rate kecil untuk adaptasi lanjutan.
- **Domain shift:** perbedaan karakteristik data latih (foto studio) dan data uji lapangan (foto HP), yang menurunkan akurasi dunia nyata.
- **Softmax:** lapisan output yang mengubah nilai menjadi probabilitas per kelas.
