# Panduan Menjalankan Training IndoBERT di Google Colab (GPU T4)

Guna mempercepat training IndoBERT-large yang sangat berat di laptop, Anda dapat memanfaatkan GPU T4 gratis di Google Colab. Dengan GPU T4 (16GB VRAM & Tensor Cores), training satu epoch yang tadinya memakan waktu **28 menit** di laptop akan selesai dalam waktu **15-30 detik saja**!

Berikut adalah langkah-langkah mudah untuk menjalankannya di Google Colab:

---

## Langkah 1: Siapkan File yang Diperlukan
Unggah file-file berikut ke Google Drive Anda (misal buat folder baru bernama `Skripsi_IndoBERT`):
1. File dataset teks: `dataset_text/data_text.csv`
2. Script tuning: `hyperparameter_tuning_indobert.py`
3. Script training utama: `train_indobert_text.py`

---

## Langkah 2: Buat Notebook Baru di Google Colab
1. Buka [Google Colab](https://colab.research.google.com/).
2. Buat Notebook baru.
3. Ubah runtime ke GPU:
   * Klik menu **Runtime** -> **Change runtime type**.
   * Pilih **T4 GPU** pada pilihan *Hardware accelerator*.
   * Klik **Save**.

---

## Langkah 3: Tulis dan Jalankan Perintah di Cell Colab

### 1. Hubungkan (Mount) Google Colab ke Google Drive Anda
Jalankan kode berikut di cell pertama untuk mengakses file di Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```
*Ikuti petunjuk di layar untuk memberikan izin akses.*

### 2. Pindah ke Folder Tempat File Disimpan
Ganti `/content/drive/MyDrive/Skripsi_IndoBERT` dengan nama folder yang Anda buat di Google Drive:
```python
%cd /content/drive/MyDrive/Skripsi_IndoBERT
```

### 3. Install Library yang Dibutuhkan
Jalankan perintah ini untuk menginstal dependensi Hugging Face di lingkungan Colab:
```bash
!pip install -q transformers[torch] datasets scikit-learn matplotlib pandas
```

### 4. Jalankan Hyperparameter Tuning
Jalankan script tuning di Google Colab. Karena GPU T4 memiliki 16GB VRAM, Anda bisa menaikkan batch size fisik (`--physical_batch_size` atau langsung menggunakan konfigurasi default tanpa takut OOM):
```bash
!python hyperparameter_tuning_indobert.py --csv data_text.csv
```
*Hasil tuning berupa metrics JSON, tabel perbandingan, dan model terbaik akan langsung tersimpan di folder Google Drive Anda secara otomatis.*

### 5. Jalankan Training Tunggal (Opsional)
Jika Anda ingin melatih model tunggal dengan hyperparameter terbaik (misal batch size 16 dan learning rate 2e-5):
```bash
!python train_indobert_text.py --csv data_text.csv --batch 16 --lr 2e-5 --epochs 20 --patience 7
```

---

## Tips Tambahan untuk Google Colab (GPU T4)
* **Waktu Eksekusi**: Tuning yang membutuhkan waktu total ~60 jam di laptop Anda akan selesai dalam waktu **~1,5 jam** saja di Google Colab T4.
* **Mencegah Colab Terputus (Disconnect)**: Jika ditinggal lama, Google Colab kadang terputus. Anda bisa membuka Developer Console di browser (tekan `Ctrl+Shift+I` atau `F12`), masuk ke tab **Console**, dan tempel kode berikut untuk mencegah disconnect otomatis:
  ```javascript
  function ClickConnect(){
    console.log("Klik tombol Connect");
    document.querySelector("colab-connect-button").click()
  }
  setInterval(ClickConnect, 60000)
  ```
