import os
import random
import shutil

# 1. Konfigurasi Direktori
# Sesuaikan 'dataset_mentah' dengan nama folder asal yang berisi 5 kategori Hugging Face
input_base_dir = "dataset_mentah"
output_base_dir = "dataset_yolo"

# Mengunci seed agar pengacakan data selalu konsisten jika dijalankan ulang
random.seed(42)

# 2. Pemetaan Kategori Mentah ke Kelas Final
pemetaan_kelas = {
    "vulgar": ["porn", "hentai", "sexy"],
    "nonvulgar": ["neutral", "drawings"],
}

# Membuat struktur folder output (train, val, test)
for split in ["train", "val", "test"]:
    for kelas in pemetaan_kelas.keys():
        os.makedirs(os.path.join(output_base_dir, split, kelas), exist_ok=True)

print("⚙️ Memulai proses pembersihan, penamaan ulang, dan split (70:15:15)...")

# 3. Eksekusi Pemrosesan per Kelas Target
for kelas_target, folder_asal_list in pemetaan_kelas.items():
    semua_file_kelas = []

    # Kumpulkan semua file gambar dari folder asal
    for folder_asal in folder_asal_list:
        path_folder = os.path.join(input_base_dir, folder_asal)
        if not os.path.exists(path_folder):
            continue

        file_gambar = [
            os.path.join(folder_asal, f)
            for f in os.listdir(path_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        semua_file_kelas.extend(file_gambar)

    total_file = len(semua_file_kelas)
    print(f"\nTotal gambar mentah untuk kelas '{kelas_target}': {total_file} file")

    # Acak urutan file agar merata
    random.shuffle(semua_file_kelas)

    # Hitung batas pemotongan indeks untuk rasio 70:15:15
    batas_train = int(0.70 * total_file)
    batas_val = int(0.85 * total_file)

    file_splits = {
        "train": semua_file_kelas[:batas_train],
        "val": semua_file_kelas[batas_train:batas_val],
        "test": semua_file_kelas[batas_val:],
    }

    # Penghitung urutan global untuk penamaan file per kelas (mulai dari 1)
    counter_nama = 1

    # 4. Penamaan Ulang dan Distribusi File
    for split_name, list_file in file_splits.items():
        folder_tujuan = os.path.join(output_base_dir, split_name, kelas_target)
        print(
            f" -> Menyalin {len(list_file)} file ke folder {split_name}/{kelas_target}..."
        )

        for rel_path in list_file:
            src_path = os.path.join(input_base_dir, rel_path)
            ekstensi = os.path.splitext(rel_path)[1].lower()

            # Bentuk nama baru yang seragam: vulgar_00001.jpg / nonvulgar_00001.jpg
            nama_file_baru = f"{kelas_target}_{counter_nama:05d}{ekstensi}"
            dst_path = os.path.join(folder_tujuan, nama_file_baru)

            # Salin file ke folder tujuan
            shutil.copy(src_path, dst_path)
            counter_nama += 1

print(
    "\n✨ Proses Split Selesai! Folder 'dataset_yolo' Anda sudah bersih dan siap dilatih."
)