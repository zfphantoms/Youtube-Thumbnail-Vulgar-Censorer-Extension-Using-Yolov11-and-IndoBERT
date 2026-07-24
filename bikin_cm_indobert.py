import json
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Jalur relatif menuju file json hasil training IndoBERT
path_json = os.path.join('models', 'Model Text (IndoBERT)','test_metrics.json')

if os.path.exists(path_json):
    # Membaca data dari file JSON
    with open(path_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Mengambil matriks dan dikonversi ke Numpy Array
    cm_data = np.array(data['confusion_matrix'])
    
    # Pengaturan nama label kelas pada sumbu grafik
    class_names = ['Non-Vulgar', 'Vulgar']
    
    # Inisialisasi kanvas heatmap
    plt.figure(figsize=(7, 6))
    sns.set_theme(style='white')
    
    # Plot heatmap menggunakan seaborn
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 14, "weight": "bold"})
    
    # Label teks bahasa Inggris sesuai standar penulisan skripsi
    plt.title('Confusion Matrix: IndoBERT Large-p2', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel('True Label', fontsize=12, fontweight='bold', labelpad=10)
    
    plt.tight_layout()
    
    # Menyimpan output gambar dalam resolusi tinggi 300 DPI
    output_name = 'Confusion_Matrix_IndoBERT_Final.png'
    plt.savefig(output_name, dpi=300)
    print(f"✅ Grafik Confusion Matrix berhasil dibuat: '{output_name}'")
    plt.show()
else:
    print(f"❌ File tidak ditemukan di jalur: {path_json}")
    print("Pastikan nama folder seed sudah sesuai dengan log running sebelumnya.")