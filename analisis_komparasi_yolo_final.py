import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib.ticker as ticker

print("=" * 75)
print("🚀 GENERATING PLOTS & EXTRACTING TABLE DATA FOR THESIS")
print("=" * 75)

# 1. Konfigurasi Jalur Folder Eksperimen (Relative Path)
folder_base = os.path.join('runs', 'classify', 'runs_cls_experiment')

model_configs = {
    'YOLOv11 Nano': {
        'folder': os.path.join(folder_base, 'yolo11nano_compare'),
        'csv': os.path.join(folder_base, 'yolo11nano_compare', 'results.csv'),
    },
    'YOLOv11 Small': {
        'folder': os.path.join(folder_base, 'yolo11small_compare'),
        'csv': os.path.join(folder_base, 'yolo11small_compare', 'results.csv'),
    },
    'YOLOv11 Medium': {
        'folder': os.path.join(folder_base, 'yolo11medium_compare-3'),
        'csv': os.path.join(folder_base, 'yolo11medium_compare-3', 'results.csv'),
    }
}

# Penampung data untuk dicetak sebagai tabel di akhir eksekusi
data_tabel = []

# Proses pembuatan grafik dan ekstraksi data untuk masing-masing model
for nama_model, konfigurasi in model_configs.items():
    path_csv = konfigurasi['csv']
    path_folder = konfigurasi['folder']
    
    if os.path.exists(path_csv):
        try:
            print(f"\n⌛ Processing data and rendering plots for {nama_model}...")
            
            # --- FASE 1: EKSTRAKSI DATA CSV ---
            df = pd.read_csv(path_csv)
            df.columns = df.columns.str.strip()
            
            # Cari Epoch Terbaik (Best) berdasarkan Validation Accuracy Top-1
            idx_terbaik = df['metrics/accuracy_top1'].idxmax()
            baris_terbaik = df.loc[idx_terbaik]
            epoch_best = int(baris_terbaik['epoch'])
            akurasi_best = baris_terbaik['metrics/accuracy_top1']
            
            # --- FASE 2: EKSTRAKSI UKURAN FILE best.pt ---
            weight_path = os.path.join(path_folder, 'weights', 'best.pt')
            ukuran_mb_str = "[Tidak ditemukan]"
            if os.path.exists(weight_path):
                ukuran_mb = os.path.getsize(weight_path) / (1024 * 1024)
                ukuran_mb_str = f"{ukuran_mb:.2f} MB"
                
            # Simpan data ke memori untuk dicetak nanti
            data_tabel.append({
                'model': nama_model,
                'akurasi': f"{akurasi_best * 100:.2f}%",
                'ukuran': ukuran_mb_str
            })
            
            # --- FASE 3: PEMBUATAN GRAFIK ---
            fig_ind, ax_ind = plt.subplots(1, 2, figsize=(16, 7))
            
            # SUBPLOT 1 (KIRI): TRAIN vs VAL LOSS
            ax_ind[0].plot(df['epoch'], df['train/loss'], label='Train Loss', linewidth=2.5, color='#1f77b4', alpha=0.8)
            ax_ind[0].plot(df['epoch'], df['val/loss'], label='Val Loss', linewidth=2.5, color='#d62728')
            
            ax_ind[0].set_title('Training vs Validation Loss', fontsize=14, fontweight='bold', pad=10)
            ax_ind[0].set_xlabel('Epoch', fontsize=12)
            ax_ind[0].set_ylabel('Loss', fontsize=12)
            ax_ind[0].grid(True, linestyle='--', alpha=0.6)
            ax_ind[0].legend(loc='upper right', fontsize=11, framealpha=0.9)
            ax_ind[0].xaxis.set_major_locator(ticker.MultipleLocator(10))
            
            # SUBPLOT 2 (KANAN): TRAIN vs VAL ACCURACY
            train_acc_col = next((col for col in df.columns if 'train' in col.lower() and 'acc' in col.lower()), None)
            
            if train_acc_col:
                ax_ind[1].plot(df['epoch'], df[train_acc_col], label='Train Accuracy', linewidth=2.5, color='#1f77b4', alpha=0.8)
                ax_ind[1].set_title('Training vs Validation Accuracy', fontsize=14, fontweight='bold', pad=10)
            else:
                ax_ind[1].set_title('Validation Accuracy (Top-1)', fontsize=14, fontweight='bold', pad=10)
                
            ax_ind[1].plot(df['epoch'], df['metrics/accuracy_top1'], label='Val Accuracy', linewidth=2.5, color='#2ca02c')
            
            # Tandai titik terbaik pada plot akurasi
            ax_ind[1].scatter(epoch_best, akurasi_best, color='red', s=100, zorder=5, edgecolors='black')
            ax_ind[1].annotate(f"Best: {akurasi_best*100:.2f}% (Ep:{epoch_best})", 
                             (epoch_best, akurasi_best),
                             textcoords="offset points", 
                             xytext=(0, 15), 
                             ha='center', 
                             fontsize=11, 
                             fontweight='bold',
                             color='#d62728')
            
            ax_ind[1].set_xlabel('Epoch', fontsize=12)
            ax_ind[1].set_ylabel('Accuracy', fontsize=12)
            ax_ind[1].set_ylim(0.0, 1.05)
            ax_ind[1].grid(True, linestyle='--', alpha=0.6)
            ax_ind[1].legend(loc='lower right', fontsize=11, framealpha=0.9)
            ax_ind[1].xaxis.set_major_locator(ticker.MultipleLocator(10))
            
            # TEKS JUDUL UTAMA
            fig_ind.suptitle(f'Training Progress: {nama_model}', fontsize=18, fontweight='bold', color='black', y=0.98)
            fig_ind.tight_layout(rect=[0, 0.03, 1, 0.94])
            
            # Simpan grafik
            nama_file_individu = f'Training_Curve_{nama_model.replace("YOLOv11 ", "")}.png'
            fig_ind.savefig(nama_file_individu, dpi=300)
            plt.close(fig_ind)
            
            print(f"   ✅ Saved plot: '{nama_file_individu}'")
            
        except Exception as e:
            data_tabel.append({'model': nama_model, 'akurasi': 'Error', 'ukuran': 'Error'})
            print(f"⚠️ Warning: Failed to process {nama_model}. Error: {e}")
    else:
        data_tabel.append({'model': nama_model, 'akurasi': 'CSV tidak ditemukan', 'ukuran': '-'})
        print(f"❌ Error: CSV not found for {nama_model}")

# --- FASE 4: MENAMPILKAN TABEL KOMPARASI KE LAYAR CMD ---
print("\n" + "=" * 75)
print("📊 HASIL EKSTRAKSI DATA UNTUK TABEL BAB IV")
print("-" * 75)
print(f"{'VARIAN MODEL':<18} | {'AKURASI TOP-1 MAKSIMUM':<25} | {'UKURAN FILE best.pt':<20}")
print("-" * 75)
for data in data_tabel:
    print(f"{data['model']:<18} | {data['akurasi']:<25} | {data['ukuran']:<20}")
print("-" * 75)
print("🎯 Eksekusi selesai! Silakan salin teks tabel di atas.")