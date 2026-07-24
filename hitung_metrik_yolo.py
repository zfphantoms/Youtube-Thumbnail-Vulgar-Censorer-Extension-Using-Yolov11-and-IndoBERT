from ultralytics import YOLO
import os

def hitung_metrik():
    print("="*70)
    print("📊 EKSTRAKSI PRECISION, RECALL, & F1-SCORE YOLOv11 LOKAL")
    print("="*70)

    # Pastikan menggunakan dataset awal (bukan finetune) untuk komparasi awal
    dataset_path = os.path.abspath('dataset_yolo')

    # Jalur menuju model dari eksperimen pertama (sebelum finetune)
    folder_base = os.path.join('runs', 'classify', 'runs_cls_experiment')
    models = {
        'YOLOv11 Nano': os.path.join(folder_base, 'yolo11nano_compare', 'weights', 'best.pt'),
        'YOLOv11 Small': os.path.join(folder_base, 'yolo11small_compare', 'weights', 'best.pt'),
        'YOLOv11 Medium': os.path.join(folder_base, 'yolo11medium_compare-3', 'weights', 'best.pt')
    }

    for nama_model, path_model in models.items():
        if os.path.exists(path_model):
            print(f"\n⏳ Mengevaluasi {nama_model} pada data Test...")
            model = YOLO(path_model)
            
            # PERBAIKAN: Tambahkan parameter workers=0 agar aman di Windows
            metrics = model.val(data=dataset_path, split='test', imgsz=640, batch=16, device='cuda:0', workers=0, verbose=False)
            
            # Mengambil data mentah dari Confusion Matrix YOLO
            cm = metrics.confusion_matrix.matrix
            
            # YOLO membaca kelas sesuai urutan abjad folder: 0 = nonvulgar, 1 = vulgar
            tp = cm[1, 1]
            fp = cm[0, 1]
            fn = cm[1, 0]
            
            # Rumus Matematika Metrik Evaluasi
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"✅ {nama_model} Metrics:")
            print(f"   ├── Precision : {precision * 100:.2f}%")
            print(f"   ├── Recall    : {recall * 100:.2f}%")
            print(f"   └── F1-Score  : {f1_score * 100:.2f}%")
            
        else:
            print(f"\n❌ {nama_model} tidak ditemukan di {path_model}")

    print("\n" + "="*70)
    print("🎯 Silakan salin angka di atas untuk tabel Bab IV Skripsi Anda!")
    print("="*70)

# PERBAIKAN: Blok pengaman wajib untuk multiprocessing Windows
if __name__ == '__main__':
    hitung_metrik()