from ultralytics import YOLO
import os
import torch

def jalankan_finetuning():
    print("="*65)
    print("🚀 SISTEM AUTOMATISASI FINE-TUNING YOLOv11 (ANTI-OOM)")
    print("="*65)

    dataset_finetune = os.path.abspath('dataset_finetune')
    folder_eksperimen_lama = os.path.join('runs', 'classify', 'runs_cls_experiment')
    
    # Konfigurasi Jalur Model Lama
    model_configs = {
        'YOLOv11 Nano': os.path.join(folder_eksperimen_lama, 'yolo11nano_compare', 'weights', 'best.pt'),
        'YOLOv11 Small': os.path.join(folder_eksperimen_lama, 'yolo11small_compare', 'weights', 'best.pt'),
        'YOLOv11 Medium': os.path.join(folder_eksperimen_lama, 'yolo11medium_compare-3', 'weights', 'best.pt')
    }

    # KONFIGURASI PORSI MAKAN (BATCH SIZE) BERDASARKAN UKURAN MODEL
    # Ini akan menyelamatkan VRAM 4GB dari kehancuran
    batch_sizes = {
        'YOLOv11 Nano': 64,  # Model kecil, VRAM aman
        'YOLOv11 Small': 32,  # Model sedang, kurangi porsi agar di bawah 4GB
        'YOLOv11 Medium': 16  # Model raksasa, suapi sedikit-sedikit
    }

    for nama_model, jalur_bobot in model_configs.items():
        if os.path.exists(jalur_bobot):
            print(f"\n⏳ [MEMULAI] Memuat bobot awal {nama_model}...")
            
            model = YOLO(jalur_bobot)
            nama_output = f"{nama_model.replace(' ', '_').lower()}_finetuned_final"
            porsi_batch = batch_sizes[nama_model]
            
            print(f"⚡ Melatih {nama_model} (Batch Size diatur ke: {porsi_batch})...")
            
            model.train(
                data=dataset_finetune,
                epochs=50,              # Cukup banyak untuk hafal
                imgsz=640,
                batch=porsi_batch,       # Menerapkan perlindungan VRAM
                device='cuda:0',
                workers=0,
                project='runs/classify/finetune_experiment',
                name=nama_output,
                pretrained=True,
                
                # === STRATEGI FINETUNING YANG BENAR ===
                # LR RENDAH agar tidak merusak bobot pretrained!
                lr0=0.002,               # LR rendah & aman untuk finetune
                lrf=0.1,                 # LR akhir = 0.002 * 0.1 = 0.0002
                cos_lr=True,             # Cosine annealing turun halus
                warmup_epochs=3,         # Warmup standar
                
                # === FREEZE BACKBONE ===
                # Kunci layer awal (fitur umum), latih layer akhir (klasifikasi) saja
                freeze=10,               # Freeze 10 layer pertama backbone
                
                # === OPTIMIZER STABIL UNTUK FINETUNE ===
                optimizer='AdamW',       # AdamW lebih stabil dari SGD untuk finetune
                weight_decay=0.0005,     # Regularisasi standar
                dropout=0.0,             # Dropout mati biar hafal data finetune
                
                # === AUGMENTASI MINIMAL ===
                # Sedikit augmentasi untuk bantu generalisasi, tapi tidak berlebihan
                hsv_h=0.005,             # Variasi warna sangat kecil
                hsv_s=0.1,              # Sedikit variasi saturasi
                hsv_v=0.1,              # Sedikit variasi brightness
                degrees=0.0,            # Jangan rotasi
                translate=0.05,          # Geser sedikit saja
                scale=0.1,              # Zoom sedikit saja
                shear=0.0,              # Jangan miring
                perspective=0.0,        # Jangan perspektif
                flipud=0.0,             # Jangan flip vertikal
                fliplr=0.3,             # Flip horizontal boleh (thumbnail bisa mirror)
                erasing=0.0,            # Jangan random erase
                
                # === KONTROL TRAINING ===
                patience=0,              # Matikan early stopping, paksa 50 epoch penuh
            )
            
            print(f"✅ [SELESAI] {nama_model} berhasil disimpan!")
            
            # Bilas tuntas VRAM setiap ganti model
            del model
            torch.cuda.empty_cache()
            
        else:
            print(f"❌ ERROR: Bobot awal untuk {nama_model} tidak ditemukan!")

    print("\n" + "="*65)
    print("🎯 SELURUH PROSES FINE-TUNING TELAH SELESAI!")
    print("="*65)

if __name__ == '__main__':
    jalankan_finetuning()