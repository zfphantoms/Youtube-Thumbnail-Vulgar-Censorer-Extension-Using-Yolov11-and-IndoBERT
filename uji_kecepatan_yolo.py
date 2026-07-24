from ultralytics import YOLO
import os
import torch

def jalankan_pengujian():
    print("="*65)
    print("🚀 SISTEM UJI KECEPATAN INFERENSI YOLOv11 (LOKAL)")
    print("="*65)

    # 1. Cek Ketersediaan GPU Lokal
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    nama_device = torch.cuda.get_device_name(0) if device == 'cuda:0' else 'CPU'
    print(f"🖥️ Perangkat Komputasi Aktif : {nama_device}\n")

    # 2. Definisikan Jalur Dataset
    dataset_path = os.path.abspath('dataset_yolo')

    # 3. Definisikan Jalur File Model
    folder_base = os.path.join('runs', 'classify', 'runs_cls_experiment')
    models = {
        'YOLOv11 Nano': os.path.join(folder_base, 'yolo11nano_compare', 'weights', 'best.pt'),
        'YOLOv11 Small': os.path.join(folder_base, 'yolo11small_compare', 'weights', 'best.pt'),
        'YOLOv11 Medium': os.path.join(folder_base, 'yolo11medium_compare-3', 'weights', 'best.pt')
    }

    hasil_kecepatan = []

    # 4. Eksekusi Pengujian Bergilir
    for nama_model, path_model in models.items():
        if os.path.exists(path_model):
            print(f"⏳ Memuat model {nama_model} ke VRAM...")
            model = YOLO(path_model)
            
            print(f"⚡ Menjalankan inferensi pada folder 'test' ({nama_model})...")
            
            # PERBAIKAN: Menambahkan workers=0 agar aman di Windows
            metrics = model.val(data=dataset_path, split='test', imgsz=640, batch=16, device=device, workers=0, verbose=False)
            
            # Mengambil nilai inferensi murni dalam milidetik (ms)
            inference_time = metrics.speed['inference']
            print(f"✅ {nama_model} selesai! Kecepatan: {inference_time:.2f} ms / gambar\n")
            
            hasil_kecepatan.append({
                'Model': nama_model,
                'Kecepatan': f"{inference_time:.2f} ms"
            })
            
            # Bersihkan VRAM GPU sebelum memuat model selanjutnya
            del model
            torch.cuda.empty_cache() 
            
        else:
            print(f"❌ File tidak ditemukan: {path_model}\n")
            hasil_kecepatan.append({
                'Model': nama_model,
                'Kecepatan': "Error: File Hilang"
            })

    # 5. Cetak Hasil Akhir ke Konsol
    print("="*65)
    print(f"📊 TABEL FINAL KECEPATAN INFERENSI (GPU: {nama_device})")
    print("-" * 65)
    print(f"{'VARIAN MODEL':<18} | {'WAKTU INFERENSI PER GAMBAR':<30}")
    print("-" * 65)
    for hasil in hasil_kecepatan:
        print(f"{hasil['Model']:<18} | {hasil['Kecepatan']:<30}")
    print("="*65)
    print("🎯 Silakan salin angka ms di atas untuk melengkapi Tabel Bab IV Anda!")


# PERBAIKAN UTAMA: Blok pengaman wajib untuk multiprocessing di Windows
if __name__ == '__main__':
    jalankan_pengujian()