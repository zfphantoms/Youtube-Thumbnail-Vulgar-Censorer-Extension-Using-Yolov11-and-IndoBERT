import os
import shutil

print("="*65)
print("🧹 PEMBERSIH DATASET: HANYA SISAKAN .JPG & HAPUS CACHE")
print("="*65)

dataset_path = 'dataset_finetune'
kelas_resmi = ['vulgar', 'nonvulgar']
folder_splits = ['train', 'val']

# 1. Menghapus file rekaman memori YOLO (.cache) agar YOLO membaca ulang dari nol
for cache_file in ['train.cache', 'val.cache', 'test.cache']:
    cache_path = os.path.join(dataset_path, cache_file)
    if os.path.exists(cache_path):
        os.remove(cache_path)
        print(f"🗑️ Menghapus file cache usang : {cache_file}")

# 2. Menyisir folder train dan val
for split in folder_splits:
    split_path = os.path.join(dataset_path, split)
    
    if os.path.exists(split_path):
        # A. Mengecek item di dalam train/ dan val/
        for item in os.listdir(split_path):
            item_path = os.path.join(split_path, item)
            
            # Jika itu folder siluman (selain vulgar/nonvulgar), HAPUS!
            if os.path.isdir(item_path) and item.lower() not in kelas_resmi:
                print(f"🗑️ Menghapus folder ilegal : {item_path}")
                shutil.rmtree(item_path)
                
            # B. Masuk ke dalam folder kelas resmi (vulgar/nonvulgar)
            elif os.path.isdir(item_path) and item.lower() in kelas_resmi:
                for sub_item in os.listdir(item_path):
                    sub_item_path = os.path.join(item_path, sub_item)
                    
                    # B1. Jika ada folder di dalam folder kelas (misal '_backup'), HAPUS!
                    if os.path.isdir(sub_item_path):
                        print(f"🗑️ Menghapus folder nyasar  : {sub_item_path}")
                        shutil.rmtree(sub_item_path)
                    
                    # B2. Jika ada file SELAIN .jpg (termasuk .png), HAPUS!
                    elif os.path.isfile(sub_item_path):
                        if not sub_item.lower().endswith('.jpg'):
                            print(f"🗑️ Menghapus file non-.jpg : {sub_item_path}")
                            os.remove(sub_item_path)

print("\n" + "="*65)
print("✅ Dataset sekarang 100% SUCI!")
print("✅ File .cache hilang, folder _backup musnah, tersisa hanya gambar .jpg.")
print("🚀 Silakan jalankan ulang: python finetune_yolo.py")
print("="*65)