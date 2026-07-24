# YouTube Content Censorer (Chrome Extension)

Automatically blur vulgar content (images and titles) on YouTube using AI models (YOLO11 + IndoBERT).

## Architecture

- **Backend**: Flask API server (Python) yang melakukan inference dengan 2 model:
  - **YOLO11** untuk klasifikasi gambar thumbnail
  - **IndoBERT (Large-p2)** untuk klasifikasi judul teks
  
- **Frontend**: Chrome Extension yang:
  - Deteksi thumbnail dan judul video di YouTube
  - Kirim ke backend untuk klasifikasi
  - Blur hasil yang terdeteksi vulgar

## Prerequisites

- Python 3.9+
- Chrome browser (atau Chromium-based)
- CUDA GPU (optional, recommended for faster inference)

## Setup

### 1. Backend Setup

#### 1.1 Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

#### 1.2 Verify model paths

Edit `backend/app.py`, pastikan model paths sesuai:
```python
MODEL_DIR = Path(__file__).parent.parent.parent / "models"
YOLO_MODEL_PATH = MODEL_DIR / "Model Gambar (YoloV11)" / "best.pt"
INDOBERT_MODEL_PATH = MODEL_DIR / "Model Text (IndoBERT)"
```

Pastikan folder struktur:
```
models/
├── Model Gambar (YoloV11)/
│   └── best.pt              (YOLO model)
└── Model Text (IndoBERT)/
    ├── config.json
    ├── pytorch_model.bin    (or model.safetensors)
    ├── tokenizer.json
    └── ...
```

#### 1.3 Run backend server
```bash
python app.py
```

Server akan berjalan di `http://localhost:5000`

Cek status:
```bash
curl http://localhost:5000/health
```

Contoh output:
```json
{
  "status": "ok",
  "yolo_loaded": true,
  "indobert_loaded": true,
  "device": "cuda"
}
```

### 2. Chrome Extension Setup

#### 2.1 Open Extension Management
1. Buka Chrome → hamburger menu (⋮) → More tools → Extensions
   - atau buka: `chrome://extensions/`

#### 2.2 Enable Developer Mode
Klik tombol **Developer mode** di kanan atas.

#### 2.3 Load Extension
1. Klik tombol **"Load unpacked"**
2. Pilih folder: `youtube_censorer_extension/extension/`

Extension akan muncul di daftar.

#### 2.4 Verify Installation
- Cek icon extension di toolbar (sudah ada icon 🔞)
- Klik untuk membuka popup (seharusnya menunjukkan backend status)

### 3. Test

#### 3.1 Make sure backend running
```bash
# Terminal 1
cd backend
python app.py
# Should see: "Starting YouTube Content Censorer Backend on http://localhost:5000"
```

#### 3.2 Open YouTube
1. Buka https://www.youtube.com
2. Scroll ke video list
3. Lihat jika ada thumbnail/judul yang ter-blur
4. Check console (F12 → Console) untuk debug logs

#### 3.3 Test API endpoints (optional)
```bash
# Test image classification
curl -X POST http://localhost:5000/classify-image \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64-image>"}'

# Test text classification
curl -X POST http://localhost:5000/classify-text \
  -H "Content-Type: application/json" \
  -d '{"text": "contoh teks vulgar"}'

# Test both
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64-image>", "text": "judul video"}'
```

## API Endpoints

### `/health` (GET)
Cek status backend dan model.

**Response:**
```json
{
  "status": "ok",
  "yolo_loaded": true,
  "indobert_loaded": true,
  "device": "cuda" or "cpu"
}
```

---

### `/classify-image` (POST)
Klasifikasi gambar.

**Request:**
```json
{
  "image": "<base64-encoded-image>"
}
```

**Response:**
```json
{
  "label": "vulgar" or "non_vulgar",
  "confidence": 0.95,
  "error": null
}
```

---

### `/classify-text` (POST)
Klasifikasi teks/judul.

**Request:**
```json
{
  "text": "contoh teks untuk dianalisis"
}
```

**Response:**
```json
{
  "label": "vulgar" or "non_vulgar",
  "confidence": 0.87,
  "error": null
}
```

---

### `/classify` (POST)
Klasifikasi keduanya (combined).

**Request:**
```json
{
  "image": "<base64-encoded-image>",
  "text": "judul video"
}
```

**Response:**
```json
{
  "image": {
    "label": "non_vulgar",
    "confidence": 0.92,
    "error": null
  },
  "text": {
    "label": "vulgar",
    "confidence": 0.88,
    "error": null
  },
  "is_vulgar": true,
  "reason": "text"  // or "image", "both", "none"
}
```

## Troubleshooting

### Backend tidak bisa connect
- Pastikan backend server running di `http://localhost:5000`
- Cek firewall
- Buka console extension (F12) untuk error messages

### Model tidak ter-load
- Verifikasi path model di `app.py`
- Pastikan `best.pt` dan file IndoBERT ada di tempat yang benar
- Cek log terminal backend untuk error message

### Blur tidak bekerja di YouTube
- Refresh halaman YouTube (Ctrl+R)
- Cek console (F12 → Console) untuk error
- Pastikan extension enabled di popup

### Performance lambat
- Kurangi resolusi input di preprocessing
- Gunakan GPU (CUDA)
- Adjust batch inference jika perlu

## Extension Controls

### Popup Menu
Klik icon extension untuk:
- **Toggle** extension on/off
- Lihat status backend
- Info tentang models

### Disable Extension Temporarily
- Uncheck di popup, atau
- Disable di `chrome://extensions/`

## Models Used

- **Image Classification**: YOLOv11 Nano (classification mode)
  - Input size: 224x224
  - Classes: vulgar, non_vulgar
  - Model: `best.pt`

- **Text Classification**: IndoBERT Large P2
  - Max length: 50 tokens
  - Classes: vulgar (1), non_vulgar (0)
  - Model: `model.safetensors` (or `pytorch_model.bin`)

## Privacy

- **Local Processing**: Semua inference dilakukan secara lokal di komputer Anda
- **No Cloud Upload**: Gambar dan teks tidak dikirim ke server eksternal
- **No Tracking**: Extension tidak tracking user behavior

## Limitations

- Hanya bekerja di YouTube (bisa diperluas ke website lain)
- Bergantung pada akurasi model (false positive/negative masih mungkin)
- Membutuhkan backend server running (local atau remote)

## Future Improvements

- [ ] Support lebih banyak website (Instagram, TikTok, etc)
- [ ] Configurable threshold probabilitas
- [ ] Whitelist/blacklist domains
- [ ] Logging & statistics dashboard
- [ ] Auto-start backend service
- [ ] Cloud deployment option

## License

SKRIPSI - Personal Use Only

---

**Author**: Adam 22 (Skripsi Deteksi Konten Vulgar)  
**Date**: 2026
