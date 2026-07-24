# YouTube Content Censorer - Project Summary

## Apa yang sudah dibuat?

Sistem **Chrome Extension + Local Backend** untuk otomatis blur konten vulgar (gambar + teks) di YouTube.

---

## Struktur Folder

```
youtube_censorer_extension/
│
├── backend/
│   ├── app.py                    ← Flask server (inference)
│   ├── requirements.txt          ← Dependencies
│   ├── test_api.py              ← Script test API
│   └── start_backend.bat        ← Quick start (Windows)
│
├── extension/
│   ├── manifest.json            ← Chrome extension config
│   ├── content.js               ← YouTube detector & blurrer
│   ├── background.js            ← Service worker
│   ├── popup.html               ← Popup UI
│   ├── popup.js                 ← Popup logic
│   └── styles.css               ← Styling
│
├── README.md                    ← Full documentation
├── QUICK_START.md               ← Quick setup guide
└── PROJECT_SUMMARY.md           ← File ini
```

---

## Components Explained

### 1. Backend (Flask Server)
**File: `backend/app.py`**

Fungsi:
- Load YOLO11 model (untuk klasifikasi gambar)
- Load IndoBERT Large P2 (untuk klasifikasi teks)
- Serve 4 API endpoints:
  - `/health` → cek status backend & model
  - `/classify-image` → klasifikasi gambar
  - `/classify-text` → klasifikasi teks
  - `/classify` → klasifikasi keduanya (combined)

Cara kerja:
1. Extension mengirim request JSON ke `http://localhost:5000`
2. Backend melakukan inference dengan 2 model
3. Return hasil klasifikasi (label + confidence)

**Dependencies:**
- Flask, Flask-CORS (web framework)
- torch, transformers (untuk model)
- Ultralytics (untuk YOLO)
- Pillow, numpy (image processing)

---

### 2. Chrome Extension
**File: `extension/manifest.json` + `extension/content.js` + etc**

Fungsi:
- Detect halaman YouTube
- Find all thumbnail images & video titles
- Convert image ke base64
- Send ke backend untuk klasifikasi
- Blur hasil yang terdeteksi vulgar

Key files:

**manifest.json**
- Deklarasi extension metadata
- Permissions (YouTube, localhost:5000)
- Content script config

**content.js** (main logic)
- Scan halaman untuk video cards
- Extract thumbnail + title
- Kirim ke backend
- Apply blur CSS jika vulgar
- MutationObserver untuk dynamic content (infinite scroll)

**popup.html/popup.js**
- UI untuk on/off extension
- Status backend (online/offline)
- Toggle di Chrome toolbar

**background.js**
- Service worker
- Handle storage & messaging

---

## Flow Diagram

```
User Opens YouTube
        ↓
Content Script Detects Video Cards
        ↓
Extract Thumbnail Image & Title Text
        ↓
        ├─→ Convert image to base64
        └─→ Get title text
        ↓
Send to Backend API (POST requests)
        ↓
Backend (Flask):
├─→ Image → YOLO11 → [vulgar/non_vulgar + confidence]
└─→ Text → IndoBERT → [vulgar/non_vulgar + confidence]
        ↓
Return Results to Extension
        ↓
Extension Check Results:
├─→ If image == vulgar OR text == vulgar
│   └─→ Apply CSS blur: filter: blur(10px)
└─→ If both non_vulgar
    └─→ Do nothing
        ↓
YouTube Page Shows Blurred Content
```

---

## How to Use

### Quick Start (3 steps)

**Step 1: Start Backend**
```powershell
cd "D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\backend"
python app.py
```

**Step 2: Load Extension**
- Chrome → chrome://extensions/
- Developer mode ON
- Load unpacked → select `extension/` folder

**Step 3: Test**
- Open YouTube
- Scroll
- See blurred vulgar content

---

## API Endpoints Reference

### `/health` (GET)
Check if backend is alive and models are loaded.

```bash
curl http://localhost:5000/health
```

Response:
```json
{
  "status": "ok",
  "yolo_loaded": true,
  "indobert_loaded": true,
  "device": "cuda"
}
```

---

### `/classify-image` (POST)
Classify image (thumbnail).

```bash
curl -X POST http://localhost:5000/classify-image \
  -H "Content-Type: application/json" \
  -d '{"image": "..."}'
```

Response:
```json
{
  "label": "vulgar",
  "confidence": 0.95,
  "error": null
}
```

---

### `/classify-text` (POST)
Classify text (title).

```bash
curl -X POST http://localhost:5000/classify-text \
  -H "Content-Type: application/json" \
  -d '{"text": "contoh teks"}'
```

Response:
```json
{
  "label": "non_vulgar",
  "confidence": 0.88,
  "error": null
}
```

---

### `/classify` (POST)
Classify both image and text together.

```bash
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"image": "...", "text": "..."}'
```

Response:
```json
{
  "image": {"label": "non_vulgar", "confidence": 0.92, "error": null},
  "text": {"label": "vulgar", "confidence": 0.88, "error": null},
  "is_vulgar": true,
  "reason": "text"
}
```

---

## Configuration & Customization

### Change Model Paths
Edit `backend/app.py`:
```python
YOLO_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "Model Gambar (YoloV11)" / "best.pt"
INDOBERT_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "Model Text (IndoBERT)"
```

### Change Backend Port
Edit `backend/app.py` (at bottom):
```python
app.run(host="127.0.0.1", port=5000, debug=False)
```

And update extension `popup.js` + `content.js`:
```javascript
const API_BASE = "http://localhost:5000";  // ← change port here
```

### Change Blur Intensity
Edit `extension/content.js`:
```javascript
const BLUR_STYLE = "filter: blur(10px); pointer-events: none;";  // ← change blur value
```

### Confidence Threshold
Edit `backend/app.py` atau `extension/content.js` untuk set threshold kapan dianggap vulgar.

---

## Troubleshooting

### Backend tidak connect
- Pastikan backend running: `python app.py`
- Cek firewall: pastikan port 5000 open
- Check logs di terminal backend

### Model tidak load
- Verify path di `app.py`
- Pastikan file exist: `best.pt` dan model IndoBERT
- Check: `ls models/`

### Blur tidak bekerja
- Refresh YouTube (Ctrl+R)
- Check console (F12)
- Toggle extension off/on

### Performance lambat
- Use GPU: pastikan CUDA installed
- Reduce image resolution
- Adjust inference settings

---

## Testing

### Manual API Test
```bash
cd backend
python test_api.py
```

Ini akan test semua endpoints dengan contoh data.

---

## Deployment Notes

### For Local Use Only (Currently)
- Backend berjalan di `localhost:5000` (local machine only)
- Extension only works on same machine
- Perfect untuk personal use / skripsi demo

### For Remote Deployment (Future)
- Deploy backend ke cloud (AWS, GCP, Heroku, etc)
- Update API_BASE di extension
- Handle authentication/authorization
- Consider privacy implications

---

## Known Limitations

1. **Only YouTube** - bisa diperluas ke site lain
2. **Depends on backend running** - perlu terminal terpisah
3. **Model accuracy** - masih bisa ada false positive/negative
4. **Performance** - inference butuh waktu (1-5 detik per item)
5. **GPU optional** - CPU lebih lambat tapi bisa jalan

---

## Next Steps / Improvements

- [ ] Add configurable threshold
- [ ] Add whitelist/blacklist
- [ ] Support more sites (Instagram, TikTok, etc)
- [ ] Auto-start backend
- [ ] Cloud backend option
- [ ] Statistics dashboard
- [ ] Better error handling
- [ ] Caching untuk gambar sama

---

## Files Checklist

```
✓ backend/app.py           - Main Flask server
✓ backend/requirements.txt  - Dependencies
✓ backend/test_api.py      - Test script
✓ backend/start_backend.bat - Windows batch file
✓ extension/manifest.json  - Extension config
✓ extension/content.js     - Main logic
✓ extension/background.js  - Service worker
✓ extension/popup.html     - UI
✓ extension/popup.js       - Popup logic
✓ extension/styles.css     - Styling
✓ README.md               - Full docs
✓ QUICK_START.md          - Quick guide
✓ PROJECT_SUMMARY.md      - This file
```

---

## Support

Jika ada error/issue:
1. Check console (F12 → Console)
2. Check backend logs (terminal)
3. Read README.md section "Troubleshooting"
4. Test API manually dengan `test_api.py`

---

**Project**: YouTube Content Censorer  
**Created**: 2026  
**Status**: Ready to Deploy  
**Privacy**: Local Processing ✓  

Enjoy! 🚀
