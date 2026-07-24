# Quick Start Guide - YouTube Content Censorer

## Prerequisites Check
- ✓ Python 3.9+ installed
- ✓ Chrome browser installed
- ✓ Models available di `models/` folder

## Step-by-Step Setup

### Step 1: Install Backend Dependencies
```powershell
cd "D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\backend"
pip install -r requirements.txt
```

### Step 2: Run Backend Server

**Option A (Recommended):**
```powershell
# Activate venv terlebih dahulu
cd "D:\SKRIPSI ORANG\Adam 22"
.\yolo_env\Scripts\Activate.ps1

# Go to backend folder
cd .\youtube_censorer_extension\backend

# Run server
python app.py
```

**Option B (Quick - double-click):**
- Navigate ke `youtube_censorer_extension\backend\`
- Double-click `start_backend.bat`

**Expected output:**
```
...
Loading YOLO model from: ...
✓ YOLO model loaded
Loading IndoBERT model from: ...
✓ IndoBERT model loaded
Starting YouTube Censorer Backend on http://localhost:5000
```

### Step 3: Load Extension di Chrome

1. **Buka Chrome**, tekan `Ctrl+Shift+Escape` → pilih "Open Extensions page"
   - Atau: hamburger menu (⋮) → More tools → Extensions
   - Atau paste di address bar: `chrome://extensions/`

2. **Enable "Developer mode"** (toggle di kanan atas)

3. **Click "Load unpacked"** button

4. **Navigate to**: `D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\extension\`

5. **Select folder** (jangan masuk ke subfolder, pilih `extension` folder)

### Step 4: Verify Extension Loaded

- Cek toolbar Chrome → icon 🔞 muncul
- Click icon → popup terbuka
- Seharusnya terlihat: "✓ Backend Online"

### Step 5: Test di YouTube

1. Buka https://www.youtube.com
2. Scroll ke beranda/search results
3. Lihat jika ada thumbnail yang ter-blur
4. Lihat jika ada judul video yang ter-blur

**Debug:**
- Tekan `F12` → Console tab
- Lihat logs (misal: "Censoring image (vulgar)")

---

## If Something Goes Wrong

### Error: "Backend Offline"
- Cek apakah backend server masih running
- Cek terminal backend untuk error messages
- Pastikan port 5000 tidak dipakai service lain

### Error: "YOLO model not loaded" atau "IndoBERT model not loaded"
- Cek path model di `backend/app.py`
- Pastikan folder struktur benar:
  ```
  models/
  ├── Model Gambar (YoloV11)/
  │   └── best.pt
  └── Model Text (IndoBERT)/
      ├── config.json
      └── ... (model files)
  ```

### Blur tidak bekerja di YouTube
- Refresh halaman (Ctrl+R)
- Disable + Enable extension
- Cek console untuk errors (F12)

### Port 5000 already in use
```powershell
# Find process using port 5000
netstat -ano | findstr :5000

# Kill process (replace PID)
taskkill /PID <PID> /F
```

---

## Files Structure

```
youtube_censorer_extension/
├── backend/
│   ├── app.py                 ← Main Flask server
│   ├── requirements.txt        ← Dependencies
│   ├── start_backend.bat      ← Quick start Windows
│   └── (models diload dari ../../../models/)
│
├── extension/
│   ├── manifest.json          ← Extension config
│   ├── content.js             ← YouTube detector
│   ├── background.js          ← Service worker
│   ├── popup.html             ← UI popup
│   ├── popup.js               ← Popup logic
│   └── styles.css             ← Styling
│
└── README.md                  ← Full documentation
```

---

## API Endpoints (Advanced)

Test dengan terminal/Postman:

```bash
# Check backend health
curl http://localhost:5000/health

# Classify text
curl -X POST http://localhost:5000/classify-text \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"parah banget nih\"}"

# Output: {"label": "vulgar", "confidence": 0.95, "error": null}
```

---

## Tips

1. **Keep backend running** while using extension
2. **Refresh YouTube** after toggling extension on/off
3. **Check console** (F12 → Console) untuk debug
4. **Performance**: Inference baru jalan saat scroll (not immediately on page load)

---

## Disable/Remove Extension

- Extension page → Find "YouTube Content Censorer" → toggle off
- atau klik trash icon untuk uninstall

---

## Questions / Issues?

Cek `README.md` di folder ini untuk dokumentasi lengkap.

Good luck! 🚀
