# ✅ YouTube Content Censorer - READY TO USE

Semua file sudah dibuat! Berikut panduan ringkas:

---

## 📂 Lokasi Project
```
D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\
```

---

## 🚀 Quick Start (3 Steps)

### Step 1: Start Backend Server
```powershell
cd "D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\backend"
python app.py
```

Expected output:
```
✓ YOLO model loaded
✓ IndoBERT model loaded
Starting YouTube Censorer Backend on http://localhost:5000
```

**Keep this terminal open!**

---

### Step 2: Load Extension di Chrome
1. Open Chrome → `chrome://extensions/`
2. Turn ON "Developer mode" (toggle di kanan atas)
3. Click "Load unpacked"
4. Select folder: `D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\extension\`
5. Done! Icon 🔞 muncul di toolbar

---

### Step 3: Test di YouTube
1. Open https://www.youtube.com
2. Scroll through videos
3. See blurred content (if vulgar detected)
4. Done!

---

## 📋 Files Created

### Backend (`backend/`)
- **app.py** - Flask server with 2 models (YOLO11 + IndoBERT)
- **requirements.txt** - Python dependencies
- **test_api.py** - API testing script
- **start_backend.bat** - Quick start batch file (Windows)

### Extension (`extension/`)
- **manifest.json** - Extension config
- **content.js** - Main detection & blur logic
- **background.js** - Service worker
- **popup.html** - Popup UI
- **popup.js** - Popup logic
- **styles.css** - Popup styling

### Documentation
- **README.md** - Full documentation
- **QUICK_START.md** - Setup guide
- **SETUP_CHECKLIST.md** - Verification checklist
- **PROJECT_SUMMARY.md** - Technical overview

---

## 🔍 How It Works

```
YouTube Page
    ↓
Extension Detects Videos (thumbnail + title)
    ↓
Send to Backend (localhost:5000)
    ↓
Backend:
├─ YOLO11 classifies image → vulgar/non_vulgar
└─ IndoBERT classifies text → vulgar/non_vulgar
    ↓
If EITHER is vulgar → Blur in Chrome
    ↓
User sees censored content
```

---

## ⚙️ API Endpoints

Backend provides these endpoints:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Check backend & models status |
| `/classify-image` | POST | Classify thumbnail image |
| `/classify-text` | POST | Classify video title |
| `/classify` | POST | Classify both (combined) |

Example:
```bash
curl http://localhost:5000/classify-text -X POST \
  -H "Content-Type: application/json" \
  -d '{"text": "video title here"}'
```

---

## 🛠️ Configuration

### Change Backend Port
Edit `backend/app.py` (last line):
```python
app.run(host="127.0.0.1", port=5000, debug=False)
```

Then update extension files:
- `extension/content.js`: `const API_BASE = "http://localhost:5000";`
- `extension/popup.js`: same line

### Change Model Paths
Edit `backend/app.py` (top):
```python
YOLO_MODEL_PATH = "path/to/best.pt"
INDOBERT_MODEL_PATH = "path/to/model"
```

### Change Blur Intensity
Edit `extension/content.js`:
```javascript
element.style.filter = "blur(10px)";  // change 10px to higher/lower
```

---

## 📊 Supported Models

- **Image**: YOLOv11 Nano Classification (224x224 input)
- **Text**: IndoBERT Large P2 (50 token max)
- **Device**: GPU (CUDA) or CPU (slower)

---

## ✅ Verification

Quick check:

```powershell
# 1. Backend health
curl http://localhost:5000/health

# Should return: {"status": "ok", "yolo_loaded": true, "indobert_loaded": true}

# 2. Text classification
curl -X POST http://localhost:5000/classify-text `
  -H "Content-Type: application/json" `
  -d '{"text": "parah banget"}'

# Should return: {"label": "vulgar", "confidence": 0.95, "error": null}
```

---

## ❌ Troubleshooting

### Backend won't start
- Check Python installed: `python --version`
- Check dependencies: `pip install -r requirements.txt`
- Check models exist: `ls models/`

### Extension not working
- Refresh YouTube (Ctrl+R)
- Check console (F12)
- Toggle extension off/on

### Backend shows "offline" in popup
- Check if backend terminal is still open
- Check port 5000 is free: `netstat -ano | findstr :5000`

### Blur not appearing
- Check console for errors (F12)
- Verify content is actually vulgar
- Manually test API with `test_api.py`

---

## 📚 Full Documentation

For more details, see:
- **README.md** - Complete documentation
- **QUICK_START.md** - Step-by-step setup
- **PROJECT_SUMMARY.md** - Technical details
- **SETUP_CHECKLIST.md** - Verification steps

---

## 🎯 Features

✅ Auto-blur vulgar images on YouTube  
✅ Auto-blur vulgar titles on YouTube  
✅ Works with infinite scroll  
✅ Local processing (privacy-friendly)  
✅ Easy on/off toggle  
✅ Shows backend status  
✅ Support for custom thresholds  

---

## 🔐 Privacy

- ✓ Local processing (no cloud upload)
- ✓ Runs on your machine only
- ✓ No tracking or logging
- ✓ No external API calls (except HuggingFace model download on first run)

---

## 📝 Notes

1. **Backend must be running** while using extension
2. **Inference takes 1-5 seconds** per video (depending on GPU/CPU)
3. **Models download on first run** from HuggingFace (one-time)
4. **Currently works on YouTube only** (can be extended to other sites)

---

## 🚀 Ready to Go!

Everything is set up and ready. Just:
1. Run backend
2. Load extension
3. Open YouTube
4. Enjoy content filtering! 🎬🔞

---

**Status**: ✅ COMPLETE  
**Date**: 2026  
**Privacy**: 🔒 Local Processing  
**Performance**: ⚡ Fast (with GPU)  

Questions? Check the documentation files or test with `test_api.py`.

Good luck! 🎉
