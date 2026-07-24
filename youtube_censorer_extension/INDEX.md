# 📖 YouTube Content Censorer - Complete Index

## 🎯 Start Here

| Document | Purpose | Audience | Time |
|----------|---------|----------|------|
| **[START_HERE.md](./START_HERE.md)** | Quick overview & 3-step setup | Everyone | 5 min |
| **[INSTALLATION_SUMMARY.py](./INSTALLATION_SUMMARY.py)** | Detailed summary (run: `python INSTALLATION_SUMMARY.py`) | Everyone | 2 min |

---

## 📚 Documentation (Choose Your Path)

### Path 1: Quick Setup (First-Time Users)
1. [START_HERE.md](./START_HERE.md) ← Start here
2. [QUICK_START.md](./QUICK_START.md) ← Follow these steps
3. [SETUP_CHECKLIST.md](./SETUP_CHECKLIST.md) ← Verify everything works

### Path 2: Complete Understanding (Developers)
1. [README.md](./README.md) ← Full documentation
2. [PROJECT_SUMMARY.md](./PROJECT_SUMMARY.md) ← Technical overview
3. [ARCHITECTURE.md](./ARCHITECTURE.md) ← System design
4. [API_REFERENCE.md](#api-endpoints) ← API endpoints

### Path 3: Troubleshooting (Something Broke)
1. [SETUP_CHECKLIST.md](./SETUP_CHECKLIST.md) ← Check each step
2. [README.md - Troubleshooting Section](./README.md#troubleshooting) ← Common issues
3. Run: `python backend/test_api.py` ← Test API manually

---

## 📁 Backend (Flask Server)

### Files
| File | Purpose | Edit? |
|------|---------|-------|
| `backend/app.py` | Main Flask server (YOLO11 + IndoBERT) | ⚠️ Careful |
| `backend/requirements.txt` | Python dependencies | ⚠️ Only if needed |
| `backend/test_api.py` | Manual API testing script | ✅ Safe |
| `backend/start_backend.bat` | Windows quick start | ✅ Safe |

### Running Backend
```powershell
cd backend
python app.py
```

### API Endpoints
- `GET /health` - Check status
- `POST /classify-image` - Classify thumbnail
- `POST /classify-text` - Classify title
- `POST /classify` - Classify both

**Full API Reference**: See [README.md - API Endpoints](./README.md#api-endpoints)

---

## 📱 Extension (Chrome)

### Files
| File | Purpose | Edit? |
|------|---------|-------|
| `extension/manifest.json` | Extension config (v3) | ⚠️ Careful |
| `extension/content.js` | YouTube detector & blur logic | ⚠️ Careful |
| `extension/background.js` | Service worker | ⚠️ Careful |
| `extension/popup.html` | Popup UI | ✅ Can modify |
| `extension/popup.js` | Popup logic | ✅ Can modify |
| `extension/styles.css` | Styling | ✅ Can modify |

### Loading in Chrome
1. Open `chrome://extensions/`
2. Enable "Developer mode"
3. Click "Load unpacked"
4. Select `extension/` folder

**Full Setup Guide**: See [QUICK_START.md - Chrome Extension Setup](./QUICK_START.md#step-2-chrome-extension-setup)

---

## 🔧 Configuration

### Change Backend Port
```python
# In backend/app.py (last line)
app.run(host="127.0.0.1", port=5000, debug=False)  # ← Change 5000
```

Then update extension:
```javascript
// In extension/content.js and popup.js
const API_BASE = "http://localhost:5000";  // ← Change 5000
```

### Change Blur Intensity
```javascript
// In extension/content.js
element.style.filter = "blur(10px)";  // ← Change 10px
```

### Change Model Paths
```python
# In backend/app.py
YOLO_MODEL_PATH = "path/to/best.pt"
INDOBERT_MODEL_PATH = "path/to/model"
```

**Full Configuration Guide**: See [README.md - Configuration](./README.md#configuration--customization)

---

## 🧪 Testing

### Quick Health Check
```bash
curl http://localhost:5000/health
```

### Full API Test
```bash
python backend/test_api.py
```

### Manual Text Classification
```bash
curl -X POST http://localhost:5000/classify-text \
  -H "Content-Type: application/json" \
  -d '{"text": "test text"}'
```

---

## 📊 Models Used

### Image Classification (YOLO11)
- **Model**: YOLOv11 Nano
- **Location**: `models/Model Gambar (YoloV11)/best.pt`
- **Input**: 224×224 RGB image
- **Output**: vulgar / non_vulgar + confidence
- **Speed**: ~500ms (GPU), ~2s (CPU)

### Text Classification (IndoBERT)
- **Model**: IndoBERT Large P2
- **Location**: `models/Model Text (IndoBERT)/`
- **Input**: Text (max 50 tokens)
- **Output**: vulgar (1) / non_vulgar (0) + confidence
- **Speed**: ~500ms (GPU), ~1.5s (CPU)

---

## 🔍 Monitoring & Debugging

### Check Backend Status
```powershell
# Terminal 1: Start backend
python backend/app.py

# Terminal 2: Monitor health
curl http://localhost:5000/health
```

### Browser Console Logs
```javascript
// Open DevTools in Chrome: F12 → Console
// Look for messages like:
// "YouTube Content Censorer: Starting..."
// "Censoring image (vulgar):"
// "Censoring title (vulgar):"
```

### Backend Logs
- Look in terminal where `python app.py` is running
- Search for:
  - `✓ YOLO model loaded`
  - `✓ IndoBERT model loaded`
  - Error messages

---

## 📋 Troubleshooting Quick Reference

| Problem | Check | Solution |
|---------|-------|----------|
| Backend won't start | Python installed? | `python --version` |
| Models won't load | Files exist? | `ls models/` |
| "Backend Offline" | Terminal open? | See [Setup Checklist](./SETUP_CHECKLIST.md) |
| No blurring | Extension enabled? | Refresh YouTube, toggle extension |
| Port 5000 in use | What's using it? | `netstat -ano \| findstr :5000` |

**Full Troubleshooting**: See [SETUP_CHECKLIST.md - Common Issues](./SETUP_CHECKLIST.md#common-issues--fixes)

---

## 🚀 Performance Tips

### Fast Inference (GPU)
1. Install CUDA: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
2. Run backend: `python backend/app.py`
3. Should detect GPU automatically

### Faster on CPU
1. Reduce batch size
2. Lower image resolution
3. Use quantization (advanced)

---

## 🔐 Privacy & Security

✅ **What's Private**
- All processing happens on your machine
- No data sent to cloud
- Models trained on your data
- No tracking or logging

❌ **What's Shared**
- Nothing! All local processing

---

## 📈 Next Steps / Customization

### Easy (Can do now)
- [ ] Change blur intensity
- [ ] Customize popup UI
- [ ] Change backend port
- [ ] Add logging

### Medium (Needs coding)
- [ ] Support more websites
- [ ] Add whitelist/blacklist
- [ ] Custom thresholds UI
- [ ] Statistics dashboard

### Advanced (Requires expertise)
- [ ] Cloud backend deployment
- [ ] Multi-user setup
- [ ] Model fine-tuning
- [ ] Batch inference

---

## 📞 Getting Help

### I Don't Know Where to Start
→ Read [START_HERE.md](./START_HERE.md)

### I Want to Setup Quickly
→ Follow [QUICK_START.md](./QUICK_START.md)

### I Need Complete Information
→ Read [README.md](./README.md)

### I Want Technical Details
→ Read [PROJECT_SUMMARY.md](./PROJECT_SUMMARY.md) + [ARCHITECTURE.md](./ARCHITECTURE.md)

### Something Isn't Working
→ Use [SETUP_CHECKLIST.md](./SETUP_CHECKLIST.md)

### I Want to Understand the System Design
→ Read [ARCHITECTURE.md](./ARCHITECTURE.md)

---

## 📚 Document Quick Reference

| File | Type | Length | For |
|------|------|--------|-----|
| START_HERE.md | Guide | 2 min | Quick start |
| QUICK_START.md | Guide | 5 min | Step-by-step |
| README.md | Reference | 15 min | Complete info |
| PROJECT_SUMMARY.md | Reference | 10 min | Technical details |
| ARCHITECTURE.md | Reference | 10 min | System design |
| SETUP_CHECKLIST.md | Checklist | 10 min | Verification |
| INSTALLATION_SUMMARY.py | Script | 2 min | Run for summary |

---

## ⚡ Quick Commands Reference

```powershell
# Start backend
cd backend; python app.py

# Test API
python backend/test_api.py

# Check health
curl http://localhost:5000/health

# Run summary script
python INSTALLATION_SUMMARY.py

# Find process on port 5000
netstat -ano | findstr :5000

# Kill process
taskkill /PID <PID> /F
```

---

## 🎯 Success Indicators

✅ Backend started successfully
- "Starting YouTube Censorer Backend on http://localhost:5000"

✅ Extension loaded
- Icon 🔞 visible in Chrome toolbar

✅ Extension working
- Extension popup shows "✓ Backend Online"

✅ System working
- YouTube videos are blurred when vulgar

---

## 📝 File Checklist

Backend:
- [x] app.py
- [x] requirements.txt
- [x] test_api.py
- [x] start_backend.bat

Extension:
- [x] manifest.json
- [x] content.js
- [x] background.js
- [x] popup.html
- [x] popup.js
- [x] styles.css

Documentation:
- [x] START_HERE.md
- [x] QUICK_START.md
- [x] README.md
- [x] PROJECT_SUMMARY.md
- [x] ARCHITECTURE.md
- [x] SETUP_CHECKLIST.md
- [x] INSTALLATION_SUMMARY.py
- [x] INDEX.md (this file)

---

## 🎉 Ready to Begin?

**Best way to start:**

1. Read: [START_HERE.md](./START_HERE.md) (2 min)
2. Follow: [QUICK_START.md](./QUICK_START.md) (5 min)
3. Verify: [SETUP_CHECKLIST.md](./SETUP_CHECKLIST.md) (5 min)
4. Enjoy YouTube! 🎬

---

**Status**: ✅ Complete & Ready  
**Last Updated**: 2026  
**Privacy**: 🔒 Local Processing  

For more info: See [README.md](./README.md)
