# Setup Checklist - YouTube Content Censorer

Gunakan checklist ini untuk pastikan setup berhasil.

---

## Pre-Setup Checklist

- [ ] Python 3.9+ installed (`python --version`)
- [ ] Chrome/Chromium browser installed
- [ ] Model files exist:
  - [ ] `models/Model Gambar (YoloV11)/best.pt`
  - [ ] `models/Model Text (IndoBERT)/config.json`
  - [ ] `models/Model Text (IndoBERT)/model.safetensors` atau `pytorch_model.bin`
- [ ] Virtual environment available (yolo_env)

---

## Backend Setup Checklist

### 1. Install Dependencies
```powershell
cd "D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\backend"
pip install -r requirements.txt
```

- [ ] Installation selesai tanpa error

### 2. Verify Flask Installed
```powershell
python -c "import flask; print(flask.__version__)"
```

- [ ] Output menunjukkan version (misal: 2.3.3)

### 3. Verify PyTorch/Transformers
```powershell
python -c "import torch; import transformers; print(f'PyTorch: {torch.__version__}'); print(f'Transformers: {transformers.__version__}')"
```

- [ ] Kedua library terbaca

### 4. Test Backend Startup
```powershell
# Activate venv jika belum
.\..\..\yolo_env\Scripts\Activate.ps1

# Run backend
python app.py
```

- [ ] Backend started tanpa error
- [ ] Output menunjukkan:
  - `✓ YOLO model loaded`
  - `✓ IndoBERT model loaded`
  - `Starting YouTube Censorer Backend on http://localhost:5000`

### 5. Test Health Endpoint (di terminal/PowerShell baru)
```powershell
curl http://localhost:5000/health
```

- [ ] Response menunjukkan:
  - `"status": "ok"`
  - `"yolo_loaded": true`
  - `"indobert_loaded": true`

---

## Extension Setup Checklist

### 1. Open Chrome Extensions Page
- Chrome → hamburger menu (⋮) → More tools → Extensions
- Atau: `chrome://extensions/`

- [ ] Extensions page terbuka

### 2. Enable Developer Mode
- [ ] Toggle "Developer mode" di kanan atas aktif (biru)

### 3. Load Unpacked Extension
- [ ] Click "Load unpacked" button
- [ ] Navigate to: `D:\SKRIPSI ORANG\Adam 22\youtube_censorer_extension\extension\`
- [ ] Select folder dan confirm

- [ ] Extension muncul di daftar
- [ ] Status: "Enabled"
- [ ] Icon 🔞 muncul di toolbar Chrome

### 4. Verify Extension Loaded
- [ ] Click icon 🔞 di toolbar
- [ ] Popup muncul
- [ ] Check "Backend Online" status:
  - Harus menunjukkan: "✓ Backend Online"
  - With checkmarks untuk YOLO dan IndoBERT

- [ ] If offline: pastikan backend masih running

---

## Integration Checklist

### 1. Keep Backend Running
- [ ] Backend terminal tetap terbuka
- [ ] No errors di log

### 2. Test di YouTube
- [ ] Open https://www.youtube.com
- [ ] Homepage muncul dengan video list
- [ ] Extension popup masih bisa di-click
- [ ] Toggle di popup tetap bisa di-on/off

### 3. Check Console for Activity
- [ ] Open DevTools: F12 → Console
- [ ] Search YouTube pages
- [ ] Check logs (should see processing messages)

### 4. Look for Blurred Content
- [ ] Scroll YouTube feed
- [ ] Look for blurred thumbnails (should be visible if vulgar)
- [ ] Look for blurred titles (should be visible if vulgar)

- [ ] If found → SUCCESS! ✓
- [ ] If not found → Check console for errors

---

## API Testing Checklist (Optional Advanced)

### 1. Test API Manually
```powershell
cd backend
python test_api.py
```

- [ ] Script runs tanpa crash
- [ ] Outputs show test results untuk semua endpoints

### 2. Test Text Classification
```powershell
curl -X POST http://localhost:5000/classify-text `
  -H "Content-Type: application/json" `
  -d '{"text": "parah banget nih"}'
```

- [ ] Response: `"label": "vulgar"`
- [ ] Confidence > 0.7

### 3. Test Image Classification (optional)
- Jika ada image file, bisa test dengan `test_api.py`

---

## Common Issues & Fixes

### Issue: "Backend Offline" di Extension Popup

**Check:**
1. Is backend terminal still open? (Not closed accidentally?)
2. Any error messages di terminal?
3. Is port 5000 still listening?

**Fix:**
```powershell
# Kill any existing process on port 5000
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Restart backend
python app.py
```

---

### Issue: Models "Not Loaded"

**Check:**
1. Model paths correct di `app.py`?
2. Model files exist?
   ```powershell
   ls models/
   ```
3. Any permission errors?

**Fix:**
- Verify paths exactly match folder names
- Check spelling (case-sensitive on some systems)
- Restart backend

---

### Issue: No Blurring Happening

**Check:**
1. Is extension enabled? (popup shows ✓ Backend Online?)
2. Refresh YouTube page (Ctrl+R)
3. Check console (F12 → Console)
   - Should see logs like: "Censoring image (vulgar)"
   - Should see: "YouTube Content Censorer: Ready!"

**Fix:**
- Refresh page
- Disable + Enable extension
- Check if content is actually vulgar (might be false negative)

---

## Final Verification

Run through this quick test:

```
1. Backend Terminal Open
   - [ ] Shows "Starting YouTube Censorer Backend on http://localhost:5000"
   - [ ] No error messages
   - [ ] No hanging/frozen output

2. Extension Loaded
   - [ ] Icon visible 🔞 in Chrome toolbar
   - [ ] Popup shows "✓ Backend Online"

3. YouTube Works
   - [ ] Can open YouTube.com
   - [ ] Can scroll through videos
   - [ ] Extension popup still clickable

4. API Responsive
   - [ ] curl http://localhost:5000/health returns 200 OK
   - [ ] Response shows both models loaded: true
```

- [ ] All 4 sections pass → Ready to use! ✓

---

## Next Steps After Setup

1. **Explore Settings**
   - Can toggle extension on/off
   - Can see backend status

2. **Test on Various YouTube Pages**
   - Homepage
   - Search results
   - Recommended videos
   - Your subscriptions

3. **Monitor Performance**
   - Is blurring fast enough?
   - Any lag/performance issues?
   - Check console for warnings

4. **Report Issues**
   - If something not working, check console (F12)
   - Compare logs with documentation

---

## Troubleshooting Resources

- Full docs: `README.md`
- Quick start: `QUICK_START.md`
- Project overview: `PROJECT_SUMMARY.md`
- API reference: `README.md` → API Endpoints section

---

✅ Setup complete! Enjoy content filtering! 🎥🔞
