# 🚀 AUTOMATIC SETUP SCRIPTS

Ada 3 script untuk otomatis install semua dependencies sesuai OS Anda.

---

## 📋 Files

```
setup.bat        ← Windows (CMD/Command Prompt)
setup.ps1        ← Windows (PowerShell)
setup.sh         ← Mac/Linux (Bash)
```

---

## 🪟 Windows Users

### Option 1: Using Command Prompt (easiest)
1. Double-click: `setup.bat`
2. Wait for installation to complete
3. Script will verify everything works
4. Done!

### Option 2: Using PowerShell
1. Right-click: `setup.ps1`
2. Select "Run with PowerShell"
3. If you get permission error, run PowerShell as Administrator first:
   ```
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
4. Then right-click setup.ps1 again
5. Wait for installation
6. Done!

### Option 3: Manual (if scripts don't work)
See: `SETUP_FOR_NEW_DEVICE.txt`

---

## 🍎 Mac Users

1. Open Terminal
2. Navigate to project folder:
   ```
   cd youtube_censorer_extension
   ```
3. Make script executable:
   ```
   chmod +x setup.sh
   ```
4. Run setup:
   ```
   ./setup.sh
   ```
5. Wait for installation
6. Done!

---

## 🐧 Linux Users

1. Open Terminal
2. Navigate to project folder:
   ```
   cd youtube_censorer_extension
   ```
3. Make script executable:
   ```
   chmod +x setup.sh
   ```
4. Run setup:
   ```
   ./setup.sh
   ```
5. Wait for installation
6. Done!

---

## ⚙️ What These Scripts Do

Each script:

1. ✓ Checks Python installed
2. ✓ Creates virtual environment
3. ✓ Activates virtual environment
4. ✓ Installs all dependencies from `requirements.txt`
5. ✓ Verifies each package installed correctly
6. ✓ Shows next steps

Total time: **5-15 minutes** (depends on internet speed)

---

## ❌ Troubleshooting

### "Command not found" or "is not recognized"
- Make sure you're in the right folder (youtube_censorer_extension)
- Try full path: `python -c "import flask"`

### "Permission denied"
- On Mac/Linux: `chmod +x setup.sh` then `./setup.sh`
- On Windows: Right-click → "Run as administrator"

### "pip: command not found"
- Use: `python -m pip install -r backend/requirements.txt`

### Script stuck/hangs
- Wait a bit (sometimes downloads are slow)
- If still stuck after 10 min, press Ctrl+C to stop
- Try manual installation from `SETUP_FOR_NEW_DEVICE.txt`

---

## ✅ After Setup Complete

Script will show:
```
✓ SETUP COMPLETE!

Next steps:
  1. Make sure model files are in [paths shown]
  2. Start backend server
  3. Load extension in Chrome
  4. Open YouTube and test!
```

Follow those steps!

---

## 🔄 Useful Commands After Setup

### Activate virtual environment (next time)
```
# Windows CMD
venv\Scripts\activate.bat

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

### Start backend server
```
cd backend
python app.py
```

### Run test
```
python backend/test_api.py
```

### Deactivate virtual environment (when done)
```
deactivate
```

---

## 📖 For More Info

- Setup details: `SETUP_FOR_NEW_DEVICE.txt`
- Quick start: `START_HERE.md` or `QUICK_START.md`
- Full docs: `README.md`

---

## 🎯 Summary

**Windows?** → Double-click `setup.bat`  
**Mac?** → Run `./setup.sh` in Terminal  
**Linux?** → Run `./setup.sh` in Terminal  

Done! Easy! 🚀
