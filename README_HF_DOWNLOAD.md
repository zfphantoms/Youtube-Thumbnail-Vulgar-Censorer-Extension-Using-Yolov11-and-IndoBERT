# Download IndoBERT Pretrained (for offline or 401 issues)

If you received `401 Unauthorized` when running `train_indobert_text.py`, download the model once using authentication.

## Option A: Login once (recommended)
1. Create an access token (Read) at: https://huggingface.co/settings/tokens
2. In PowerShell:
   - `huggingface-cli login`
3. Download:
   - `python .\download_indobert_pretrained.py`

## Option B: Temporary token via env var
- `$env:HF_TOKEN = "hf_xxx"; python .\download_indobert_pretrained.py`

## Output
This creates a local folder:
- `models/IndoBERT Pretrained (HF Cache)/`

## Train using local folder
- `python .\train_indobert_text.py --model_dir "models\IndoBERT Pretrained (HF Cache)"`

Tip: If the repo is gated, open the model page in browser and accept the terms / request access.
