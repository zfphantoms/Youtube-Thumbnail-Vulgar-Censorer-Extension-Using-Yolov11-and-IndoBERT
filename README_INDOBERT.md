# IndoBERT Text Classification (vulgar vs non vulgar)

## Dataset
CSV: `dataset_text/data_text.csv` (delimiter `;`)
- `teks`: judul
- `kelas`: `vulgar` atau `non vulgar`

## Install dependencies (inside venv)
- `pip install -r requirements_indobert.txt`

## Train
- `python .\train_indobert_text.py`

Output saved to:
- `indobert_text_final/`

## Inference
- `python .\infer_indobert_text.py --text "Prank Buka Baju di Depan Ojol NO SENSOR"`

## Notes
- Max token length fixed to 50 as required.
- Split is stratified 70/15/15.
- Early stopping monitors `eval_loss` with patience=10.
