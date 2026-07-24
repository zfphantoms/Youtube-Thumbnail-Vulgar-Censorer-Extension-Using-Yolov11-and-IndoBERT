# Text App (IndoBERT)

Aplikasi sederhana untuk input teks judul thumbnail YouTube dan menampilkan hasil klasifikasi `vulgar` vs `non vulgar`.

## Prasyarat
- Model sudah ditraining dan tersimpan di: `models/Model Text (IndoBERT)/`

## Install
- `pip install gradio`

## Run
- `python .\app_text_indobert.py`

## Catatan
- App menampilkan probabilitas dan juga info embedding `d_t` (CLS) untuk kebutuhan Late Fusion.
