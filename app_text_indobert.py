"""Simple Text Classification App (IndoBERT) for YouTube thumbnail titles.

Features:
- Input: text/title
- Output: predicted class (vulgar / non vulgar) + probability
- Also shows d_t embedding vector shape for late-fusion readiness

Model directory default:
- models/Model Text (IndoBERT)

Run:
  # after training and saving the model to models/Model Text (IndoBERT)
  python .\app_text_indobert.py

Dependencies:
- gradio
- torch
- transformers

Install (if needed):
  pip install gradio
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Tuple

import gradio as gr
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

try:
    import joblib
except Exception:
    joblib = None


MAX_LENGTH = 50
DEFAULT_MODEL_DIR = Path("models") / "Model Text (IndoBERT)"
DEFAULT_SVM_DIR = Path("models") / "Model Text (IndoBERT+SVM)"
DEFAULT_SVM_ENCODER = "indobenchmark/indobert-large-p2"

_url_re = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_clean_re = re.compile(r"[^0-9a-zA-Z_\s]", flags=re.UNICODE)
_ws_re = re.compile(r"\s+", flags=re.UNICODE)


def preprocess_text(text: str) -> str:
    if text is None:
        return ""
    t = str(text).lower()
    t = _url_re.sub(" ", t)
    t = _clean_re.sub(" ", t)
    t = _ws_re.sub(" ", t).strip()
    return t


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


class Predictor:
    """Neural head predictor (AutoModelForSequenceClassification)."""

    def __init__(self):
        self.model_dir: Path | None = None
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vulgar_index: int | None = None
        self.nonvulgar_index: int | None = None

    def load(self, model_dir: str) -> None:
        p = Path(model_dir)
        if not p.exists():
            raise FileNotFoundError(f"Model directory not found: {p}")

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(str(p), use_fast=True, token=token)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(p), token=token)
        self.model.to(self.device)
        self.model.eval()
        self.model_dir = p

        # Determine class indices from config
        id2label = getattr(self.model.config, "id2label", None) or {}
        label2id = {str(v).lower(): int(k) for k, v in id2label.items()} if isinstance(id2label, dict) else {}

        self.vulgar_index = label2id.get("vulgar")
        self.nonvulgar_index = label2id.get("non vulgar")

        # Fallback to conventional indices if not defined
        if self.vulgar_index is None:
            self.vulgar_index = 1
        if self.nonvulgar_index is None:
            self.nonvulgar_index = 0

    @torch.inference_mode()
    def predict(self, text: str) -> Tuple[str, float, str]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded")

        text = preprocess_text(text)
        if not text:
            return "-", 0.0, ""

        batch = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}

        out = self.model(**batch, output_hidden_states=True, return_dict=True)
        probs = softmax_probs(out.logits)[0]

        prob_vulgar = float(probs[self.vulgar_index].detach().cpu())
        pred = int(torch.argmax(probs).item())

        label = "vulgar" if pred == int(self.vulgar_index) else "non vulgar"

        # d_t embedding: CLS from last hidden state
        hidden = out.hidden_states[-1]  # (B,T,H)
        dt = hidden[:, 0, :]  # (B,H)
        dt_info = f"d_t shape: {tuple(dt.shape)} (B,H) | hidden_size={dt.shape[-1]}"

        return label, prob_vulgar, dt_info


class SVMPredictor:
    """IndoBERT encoder + scikit-learn SVM pipeline predictor."""

    def __init__(self):
        self.svm_dir: Path | None = None
        self.pipeline = None
        self.tokenizer = None
        self.encoder = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length: int = 64
        self.vulgar_index: int = 1
        self.expected_dim: int | None = None
        # optional: for reload logic in ui_predict (can be HF repo id or local path)
        self.encoder_name: str | None = None

    def load(self, svm_dir: str, encoder_model_dir: str | None = None) -> None:
        if joblib is None:
            raise RuntimeError("joblib not installed. Run: pip install joblib")

        p = Path(svm_dir)
        if not p.exists():
            raise FileNotFoundError(f"SVM directory not found: {p}")

        svm_path = p / "svm.joblib"
        if not svm_path.exists():
            raise FileNotFoundError(f"Missing SVM file: {svm_path}")

        obj = joblib.load(svm_path)
        self.pipeline = obj["pipeline"]
        self.max_length = int(obj.get("max_length", 64))

        # Expected input dimension (from StandardScaler) for a clear mismatch error
        self.expected_dim = None
        try:
            steps = getattr(self.pipeline, "named_steps", {})
            scaler = steps.get("standardscaler")
            if scaler is not None and hasattr(scaler, "n_features_in_"):
                self.expected_dim = int(scaler.n_features_in_)
        except Exception:
            self.expected_dim = None

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

        # Encoder directory:
        # - if user provides local embedding-finetuned encoder, use it
        # - else use the model_name saved in joblib
        # - else fallback to DEFAULT_SVM_ENCODER
        enc_dir = (encoder_model_dir or obj.get("model_name") or "").strip() or DEFAULT_SVM_ENCODER

        self.tokenizer = AutoTokenizer.from_pretrained(enc_dir, use_fast=True, token=token)
        self.encoder = AutoModel.from_pretrained(enc_dir, token=token, use_safetensors=True)
        self.encoder.to(self.device)
        self.encoder.eval()

        self.svm_dir = p

    @torch.inference_mode()
    def predict(self, text: str) -> Tuple[str, float, str]:
        if self.pipeline is None or self.tokenizer is None or self.encoder is None:
            raise RuntimeError("SVM model not loaded")

        text = preprocess_text(text)
        if not text:
            return "-", 0.0, ""

        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        out = self.encoder(**enc, return_dict=True)
        last = out.last_hidden_state
        cls = last[:, 0, :]  # (1,H)

        if self.expected_dim is not None and int(cls.shape[-1]) != int(self.expected_dim):
            raise ValueError(
                "SVM encoder mismatch: embedding dim does not match SVM scaler. "
                f"Got H={int(cls.shape[-1])} from encoder, but SVM expects {int(self.expected_dim)}. "
                "Fix: in SVM mode, set 'Encoder directory' to the same model used during training "
                "(e.g., indobenchmark/indobert-large-p2), or retrain the SVM with the encoder you are using."
            )

        # SVM decision
        X = cls.detach().cpu().numpy()
        pred = int(self.pipeline.predict(X)[0])

        # Convert decision_function to a pseudo-probability via logistic (for display only)
        # LinearSVC has no predict_proba.
        score = float(self.pipeline.decision_function(X).ravel()[0])
        prob_vulgar = float(1.0 / (1.0 + float(torch.exp(torch.tensor(-score)))))

        label = "vulgar" if pred == 1 else "non vulgar"
        dt_info = f"d_t shape: {tuple(cls.shape)} (B,H) | hidden_size={cls.shape[-1]} | svm_score={score:.4f}"
        return label, prob_vulgar, dt_info


PRED = Predictor()
SVM_PRED = SVMPredictor()


def ui_predict(predictor_type: str, model_dir: str, svm_dir: str, text: str) -> Dict:
    predictor_type = (predictor_type or "Neural (IndoBERT head)").strip()

    try:
        if predictor_type.startswith("SVM"):
            svm_dir = svm_dir.strip() if svm_dir else str(DEFAULT_SVM_DIR)
            encoder_hint = (model_dir or "").strip()  # can be HF repo id OR local folder

            # Reload when either SVM directory changes OR encoder hint changes.
            current_svm = str(SVM_PRED.svm_dir) if SVM_PRED.svm_dir is not None else None
            current_enc = getattr(SVM_PRED, "encoder_name", None)
            needs_reload = (current_svm != str(Path(svm_dir))) or (current_enc != (encoder_hint or None))

            if needs_reload:
                SVM_PRED.load(
                    svm_dir=svm_dir,
                    encoder_model_dir=(encoder_hint if encoder_hint else None),
                )
                # remember what the user requested (HF id / local path)
                SVM_PRED.encoder_name = encoder_hint or None

            label, prob_vulgar, dt_info = SVM_PRED.predict(text)
        else:
            model_dir = model_dir.strip() if model_dir else str(DEFAULT_MODEL_DIR)
            if PRED.model_dir is None or (PRED.model_dir and str(PRED.model_dir) != str(Path(model_dir))):
                PRED.load(model_dir)
            label, prob_vulgar, dt_info = PRED.predict(text)

        prob_non = 1.0 - prob_vulgar

        result = (
            f"Input: {text}\n\n"
            f"Prediksi: {label}\n"
            f"P(vulgar): {prob_vulgar:.4f}\n"
            f"P(non vulgar): {prob_non:.4f}\n\n"
            f"{dt_info}\n"
        )
        return {"result": result}

    except Exception as e:
        # Show the exception message in the UI (Gradio otherwise shows a generic 'Error').
        return {
            "result": (
                "Terjadi error saat prediksi.\n\n"
                f"{type(e).__name__}: {e}\n\n"
                "Tips:\n"
                "- Mode SVM: isi 'Encoder directory' dengan model yang sama seperti saat training (mis. indobenchmark/indobert-large-p2), atau kosongkan.\n"
                "- Pastikan 'SVM directory' menunjuk ke folder yang berisi svm.joblib.\n"
            )
        }


def build_app() -> gr.Blocks:
    with gr.Blocks(title="IndoBERT Text Classifier") as demo:
        gr.Markdown("# IndoBERT Text Branch — Klasifikasi Judul Thumbnail")
        gr.Markdown(
            "Masukkan judul video YouTube (teks thumbnail). Output: label vulgar/non vulgar + probabilitas. "
            "Untuk eksperimen, bisa pilih Neural head (default) atau SVM (IndoBERT CLS embedding)."
        )

        predictor_type = gr.Radio(
            choices=["Neural (IndoBERT head)", "SVM (IndoBERT CLS + LinearSVC)"],
            value="Neural (IndoBERT head)",
            label="Mode",
        )

        model_dir = gr.Textbox(
            label="Model directory (Neural) / Encoder directory (SVM - optional)",
            value=str(DEFAULT_MODEL_DIR),
            placeholder=r"indobenchmark/indobert-large-p2 (recommended for SVM)",
        )

        svm_dir = gr.Textbox(
            label="SVM directory",
            value=str(DEFAULT_SVM_DIR),
            placeholder=r"models\Model Text (IndoBERT+SVM)",
        )

        text = gr.Textbox(
            label="Teks judul",
            placeholder="contoh: prank buka baju no sensor",
            lines=3,
        )

        btn = gr.Button("Klasifikasikan")
        out = gr.Textbox(label="Hasil", lines=10, interactive=False)

        def _on_click(mode, mdir, sdir, t):
            return ui_predict(mode, mdir, sdir, t)["result"]

        btn.click(_on_click, inputs=[predictor_type, model_dir, svm_dir, text], outputs=[out])

    return demo


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    app = build_app()
    app.launch()
