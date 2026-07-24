from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CSV_IN = Path("dataset_text/data_text.csv")
CSV_OUT = Path("dataset_text/data_text_50pct_balanced_best.csv")
SEED = 42

# --- Normalization consistent with training ---
_url_re = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_clean_re = re.compile(r"[^0-9a-zA-Z_\s]", flags=re.UNICODE)
_ws_re = re.compile(r"\s+", flags=re.UNICODE)


def preprocess_text(t: str) -> str:
    if t is None:
        return ""
    t = str(t).lower()
    t = _url_re.sub(" ", t)
    t = _clean_re.sub(" ", t)
    t = _ws_re.sub(" ", t).strip()
    return t


def normalize_label(x: str) -> str:
    k = str(x).strip().lower()
    k = _ws_re.sub(" ", k).strip()
    k = k.replace("nonvulgar", "non vulgar").replace("non-vulgar", "non vulgar").replace("non_vulgar", "non vulgar")
    return k


# --- Quality scoring heuristic (keeps 'best' / most natural titles) ---

def caps_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    u = sum(1 for c in letters if c.isupper())
    return u / len(letters)


def quality_score(raw: str) -> float:
    """Higher score => keep.

    Designed to prioritize more natural YouTube-like titles and penalize extreme punctuation/caps.
    """
    if raw is None:
        return -1e9
    s = str(raw).strip()
    if not s:
        return -1e9

    length = len(s)
    cap = caps_ratio(s)
    ex = s.count("!") + s.count("?")

    toks = re.findall(r"[0-9a-zA-Z_]+", s.lower())
    uniq = len(set(toks)) if toks else 0
    rep_ratio = ((len(toks) - uniq) / len(toks)) if toks else 0.0

    score = 0.0
    # prefer moderate length
    score += min(length, 80) / 80.0
    # too much caps and !!! is usually low-quality template/clickbait
    score -= 1.25 * max(0.0, cap - 0.60)
    score -= 0.12 * max(0, ex - 2)
    # repetitive token patterns
    score -= 0.8 * max(0.0, rep_ratio - 0.25)
    # very short titles are noisy
    if length < 12:
        score -= 1.0

    return float(score)


def describe(series: pd.Series) -> dict:
    return {
        "n": int(series.shape[0]),
        "min": float(series.min()),
        "p25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "p75": float(series.quantile(0.75)),
        "p95": float(series.quantile(0.95)),
        "max": float(series.max()),
        "mean": float(series.mean()),
    }


def top_words(texts: list[str], k: int = 25):
    cnt: dict[str, int] = {}
    for t in texts:
        for w in re.findall(r"[0-9a-zA-Z_]+", str(t).lower()):
            if len(w) < 2:
                continue
            cnt[w] = cnt.get(w, 0) + 1
    return sorted(cnt.items(), key=lambda x: x[1], reverse=True)[:k]


def audit_df(df: pd.DataFrame, title: str) -> None:
    print(f"\n==================== {title} ====================")
    print("rows:", len(df))
    print("label counts:")
    print(df["kelas"].value_counts().to_string())

    raw_len = df["teks"].astype(str).map(len)
    norm_len = df["teks_norm"].map(len)
    print("\nlength stats (chars):")
    print("overall raw:", describe(raw_len))
    print("overall norm:", describe(norm_len))

    print("\nstyle means by label:")
    for cls in ["non vulgar", "vulgar"]:
        sub = df[df["kelas"] == cls]
        if len(sub) == 0:
            continue
        cr = sub["teks"].astype(str).map(caps_ratio)
        ex = sub["teks"].astype(str).map(lambda s: str(s).count("!") + str(s).count("?"))
        tok = sub["teks_norm"].astype(str).map(lambda s: len(str(s).split()))
        print(f"  {cls}: n={len(sub)} caps_ratio_mean={cr.mean():.3f} exclam?mean={ex.mean():.3f} tokens_mean={tok.mean():.2f}")

    print("\ntop words per label (norm):")
    for cls in ["non vulgar", "vulgar"]:
        sub = df[df["kelas"] == cls]
        if len(sub) == 0:
            continue
        print(f"  {cls}:", top_words(sub["teks_norm"].tolist(), k=25))


def main() -> int:
    if not CSV_IN.exists():
        raise FileNotFoundError(CSV_IN)

    df = pd.read_csv(CSV_IN, sep=";", engine="python", encoding="utf-8")
    if not {"teks", "kelas"}.issubset(df.columns):
        raise ValueError(f"CSV must have columns teks;kelas. Found: {list(df.columns)}")

    # normalize
    df = df[["teks", "kelas"]].copy()
    df["kelas"] = df["kelas"].map(normalize_label)
    df["teks_norm"] = df["teks"].map(preprocess_text)

    # keep only known labels
    df = df[df["kelas"].isin(["vulgar", "non vulgar"])].copy()

    # drop empty + exact duplicates (within label)
    df = df[df["teks_norm"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["kelas", "teks_norm"], keep="first").reset_index(drop=True)

    audit_df(df, "AUDIT BEFORE (cleaned view)")

    np.random.seed(SEED)
    out_parts = []
    report = {}

    for cls in ["non vulgar", "vulgar"]:
        sub = df[df["kelas"] == cls].copy()
        sub["q"] = sub["teks"].map(quality_score)
        sub["q2"] = sub["q"] + (np.random.rand(len(sub)) * 1e-6)  # stable tiebreak
        sub = sub.sort_values("q2", ascending=False)

        n_keep = max(1, int(round(len(sub) * 0.5)))
        kept = sub.head(n_keep).copy()
        out_parts.append(kept)

        report[cls] = {
            "before": int(len(sub)),
            "keep": int(n_keep),
            "dropped": int(len(sub) - n_keep),
            "q_min_kept": float(kept["q"].min()) if len(kept) else None,
            "q_med_kept": float(kept["q"].median()) if len(kept) else None,
            "q_max_kept": float(kept["q"].max()) if len(kept) else None,
        }

    out = pd.concat(out_parts, ignore_index=True)
    out = out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    out[["teks", "kelas"]].to_csv(CSV_OUT, sep=";", index=False, encoding="utf-8")

    print("\n=== MODIFICATION REPORT (50% per class, keep best) ===")
    print(report)
    print("wrote:", CSV_OUT)

    # prepare audit view
    out2 = out.copy()
    out2["teks_norm"] = out2["teks"].map(preprocess_text)
    audit_df(out2, "AUDIT AFTER (50% balanced best)")

    print("\nPreview AFTER: ")
    print(out[["teks", "kelas"]].head(15).to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
