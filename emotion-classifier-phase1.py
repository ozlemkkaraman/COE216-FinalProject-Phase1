"""
COE216 - Final Project - PHASE 1
Sound Signal Analysis and Emotion Classification
Group 10: Ozlem Karaman, Elifnur Yazok, Emine Can

Features : F0 (mean, std, max, range), ZCR (mean, std), STE (mean, std),
           Voiced Ratio, Duration,
           MFCC (13 coeff – mean & std → 26 features)
Classifier: SVM with RBF kernel + StandardScaler
            (Rule-based fallback when not enough data)
Emotions  : Neutral, Happy, Angry, Sad, Surprised
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import librosa
from scipy.signal import find_peaks
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────
BG      = "#0f1117"
SURFACE = "#1a1d2e"
CARD    = "#252840"
TEXT    = "#e8eaf6"
DIM     = "#9e9eb8"

EMOTION_COLORS = {
    "Neutral":   "#90caf9",
    "Happy":     "#ffcc80",
    "Angry":     "#ef9a9a",
    "Sad":       "#b39ddb",
    "Surprised": "#80cbc4",
    "UNKNOWN":   "#9e9e9e",
}

VALID_EMOTIONS = ["Neutral", "Happy", "Angry", "Sad", "Surprised"]

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
N_MFCC = 13   # Classic 13 MFCC coefficients

# ─────────────────────────────────────────────
# DSP – F0 via ACF (unchanged)
# ─────────────────────────────────────────────
def acf_f0(frame, sr):
    n   = len(frame)
    win = frame * np.hanning(n)
    F   = np.fft.rfft(win, n=2*n)
    ac  = np.fft.irfft(F * np.conj(F))[:n]
    if ac[0] == 0:
        return None
    ac /= ac[0]
    lmin = int(sr / 600)
    lmax = min(int(sr / 50), n - 1)
    if lmin >= lmax:
        return None
    pks, props = find_peaks(ac[lmin:lmax], height=0.35)
    if len(pks) == 0:
        pks, props = find_peaks(ac[lmin:lmax], height=0.2)
    if len(pks) == 0:
        return None
    lag = pks[np.argmax(props["peak_heights"])] + lmin
    f0  = sr / lag
    if f0 > 350 and lag * 2 < n and ac[lag * 2] >= 0.75 * ac[lag]:
        f0 = sr / (lag * 2)
    return f0


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────
def analyze(path):
    """
    Returns a flat feature dict with:
      - Base prosodic features (F0, ZCR, STE, VR, Duration)
      - MFCC mean & std for 13 coefficients (26 features)
    Total: ~35 features
    """
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
    except Exception:
        return None

    # ── Base frame-level analysis ──────────────────────────
    flen = int(sr * 0.025)
    hop  = int(sr * 0.010)
    frs  = [y[s:s+flen] for s in range(0, len(y) - flen, hop)]
    if not frs:
        return None

    ens = np.array([np.sum(f**2) / len(f) for f in frs])
    eth = np.percentile(ens, 10)

    f0s, zcrs, stes, voiced = [], [], [], 0
    for i, f in enumerate(frs):
        z = np.sum(np.abs(np.diff(np.sign(f)))) / (2 * len(f))
        e = ens[i]
        zcrs.append(z)
        stes.append(e)
        if e > eth and z < 0.20:
            voiced += 1
            v = acf_f0(f, sr)
            if v and 50 <= v <= 600:
                f0s.append(v)

    if not f0s:
        return None

    feat = {
        "f0_mean":  float(np.mean(f0s)),
        "f0_std":   float(np.std(f0s)),
        "f0_max":   float(np.max(f0s)),
        "f0_range": float(np.max(f0s) - np.min(f0s)),
        "zcr_mean": float(np.mean(zcrs)),
        "zcr_std":  float(np.std(zcrs)),
        "ste_mean": float(np.mean(stes)),
        "ste_std":  float(np.std(stes)),
        "vr":       voiced / len(frs),
        "dur":      len(y) / sr,
    }

    # ── MFCC – 13 coefficients (mean + std) → 26 features ──
    hop_length = int(sr * 0.010)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                  hop_length=hop_length)
    for i in range(N_MFCC):
        feat[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        feat[f"mfcc_{i+1}_std"]  = float(np.std(mfccs[i]))

    return feat


# ─────────────────────────────────────────────
# FEATURE COLUMN LISTS
# ─────────────────────────────────────────────
BASE_FEATURES = [
    "f0_mean", "f0_std", "f0_max", "f0_range",
    "zcr_mean", "zcr_std",
    "ste_mean", "ste_std",
    "vr",
]
MFCC_FEATURES = [f"mfcc_{i}_mean" for i in range(1, N_MFCC+1)] + \
                [f"mfcc_{i}_std"  for i in range(1, N_MFCC+1)]

ALL_FEATURES = BASE_FEATURES + MFCC_FEATURES


# ─────────────────────────────────────────────
# LABEL NORMALISER (unchanged)
# ─────────────────────────────────────────────
def _tr_lower(s):
    s = str(s).strip()
    tr_map = {
        "İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ",
        "Ü": "ü", "Ö": "ö", "Ç": "ç",
    }
    for src, dst in tr_map.items():
        s = s.replace(src, dst)
    return s.lower()


def norm_emotion(raw):
    if pd.isna(raw):
        return "UNKNOWN"
    s = _tr_lower(raw)

    MAP = {
        "neutral":   "Neutral",
        "happy":     "Happy",
        "angry":     "Angry",
        "sad":       "Sad",
        "surprised": "Surprised",
        "furious":   "Angry",
        "shocked":   "Surprised",
        "notr":      "Neutral",
        "nötr":      "Neutral",
        "mutlu":     "Happy",
        "sevinçli":  "Happy",
        "sevincli":  "Happy",
        "sinirli":   "Angry",
        "kizgin":    "Angry",
        "kızgın":    "Angry",
        "ofkeli":    "Angry",
        "öfkeli":    "Angry",
        "uzgun":     "Sad",
        "üzgün":     "Sad",
        "mutsuz":    "Sad",
        "saskin":    "Surprised",
        "saskın":    "Surprised",
        "şaşkın":    "Surprised",
        "şaşırma":   "Surprised",
        "sasirma":   "Surprised",
    }

    if s in MAP:
        return MAP[s]
    for k, v in MAP.items():
        if k in s:
            return v
    return f"UNKNOWN({raw})"


# ─────────────────────────────────────────────
# FILE FINDER (unchanged)
# ─────────────────────────────────────────────
def _normalize_fname(s):
    import unicodedata
    s = unicodedata.normalize("NFC", str(s).strip()).replace("..", ".").rstrip("._")
    tr_map = {
        "İ": "I", "ı": "I", "Ş": "S", "ş": "S",
        "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U",
        "Ö": "O", "ö": "O", "Ç": "C", "ç": "C",
    }
    for src, dst in tr_map.items():
        s = s.replace(src, dst)
    return s.upper()


def find_wav(root, fname):
    base_stem = os.path.splitext(os.path.basename(str(fname)))[0].rstrip("._")
    base_norm = _normalize_fname(base_stem)
    matches   = []

    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            cand_stem = os.path.splitext(f)[0].rstrip("._")
            cand_norm = _normalize_fname(cand_stem)

            if base_norm == cand_norm:
                return os.path.join(dirpath, f)

            if base_norm in cand_norm or cand_norm in base_norm:
                matches.append(os.path.join(dirpath, f))

    return matches[0] if matches else None


# ─────────────────────────────────────────────
# RULE-BASED FALLBACK (unchanged)
# ─────────────────────────────────────────────
def rule_classify(feat):
    f0m  = feat["f0_mean"]
    f0s  = feat["f0_std"]
    f0mx = feat["f0_max"]
    f0r  = feat["f0_range"]
    ste  = feat["ste_mean"]

    if ste > 0.012 and f0s > 55:
        return "Angry"
    if f0mx > 320 and f0r > 120:
        return "Surprised"
    if f0m > 220 and f0s > 35:
        return "Happy"
    if f0m < 160 and f0s < 35 and ste < 0.006:
        return "Sad"
    return "Neutral"


# ─────────────────────────────────────────────
# SVM CLASSIFIER
# ─────────────────────────────────────────────
class EmotionSVM:
    """
    SVM with RBF kernel + StandardScaler.
    Uses 13 MFCC coefficients + base prosodic features.
    Falls back to rule_classify when training data is insufficient.
    """

    def __init__(self, C=1.0, gamma="scale"):
        self.C        = C
        self.gamma    = gamma
        self.feat_cols= ALL_FEATURES
        self.svm      = SVC(kernel="rbf", C=C, gamma=gamma,
                            class_weight="balanced", probability=True)
        self.scaler   = StandardScaler()
        self.trained  = False
        self.test_acc = None

    def fit(self, feat_df):
        valid = feat_df.dropna(subset=self.feat_cols + ["emotion"])
        valid = valid[valid["emotion"].isin(VALID_EMOTIONS)].copy()

        if len(valid) < 15:
            print("[SVM] Not enough samples to train.")
            return None, None

        X = valid[self.feat_cols].values
        y = valid["emotion"].values

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        self.scaler.fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        self.svm.fit(X_train_s, y_train)
        self.trained = True

        train_acc = self.svm.score(X_train_s, y_train) * 100
        test_acc  = self.svm.score(X_test_s,  y_test)  * 100
        self.test_acc = test_acc

        cv_n = min(5, len(X_train) // max(1, len(set(y_train))))
        if cv_n >= 2:
            cv_scores = cross_val_score(
                SVC(kernel="rbf", C=self.C, gamma=self.gamma,
                    class_weight="balanced"),
                X_train_s, y_train, cv=cv_n, scoring="accuracy"
            )
            print(f"[SVM] Train CV:  {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

        print(f"[SVM] Train acc: {train_acc:.1f}%")
        print(f"[SVM] Test  acc: {test_acc:.1f}%  (held-out 20%)")
        print(f"[SVM] Total features used: {len(self.feat_cols)}")
        print(f"       - Base prosodic : {len(BASE_FEATURES)}")
        print(f"       - MFCC (13×2)  : {len(MFCC_FEATURES)}")
        return train_acc, test_acc

    def predict(self, feat_dict):
        if not self.trained:
            return rule_classify(feat_dict)
        x   = np.array([[feat_dict.get(c, 0.0) for c in self.feat_cols]])
        x_s = self.scaler.transform(x)
        return self.svm.predict(x_s)[0]

    def predict_batch(self, feat_df):
        if not self.trained:
            return [rule_classify(row) for _, row in feat_df.iterrows()]
        X   = feat_df[self.feat_cols].fillna(0).values
        X_s = self.scaler.transform(X)
        return list(self.svm.predict(X_s))


# ─────────────────────────────────────────────
# BATCH PIPELINE
# ─────────────────────────────────────────────
def run_batch(excel_path, dataset_root):
    df = pd.read_excel(excel_path)
    df.columns = [c.strip().lower() for c in df.columns]

    cfile = cemo = None
    for c in df.columns:
        if not cfile and any(k in c for k in ["file", "dosya", "path", "wav", "ad", "name"]):
            cfile = c
        if not cemo  and any(k in c for k in ["emotion", "duygu", "his", "feeling", "mood", "durum"]):
            cemo  = c

    if not cfile or not cemo:
        print(f"[ERROR] Could not detect columns. Found: {list(df.columns)}")
        return None, None

    print(f"[INFO] File column   : '{cfile}'")
    print(f"[INFO] Emotion column: '{cemo}'")

    df["emotion"]    = df[cemo].apply(norm_emotion)
    df["audio_path"] = df[cfile].apply(lambda f: find_wav(dataset_root, f))

    found = int(df["audio_path"].notna().sum())
    total = len(df)
    print(f"\n[INFO] Audio files found: {found}/{total}")
    if found < total:
        missing = df[df["audio_path"].isna()][cfile].tolist()
        print(f"[WARN] Files not found:")
        for m in missing:
            print(f"       {m}")

    print("\n[INFO] Emotion distribution:")
    print(df["emotion"].value_counts().to_string())

    unknown = df[df["emotion"].str.startswith("UNKNOWN", na=False)]["emotion"].unique()
    if len(unknown):
        print(f"\n[WARN] Unrecognized emotion labels: {list(unknown)}")

    rows = df[df["audio_path"].notna()].reset_index(drop=True)
    if len(rows) == 0:
        print("[ERROR] No audio files found. Check dataset_root path.")
        return None, None

    print(f"\n[INFO] Extracting features from {len(rows)} files ...")
    print("[INFO] Features: Base prosodic + MFCC(13 mean+std) = ~35 features")
    feat_list = []
    for i, row in rows.iterrows():
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  Progress: {i+1}/{len(rows)}", end="\r")
        feat = analyze(row["audio_path"])
        if feat:
            feat["emotion"] = row["emotion"]
            feat["path"]    = row["audio_path"]
            feat_list.append(feat)

    print(f"\n[INFO] Feature extraction done: {len(feat_list)}/{len(rows)} files")
    feat_df = pd.DataFrame(feat_list)

    model = EmotionSVM(C=1.0, gamma="scale")
    print("\n[SVM] Training ...")
    model.fit(feat_df)

    print("\n[INFO] Running predictions ...")
    results = []
    for _, row in feat_df.iterrows():
        feat   = {c: row.get(c, 0.0) for c in ALL_FEATURES}
        pred   = model.predict(feat)
        actual = row["emotion"]
        results.append({
            "actual":    actual,
            "predicted": pred,
            "f0_mean":   row.get("f0_mean"),
            "f0_std":    row.get("f0_std"),
            "zcr_mean":  row.get("zcr_mean"),
            "ste_mean":  row.get("ste_mean"),
            "ok":        pred == actual,
            "path":      row["path"],
        })

    res_df      = pd.DataFrame(results)
    valid       = res_df[res_df["actual"].isin(VALID_EMOTIONS)]
    overall_acc = valid["ok"].mean() * 100

    print(f"\n{'='*55}")
    print(f"  Overall Accuracy (all data) : {overall_acc:.1f}%")
    if model.test_acc is not None:
        print(f"  Held-out Test Accuracy      : {model.test_acc:.1f}%  (honest estimate)")
    print(f"{'='*55}")

    print("\nPer-class accuracy:")
    for emo in VALID_EMOTIONS:
        sub = valid[valid["actual"] == emo]
        if len(sub):
            print(f"  {emo:<12}: {sub['ok'].mean()*100:.1f}%  (n={len(sub)})")

    valid2 = valid[valid["predicted"].isin(VALID_EMOTIONS)]
    print("\nClassification Report:")
    print(classification_report(
        valid2["actual"], valid2["predicted"],
        labels=VALID_EMOTIONS, zero_division=0
    ))

    return res_df, overall_acc


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────
def plot_results(res_df, save_path="phase1_results.png"):
    valid  = res_df[res_df["actual"].isin(VALID_EMOTIONS)]
    valid2 = valid[valid["predicted"].isin(VALID_EMOTIONS)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor(SURFACE)

    def style_ax(ax, title):
        ax.set_facecolor(BG)
        ax.set_title(title, color=TEXT, fontsize=10, pad=6)
        ax.tick_params(colors=DIM, labelsize=8)
        for s in ax.spines.values():
            s.set_edgecolor(CARD)

    for emo in VALID_EMOTIONS:
        sub = valid[valid["actual"] == emo]["f0_mean"].dropna()
        if len(sub):
            axes[0].hist(sub, bins=12, alpha=0.65,
                         color=EMOTION_COLORS[emo], label=emo, edgecolor="none")
    axes[0].legend(fontsize=7, labelcolor=TEXT, facecolor=CARD, edgecolor="none")
    axes[0].set_xlabel("F0 Mean (Hz)", color=DIM, fontsize=8)
    style_ax(axes[0], "F0 Distribution by Emotion")

    cm = confusion_matrix(valid2["actual"], valid2["predicted"], labels=VALID_EMOTIONS)
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(VALID_EMOTIONS, fontsize=6, color=TEXT, rotation=30)
    axes[1].set_yticks(range(5))
    axes[1].set_yticklabels(VALID_EMOTIONS, fontsize=6, color=TEXT)
    for ii in range(5):
        for jj in range(5):
            axes[1].text(jj, ii, str(cm[ii, jj]),
                         ha="center", va="center",
                         color="white", fontsize=9, fontweight="bold")
    axes[1].set_xlabel("Predicted", color=DIM, fontsize=8)
    axes[1].set_ylabel("Actual",    color=DIM, fontsize=8)
    style_ax(axes[1], "Confusion Matrix – SVM (RBF)")

    accs   = []
    colors = []
    for emo in VALID_EMOTIONS:
        sub = valid[valid["actual"] == emo]
        accs.append(sub["ok"].mean() * 100 if len(sub) else 0)
        colors.append(EMOTION_COLORS[emo])

    bars = axes[2].bar(VALID_EMOTIONS, accs, color=colors, edgecolor="none", width=0.5)
    axes[2].set_ylim(0, 115)
    for bar, v in zip(bars, accs):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, v + 2,
            f"{v:.0f}%", ha="center", va="bottom",
            color=TEXT, fontsize=9, fontweight="bold"
        )
    axes[2].tick_params(axis="x", labelsize=7, labelcolor=TEXT, rotation=20)
    style_ax(axes[2], "Per-Class Accuracy")

    plt.tight_layout(pad=1.4)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Plot saved: {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("COE216 Final Project - Phase 1")
    print("Classifier  : SVM with RBF kernel")
    print("Features    : Base prosodic + MFCC(13 mean+std)")
    print("Total feats : ~35")
    print("Emotions    : Neutral / Happy / Angry / Sad / Surprised")
    print("=" * 60)

    EXCEL_PATH   = "Master_Metadata_Final.xlsx"
    DATASET_ROOT = "Dataset"

    if not os.path.isfile(EXCEL_PATH):
        print(f"\n[ERROR] Excel not found: {EXCEL_PATH}")
        sys.exit(1)

    if not os.path.isdir(DATASET_ROOT):
        print(f"\n[ERROR] Dataset folder not found: {DATASET_ROOT}")
        sys.exit(1)

    result = run_batch(EXCEL_PATH, DATASET_ROOT)

    if result[0] is not None:
        res_df, acc = result
        plot_results(res_df, save_path="phase1_results.png")
        res_df.to_csv("phase1_predictions.csv", index=False)
        print("\n[INFO] Saved: phase1_predictions.csv")
        print("[INFO] Saved: phase1_results.png")
        print(f"\n>>> PHASE 1 ACCURACY: {acc:.1f}% <<<")