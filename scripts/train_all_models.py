# train_all_models.py
# trains everything from scratch: ML models, BiLSTM, DistilBERT, and stacking ensemble
# note: the SSL monkey-patch is needed because my corporate wifi blocks huggingface downloads
import gc, json, os, sys, time
from datetime import datetime
from pathlib import Path

# --- SSL fix for corporate proxy (must be before any HF imports) ---
import ssl
_orig_ctx = ssl.create_default_context
def _patched_ctx(*a, **kw):
    ctx = _orig_ctx(*a, **kw)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx
ssl.create_default_context = _patched_ctx
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.preprocessing import preprocess_text

DATASET = Path(__file__).resolve().parent.parent / "app" / "data" / "combined_dataset.csv"
ARTDIR = Path(__file__).resolve().parent.parent / "app" / "models_artifacts"
CHARTS = Path(__file__).resolve().parent.parent / "paper_charts"

MAX_SAMPLES = 20000
BERT_SAMPLES = 3000
BERT_EPOCHS = 2
BERT_BATCH = 16

def metrics(yt, yp, prob=None):
    d = {"accuracy": round(accuracy_score(yt, yp), 4),
         "precision": round(precision_score(yt, yp, zero_division=0), 4),
         "recall": round(recall_score(yt, yp, zero_division=0), 4),
         "f1_score": round(f1_score(yt, yp, zero_division=0), 4)}
    if prob is not None:
        d["auc"] = round(roc_auc_score(yt, prob), 4)
    return d

def main():
    t0 = time.time()
    ARTDIR.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    print("[1/8] Loading dataset...")
    df = pd.read_csv(DATASET)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.dropna(subset=["text","label"])
    df["label"] = df["label"].astype(int)
    full_size = len(df)
    print(f"  {full_size} articles")

    if len(df) > MAX_SAMPLES:
        half = MAX_SAMPLES // 2
        df = pd.concat([
            df[df["label"]==0].sample(n=min(len(df[df["label"]==0]), half), random_state=42),
            df[df["label"]==1].sample(n=min(len(df[df["label"]==1]), half), random_state=42),
        ]).reset_index(drop=True)
        print(f"  Sampled to {len(df)}")

    print("[2/8] Preprocessing...")
    df["processed"] = df["text"].astype(str).apply(preprocess_text)
    df = df[df["processed"].str.len() > 10].reset_index(drop=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["processed"], df["label"], test_size=0.25, random_state=42, stratify=df["label"])
    print(f"  Train={len(X_tr)} Test={len(X_te)}")

    # 2. TF-IDF
    print("[3/8] TF-IDF...")
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    Xtr_tf = vec.fit_transform(X_tr)
    Xte_tf = vec.transform(X_te)

    # 3. ML models
    print("[4/8] ML models...")
    ml = {"logistic_regression": LogisticRegression(max_iter=2000),
          "linear_svm": LinearSVC(max_iter=2000),
          "naive_bayes": MultinomialNB()}
    ml_res, ml_probs = {}, {}
    for n, m in ml.items():
        m.fit(Xtr_tf, y_tr)
        if hasattr(m, "predict_proba"):
            p = m.predict_proba(Xte_tf)[:,1]
        else:
            mg = m.decision_function(Xte_tf)
            p = 1/(1+np.exp(-mg))
        ml_res[n] = metrics(y_te, (p>=0.5).astype(int), p)
        ml_probs[n] = p
        print(f"  {n}: Acc={ml_res[n]['accuracy']:.4f} F1={ml_res[n]['f1_score']:.4f} AUC={ml_res[n]['auc']:.4f}")

    # CV
    print("  5-Fold CV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_tf = vec.transform(df["processed"])
    cv_res = {}
    for n in ml:
        sc = []
        for ti, vi in cv.split(all_tf, df["label"]):
            m2 = type(ml[n])(**ml[n].get_params())
            m2.fit(all_tf[ti], df["label"].iloc[ti])
            sc.append(accuracy_score(df["label"].iloc[vi], m2.predict(all_tf[vi])))
        cv_res[n] = {"mean": round(np.mean(sc),4), "std": round(np.std(sc),4)}
        print(f"    {n}: {cv_res[n]['mean']*100:.2f}% +/- {cv_res[n]['std']*100:.2f}%")

    joblib.dump(vec, ARTDIR/"vectorizer.joblib")
    joblib.dump(ml, ARTDIR/"ml_models.joblib")

    # 4. BiLSTM
    print("[5/8] BiLSTM...")
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Embedding
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    tok = Tokenizer(num_words=8000, oov_token="<OOV>")
    tok.fit_on_texts(X_tr.tolist())
    Xtr_s = pad_sequences(tok.texts_to_sequences(X_tr.tolist()), maxlen=200, padding="post")
    Xte_s = pad_sequences(tok.texts_to_sequences(X_te.tolist()), maxlen=200, padding="post")

    lstm = Sequential([
        Embedding(8000, 64, input_length=200),
        Bidirectional(LSTM(64)),
        Dropout(0.3), Dense(32, activation="relu"),
        Dropout(0.2), Dense(1, activation="sigmoid")])
    lstm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    lstm.fit(Xtr_s, y_tr, epochs=5, batch_size=32, validation_split=0.15, verbose=1,
             callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)])

    dl_p = lstm.predict(Xte_s, verbose=0).flatten()
    dl_res = metrics(y_te, (dl_p>=0.5).astype(int), dl_p)
    print(f"  BiLSTM: Acc={dl_res['accuracy']:.4f} F1={dl_res['f1_score']:.4f} AUC={dl_res['auc']:.4f}")

    joblib.dump(tok, ARTDIR/"dl_tokenizer.joblib")
    lstm.save(ARTDIR/"dl_lstm.keras")

    # Free TF
    del lstm; tf.keras.backend.clear_session(); gc.collect()
    print("  TF freed.")

    # 5. DistilBERT
    print(f"[6/8] DistilBERT ({BERT_SAMPLES} samples, {BERT_EPOCHS} epochs)...")
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

    btok = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    bmod = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    # Freeze all except last transformer layer + classifier
    for nm, par in bmod.named_parameters():
        if "layer.5" not in nm and "classifier" not in nm and "pre_classifier" not in nm:
            par.requires_grad = False
    trainable = sum(p.numel() for p in bmod.parameters() if p.requires_grad)
    total = sum(p.numel() for p in bmod.parameters())
    print(f"  Trainable: {trainable:,}/{total:,} ({trainable/total*100:.1f}%)")

    class DS(Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.t, self.l, self.tk = texts, labels, tokenizer
        def __len__(self): return len(self.t)
        def __getitem__(self, i):
            e = self.tk(str(self.t[i]), truncation=True, padding="max_length", max_length=128, return_tensors="pt")
            return {"input_ids": e["input_ids"].squeeze(0),
                    "attention_mask": e["attention_mask"].squeeze(0),
                    "labels": torch.tensor(int(self.l[i]), dtype=torch.long)}

    train_dl = DataLoader(DS(X_tr.values[:BERT_SAMPLES], y_tr.values[:BERT_SAMPLES], btok),
                          batch_size=BERT_BATCH, shuffle=True)
    opt = torch.optim.AdamW([p for p in bmod.parameters() if p.requires_grad], lr=2e-5)
    bmod.train()
    for ep in range(BERT_EPOCHS):
        tloss = 0
        for bi, batch in enumerate(train_dl):
            opt.zero_grad()
            out = bmod(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            out.loss.backward(); opt.step(); tloss += out.loss.item()
            if (bi+1) % 30 == 0:
                print(f"    Ep{ep+1} batch {bi+1}/{len(train_dl)} loss={out.loss.item():.4f}")
        print(f"  Epoch {ep+1} avg loss: {tloss/len(train_dl):.4f}")

    print("  Evaluating BERT...")
    bmod.eval()
    test_dl = DataLoader(DS(X_te.values, y_te.values, btok), batch_size=BERT_BATCH)
    bp, bpreds = [], []
    with torch.no_grad():
        for batch in test_dl:
            out = bmod(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            pr = torch.softmax(out.logits, dim=1)[:,1].numpy()
            bp.extend(pr); bpreds.extend((pr>=0.5).astype(int))
    bert_probs = np.array(bp)
    bert_res = metrics(y_te, np.array(bpreds), bert_probs)
    print(f"  DistilBERT: Acc={bert_res['accuracy']:.4f} F1={bert_res['f1_score']:.4f} AUC={bert_res['auc']:.4f}")

    bd = ARTDIR/"distilbert"; bd.mkdir(exist_ok=True)
    bmod.save_pretrained(str(bd)); btok.save_pretrained(str(bd))

    # 6. Stacking
    print("[7/8] Stacking ensemble...")
    dl_tok2 = joblib.load(ARTDIR/"dl_tokenizer.joblib")
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences as ps2
    lstm2 = load_model(ARTDIR/"dl_lstm.keras")
    dl_p2 = lstm2.predict(ps2(dl_tok2.texts_to_sequences(X_te.tolist()), maxlen=200, padding="post"), verbose=0).flatten()

    stack = np.column_stack([ml_probs["logistic_regression"], ml_probs["linear_svm"],
                             ml_probs["naive_bayes"], dl_p2, bert_probs])
    n_mt = int(len(stack)*0.7)
    meta = LogisticRegression(max_iter=1000)
    meta.fit(stack[:n_mt], y_te.values[:n_mt])
    mp = meta.predict_proba(stack[n_mt:])[:,1]
    stack_res = metrics(y_te.values[n_mt:], (mp>=0.5).astype(int), mp)
    print(f"  Stacking: Acc={stack_res['accuracy']:.4f} F1={stack_res['f1_score']:.4f} AUC={stack_res['auc']:.4f}")

    # Weighted ensemble
    af1 = {"logistic_regression": ml_res["logistic_regression"]["f1_score"],
           "linear_svm": ml_res["linear_svm"]["f1_score"],
           "naive_bayes": ml_res["naive_bayes"]["f1_score"],
           "bilstm": dl_res["f1_score"], "distilbert": bert_res["f1_score"]}
    tf1 = sum(af1.values())
    wts = {k: v/tf1 for k,v in af1.items()}
    wp = sum(wts[k]*ml_probs[k][n_mt:] for k in ml_probs) + wts["bilstm"]*dl_p2[n_mt:] + wts["distilbert"]*bert_probs[n_mt:]
    wt_res = metrics(y_te.values[n_mt:], (wp>=0.5).astype(int), wp)
    print(f"  Weighted: Acc={wt_res['accuracy']:.4f} F1={wt_res['f1_score']:.4f} AUC={wt_res['auc']:.4f}")

    joblib.dump(meta, ARTDIR/"meta_learner.joblib")

    # 7. Save metadata
    best_ml = max(ml_res, key=lambda n: ml_res[n]["f1_score"])
    metadata = {
        "trained_at": datetime.utcnow().isoformat(),
        "dataset_size": full_size,
        "dataset_sources": ["WELFake","ISOT","FakeNewsNet"],
        "labels": {"real":0,"fake":1},
        "best_ml_model": best_ml,
        "ml_models": ml_res,
        "dl_model": "bilstm",
        "bert_model": "distilbert",
        "performance": {"ml": ml_res[best_ml], "dl": dl_res, "bert": bert_res,
                        "stacking_ensemble": stack_res, "weighted_ensemble": wt_res},
        "per_model_weights": {k: round(v,4) for k,v in wts.items()},
        "cv_results": cv_res,
        "config": {"max_samples": MAX_SAMPLES, "bert_samples": BERT_SAMPLES,
                   "bert_epochs": BERT_EPOCHS, "tfidf_features": 5000,
                   "lstm_vocab": 8000, "lstm_maxlen": 200},
    }
    (ARTDIR/"metadata.json").write_text(json.dumps(metadata, indent=2))

    # 8. Summary
    print("\n" + "="*65)
    print(f"{'Model':<22} {'Acc':>7} {'F1':>7} {'AUC':>7}")
    print("-"*65)
    for n in ml_res: print(f"{n:<22} {ml_res[n]['accuracy']*100:>6.2f}% {ml_res[n]['f1_score']*100:>6.2f}% {ml_res[n]['auc']*100:>6.2f}%")
    print(f"{'BiLSTM':<22} {dl_res['accuracy']*100:>6.2f}% {dl_res['f1_score']*100:>6.2f}% {dl_res['auc']*100:>6.2f}%")
    print(f"{'DistilBERT':<22} {bert_res['accuracy']*100:>6.2f}% {bert_res['f1_score']*100:>6.2f}% {bert_res['auc']*100:>6.2f}%")
    print("-"*65)
    print(f"{'Stacking Ensemble':<22} {stack_res['accuracy']*100:>6.2f}% {stack_res['f1_score']*100:>6.2f}% {stack_res['auc']*100:>6.2f}%")
    print(f"{'Weighted Ensemble':<22} {wt_res['accuracy']*100:>6.2f}% {wt_res['f1_score']*100:>6.2f}% {wt_res['auc']*100:>6.2f}%")
    print("="*65)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")

    # Charts
    print("[8/8] Charts...")
    make_charts(ml_res, dl_res, bert_res, stack_res, wt_res, df)
    print("All done!")

def make_charts(ml_res, dl_res, bert_res, stack_res, wt_res, df):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = {"LR": ml_res["logistic_regression"], "SVM": ml_res["linear_svm"],
              "NB": ml_res["naive_bayes"], "BiLSTM": dl_res, "BERT": bert_res,
              "Stack": stack_res, "Weighted": wt_res}
    fig, ax = plt.subplots(figsize=(10,5))
    x = np.arange(len(models)); w=0.25
    ax.bar(x-w, [m["accuracy"]*100 for m in models.values()], w, label="Accuracy", color="#2196F3")
    ax.bar(x, [m["f1_score"]*100 for m in models.values()], w, label="F1", color="#4CAF50")
    ax.bar(x+w, [m.get("auc",0)*100 for m in models.values()], w, label="AUC", color="#FF9800")
    ax.set_xticks(x); ax.set_xticklabels(models.keys()); ax.legend(); ax.set_ylim(60,100)
    ax.set_title("Model Performance Comparison"); plt.tight_layout()
    fig.savefig(CHARTS/"performance_comparison.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1,2, figsize=(10,4))
    lc = df["label"].value_counts()
    ax[0].pie([lc.get(0,0), lc.get(1,0)], labels=["Real","Fake"], autopct="%1.1f%%", colors=["#4CAF50","#F44336"])
    ax[0].set_title("Label Distribution")
    if "source" in df.columns:
        sc = df["source"].value_counts()
        ax[1].bar(sc.index, sc.values, color=["#2196F3","#4CAF50","#FF9800"])
        ax[1].set_title("Articles per Source")
    plt.tight_layout(); fig.savefig(CHARTS/"dataset_distribution.png", dpi=150); plt.close()

if __name__ == "__main__":
    main()
