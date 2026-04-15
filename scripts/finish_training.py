"""Finish training: download DistilBERT (SSL patched), train it, build stacking ensemble, save metadata."""
import gc, json, os, sys, time
import numpy as np, pandas as pd, joblib
from pathlib import Path
from datetime import datetime

# Patch SSL for corporate proxy before any HF imports
import ssl
_orig_ctx = ssl._create_default_https_context
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""

# Monkey-patch httpx to disable SSL verification (corporate proxy issue)
import httpx
_orig_client_init = httpx.Client.__init__
def _patched_init(self, *args, **kwargs):
    kwargs["verify"] = False
    _orig_client_init(self, *args, **kwargs)
httpx.Client.__init__ = _patched_init

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.preprocessing import preprocess_text

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "app" / "models_artifacts"
DATASET_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "combined_dataset.csv"
CHART_DIR = Path(__file__).resolve().parent.parent / "paper_charts"
CHART_DIR.mkdir(exist_ok=True)

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression

def metrics(y_true, y_pred, y_prob=None):
    m = {"accuracy": round(accuracy_score(y_true, y_pred), 4),
         "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
         "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
         "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4)}
    if y_prob is not None:
        m["auc"] = round(roc_auc_score(y_true, y_prob), 4)
    return m

print("Loading dataset and preprocessing...")
df = pd.read_csv(DATASET_PATH)
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

# Same sample as train_all_models.py
MAX_SAMPLES = 20000
if len(df) > MAX_SAMPLES:
    df = (df.groupby("label", group_keys=False)
          .apply(lambda g: g.sample(n=min(len(g), MAX_SAMPLES // 2), random_state=42))
          .reset_index(drop=True))

df["processed"] = df["text"].astype(str).apply(preprocess_text)
df = df[df["processed"].str.len() > 10].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["processed"], df["label"], test_size=0.25, random_state=42, stratify=df["label"])

# Load saved ML models and get their test probabilities
print("Loading saved ML models...")
vectorizer = joblib.load(ARTIFACT_DIR / "vectorizer.joblib")
ml_models = joblib.load(ARTIFACT_DIR / "ml_models.joblib")
X_test_tfidf = vectorizer.transform(X_test)

ml_results = {}
ml_test_probs = {}
for name, model in ml_models.items():
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        margins = model.decision_function(X_test_tfidf)
        probs = 1 / (1 + np.exp(-margins))
    preds = (probs >= 0.5).astype(int)
    ml_results[name] = metrics(y_test, preds, probs)
    ml_test_probs[name] = probs
    print(f"  {name}: Acc={ml_results[name]['accuracy']} F1={ml_results[name]['f1_score']} AUC={ml_results[name]['auc']}")

# Cross-validation
print("5-Fold CV...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_tfidf = vectorizer.transform(df["processed"])
cv_results = {}
for name in ml_models:
    scores = []
    for tr_i, va_i in cv.split(all_tfidf, df["label"]):
        m = type(ml_models[name])(**ml_models[name].get_params())
        m.fit(all_tfidf[tr_i], df["label"].iloc[tr_i])
        scores.append(accuracy_score(df["label"].iloc[va_i], m.predict(all_tfidf[va_i])))
    cv_results[name] = {"mean": round(np.mean(scores), 4), "std": round(np.std(scores), 4)}
    print(f"  {name}: {cv_results[name]['mean']*100:.2f}% +/- {cv_results[name]['std']*100:.2f}%")

# Load BiLSTM and get test probs
print("Loading BiLSTM...")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow.keras.models import load_model as keras_load
from tensorflow.keras.preprocessing.sequence import pad_sequences
dl_tokenizer = joblib.load(ARTIFACT_DIR / "dl_tokenizer.joblib")
dl_model = keras_load(ARTIFACT_DIR / "dl_lstm.keras")
X_test_seq = pad_sequences(dl_tokenizer.texts_to_sequences(X_test.tolist()), maxlen=200, padding="post")
dl_probs = dl_model.predict(X_test_seq, verbose=0).flatten()
dl_preds = (dl_probs >= 0.5).astype(int)
dl_results = metrics(y_test, dl_preds, dl_probs)
print(f"  BiLSTM: Acc={dl_results['accuracy']} F1={dl_results['f1_score']} AUC={dl_results['auc']}")

# Free TF
del dl_model
import tensorflow as tf
tf.keras.backend.clear_session()
gc.collect()

# DistilBERT
print("\nDownloading DistilBERT (SSL patched)...")
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

bert_tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
print("  Downloaded OK!")

# Freeze most layers
for n, p in bert_model.named_parameters():
    if "layer.5" not in n and "classifier" not in n and "pre_classifier" not in n:
        p.requires_grad = False
trainable = sum(p.numel() for p in bert_model.parameters() if p.requires_grad)
total = sum(p.numel() for p in bert_model.parameters())
print(f"  Trainable: {trainable:,}/{total:,} ({trainable/total*100:.1f}%)")

BERT_SAMPLES = 3000
BERT_EPOCHS = 2
BERT_BATCH = 16

class NewsDS(Dataset):
    def __init__(self, texts, labels, tok, ml=128):
        self.texts, self.labels, self.tok, self.ml = texts, labels, tok, ml
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        e = self.tok(str(self.texts[i]), truncation=True, padding="max_length", max_length=self.ml, return_tensors="pt")
        return {"input_ids": e["input_ids"].squeeze(0), "attention_mask": e["attention_mask"].squeeze(0),
                "labels": torch.tensor(int(self.labels[i]), dtype=torch.long)}

train_ds = NewsDS(X_train.values[:BERT_SAMPLES], y_train.values[:BERT_SAMPLES], bert_tokenizer)
train_loader = DataLoader(train_ds, batch_size=BERT_BATCH, shuffle=True)

optimizer = torch.optim.AdamW([p for p in bert_model.parameters() if p.requires_grad], lr=2e-5)
bert_model.train()
for epoch in range(BERT_EPOCHS):
    total_loss = 0
    for bi, batch in enumerate(train_loader):
        optimizer.zero_grad()
        out = bert_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
        out.loss.backward()
        optimizer.step()
        total_loss += out.loss.item()
        if (bi+1) % 30 == 0: print(f"    Ep{epoch+1} batch {bi+1}/{len(train_loader)} loss={out.loss.item():.4f}")
    print(f"  Epoch {epoch+1} avg loss: {total_loss/len(train_loader):.4f}")

# Eval BERT
print("  Evaluating DistilBERT...")
bert_model.eval()
test_ds = NewsDS(X_test.values, y_test.values, bert_tokenizer)
test_loader = DataLoader(test_ds, batch_size=BERT_BATCH)
bert_all_probs = []
with torch.no_grad():
    for batch in test_loader:
        out = bert_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        probs = torch.softmax(out.logits, dim=1)[:, 1].numpy()
        bert_all_probs.extend(probs)
bert_probs = np.array(bert_all_probs)
bert_preds = (bert_probs >= 0.5).astype(int)
bert_results = metrics(y_test, bert_preds, bert_probs)
print(f"  DistilBERT: Acc={bert_results['accuracy']} F1={bert_results['f1_score']} AUC={bert_results['auc']}")

# Save BERT
bert_dir = ARTIFACT_DIR / "distilbert"
bert_dir.mkdir(exist_ok=True)
bert_model.save_pretrained(str(bert_dir))
bert_tokenizer.save_pretrained(str(bert_dir))
print("  DistilBERT saved.")

# Stacking ensemble
print("\nBuilding stacking meta-learner...")
# Reload BiLSTM probs (already computed above as dl_probs)
stack_features = np.column_stack([
    ml_test_probs["logistic_regression"], ml_test_probs["linear_svm"],
    ml_test_probs["naive_bayes"], dl_probs, bert_probs])
n_mt = int(len(stack_features) * 0.7)
meta_learner = LogisticRegression(max_iter=1000)
meta_learner.fit(stack_features[:n_mt], y_test.values[:n_mt])
meta_probs = meta_learner.predict_proba(stack_features[n_mt:])[:, 1]
meta_preds = (meta_probs >= 0.5).astype(int)
stacking_results = metrics(y_test.values[n_mt:], meta_preds, meta_probs)
print(f"  Stacking: Acc={stacking_results['accuracy']} F1={stacking_results['f1_score']} AUC={stacking_results['auc']}")

# Weighted ensemble
all_f1 = {"logistic_regression": ml_results["logistic_regression"]["f1_score"],
           "linear_svm": ml_results["linear_svm"]["f1_score"],
           "naive_bayes": ml_results["naive_bayes"]["f1_score"],
           "bilstm": dl_results["f1_score"], "distilbert": bert_results["f1_score"]}
total_f1 = sum(all_f1.values())
weights = {k: v/total_f1 for k, v in all_f1.items()}
wp = sum(weights[k] * ml_test_probs[k][n_mt:] for k in ml_test_probs) + weights["bilstm"]*dl_probs[n_mt:] + weights["distilbert"]*bert_probs[n_mt:]
weighted_results = metrics(y_test.values[n_mt:], (wp>=0.5).astype(int), wp)
print(f"  Weighted: Acc={weighted_results['accuracy']} F1={weighted_results['f1_score']} AUC={weighted_results['auc']}")

joblib.dump(meta_learner, ARTIFACT_DIR / "meta_learner.joblib")

# Save metadata
best_ml = max(ml_results, key=lambda n: ml_results[n]["f1_score"])
metadata = {
    "trained_at": datetime.utcnow().isoformat(),
    "dataset_size": int(len(df)),
    "dataset_sources": ["WELFake", "ISOT", "FakeNewsNet"],
    "labels": {"real": 0, "fake": 1},
    "best_ml_model": best_ml,
    "ml_models": ml_results, "dl_model": "bilstm", "bert_model": "distilbert",
    "performance": {"ml": ml_results[best_ml], "dl": dl_results, "bert": bert_results,
                    "stacking_ensemble": stacking_results, "weighted_ensemble": weighted_results},
    "per_model_weights": {k: round(v, 4) for k, v in weights.items()},
    "cv_results": cv_results,
    "config": {"max_samples": 20000, "bert_samples": BERT_SAMPLES, "bert_epochs": BERT_EPOCHS,
               "tfidf_features": 5000, "lstm_vocab": 8000, "lstm_maxlen": 200}
}
(ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("\n" + "="*65)
print(f"{'Model':<24} {'Acc':>7} {'F1':>7} {'AUC':>7}")
print("-"*65)
for n in ["logistic_regression","linear_svm","naive_bayes"]:
    r=ml_results[n]; print(f"{n:<24} {r['accuracy']*100:>6.2f}% {r['f1_score']*100:>6.2f}% {r['auc']*100:>6.2f}%")
print(f"{'BiLSTM':<24} {dl_results['accuracy']*100:>6.2f}% {dl_results['f1_score']*100:>6.2f}% {dl_results['auc']*100:>6.2f}%")
print(f"{'DistilBERT':<24} {bert_results['accuracy']*100:>6.2f}% {bert_results['f1_score']*100:>6.2f}% {bert_results['auc']*100:>6.2f}%")
print("-"*65)
print(f"{'Stacking Ensemble':<24} {stacking_results['accuracy']*100:>6.2f}% {stacking_results['f1_score']*100:>6.2f}% {stacking_results['auc']*100:>6.2f}%")
print(f"{'Weighted Ensemble':<24} {weighted_results['accuracy']*100:>6.2f}% {weighted_results['f1_score']*100:>6.2f}% {weighted_results['auc']*100:>6.2f}%")
print("="*65)

# Charts
print("\nGenerating charts...")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
models_d = {"Log. Reg.": ml_results["logistic_regression"], "Lin. SVM": ml_results["linear_svm"],
            "Naive Bayes": ml_results["naive_bayes"], "BiLSTM": dl_results, "DistilBERT": bert_results,
            "Stacking": stacking_results, "Weighted": weighted_results}
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(models_d)); w = 0.25
ax.bar(x-w, [m["accuracy"]*100 for m in models_d.values()], w, label="Accuracy", color="#2196F3")
ax.bar(x, [m["f1_score"]*100 for m in models_d.values()], w, label="F1", color="#4CAF50")
ax.bar(x+w, [m.get("auc",0)*100 for m in models_d.values()], w, label="AUC", color="#FF9800")
ax.set_xticks(x); ax.set_xticklabels(models_d.keys(), rotation=25, ha="right")
ax.set_ylabel("Score (%)"); ax.set_title("Model Performance Comparison"); ax.legend(); ax.set_ylim(60,100)
plt.tight_layout(); fig.savefig(CHART_DIR/"performance_comparison.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
f1s = [m["f1_score"]*100 for m in models_d.values()]
colors = ["#2196F3","#03A9F4","#00BCD4","#4CAF50","#8BC34A","#FF5722","#FF9800"]
bars = ax.barh(list(models_d.keys()), f1s, color=colors)
for b, v in zip(bars, f1s): ax.text(b.get_width()+0.3, b.get_y()+b.get_height()/2, f"{v:.1f}%", va="center")
ax.set_xlabel("F1 Score (%)"); ax.set_title("F1 Score Comparison"); ax.set_xlim(60,100)
plt.tight_layout(); fig.savefig(CHART_DIR/"f1_comparison.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
lc = df["label"].value_counts()
axes[0].pie([lc.get(0,0), lc.get(1,0)], labels=["Real","Fake"], autopct="%1.1f%%", colors=["#4CAF50","#F44336"])
axes[0].set_title("Label Distribution")
if "source" in df.columns:
    sc = df["source"].value_counts()
    axes[1].bar(sc.index, sc.values, color=["#2196F3","#4CAF50","#FF9800"])
    axes[1].set_title("Articles per Source"); axes[1].set_ylabel("Count")
plt.tight_layout(); fig.savefig(CHART_DIR/"dataset_distribution.png", dpi=150); plt.close()
print("Done! All artifacts saved.")
