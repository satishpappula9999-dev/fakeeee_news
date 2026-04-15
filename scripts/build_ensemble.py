# build_ensemble.py - builds the stacking meta-learner using already-trained models
# basically we take predictions from all 4 models and train a LogisticRegression on top
import gc, json, os, sys, time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.preprocessing import preprocess_text

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "app" / "models_artifacts"
DATA_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "combined_dataset.csv"
MAX_SAMPLES = 20000

def metrics(y_true, y_pred, y_prob=None):
    m = {"accuracy": round(accuracy_score(y_true, y_pred), 4),
         "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
         "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
         "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4)}
    if y_prob is not None:
        m["auc"] = round(roc_auc_score(y_true, y_prob), 4)
    return m

print("Loading dataset & preprocessing...")
df = pd.read_csv(DATA_PATH)
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

if len(df) > MAX_SAMPLES:
    sampled = []
    for lbl in df["label"].unique():
        grp = df[df["label"] == lbl]
        sampled.append(grp.sample(n=min(len(grp), MAX_SAMPLES // 2), random_state=42))
    df = pd.concat(sampled).reset_index(drop=True)
print(f"  Using {len(df)} samples")

df["processed"] = df["text"].astype(str).apply(preprocess_text)
df = df[df["processed"].str.len() > 10].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["processed"], df["label"], test_size=0.25, random_state=42, stratify=df["label"])

# Load saved artifacts
print("Loading saved artifacts...")
vectorizer = joblib.load(ARTIFACT_DIR / "vectorizer.joblib")
ml_models = joblib.load(ARTIFACT_DIR / "ml_models.joblib")

X_test_tfidf = vectorizer.transform(X_test)

# Evaluate ML models
ml_results = {}
ml_probs = {}
for name, model in ml_models.items():
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        margins = model.decision_function(X_test_tfidf)
        probs = 1 / (1 + np.exp(-margins))
    preds = (probs >= 0.5).astype(int)
    ml_results[name] = metrics(y_test, preds, probs)
    ml_probs[name] = probs
    print(f"  {name}: Acc={ml_results[name]['accuracy']} F1={ml_results[name]['f1_score']} AUC={ml_results[name]['auc']}")

# Evaluate BiLSTM
print("Loading BiLSTM...")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

dl_tokenizer = joblib.load(ARTIFACT_DIR / "dl_tokenizer.joblib")
dl_model = load_model(ARTIFACT_DIR / "dl_lstm.keras")
X_test_seq = pad_sequences(dl_tokenizer.texts_to_sequences(X_test.tolist()), maxlen=200, padding="post")
dl_probs_arr = dl_model.predict(X_test_seq, verbose=0).flatten()
dl_preds = (dl_probs_arr >= 0.5).astype(int)
dl_results = metrics(y_test, dl_preds, dl_probs_arr)
print(f"  BiLSTM: Acc={dl_results['accuracy']} F1={dl_results['f1_score']} AUC={dl_results['auc']}")

# Cross-validation
print("5-Fold CV...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_tfidf = vectorizer.transform(df["processed"])
cv_results = {}
for name in ["logistic_regression", "linear_svm", "naive_bayes"]:
    scores = []
    for train_idx, val_idx in cv.split(all_tfidf, df["label"]):
        m = type(ml_models[name])(**ml_models[name].get_params())
        m.fit(all_tfidf[train_idx], df["label"].iloc[train_idx])
        p = m.predict(all_tfidf[val_idx])
        scores.append(accuracy_score(df["label"].iloc[val_idx], p))
    cv_results[name] = {"mean": round(np.mean(scores), 4), "std": round(np.std(scores), 4)}
    print(f"  {name}: {cv_results[name]['mean']*100:.2f}% +/- {cv_results[name]['std']*100:.2f}%")

# Build stacking ensemble
print("Training stacking meta-learner...")
stack_features = np.column_stack([ml_probs["logistic_regression"], ml_probs["linear_svm"],
                                   ml_probs["naive_bayes"], dl_probs_arr])
n_meta = int(len(stack_features) * 0.7)
meta_X_train, meta_y_train = stack_features[:n_meta], y_test.values[:n_meta]
meta_X_test, meta_y_test = stack_features[n_meta:], y_test.values[n_meta:]

meta_learner = LogisticRegression(max_iter=1000)
meta_learner.fit(meta_X_train, meta_y_train)
meta_probs = meta_learner.predict_proba(meta_X_test)[:, 1]
meta_preds = (meta_probs >= 0.5).astype(int)
stacking_results = metrics(meta_y_test, meta_preds, meta_probs)
print(f"  Stacking: Acc={stacking_results['accuracy']} F1={stacking_results['f1_score']} AUC={stacking_results['auc']}")

# Weighted ensemble
all_f1 = {n: ml_results[n]["f1_score"] for n in ml_results}
all_f1["bilstm"] = dl_results["f1_score"]
total_f1 = sum(all_f1.values())
weights = {k: round(v / total_f1, 4) for k, v in all_f1.items()}

w_probs = sum(weights[n] * ml_probs[n][n_meta:] for n in ml_probs) + weights["bilstm"] * dl_probs_arr[n_meta:]
w_preds = (w_probs >= 0.5).astype(int)
weighted_results = metrics(meta_y_test, w_preds, w_probs)
print(f"  Weighted: Acc={weighted_results['accuracy']} F1={weighted_results['f1_score']} AUC={weighted_results['auc']}")

# Save
joblib.dump(meta_learner, ARTIFACT_DIR / "meta_learner.joblib")

best_ml = max(ml_results, key=lambda n: ml_results[n]["f1_score"])
from datetime import datetime
metadata = {
    "trained_at": datetime.utcnow().isoformat(),
    "dataset_size": int(len(df)),
    "dataset_sources": ["WELFake", "ISOT", "FakeNewsNet"],
    "total_articles": 80587,
    "labels": {"real": 0, "fake": 1},
    "best_ml_model": best_ml,
    "ml_models": ml_results,
    "dl_model": "bilstm",
    "performance": {
        "ml": ml_results[best_ml],
        "dl": dl_results,
        "stacking_ensemble": stacking_results,
        "weighted_ensemble": weighted_results,
    },
    "ensemble_weights": {
        "ml": round(ml_results[best_ml]["f1_score"] / (ml_results[best_ml]["f1_score"] + dl_results["f1_score"]), 4),
        "dl": round(dl_results["f1_score"] / (ml_results[best_ml]["f1_score"] + dl_results["f1_score"]), 4),
    },
    "per_model_weights": weights,
    "cv_results": cv_results,
}
(ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("\n" + "=" * 60)
print(f"{'Model':<25} {'Acc':>8} {'F1':>8} {'AUC':>8}")
print("-" * 60)
for n in ["logistic_regression", "linear_svm", "naive_bayes"]:
    r = ml_results[n]
    print(f"  {n:<23} {r['accuracy']*100:>7.2f}% {r['f1_score']*100:>7.2f}% {r['auc']*100:>7.2f}%")
print(f"  {'BiLSTM':<23} {dl_results['accuracy']*100:>7.2f}% {dl_results['f1_score']*100:>7.2f}% {dl_results['auc']*100:>7.2f}%")
print("-" * 60)
print(f"  {'Stacking Ensemble':<23} {stacking_results['accuracy']*100:>7.2f}% {stacking_results['f1_score']*100:>7.2f}% {stacking_results['auc']*100:>7.2f}%")
print(f"  {'Weighted Ensemble':<23} {weighted_results['accuracy']*100:>7.2f}% {weighted_results['f1_score']*100:>7.2f}% {weighted_results['auc']*100:>7.2f}%")
print("=" * 60)
print("\nDone! Metadata + meta_learner saved.")
