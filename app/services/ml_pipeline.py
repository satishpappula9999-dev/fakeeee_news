# ml_pipeline.py
# this file has all the model training and prediction logic
# ref: sklearn docs, keras docs, some stackoverflow answers lol

from __future__ import annotations

import copy
import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .preprocessing import get_word_frequency, preprocess_text


class HybridFakeNewsService:
    """Main class that handles everything related to the ML pipeline."""

    def __init__(self, app=None):
        self.app = None
        self.artifact_dir = None
        self.dataset_path = None
        # keep these in memory so we dont have to load from disk every request
        self._vectorizer = None
        self._ml_models = None
        self._dl_tokenizer = None
        self._dl_model = None
        self._meta_learner = None
        self._metadata = None
        if app is not None:
            self.init_app(app)

    @classmethod
    def from_app(cls, app) -> "HybridFakeNewsService":
        # make sure we reuse the same instance so models stay in memory
        detector = app.extensions.get("hybrid_detector")
        if detector is None:
            detector = cls(app)
            app.extensions["hybrid_detector"] = detector
        return detector

    def init_app(self, app) -> None:
        self.app = app
        self.artifact_dir = Path(app.config["MODEL_ARTIFACTS_DIR"])
        self.dataset_path = Path(app.config["DATASET_PATH"])

    def ensure_model_artifacts(self) -> None:
        # if any of these files are missing we have to retrain everything
        required_files = [
            self.artifact_dir / "vectorizer.joblib",
            self.artifact_dir / "ml_models.joblib",
            self.artifact_dir / "dl_tokenizer.joblib",
            self.artifact_dir / "dl_lstm.keras",
            self.artifact_dir / "meta_learner.joblib",
            self.artifact_dir / "metadata.json",
        ]
        if all(path.exists() for path in required_files):
            return
        self.train_models()

    def train_models(self) -> None:
        # WARNING: this is slow! only runs when model files are missing
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Embedding
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.preprocessing.text import Tokenizer

        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        MAX_TRAINING_SAMPLES = 20000  # dont go higher, my laptop cant handle it

        dataset = pd.read_csv(self.dataset_path)
        # WELFake has some weird unnamed index columns
        dataset = dataset.loc[:, ~dataset.columns.str.contains("^Unnamed")]
        dataset = dataset.dropna(subset=["text", "label"])
        dataset["label"] = dataset["label"].astype(int)

        # take a random subset if the dataset is too large
        if len(dataset) > MAX_TRAINING_SAMPLES:
            dataset = (
                dataset.groupby("label", group_keys=False)
                .apply(lambda g: g.sample(n=min(len(g), MAX_TRAINING_SAMPLES // 2), random_state=42))
                .reset_index(drop=True)
            )

        dataset["processed_text"] = dataset["text"].astype(str).apply(preprocess_text)

        x_train, x_test, y_train, y_test = train_test_split(
            dataset["processed_text"],
            dataset["label"].astype(int),
            test_size=0.25,
            random_state=42,
            stratify=dataset["label"].astype(int),
        )

        # convert text to tfidf features (unigrams + bigrams)
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        x_train_tfidf = vectorizer.fit_transform(x_train)
        x_test_tfidf = vectorizer.transform(x_test)

        # --- train the three ML models ---
        logistic_model = LogisticRegression(max_iter=2000)
        logistic_model.fit(x_train_tfidf, y_train)

        svm_model = LinearSVC()
        svm_model.fit(x_train_tfidf, y_train)

        nb_model = MultinomialNB()
        nb_model.fit(x_train_tfidf, y_train)

        ml_models = {
            "logistic_regression": logistic_model,
            "linear_svm": svm_model,
            "naive_bayes": nb_model,
        }

        # check how each model does on test data
        ml_results = {}
        for name, model in ml_models.items():
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(x_test_tfidf)[:, 1]
            else:
                # SVM doesnt give probabilities directly, have to convert
                margins = model.decision_function(x_test_tfidf)
                probabilities = 1 / (1 + np.exp(-margins))
            predictions = (probabilities >= 0.5).astype(int)
            ml_results[name] = self._compute_metrics(y_test, predictions)

        best_ml_name = max(ml_results, key=lambda name: ml_results[name]["f1_score"])

        # --- BiLSTM part ---
        # tokenize for the neural network (separate from tfidf)
        tokenizer = Tokenizer(num_words=8000, oov_token="<OOV>")
        tokenizer.fit_on_texts(x_train.tolist())
        x_train_seq = pad_sequences(tokenizer.texts_to_sequences(x_train.tolist()), maxlen=200, padding="post")
        x_test_seq = pad_sequences(tokenizer.texts_to_sequences(x_test.tolist()), maxlen=200, padding="post")

        dl_model = Sequential(
            [
                Embedding(input_dim=8000, output_dim=64, input_length=200),
                Bidirectional(LSTM(64, return_sequences=False)),
                Dropout(0.3),
                Dense(32, activation="relu"),
                Dropout(0.2),
                Dense(1, activation="sigmoid"),
            ]
        )
        dl_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        dl_model.fit(
            x_train_seq,
            y_train,
            epochs=5,
            batch_size=32,
            validation_split=0.15,
            verbose=0,
            callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        )
        dl_probabilities = dl_model.predict(x_test_seq, verbose=0).flatten()
        dl_predictions = (dl_probabilities >= 0.5).astype(int)
        dl_results = self._compute_metrics(y_test, dl_predictions)

        # calculate how much each model should contribute to ensemble
        # better f1 = higher weight (makes sense right?)
        all_f1 = {name: ml_results[name]["f1_score"] for name in ml_results}
        all_f1["bilstm"] = dl_results["f1_score"]
        total_f1 = max(sum(all_f1.values()), 0.001)
        per_model_weights = {name: f1 / total_f1 for name, f1 in all_f1.items()}

        ml_f1 = ml_results[best_ml_name]["f1_score"]
        dl_f1 = dl_results["f1_score"]
        total_weight = max(ml_f1 + dl_f1, 0.001)
        metadata = {
            "trained_at": datetime.utcnow().isoformat(),
            "dataset_size": int(len(dataset)),
            "labels": {"real": 0, "fake": 1},
            "best_ml_model": best_ml_name,
            "ml_models": ml_results,
            "dl_model": "bilstm",
            "performance": {
                "ml": ml_results[best_ml_name],
                "dl": dl_results,
            },
            "ensemble_weights": {
                "ml": ml_f1 / total_weight,
                "dl": dl_f1 / total_weight,
            },
            "per_model_weights": per_model_weights,
        }

        # save everything so we dont have to retrain next time
        joblib.dump(vectorizer, self.artifact_dir / "vectorizer.joblib")
        joblib.dump(ml_models, self.artifact_dir / "ml_models.joblib")
        joblib.dump(tokenizer, self.artifact_dir / "dl_tokenizer.joblib")
        dl_model.save(self.artifact_dir / "dl_lstm.keras")
        (self.artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _load_artifacts(self) -> None:
        # loads models from disk into RAM (first time only, then cached)
        if self._metadata is not None:
            return
        from tensorflow.keras.models import load_model as keras_load_model

        self._vectorizer = joblib.load(self.artifact_dir / "vectorizer.joblib")
        self._ml_models = joblib.load(self.artifact_dir / "ml_models.joblib")
        self._dl_tokenizer = joblib.load(self.artifact_dir / "dl_tokenizer.joblib")
        self._dl_model = keras_load_model(self.artifact_dir / "dl_lstm.keras")
        meta_path = self.artifact_dir / "meta_learner.joblib"
        if meta_path.exists():
            self._meta_learner = joblib.load(meta_path)
        self._metadata = json.loads(
            (self.artifact_dir / "metadata.json").read_text(encoding="utf-8")
        )

    def get_metrics(self) -> dict:
        # sends model stats to the dashboard
        # deepcopy so we dont corrupt the cached version (learned this the hard way)
        self.ensure_model_artifacts()
        self._load_artifacts()
        meta = copy.deepcopy(self._metadata)

        # build up detailed info for each model to show on frontend
        model_details = []

        ml_param_map = {
            "logistic_regression": {
                "display_name": "Logistic Regression",
                "type": "ML — Linear Classifier",
                "description": "Standard logistic regression with L2 penalty. Outputs class probabilities directly.",
                "params": {"max_iter": 2000, "solver": "lbfgs", "penalty": "l2"},
            },
            "linear_svm": {
                "display_name": "Linear SVM",
                "type": "ML — Support Vector Machine",
                "description": "Linear classifier that maximizes the margin between classes. Converted decision scores to probs with sigmoid.",
                "params": {"loss": "squared_hinge", "penalty": "l2", "max_iter": 1000},
            },
            "naive_bayes": {
                "display_name": "Multinomial Naive Bayes",
                "type": "ML — Probabilistic Classifier",
                "description": "Probabilistic classifier based on Bayes theorem. Assumes feature independence which works ok for text.",
                "params": {"alpha": 1.0, "fit_prior": True},
            },
        }

        for name, metrics in meta.get("ml_models", {}).items():
            info = ml_param_map.get(name, {})
            model_details.append({
                "key": name,
                "display_name": info.get("display_name", name),
                "model_type": info.get("type", "ML"),
                "description": info.get("description", ""),
                "hyperparameters": info.get("params", {}),
                "is_best_ml": name == meta.get("best_ml_model"),
                "metrics": metrics,
            })

        # deep learning model info
        model_details.append({
            "key": "bilstm",
            "display_name": "Bidirectional LSTM",
            "model_type": "DL — Deep Learning",
            "description": "Embedding + BiLSTM + Dense layers. Reads text both forward and backward for better context understanding.",
            "hyperparameters": {
                "embedding_dim": 64,
                "vocab_size": 8000,
                "max_sequence_length": 200,
                "lstm_units": 64,
                "dense_units": 32,
                "dropout": "0.3 + 0.2",
                "activation": "sigmoid",
                "optimizer": "adam",
                "loss": "binary_crossentropy",
                "epochs": "5 (EarlyStopping patience=2)",
                "batch_size": 32,
            },
            "is_best_ml": False,
            "metrics": meta.get("performance", {}).get("dl", {}),
        })

        # stacking ensemble info (only show if we actually have it)
        stacking_perf = meta.get("performance", {}).get("stacking_ensemble", {})
        if stacking_perf:
            model_details.append({
                "key": "stacking_ensemble",
                "display_name": "Stacking Ensemble",
                "model_type": "Ensemble — Meta-Learner",
                "description": "Logistic regression trained on base model outputs. Learns optimal combination from data instead of fixed weights.",
                "hyperparameters": {
                    "meta_model": "LogisticRegression",
                    "base_models": "LR + SVM + NB + BiLSTM",
                    "stacking_features": "predicted probabilities",
                    "max_iter": 1000,
                },
                "is_best_ml": False,
                "metrics": stacking_perf,
            })

        # text cleaning steps (same as in preprocessing.py)
        preprocessing_config = {
            "vectorizer": "TfidfVectorizer",
            "max_features": 5000,
            "ngram_range": "unigrams + bigrams (1, 2)",
            "steps": [
                "Lowercase + remove HTML",
                "Remove URLs, emails, digits",
                "Word-level tokenization",
                "Remove stopwords",
                "Lemmatize with WordNet",
                "Remove duplicate tokens",
            ],
        }

        # ensemble decision logic explanation
        weights = meta.get("ensemble_weights", {})
        per_model_w = meta.get("per_model_weights", {})
        decision_factors = {
            "method": "Stacking meta-learner with F1-weighted fallback (4 models)",
            "ml_weight": round(weights.get("ml", 0), 4),
            "dl_weight": round(weights.get("dl", 0), 4),
            "per_model_weights": {k: round(v, 4) for k, v in per_model_w.items()},
            "fallback_rule": "If models disagree a lot (gap > 35%), use the single best model instead.",
            "best_model_selection": "Best ML = highest F1 score on test set.",
        }

        meta["model_details"] = model_details
        meta["preprocessing_config"] = preprocessing_config
        meta["decision_factors"] = decision_factors
        return meta

    def analyze(self, title: str, raw_text: str) -> dict:
        # run the full analysis pipeline on a news article
        self.ensure_model_artifacts()
        processed_text = preprocess_text(raw_text)
        if not processed_text:
            raise ValueError("The submitted article does not contain enough analyzable text.")

        all_ml_results = self._predict_all_ml(processed_text)
        dl_result = self._predict_dl(processed_text)
        metadata = self.get_metrics()
        weights = metadata.get("ensemble_weights", {"ml": 0.5, "dl": 0.5})

        best_ml_name = metadata["best_ml_model"]
        ml_result = all_ml_results[best_ml_name]

        # stacking method is our best approach
        per_model_weights = metadata.get("per_model_weights", {})
        stacking_probability = None
        if self._meta_learner is not None:
            # pass all model outputs as features to the meta-learner
            stack_input = np.array([[
                all_ml_results["logistic_regression"]["probability"],
                all_ml_results["linear_svm"]["probability"],
                all_ml_results["naive_bayes"]["probability"],
                dl_result["probability"],
            ]])
            stacking_probability = float(self._meta_learner.predict_proba(stack_input)[0][1])

        # fallback: weighted avg if stacking not available
        if per_model_weights:
            weighted_sum = 0.0
            for name, res in all_ml_results.items():
                w = per_model_weights.get(name, 0)
                weighted_sum += w * res["probability"]
            weighted_sum += per_model_weights.get("bilstm", 0) * dl_result["probability"]
            hybrid_probability = weighted_sum
        else:
            hybrid_probability = (weights["ml"] * ml_result["probability"]) + (weights["dl"] * dl_result["probability"])

        # if models cant agree, just go with the best individual one
        all_probs = [res["probability"] for res in all_ml_results.values()] + [dl_result["probability"]]
        probability_gap = max(all_probs) - min(all_probs)
        use_best_model = probability_gap > 0.35

        if use_best_model:
            if metadata["performance"]["ml"]["f1_score"] >= metadata["performance"]["dl"]["f1_score"]:
                final_probability = ml_result["probability"]
                selected_strategy = f"best performing model: {best_ml_name}"
                decision_reason = (f"Models disagreed significantly (gap {probability_gap*100:.1f}%). "
                                   f"The best ML model ({best_ml_name}) was selected based on higher F1 score.")
            else:
                final_probability = dl_result["probability"]
                selected_strategy = "best performing model: bilstm"
                decision_reason = (f"Models disagreed significantly (gap {probability_gap*100:.1f}%). "
                                   f"The BiLSTM deep learning model was selected based on higher F1 score.")
        elif stacking_probability is not None:
            final_probability = stacking_probability
            selected_strategy = "stacking ensemble (meta-learner)"
            decision_reason = (f"Models agreed closely (gap {probability_gap*100:.1f}%). "
                               f"A stacking meta-learner trained on all 4 base model outputs was used for final prediction.")
        else:
            final_probability = hybrid_probability
            selected_strategy = "weighted ensemble (all 4 models)"
            weight_parts = [f"{n.replace('_', ' ').title()} {per_model_weights.get(n, 0):.2f}" for n in all_ml_results]
            weight_parts.append(f"BiLSTM {per_model_weights.get('bilstm', 0):.2f}")
            decision_reason = (f"All models agreed closely (gap {probability_gap*100:.1f}%). "
                               f"A weighted ensemble of all 4 models was used: {', '.join(weight_parts)}.")

        predicted_label = "Fake News" if final_probability >= 0.5 else "Real News"
        confidence_score = round(max(final_probability, 1 - final_probability) * 100, 2)
        credibility_score = round((1 - final_probability) * 100, 2)

        # --- Explainability: split terms into fake-supporting vs real-supporting ---
        fake_supporting_terms = ml_result["fake_supporting_terms"]
        real_supporting_terms = ml_result["real_supporting_terms"]

        # Build per-model individual predictions for transparency
        individual_predictions = []
        for name, res in all_ml_results.items():
            prob = res["probability"]
            label = "Fake News" if prob >= 0.5 else "Real News"
            trained_metrics = metadata["ml_models"].get(name, {})
            individual_predictions.append({
                "model_name": name.replace("_", " ").title(),
                "model_type": "ML",
                "probability_fake": round(prob * 100, 2),
                "prediction": label,
                "is_best_ml": name == best_ml_name,
                "f1_score": trained_metrics.get("f1_score", 0),
                "accuracy": trained_metrics.get("accuracy", 0),
                "ensemble_weight": round(per_model_weights.get(name, 0), 4),
            })

        dl_prob = dl_result["probability"]
        dl_label = "Fake News" if dl_prob >= 0.5 else "Real News"
        individual_predictions.append({
            "model_name": "BiLSTM (Deep Learning)",
            "model_type": "DL",
            "probability_fake": round(dl_prob * 100, 2),
            "prediction": dl_label,
            "is_best_ml": False,
            "f1_score": metadata["performance"]["dl"].get("f1_score", 0),
            "accuracy": metadata["performance"]["dl"].get("accuracy", 0),
            "ensemble_weight": round(per_model_weights.get("bilstm", 0), 4),
        })

        # build insights list for the dashboard
        insights = [
            f"Final classification used the {selected_strategy} strategy.",
            decision_reason,
        ]
        for name, res in all_ml_results.items():
            w = per_model_weights.get(name, 0)
            insights.append(f"{name.replace('_', ' ').title()} (weight {w:.2f}) estimated {res['probability']*100:.2f}% fake probability.")
        insights.extend([
            f"BiLSTM (weight {per_model_weights.get('bilstm', 0):.2f}) estimated {dl_prob*100:.2f}% fake probability.",
            f"The weighted ensemble probability was {hybrid_probability*100:.2f}%.",
            "Influential keywords come from TF-IDF * model coefficient values.",
            f"Top words pushing toward Fake: {', '.join(fake_supporting_terms) if fake_supporting_terms else 'none identified'}.",
            f"Top words pushing toward Real: {', '.join(real_supporting_terms) if real_supporting_terms else 'none identified'}.",
        ])

        return {
            "title": title,
            "processed_text": processed_text,
            "predicted_label": predicted_label,
            "confidence_score": confidence_score,
            "credibility_score": credibility_score,
            "explanation": {
                "influential_terms": fake_supporting_terms + real_supporting_terms,
                "fake_supporting_terms": fake_supporting_terms,
                "real_supporting_terms": real_supporting_terms,
                "insights": insights,
            },
            "charts": {
                "word_frequency": get_word_frequency(processed_text),
            },
            "model_breakdown": {
                "selected_strategy": selected_strategy,
                "decision_reason": decision_reason,
                "ensemble_weights": weights,
                "per_model_weights": per_model_weights,
                "ml_model": ml_result["model_name"],
                "ml_probability_fake": round(ml_result["probability"] * 100, 2),
                "dl_probability_fake": round(dl_prob * 100, 2),
                "hybrid_probability_fake": round(hybrid_probability * 100, 2),
                "ml_metrics": metadata["performance"]["ml"],
                "dl_metrics": metadata["performance"]["dl"],
                "individual_predictions": individual_predictions,
            },
        }

    def _predict_all_ml(self, processed_text: str) -> dict:
        # get predictions from all 3 ML models + extract important words
        self._load_artifacts()
        vectorizer = self._vectorizer
        models = self._ml_models
        features = vectorizer.transform([processed_text])
        feature_names = np.array(vectorizer.get_feature_names_out())
        non_zero_indices = features.nonzero()[1]

        results = {}
        for name, model in models.items():
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(features)[0][1])
            else:
                margin = float(model.decision_function(features)[0])
                probability = 1 / (1 + math.exp(-margin))

            fake_supporting_terms = []
            real_supporting_terms = []
            if hasattr(model, "coef_"):
                contribution_values = []
                coef_weights = model.coef_[0]
                feature_values = features.toarray()[0]
                for index in non_zero_indices:
                    contribution_values.append((feature_names[index], feature_values[index] * coef_weights[index]))
                # positive = pushes toward fake, negative = pushes toward real
                sorted_by_score = sorted(contribution_values, key=lambda item: item[1], reverse=True)
                fake_supporting_terms = [term for term, score in sorted_by_score if score > 0][:6]
                sorted_by_score_asc = sorted(contribution_values, key=lambda item: item[1])
                real_supporting_terms = [term for term, score in sorted_by_score_asc if score < 0][:6]

            results[name] = {
                "model_name": name,
                "probability": probability,
                "fake_supporting_terms": fake_supporting_terms,
                "real_supporting_terms": real_supporting_terms,
                "influential_terms": fake_supporting_terms + real_supporting_terms,
            }
        return results

    def _predict_ml(self, processed_text: str) -> dict:
        self._load_artifacts()
        vectorizer = self._vectorizer
        models = self._ml_models
        best_ml_name = self._metadata["best_ml_model"]
        model = models[best_ml_name]
        features = vectorizer.transform([processed_text])

        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(features)[0][1])
        else:
            margin = float(model.decision_function(features)[0])
            probability = 1 / (1 + math.exp(-margin))

        feature_names = np.array(vectorizer.get_feature_names_out())
        non_zero_indices = features.nonzero()[1]
        fake_supporting_terms = []
        real_supporting_terms = []
        if hasattr(model, "coef_"):
            contribution_values = []
            coef_weights = model.coef_[0]
            feature_values = features.toarray()[0]
            for index in non_zero_indices:
                contribution_values.append((feature_names[index], feature_values[index] * coef_weights[index]))
            sorted_desc = sorted(contribution_values, key=lambda item: item[1], reverse=True)
            fake_supporting_terms = [term for term, score in sorted_desc if score > 0][:6]
            sorted_asc = sorted(contribution_values, key=lambda item: item[1])
            real_supporting_terms = [term for term, score in sorted_asc if score < 0][:6]

        return {
            "model_name": best_ml_name,
            "probability": probability,
            "fake_supporting_terms": fake_supporting_terms,
            "real_supporting_terms": real_supporting_terms,
            "influential_terms": fake_supporting_terms + real_supporting_terms,
        }

    def _predict_dl(self, processed_text: str) -> dict:
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        self._load_artifacts()
        sequence = self._dl_tokenizer.texts_to_sequences([processed_text])
        padded_sequence = pad_sequences(sequence, maxlen=200, padding="post")
        probability = float(self._dl_model.predict(padded_sequence, verbose=0)[0][0])
        return {"probability": probability}

    @staticmethod
    def _compute_metrics(y_true, y_pred) -> dict:
        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        }
