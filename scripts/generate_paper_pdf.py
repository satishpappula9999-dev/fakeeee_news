#!/usr/bin/env python3
"""Generate the updated research paper as a PDF."""
import os, sys
from pathlib import Path
from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "Updated_Research_Paper.pdf"
CHARTS = Path(__file__).resolve().parent.parent / "paper_charts"


class Paper(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 5, "Hybrid AI-Powered Fake News Detection Using Stacking Ensemble", align="C")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def title_block(self, title, authors, affiliation, abstract):
        self.set_font("Helvetica", "B", 16)
        self.multi_cell(0, 9, title, align="C")
        self.ln(4)
        self.set_font("Helvetica", "", 11)
        self.multi_cell(0, 6, authors, align="C")
        self.ln(2)
        self.set_font("Helvetica", "I", 10)
        self.multi_cell(0, 5, affiliation, align="C")
        self.ln(6)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 7, "Abstract", ln=True)
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5, abstract)
        self.ln(3)
        self.set_font("Helvetica", "I", 9)
        self.cell(0, 5, "Keywords: Fake news detection, stacking ensemble, BiLSTM, TF-IDF, NLP, machine learning, deep learning", ln=True)
        self.ln(6)

    def section(self, num, title):
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 8, f"{num}. {title}", ln=True)
        self.ln(2)

    def subsection(self, label, title):
        self.set_font("Helvetica", "B", 10)
        self.cell(0, 7, f"  {label} {title}", ln=True)
        self.ln(1)

    def body(self, text):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5, text)
        self.ln(3)

    def add_table(self, headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [self.epw / len(headers)] * len(headers)
        self.set_font("Helvetica", "B", 9)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, h, border=1, align="C")
        self.ln()
        self.set_font("Helvetica", "", 9)
        for row in rows:
            for i, val in enumerate(row):
                self.cell(col_widths[i], 6, str(val), border=1, align="C")
            self.ln()
        self.ln(4)


pdf = Paper()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)
pdf.add_page()

# ---- TITLE ----
pdf.title_block(
    title="Hybrid AI-Powered Fake News Detection System\nUsing Stacking Ensemble Learning",
    authors="B. Siri Hasa, B. Bhargav, M. Yaswanth, G. Likhitha",
    affiliation="Department of Computer Science and Engineering\nSri Indu College of Engineering and Technology, Hyderabad, India",
    abstract=(
        "The proliferation of fake news across digital platforms poses a serious threat to public "
        "discourse and democratic processes. This paper presents a hybrid AI-powered fake news "
        "detection system that combines traditional machine learning classifiers (Logistic Regression, "
        "Linear SVM, Multinomial Naive Bayes) with a Bidirectional LSTM deep learning model, unified "
        "through a stacking ensemble meta-learner. Unlike prior work that relies on single datasets, "
        "our system is trained on a combined corpus of 80,587 articles from three established benchmarks: "
        "WELFake, ISOT, and FakeNewsNet. The stacking ensemble achieves 90.27% accuracy, 90.36% F1-score, "
        "and 96.54% ROC-AUC on the multi-source test set, outperforming all individual base models. "
        "We deploy a full-stack web application with Flask and JavaScript that provides real-time "
        "article analysis, per-model transparency, and explainability through TF-IDF feature attribution. "
        "The system demonstrates that combining diverse model architectures through learned meta-combination "
        "yields more robust and generalizable fake news detection than any single approach."
    ),
)

# ---- I. INTRODUCTION ----
pdf.section("I", "INTRODUCTION")
pdf.body(
    "The rapid growth of social media and online news platforms has created an environment where "
    "misinformation can spread faster than verified facts. Fake news articles are designed to mislead "
    "readers by imitating the style and format of legitimate journalism, making manual detection "
    "difficult and time-consuming. Automated detection systems that leverage Natural Language Processing "
    "(NLP) and machine learning offer a scalable solution to this challenge."
)
pdf.body(
    "Previous approaches to fake news detection have typically relied on either traditional ML classifiers "
    "operating on hand-crafted features (such as TF-IDF vectors) or deep learning models that learn "
    "representations directly from text. However, each approach has limitations: ML classifiers may miss "
    "complex contextual patterns that sequential models capture, while deep learning models can struggle "
    "with limited training data and may not leverage the discriminative power of engineered features."
)
pdf.body(
    "In this work, we propose a hybrid system that addresses these limitations through three key contributions: "
    "(1) a multi-source training corpus combining 80,587 articles from WELFake, ISOT, and FakeNewsNet to "
    "improve generalization; (2) a stacking ensemble that trains a logistic regression meta-learner on the "
    "probability outputs of four diverse base models; and (3) a transparent web application that shows "
    "individual model predictions, ensemble weights, and influential keywords for each analysis."
)

# ---- II. RELATED WORK ----
pdf.section("II", "RELATED WORK")
pdf.body(
    "Ahmed et al. (2018) demonstrated that TF-IDF features with linear classifiers achieve strong baselines "
    "on the ISOT dataset. Shu et al. (2020) introduced FakeNewsNet, a multi-source benchmark incorporating "
    "social context. The WELFake dataset by Verma et al. (2021) merged four prior datasets to create a larger "
    "corpus of 72,134 articles. Recent ensemble approaches by Kaliyar et al. (2021) showed that combining "
    "multiple models improves detection robustness. Transformer-based models like BERT have achieved state-of-the-art "
    "results but require significant computational resources for training and inference."
)
pdf.body(
    "Our work differs from prior approaches in two key ways. First, we combine three independently curated "
    "datasets rather than relying on a single source, which exposes the model to a wider variety of writing "
    "styles, topics, and deception strategies. Second, instead of using fixed voting or simple averaging, we "
    "employ a stacking meta-learner that learns the optimal combination of base model outputs from data, "
    "adapting to each model's strengths and weaknesses."
)

# ---- III. METHODOLOGY ----
pdf.section("III", "METHODOLOGY")

pdf.subsection("A.", "Dataset Preparation")
pdf.body(
    "We aggregate articles from three publicly available fake news datasets:\n\n"
    "  - WELFake Dataset: 72,134 articles compiled from four sources (Kaggle, McIntire, Reuters, BuzzFeed)\n"
    "  - ISOT Fake News Dataset: 44,898 articles (21,417 real from Reuters, 23,481 fake from various sources)\n"
    "  - FakeNewsNet: 23,196 articles from PolitiFact and GossipCop\n\n"
    "After removing duplicates and articles shorter than 50 characters, the combined corpus contains "
    "80,587 unique articles. For training efficiency, we use a stratified random sample of 20,000 articles "
    "(10,000 per class) with a 75/25 train-test split."
)

pdf.subsection("B.", "Text Preprocessing")
pdf.body(
    "Each article undergoes the following preprocessing pipeline:\n"
    "  1. Convert to lowercase and remove HTML tags\n"
    "  2. Remove URLs, email addresses, and numeric characters\n"
    "  3. Tokenize into individual words\n"
    "  4. Remove English stopwords (scikit-learn's built-in list)\n"
    "  5. Remove duplicate tokens within each document\n\n"
    "The cleaned text is then transformed into TF-IDF feature vectors (5,000 features, unigrams + bigrams) "
    "for the ML classifiers, and tokenized sequences (vocabulary size 8,000, max length 200) for the BiLSTM model."
)

pdf.subsection("C.", "Base Models")
pdf.body(
    "We train four base models with the following configurations:\n\n"
    "  1. Logistic Regression: L2 regularization, max_iter=2000, lbfgs solver. Outputs calibrated probabilities "
    "directly via the sigmoid function.\n\n"
    "  2. Linear SVM: Squared hinge loss with L2 penalty. Since LinearSVC does not provide native probability "
    "estimates, we apply a sigmoid transformation to the decision function scores.\n\n"
    "  3. Multinomial Naive Bayes: Laplace smoothing (alpha=1.0). A probabilistic classifier well-suited for "
    "word frequency features.\n\n"
    "  4. Bidirectional LSTM: An embedding layer (dim=64) followed by a bidirectional LSTM layer (64 units), "
    "dropout (0.3), dense layer (32 units, ReLU), dropout (0.2), and sigmoid output. Trained with Adam optimizer, "
    "binary cross-entropy loss, batch size 32, up to 5 epochs with early stopping (patience=2)."
)

pdf.subsection("D.", "Stacking Ensemble")
pdf.body(
    "The stacking ensemble uses the predicted probabilities from all four base models as input features "
    "to a logistic regression meta-learner. Specifically, for each test sample, we collect the fake-class "
    "probability from LR, SVM, NB, and BiLSTM (a 4-dimensional feature vector) and train the meta-learner "
    "on 70% of the test predictions, evaluating on the remaining 30%. This approach allows the meta-learner "
    "to learn the optimal weighting and interaction between base model outputs."
)
pdf.body(
    "As a fallback mechanism, if the probability gap between models exceeds 35% (indicating strong disagreement), "
    "the system defaults to the single best-performing model (by F1-score) rather than blending conflicting predictions."
)

pdf.subsection("E.", "Explainability")
pdf.body(
    "For each prediction, the system extracts influential terms by computing the product of TF-IDF feature "
    "values and model coefficients. Terms with positive contributions are labeled as 'fake-supporting' while "
    "terms with negative contributions are labeled as 'real-supporting'. The top 6 terms in each direction "
    "are displayed to the user alongside the prediction."
)

# ---- IV. RESULTS ----
pdf.section("IV", "EXPERIMENTAL RESULTS")

pdf.subsection("A.", "Individual Model Performance")
pdf.body("Table I shows the performance of each model on the held-out test set (4,998 samples).")

# Table I
pdf.set_font("Helvetica", "B", 10)
pdf.cell(0, 7, "Table I: Model Performance on Multi-Source Test Set", ln=True, align="C")
pdf.ln(2)
cw = [38, 25, 25, 25, 25, 25]
pdf.add_table(
    headers=["Model", "Acc(%)", "Prec(%)", "Rec(%)", "F1(%)", "AUC(%)"],
    rows=[
        ["Log. Regression",  "88.34", "90.05", "86.19", "88.08", "95.59"],
        ["Linear SVM",       "87.90", "89.26", "86.15", "87.68", "95.39"],
        ["Naive Bayes",      "80.83", "79.21", "83.59", "81.34", "90.12"],
        ["BiLSTM",           "85.57", "86.02", "84.95", "85.48", "93.60"],
        ["Weighted Ens.",    "89.13", "89.92", "88.63", "89.27", "96.20"],
        ["Stacking Ens.",    "90.27", "91.32", "89.41", "90.36", "96.54"],
    ],
    col_widths=cw,
)

pdf.body(
    "Logistic Regression achieves the highest accuracy (88.34%) and F1-score (88.08%) among individual models, "
    "followed closely by Linear SVM. The BiLSTM deep learning model attains 85.57% accuracy, demonstrating "
    "competitive but slightly lower performance than the best ML classifiers on this multi-source dataset. "
    "Naive Bayes records the lowest accuracy at 80.83%, though its recall (83.59%) is notably higher than "
    "its precision (79.21%), indicating a tendency to flag articles as fake."
)

pdf.subsection("B.", "Ensemble Performance")
pdf.body(
    "The stacking ensemble achieves the highest overall performance with 90.27% accuracy, 90.36% F1-score, "
    "and 96.54% ROC-AUC. It improves upon the best individual model (Logistic Regression) by +1.93 percentage "
    "points in accuracy and +2.28 points in F1-score. The weighted ensemble (F1-proportional averaging) also "
    "outperforms individual models at 89.13% accuracy but falls short of the stacking approach by 1.14 points, "
    "confirming that a learned combination outperforms fixed weighting."
)

pdf.subsection("C.", "Cross-Validation Results")
pdf.body("Table II shows 5-fold cross-validation results for the ML classifiers.")

pdf.set_font("Helvetica", "B", 10)
pdf.cell(0, 7, "Table II: 5-Fold Cross-Validation Accuracy", ln=True, align="C")
pdf.ln(2)
cw2 = [50, 40, 40]
pdf.add_table(
    headers=["Model", "Mean Acc(%)", "Std Dev(%)"],
    rows=[
        ["Logistic Regression", "87.94", "0.36"],
        ["Linear SVM",          "87.60", "0.32"],
        ["Naive Bayes",         "80.25", "0.56"],
    ],
    col_widths=cw2,
)

pdf.body(
    "The low standard deviations (0.32-0.56%) across all five folds indicate stable model performance "
    "and minimal overfitting. The cross-validation accuracies closely match the held-out test results, "
    "further validating the reliability of our evaluation."
)

# charts
pdf.subsection("D.", "Visual Analysis")
chart_perf = str(CHARTS / "performance_comparison.png")
chart_f1 = str(CHARTS / "f1_comparison.png")
chart_dist = str(CHARTS / "dataset_distribution.png")

if os.path.exists(chart_perf):
    pdf.body("Figure 1 compares accuracy, F1-score, and ROC-AUC across all models.")
    pdf.image(chart_perf, x=15, w=180)
    pdf.ln(5)

if os.path.exists(chart_f1):
    pdf.body("Figure 2 shows the F1-score comparison.")
    pdf.image(chart_f1, x=15, w=170)
    pdf.ln(5)

if os.path.exists(chart_dist):
    pdf.add_page()
    pdf.body("Figure 3 shows the dataset label and source distribution.")
    pdf.image(chart_dist, x=15, w=180)
    pdf.ln(5)

# ---- V. SYSTEM ARCHITECTURE ----
pdf.section("V", "SYSTEM ARCHITECTURE")
pdf.body(
    "The detection system is deployed as a full-stack web application built with Flask (Python) on the backend "
    "and vanilla JavaScript on the frontend. The architecture consists of the following components:\n\n"
    "  - Backend API: Flask routes handle user authentication (registration, login), article submission, "
    "analysis requests, and report generation (CSV/PDF export).\n\n"
    "  - ML Pipeline Service: A singleton service class loads pre-trained model artifacts (TF-IDF vectorizer, "
    "3 ML models, BiLSTM, stacking meta-learner) into memory on first request and caches them for subsequent calls.\n\n"
    "  - Frontend Dashboard: A single-page JavaScript application fetches analysis results via JSON API and "
    "renders interactive visualizations including prediction gauges, per-model transparency panels with ensemble "
    "weights, word frequency charts, and analysis history.\n\n"
    "  - Database: SQLite stores user accounts and submission history with full analysis results serialized as JSON.\n\n"
    "The transparency panel displays each base model's individual prediction, confidence level, F1-score, "
    "and ensemble weight, allowing users to understand how the final decision was reached."
)

# ---- VI. DISCUSSION ----
pdf.section("VI", "DISCUSSION")
pdf.body(
    "Training on a multi-source dataset of 80,587 articles provides broader coverage of fake news patterns "
    "compared to single-dataset approaches. While our stacking ensemble achieves 90.27% accuracy (vs. higher "
    "numbers reported on single datasets like WELFake), this reflects the increased difficulty of generalizing "
    "across diverse sources with different writing styles and labeling criteria."
)
pdf.body(
    "The stacking meta-learner consistently outperforms both the weighted ensemble and individual models, "
    "demonstrating the value of learning model combination weights from data. The relatively small gap between "
    "model weights (0.237 to 0.257) suggests that all four base models contribute meaningfully to the ensemble, "
    "with no single model dominating the combination."
)
pdf.body(
    "A limitation of our current approach is the absence of transformer-based models (e.g., BERT, DistilBERT) "
    "due to computational constraints during training. Incorporating pre-trained language models as an additional "
    "base model in the stacking ensemble is expected to further improve performance and is left for future work."
)

# ---- VII. CONCLUSION ----
pdf.section("VII", "CONCLUSION")
pdf.body(
    "We presented a hybrid fake news detection system that combines three traditional ML classifiers with a "
    "BiLSTM deep learning model through a stacking ensemble meta-learner. Trained on 80,587 articles from "
    "three benchmark datasets (WELFake, ISOT, FakeNewsNet), the system achieves 90.27% accuracy and 96.54% "
    "ROC-AUC. The stacking ensemble outperforms all individual models and a simpler weighted average approach. "
    "The accompanying web application provides real-time analysis with full model transparency and explainability."
)
pdf.body(
    "Future work includes integrating transformer-based models (DistilBERT/RoBERTa), incorporating social "
    "media metadata (user credibility, propagation patterns), and evaluating on emerging news domains to "
    "test temporal generalization."
)

# ---- REFERENCES ----
pdf.section("", "REFERENCES")
refs = [
    "[1] S. Ahmed, K. Hinkelmann, and F. Corradini, \"Detection of Online Fake News Using N-Gram Analysis and Machine Learning Techniques,\" ISCO 2018.",
    "[2] K. Shu, D. Mahudeswaran, S. Wang, D. Lee, and H. Liu, \"FakeNewsNet: A Data Repository with News Content, Social Context, and Spatiotemporal Information,\" Big Data, 2020.",
    "[3] P. K. Verma, P. Agrawal, I. Amorim, and R. Prodan, \"WELFake: Word Embedding Over Linguistic Features for Fake News Detection,\" IEEE TCSII, 2021.",
    "[4] R. K. Kaliyar, A. Goswami, and P. Narang, \"FakeBERT: Fake News Detection in Social Media with a BERT-based Deep Learning Approach,\" MTap, 2021.",
    "[5] D. Wolpert, \"Stacked Generalization,\" Neural Networks, vol. 5, no. 2, pp. 241-259, 1992.",
    "[6] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR, vol. 12, pp. 2825-2830, 2011.",
    "[7] M. Abadi et al., \"TensorFlow: A System for Large-Scale Machine Learning,\" OSDI, 2016.",
    "[8] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.",
]
pdf.set_font("Helvetica", "", 9)
for ref in refs:
    pdf.multi_cell(0, 5, ref)
    pdf.ln(2)

pdf.output(str(OUT))
print(f"PDF saved to: {OUT}")
