import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import pandas as pd

meta = json.load(open('app/models_artifacts/metadata.json'))
ml = meta['ml_models']
dl = meta['performance']['dl']
stack = meta['performance']['stacking_ensemble']
weighted = meta['performance']['weighted_ensemble']

models = {
    'Logistic Reg.': ml['logistic_regression'],
    'Linear SVM': ml['linear_svm'],
    'Naive Bayes': ml['naive_bayes'],
    'BiLSTM': dl,
    'Stacking Ens.': stack,
    'Weighted Ens.': weighted,
}

# 1. Performance comparison
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(models))
w = 0.25
acc = [m['accuracy'] * 100 for m in models.values()]
f1 = [m['f1_score'] * 100 for m in models.values()]
auc = [m.get('auc', 0) * 100 for m in models.values()]
ax.bar(x - w, acc, w, label='Accuracy', color='#2196F3')
ax.bar(x, f1, w, label='F1 Score', color='#4CAF50')
ax.bar(x + w, auc, w, label='AUC', color='#FF9800')
ax.set_xticks(x)
ax.set_xticklabels(models.keys(), rotation=25, ha='right')
ax.set_ylabel('Score (%)')
ax.set_title('Model Performance Comparison')
ax.legend()
ax.set_ylim(70, 100)
plt.tight_layout()
fig.savefig('paper_charts/performance_comparison.png', dpi=150)
plt.close(fig)

# 2. F1 comparison
fig, ax = plt.subplots(figsize=(10, 5))
colors = ['#2196F3', '#03A9F4', '#00BCD4', '#4CAF50', '#FF5722', '#FF9800']
bars = ax.barh(list(models.keys()), f1, color=colors)
for bar, val in zip(bars, f1):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f'{val:.2f}%', va='center')
ax.set_xlabel('F1 Score (%)')
ax.set_title('F1 Score Comparison Across Models')
ax.set_xlim(70, 100)
plt.tight_layout()
fig.savefig('paper_charts/f1_comparison.png', dpi=150)
plt.close(fig)

# 3. Dataset distribution
df = pd.read_csv('app/data/combined_dataset.csv', usecols=['label', 'source'])
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
labels_count = df['label'].value_counts()
axes[0].pie([labels_count.get(0, 0), labels_count.get(1, 0)],
            labels=['Real', 'Fake'], autopct='%1.1f%%', colors=['#4CAF50', '#F44336'])
axes[0].set_title('Label Distribution')
src_counts = df['source'].value_counts()
axes[1].bar(src_counts.index, src_counts.values, color=['#2196F3', '#4CAF50', '#FF9800'])
axes[1].set_title('Articles per Dataset Source')
axes[1].set_ylabel('Count')
plt.tight_layout()
fig.savefig('paper_charts/dataset_distribution.png', dpi=150)
plt.close(fig)

print('Charts saved!')
