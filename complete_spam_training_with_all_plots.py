#!/usr/bin/env python3
# COMPLETE Spam Detection Training Script (FULL Research Version)
# Includes ALL critical plots for a conference paper

import re
import time
import pickle
import urllib.request
import zipfile
import io
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# CONFIG
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000

DATA_DIR = Path('data')
MODEL_DIR = Path('models')
PLOT_DIR = Path('plots')

for d in [DATA_DIR, MODEL_DIR, PLOT_DIR]:
    d.mkdir(exist_ok=True)

# LOAD DATA

def load_dataset():
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
    with urllib.request.urlopen(url) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
            content = zf.read('SMSSpamCollection').decode('latin-1')

    path = DATA_DIR / 'SMSSpamCollection'
    path.write_text(content, encoding='utf-8')

    df = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'])
    return df.dropna()

# CLEAN

def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' URL ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(text.split())

# FEATURES

def engineer_features(df):
    df = df.copy()
    df['len'] = df['text'].str.len()
    df['excl'] = df['text'].str.count('!')
    df['caps'] = df['text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1))
    return df[['len', 'excl', 'caps']]

print('🚀 FULL Research Pipeline Running...')

df = load_dataset()
df['text_clean'] = df['text'].apply(clean)

# EDA
plt.figure(figsize=(15,4))

plt.subplot(1,3,1)
df['label'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('Class Distribution')

plt.subplot(1,3,2)
for label in ['ham','spam']:
    plt.hist(df[df['label']==label]['text'].str.len(), alpha=0.6, label=label, bins=30)
plt.legend()
plt.title('Text Length')

plt.subplot(1,3,3)
sns.heatmap(engineer_features(df).corr(), annot=True)
plt.title('Feature Correlation')

plt.tight_layout()
plt.savefig(PLOT_DIR/'eda.png')

# TRAIN
le = LabelEncoder()
y = le.fit_transform(df['label'])

tfidf = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1,2), stop_words='english')
X_text = tfidf.fit_transform(df['text_clean'])
X_feat = engineer_features(df).values

X = np.hstack([X_text.toarray(), X_feat])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# PREDICTIONS
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# METRICS
metrics = {
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1 Score': f1_score(y_test, y_pred)
}

plt.figure()
plt.bar(metrics.keys(), metrics.values())
plt.title('Model Performance')
plt.savefig(PLOT_DIR/'metrics.png')

# CONFUSION MATRIX
plt.figure()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', xticklabels=['Ham','Spam'], yticklabels=['Ham','Spam'])
plt.title('Confusion Matrix')
plt.savefig(PLOT_DIR/'confusion_matrix.png')

# ROC CURVE
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
plt.plot([0,1],[0,1],'--')
plt.legend()
plt.title('ROC Curve')
plt.savefig(PLOT_DIR/'roc_curve.png')

# PRECISION-RECALL CURVE
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

plt.figure()
plt.plot(recall, precision)
plt.title('Precision-Recall Curve')
plt.savefig(PLOT_DIR/'pr_curve.png')

# THRESHOLD vs METRICS
thresholds = np.linspace(0,1,50)
precisions, recalls, f1s = [], [], []

for t in thresholds:
    preds = (y_prob >= t).astype(int)
    precisions.append(precision_score(y_test, preds))
    recalls.append(recall_score(y_test, preds))
    f1s.append(f1_score(y_test, preds))

plt.figure()
plt.plot(thresholds, precisions, label='Precision')
plt.plot(thresholds, recalls, label='Recall')
plt.plot(thresholds, f1s, label='F1 Score')
plt.legend()
plt.title('Threshold vs Metrics')
plt.savefig(PLOT_DIR/'threshold_curve.png')

# FEATURE IMPORTANCE
feature_names = list(tfidf.get_feature_names_out()) + ['len','excl','caps']
coeffs = model.coef_[0]

indices = np.argsort(coeffs)

plt.figure(figsize=(8,6))
plt.barh(range(20), coeffs[indices[:20]])
plt.yticks(range(20), [feature_names[i] for i in indices[:20]])
plt.title('Top Ham Indicators')
plt.savefig(PLOT_DIR/'ham_features.png')

plt.figure(figsize=(8,6))
plt.barh(range(20), coeffs[indices[-20:]])
plt.yticks(range(20), [feature_names[i] for i in indices[-20:]])
plt.title('Top Spam Indicators')
plt.savefig(PLOT_DIR/'spam_features.png')

# PROBABILITY DISTRIBUTION
plt.figure()
plt.hist(y_prob[y_test==0], alpha=0.5, label='Ham')
plt.hist(y_prob[y_test==1], alpha=0.5, label='Spam')
plt.legend()
plt.title('Prediction Probability Distribution')
plt.savefig(PLOT_DIR/'prob_distribution.png')

# SAVE MODELS
with open(MODEL_DIR/'spam_model.pkl','wb') as f:
    pickle.dump(model,f)

with open(MODEL_DIR/'tfidf.pkl','wb') as f:
    pickle.dump(tfidf,f)

with open(MODEL_DIR/'le.pkl','wb') as f:
    pickle.dump(le,f)

print('\n🎉 ALL DONE!')
print('📊 Generated ALL research-level plots in /plots folder')