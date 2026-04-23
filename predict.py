#!/usr/bin/env python3
# Simple Spam Predictor - Matches train_simple.py
# Lightweight: single Logistic Regression model

import pickle
import numpy as np
import re
from pathlib import Path
from typing import Dict, Any

MODEL_DIR = Path('models')

class SimpleSpamPredictor:
    def __init__(self):
        self.model = None
        self.tfidf = None
        self.le = None
        self.feature_cols = None
        self._load()

    def _load(self):
        with open(MODEL_DIR / 'spam_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        # Compatibility patch for sklearn version mismatch
        if not hasattr(self.model, 'multi_class'):
            self.model.multi_class = 'auto'
        with open(MODEL_DIR / 'tfidf.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)
        with open(MODEL_DIR / 'le.pkl', 'rb') as f:
            self.le = pickle.load(f)
        with open(MODEL_DIR / 'features.pkl', 'rb') as f:
            data = pickle.load(f)
            self.feature_cols = data['cols']
        print('✅ Simple model loaded')

    def clean(self, text):
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+', ' URL ', text)
        text = re.sub(r'[^a-z\s]', ' ', text)
        return ' '.join(text.split())

    def features(self, text):
        l = len(text)
        e = text.count('!')
        c = sum(1 for char in text if char.isupper()) / max(l, 1)
        return np.array([[l, e, c]])

    def predict(self, text, threshold=0.5) -> Dict[str, Any]:
        text_clean = self.clean(text)
        X_text = self.tfidf.transform([text_clean])
        X_feat = self.features(text)
        X = np.hstack([X_text.toarray(), X_feat])
        
        proba = self.model.predict_proba(X)[0, 1]
        pred = 1 if proba >= threshold else 0
        label = self.le.inverse_transform([pred])[0]
        
        conf = 'High' if proba > 0.8 or proba < 0.2 else 'Medium' if proba > 0.6 or proba < 0.4 else 'Low'
        
        return {
            'label': label.title(),
            'probability': float(proba),
            'confidence': conf
        }

if __name__ == '__main__':
    import sys
    predictor = SimpleSpamPredictor()
    text = ' '.join(sys.argv[1:]) if len(sys.argv) > 1 else "WINNER! Free prize!"
    result = predictor.predict(text)
    print(f'Text: {text}')
    print(f'Result: {result["label"]} ({result["probability"]:.1%} | {result["confidence"]})')

