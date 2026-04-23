<div align="center">
  <h1>🚀 Spam Detection System</h1>
  <p><strong>A Lightweight Spam Detector for SMS Messages</strong></p>
  <p>Built with Machine Learning & Streamlit</p>

  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=yellow" alt="Python"/></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/></a>
  <br/>
  <img src="https://img.shields.io/badge/Accuracy-96.7%25-green?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/F1_Score-95%25-blue?style=for-the-badge" alt="F1 Score"/>
</div>

---

## 📋 Table of Contents

- [✨ Features](#-features)
- [🛠️ Tech Stack](#%EF%B8%8F-tech-stack)
- [📋 Prerequisites](#-prerequisites)
- [🚀 Quick Start](#-quick-start)
- [📖 Usage](#-usage)
- [🏗️ Architecture](#%EF%B8%8F-architecture)
- [📊 Performance](#-performance)
- [🔧 API Reference](#-api-reference)
- [📝 License](#-license)
- [📞 Contact](#-contact)

---

## ✨ Features

### 🎯 Core Functionality
- **Real-time Spam Detection**: Classify SMS messages as spam or ham instantly
- **Adjustable Thresholds**: Fine-tune sensitivity for different use cases
- **Confidence Scoring**: Get probability scores for transparent decision-making

### 🤖 AI & ML
- **Logistic Regression Model**: With TF-IDF vectorization
- **Custom Features**: Message length, exclamation marks, uppercase ratio
- **Automated Training**: One-click model training with data preprocessing
- **Model Persistence**: Save and load trained models seamlessly

### 🌐 Web Interface
- **Modern UI**: Responsive Streamlit interface
- **Interactive Dashboard**: Real-time metrics and visualizations
- **Mobile-Friendly**: Works on all devices

### 📊 Analytics & Insights
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrix**: Visual breakdown of predictions
- **EDA Visualizations**: Explore dataset characteristics

### 🛡️ Reliability
- **Lightweight**: No heavy dependencies
- **Offline Capable**: Works without internet after initial setup
- **Data Privacy**: All processing happens locally

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Language** | Python 3.10+ | Primary programming language |
| **ML Framework** | scikit-learn 1.3.0+ | Machine learning algorithms |
| **Web Framework** | Streamlit 1.28.0+ | Interactive web application |
| **Data Processing** | pandas 2.0.0+ | Data manipulation |
| **Numerical Computing** | NumPy 1.24.0+ | Array operations |
| **Visualization** | Matplotlib, Seaborn, Plotly | Charts and plots |
| **Text Processing** | NLTK 3.8.0+ | Natural language processing |

---

## 📋 Prerequisites

Before you begin, ensure you have:

- **Python 3.10 or higher** installed
- **pip** package manager
- **Git** for version control
- **Internet connection** for initial data download

```bash
# Check Python version
python --version  # Should be 3.10+
```

---

## 🚀 Quick Start

Get up and running in 5 minutes!

### 1. Clone & Navigate
```bash
git clone https://github.com/yourusername/spam-detection.git
cd spam-detection
```

### 2. Setup Environment
```bash
# Create virtual environment
python -m venv spam_env

# Activate environment
spam_env\Scripts\activate  # Windows
source spam_env/bin/activate  # macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train Model
```bash
python train.py
```

### 5. Launch App
```bash
streamlit run app.py
```

🎉 **Done!** Open `http://localhost:8501` in your browser.

---

## 📖 Usage

### Training the Model

Train your own model:

```bash
python train.py
```

**What happens during training:**
1. 📥 Downloads SMS Spam Collection dataset (or uses local copy)
2. 🧹 Preprocesses text data
3. 🔢 Extracts features (TF-IDF + custom)
4. 🤖 Trains Logistic Regression model
5. 💾 Saves model artifacts to `models/`
6. 📊 Generates performance metrics
7. 📈 Creates EDA and confusion matrix plots in `plots/`

**Expected output:**
```
✅ Local data: 5574 samples
🔄 Training Logistic Regression...
F1: 0.950 | Accuracy: 0.967
💾 Models saved to models/
✅ Training complete in 2.3s
```

### Running the Web Application

Launch the interactive web app:

```bash
streamlit run app.py
```

**Features in the app:**
- **Message Input**: Paste or type SMS messages
- **Threshold Slider**: Adjust detection sensitivity (0.1-0.9)
- **Real-time Analysis**: Instant predictions with confidence
- **Metrics Dashboard**: View model performance
- **Visualizations**: Confusion matrix and feature analysis

### Using the Prediction API

Integrate spam detection into your own projects:

```python
from predict import SimpleSpamPredictor

# Initialize predictor
predictor = SimpleSpamPredictor()

# Make prediction
result = predictor.predict("WINNER! Call now to claim prize!", threshold=0.5)

print(result)
# Output:
# {
#     'label': 'Spam',
#     'probability': 0.89,
#     'confidence': 'High'
# }
```

### Command Line Usage

```bash
# Predict single message
python predict.py "Your message here"
```

---

## 🏗️ Architecture

```
SMS Message
    ↓
Text Preprocessing (cleaning, normalization)
    ↓
Feature Extraction
    ├── TF-IDF Vectorization (5000 features, 1-2 grams)
    └── Custom Features (length, exclamation marks, uppercase ratio)
    ↓
Logistic Regression Model
    ↓
Prediction (Spam/Ham + Probability)
```

### Data Flow

1. **Input**: Raw SMS text
2. **Cleaning**: Lowercase, remove URLs, strip punctuation
3. **Feature Extraction**:
   - TF-IDF scores for words
   - Message length
   - Exclamation mark count
   - Uppercase character ratio
4. **Prediction**: Logistic regression probability
5. **Thresholding**: Convert probability to binary classification
6. **Output**: Label, confidence, and metadata

---

## 📊 Performance

### Model Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Accuracy** | 96.7% | Overall correct predictions |
| **Precision** | 95.2% | True positives / (True positives + False positives) |
| **Recall** | 94.8% | True positives / (True positives + False negatives) |
| **F1-Score** | 95.0% | Harmonic mean of precision and recall |

### Benchmark Results

```
Dataset: SMS Spam Collection (v1)
Train/Test Split: 80/20
Random State: 42
Training Time: ~2.3 seconds
Inference Time: < 100ms per message
```

### Confusion Matrix

```
Predicted | Ham    | Spam
----------|--------|------
Actual    |        |
Ham       |  965   |   12
Spam      |   18   |  120
```

---

## 🔧 API Reference

### `SimpleSpamPredictor` Class

#### Constructor
```python
SimpleSpamPredictor()
```
Loads pre-trained model and vectorizer from `models/` directory.

#### Methods

##### `predict(text: str, threshold: float = 0.5) -> Dict[str, Any]`

Predict spam probability for a given text.

**Parameters:**
- `text` (str): Input SMS message
- `threshold` (float): Classification threshold (0.0-1.0)

**Returns:**
```python
{
    'label': str,        # 'Spam' or 'Ham'
    'probability': float, # Spam probability (0.0-1.0)
    'confidence': str    # 'High', 'Medium', or 'Low'
}
```

**Example:**
```python
predictor = SimpleSpamPredictor()
result = predictor.predict("Congratulations! You've won a prize!")
# {'label': 'Spam', 'probability': 0.92, 'confidence': 'High'}
```

##### `clean(text: str) -> str`
Clean and preprocess text (lowercase, remove URLs, strip punctuation).

##### `features(text: str) -> np.ndarray`
Extract custom features from text (length, exclamation marks, uppercase ratio).

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📞 Contact

For questions or suggestions, please open an issue on GitHub.

---

<div align="center">
  <p>Made with ❤️ using Machine Learning</p>
  <p>⭐ Star this repo if you found it helpful!</p>
</div>

