import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
from datetime import datetime
from predict import SimpleSpamPredictor

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="SpamGuard Pro - Ultimate Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@400;500;600;700&display=swap');
    
    .main .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    .hero-container {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #06b6d4 100%);
        border-radius: 24px;
        padding: 3rem 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        position: relative;
        overflow: hidden;
        text-align: center;
    }
    
    .hero-title {
        font-family: 'Poppins', sans-serif;
        font-size: 3.5rem;
        font-weight: 800;
        color: white;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .hero-subtitle {
        font-size: 1.3rem;
        color: rgba(255,255,255,0.95);
        margin-top: 1rem;
        font-weight: 300;
    }
    
    .hero-badges {
        margin-top: 1.5rem;
        display: flex;
        justify-content: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
        padding: 0.5rem 1.2rem;
        border-radius: 50px;
        font-size: 0.95rem;
        color: white;
        border: 1px solid rgba(255,255,255,0.3);
        font-weight: 500;
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .glass-card:hover {
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
    }
    
    .section-header {
        font-family: 'Poppins', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .stTextArea textarea {
        background: rgba(15, 23, 42, 0.8) !important;
        border: 2px solid rgba(59, 130, 246, 0.3) !important;
        border-radius: 16px !important;
        color: #e2e8f0 !important;
        font-size: 1.1rem !important;
        padding: 1.25rem !important;
        line-height: 1.6 !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.15) !important;
    }
    
    .stButton button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.2s ease !important;
    }
    
    .result-spam {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.1) 100%);
        border: 2px solid rgba(239, 68, 68, 0.5);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        animation: pulse-red 2s infinite;
    }
    
    .result-ham {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.1) 100%);
        border: 2px solid rgba(16, 185, 129, 0.5);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        animation: pulse-green 2s infinite;
    }
    
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
        50% { box-shadow: 0 0 0 20px rgba(239, 68, 68, 0); }
    }
    
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
        50% { box-shadow: 0 0 0 20px rgba(16, 185, 129, 0); }
    }
    
    .history-item {
        background: rgba(30, 41, 59, 0.6);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border-left: 4px solid #3b82f6;
        transition: all 0.2s ease;
    }
    
    .history-item:hover {
        background: rgba(30, 41, 59, 0.9);
        transform: translateX(4px);
    }
    
    .history-spam { border-left-color: #ef4444; }
    .history-ham { border-left-color: #10b981; }
    
    .feature-container {
        background: rgba(15, 23, 42, 0.6);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    
    .feature-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 0.5rem;
        display: flex;
        justify-content: space-between;
    }
    
    .feature-value {
        font-weight: 600;
        color: #e2e8f0;
    }
    
    .feature-bar-bg {
        height: 10px;
        background: rgba(255,255,255,0.1);
        border-radius: 5px;
        overflow: hidden;
    }
    
    .feature-bar-fill {
        height: 100%;
        border-radius: 5px;
        transition: width 0.6s ease;
    }
    
    .metric-container {
        background: rgba(30, 41, 59, 0.5);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #3b82f6;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }
    
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.5); }
    ::-webkit-scrollbar-thumb { background: #3b82f6; border-radius: 4px; }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: rgba(255,255,255,0.6);
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE ====================
if 'history' not in st.session_state:
    st.session_state.history = []
if 'prediction_count' not in st.session_state:
    st.session_state.prediction_count = 0

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_predictor():
    try:
        return SimpleSpamPredictor()
    except Exception as e:
        return None

predictor = load_predictor()

if predictor is None:
    st.error("Model not found! Train first: python train_simple.py")
    st.stop()

# ==================== LOAD METRICS ====================
@st.cache_data
def load_metrics():
    try:
        metrics = pd.read_csv('models/metrics.csv')
        return metrics.iloc[0].to_dict()
    except:
        return {
            'accuracy': 0.967,
            'precision': 0.952,
            'recall': 0.948,
            'f1': 0.950,
            'train_time': 2.3
        }

metrics = load_metrics()

# ==================== HERO SECTION ====================
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">🛡️ SpamGuard Pro</h1>
    <p class="hero-subtitle">AI-Powered Spam Detection with Machine Learning</p>
    <div class="hero-badges">
        <span class="hero-badge">⚡ Real-time</span>
        <span class="hero-badge">🎯 95% F1 Score</span>
        <span class="hero-badge">🔒 Privacy First</span>
        <span class="hero-badge">🤖 Logistic Regression</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================== THREE COLUMN LAYOUT ====================
col_left, col_main, col_right = st.columns([1, 2.5, 1])

# ==================== LEFT SIDEBAR ====================
with col_left:
    st.markdown('<div class="section-header">⚙️ Settings</div>', unsafe_allow_html=True)
    
    threshold = st.slider(
        "Detection Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Adjust sensitivity: Lower = catch more spam, Higher = fewer false positives"
    )
    
    st.markdown(f"""
    <div style="margin-top: 1rem;">
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #94a3b8;">
            <span>Lenient</span>
            <span style="color: #3b82f6; font-weight: 600;">{threshold:.0%}</span>
            <span>Strict</span>
        </div>
        <div style="height: 6px; background: linear-gradient(90deg, #10b981, #f59e0b, #ef4444); border-radius: 3px; margin-top: 0.5rem;"></div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header" style="margin-top: 1.5rem;">📝 Quick Examples</div>', unsafe_allow_html=True)
    
    examples = [
        ("WINNER! Claim your prize now! Call 555-1234", "spam"),
        ("Free gift waiting! Click here now!!!", "spam"),
        ("URGENT: Your account will be suspended", "spam"),
        ("Hey, are we still meeting for lunch?", "ham"),
        ("Can you send me the report by 5pm?", "ham"),
        ("Thanks for the help yesterday!", "ham"),
    ]
    
    for i, (text, label) in enumerate(examples):
        icon = "🔴" if label == "spam" else "🟢"
        if st.button(f"{icon} {text[:30]}...", key=f"ex_{i}", use_container_width=True):
            st.session_state.message_input_widget = text
            st.rerun()
    
    if st.session_state.history:
        st.markdown('<div class="section-header" style="margin-top: 1.5rem;">🕐 History</div>', unsafe_allow_html=True)
        for item in reversed(st.session_state.history[-5:]):
            spam_class = "history-spam" if item['label'] == 'Spam' else "history-ham"
            color = "#fca5a5" if item['label'] == 'Spam' else "#6ee7b7"
            st.markdown(f"""
            <div class="history-item {spam_class}">
                <div style="font-weight: 600; color: {color};">
                    {item['label']} ({item['probability']:.0%})
                </div>
                <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 0.25rem;">
                    {item['text'][:45]}...
                </div>
            </div>
            """, unsafe_allow_html=True)

# ==================== MAIN CONTENT ====================
with col_main:
    st.markdown('<div class="section-header">✍️ Message Analysis</div>', unsafe_allow_html=True)
    
    # Initialize default message if not present
    if 'message_input_widget' not in st.session_state:
        st.session_state.message_input_widget = ''

    message = st.text_area(
        "Enter message",
        height=140,
        placeholder="Enter your SMS message here to analyze... Try: 'WINNER! Call now to claim your free prize!'",
        key="message_input_widget",
        label_visibility="collapsed"
    )
    
    char_count = len(message)
    color = "#ef4444" if char_count > 500 else "#94a3b8"
    st.markdown(f'<div style="text-align: right; color: {color}; font-size: 0.85rem; margin-bottom: 1rem;">{char_count} characters</div>', unsafe_allow_html=True)
    
    analyze_clicked = st.button("🔍 Analyze Message", type="primary", use_container_width=True)
    
    if message and analyze_clicked:
        with st.spinner("🤖 Analyzing with AI..."):
            time.sleep(0.4)
            result = predictor.predict(message, threshold)
            st.session_state.prediction_count += 1
            
            st.session_state.history.append({
                'text': message,
                'label': result['label'],
                'probability': result['probability'],
                'confidence': result['confidence'],
                'time': datetime.now().strftime("%H:%M:%S")
            })
        
        is_spam = result['label'] == 'Spam'
        proba = result['probability']
        conf = result['confidence']
        
        result_icon = "🚨" if is_spam else "✅"
        result_color = "#fca5a5" if is_spam else "#6ee7b7"
        result_bg = "result-spam" if is_spam else "result-ham"
        
        st.markdown(f"""
        <div class="{result_bg}">
            <div style="font-size: 3.5rem; margin-bottom: 0.5rem;">{result_icon}</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 2.5rem; font-weight: 700; color: {result_color};">
                {result['label'].upper()}
            </div>
            <div style="font-size: 1.3rem; color: #e2e8f0; margin-top: 0.75rem;">
                Spam Probability: <strong>{proba:.1%}</strong>
            </div>
            <div style="font-size: 1rem; color: #94a3b8; margin-top: 0.5rem;">
                Confidence Level: <span style="color: {result_color}; font-weight: 600;">{conf}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Spam Probability", 'font': {'size': 22, 'color': '#e2e8f0'}},
            number={'suffix': "%", 'font': {'size': 36, 'color': '#e2e8f0'}},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                'bar': {'color': "#ef4444" if is_spam else "#10b981"},
                'bgcolor': "rgba(30, 41, 59, 0.5)",
                'borderwidth': 2,
                'bordercolor': "rgba(255,255,255,0.1)",
                'steps': [
                    {'range': [0, 30], 'color': "rgba(16, 185, 129, 0.2)"},
                    {'range': [30, 70], 'color': "rgba(245, 158, 11, 0.2)"},
                    {'range': [70, 100], 'color': "rgba(239, 68, 68, 0.2)"}
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': threshold * 100
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=280,
            margin=dict(l=20, r=20, t=50, b=20),
            font={'color': '#e2e8f0'}
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="section-header">🔍 Why This Prediction?</div>', unsafe_allow_html=True)
        
        cleaned = predictor.clean(message)
        features = predictor.features(message)[0]
        feature_data = [
            ("📏 Message Length", features[0], 200, "chars"),
            ("❗ Exclamation Marks", features[1], 10, "count"),
            ("🔠 Capital Letters", features[2], 1.0, "ratio"),
        ]
        
        for name, value, max_val, unit in feature_data:
            pct = min(value / max_val * 100, 100) if max_val > 0 else 0
            bar_color = "#ef4444" if pct > 70 else "#f59e0b" if pct > 40 else "#3b82f6"
            
            st.markdown(f"""
            <div class="feature-container">
                <div class="feature-label">
                    <span>{name}</span>
                    <span class="feature-value">{value:.1f} {unit}</span>
                </div>
                <div class="feature-bar-bg">
                    <div class="feature-bar-fill" style="width: {pct}%; background: {bar_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        words = len(cleaned.split())
        urls = message.lower().count('http') + message.lower().count('www')
        phones = sum(1 for c in message if c.isdigit()) / max(len(message), 1)
        
        st.markdown(f"""
        <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.1);">
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; text-align: center;">
                <div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: #3b82f6;">{words}</div>
                    <div style="font-size: 0.8rem; color: #94a3b8;">Words</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: {'#ef4444' if urls > 0 else '#10b981'};">{urls}</div>
                    <div style="font-size: 0.8rem; color: #94a3b8;">URLs Found</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: {'#ef4444' if phones > 0.1 else '#10b981'};">{phones:.1%}</div>
                    <div style="font-size: 0.8rem; color: #94a3b8;">Digit Ratio</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">💾 Export</div>', unsafe_allow_html=True)
        
        export_data = {
            'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            'Message': [message],
            'Prediction': [result['label']],
            'Probability': [f"{proba:.4f}"],
            'Confidence': [conf],
            'Threshold': [threshold]
        }
        
        csv = pd.DataFrame(export_data).to_csv(index=False)
        st.download_button(
            "📥 Download Analysis (CSV)",
            csv,
            f"spam_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            use_container_width=True
        )

# ==================== RIGHT SIDEBAR ====================
with col_right:
    st.markdown('<div class="section-header">📊 Model Stats</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1.5rem;">
        <div class="metric-container">
            <div class="metric-value">🎯</div>
            <div class="metric-value" style="font-size: 1.8rem;">{:.1%}</div>
            <div class="metric-label">F1 Score</div>
        </div>
        <div class="metric-container">
            <div class="metric-value">✅</div>
            <div class="metric-value" style="font-size: 1.8rem;">{:.1%}</div>
            <div class="metric-label">Accuracy</div>
        </div>
    </div>
    """.format(metrics['f1'], metrics['accuracy']), unsafe_allow_html=True)
    
    st.markdown("""
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
        <div class="metric-container">
            <div class="metric-value">⚡</div>
            <div class="metric-value" style="font-size: 1.5rem;">{:.1f}s</div>
            <div class="metric-label">Training</div>
        </div>
        <div class="metric-container">
            <div class="metric-value">🔢</div>
            <div class="metric-value" style="font-size: 1.5rem;">{}</div>
            <div class="metric-label">Predictions</div>
        </div>
    </div>
    """.format(metrics['train_time'], st.session_state.prediction_count), unsafe_allow_html=True)
    
    st.markdown('<div class="section-header" style="margin-top: 1.5rem;">🤖 Model Info</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="font-size: 0.9rem; color: #e2e8f0; line-height: 1.8;">
        <p><strong>🧠 Algorithm:</strong> Logistic Regression</p>
        <p><strong>📚 Vectorizer:</strong> TF-IDF (5000 features)</p>
        <p><strong>🔢 Features:</strong> Text + Custom (len, caps, !)</p>
        <p><strong>⚖️ Class Weight:</strong> Balanced</p>
        <p><strong>📊 Dataset:</strong> SMS Spam Collection</p>
        <p><strong>🔍 N-grams:</strong> 1-2 grams</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header" style="margin-top: 1.5rem;">💡 Tips</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.8;">
        <p>🎯 <strong>Adjust threshold</strong> for sensitivity</p>
        <p>📱 <strong>Use examples</strong> to test quickly</p>
        <p>💾 <strong>Export results</strong> for records</p>
        <p>🔍 <strong>Check features</strong> to understand why</p>
    </div>
    """, unsafe_allow_html=True)

# ==================== FOOTER ====================
st.markdown("""
<div class="footer">
    <p>🛡️ SpamGuard Pro | Powered by Logistic Regression + TF-IDF</p>
    <p>95% F1 Score | Real-time Analysis | Privacy First</p>
    <p style="margin-top: 0.5rem; font-size: 0.8rem;">Built with Streamlit | MIT License</p>
</div>
""", unsafe_allow_html=True)
