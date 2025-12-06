import streamlit as st
import pickle
import nltk
import re
import time
import warnings
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Suppress InconsistentVersionWarning
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# Page Configuration
st.set_page_config(
    page_title="Emotion Prediction",
    page_icon="🎭",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Download NLTK resources
@st.cache_resource
def download_nltk_resources():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    
    try:
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('omw-1.4')

download_nltk_resources()

# Load Model
@st.cache_resource
def load_model():
    try:
        with open('Model/logreg_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("Model file not found. Please ensure 'Model/logreg_model.pkl' exists.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Preprocessing Function
def preprocess_text(text):
    # Initialize lemmatizer and stopwords
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Split into words
    words = text.split()
    
    # Remove stopwords and lemmatize
    cleaned_words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    
    # Join back to string
    return " ".join(cleaned_words)

# Emotion Emojis
emotion_emojis = {
    "happiness": "😊",
    "sadness": "😢",
    "hate": "😡",
    "surprise": "😲",
    "neutral": "😐",
    "love": "❤️",
    "worry": "😟",
    "fun": "😄",
    "empty": "😶",
    "enthusiasm": "🤩",
    "anger": "😠",
    "relief": "😌",
    "boredom": "🥱"
}

# UI Layout
st.title("🎭 Emotion Prediction from Text")
st.markdown("""
    <style>
    .stTextArea textarea {
        font-size: 16px;
    }
    .stButton > button {
        width: 100%;
        border: none;
        padding: 10px;
        border-radius: 5px;
        transition: all 0.3s ease;
        font-size: 18px;
        font-weight: bold;
    }
   .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    }
    .stButton > button:active {
        transform: translateY(0);
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

st.write("### How are you feeling today?")
st.write("Enter a sentence or paragraph below, and the AI will predict the emotion associated with it.")

# Input Area
with st.form(key='emotion_form'):
    user_input = st.text_area("Enter your text here:", height=150, placeholder="e.g., I am feeling so happy today because I passed my exams!")
    
    # Center the button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        submit_button = st.form_submit_button(label='Predict Emotion',type="primary")

# Prediction Logic
if submit_button:
    if user_input.strip() == "":
        st.warning("Please enter some text to predict.")
    else:
        if model:
            with st.spinner("Analyzing emotion..."):
                time.sleep(1) # Simulate processing time for better UX
                # Preprocess input
                processed_text = preprocess_text(user_input)
                
                # Predict
                prediction = model.predict([processed_text])[0]
                
                # Get emoji
                emoji = emotion_emojis.get(prediction, "🤔")
                
                # Display Result
                st.success("Prediction Complete!")
                st.markdown(f"""
                    <div style="text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px; margin-top: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                        <h2 style="color: #333; margin-bottom: 10px;">Predicted Emotion:</h2>
                        <h1 style="font-size: 80px; margin: 0;">{emoji}</h1>
                        <h3 style="color: #FF4B4B; text-transform: capitalize; font-size: 32px; margin-top: 10px;">{prediction}</h3>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.error("Model could not be loaded. Please check the logs.")

# Sidebar
with st.sidebar:
    st.header("About Project")
    st.info("This project utilizes Natural Language Processing (NLP) and Machine Learning to analyze text and predict the underlying emotion. It is built using Python, Scikit-learn, and Streamlit.")
    
    st.write("---")
    
    st.header("About the Creator")
    st.write("Developed by **Deven Machchhar**")
    
    st.write("📧 **Email:** deven81281256@gmail.com")
    
    st.markdown("""
    <div style="display: flex; gap: 10px;">
        <a href="https://www.linkedin.com/in/deven-machchhar-b13287286/" target="_blank">
            <img src="https://img.icons8.com/fluent/48/000000/linkedin.png" width="30" height="30" alt="LinkedIn">
        </a>
        <a href="https://github.com/Deven14125" target="_blank">
            <img src="https://img.icons8.com/fluent/48/000000/github.png" width="30" height="30" alt="GitHub">
        </a>
    </div>
    """, unsafe_allow_html=True)
    
    st.write("---")
    st.caption("© 2025 Emotion Prediction App")

