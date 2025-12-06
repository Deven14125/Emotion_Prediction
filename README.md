# 🎭 Emotion Prediction from Text

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![NLTK](https://img.shields.io/badge/Library-NLTK-green)

A Machine Learning powered web application that predicts the emotion behind a given text input. Built with **Streamlit** and **Scikit-Learn**, this app analyzes user input and classifies it into one of several emotion categories using a trained Logistic Regression model.

## 🚀 Features

- **Real-time Prediction**: Instantly analyzes text and predicts the corresponding emotion.
- **Text Preprocessing**: Automatically cleans input text by removing stopwords, special characters, and applying lemmatization.
- **User-Friendly Interface**: Simple and interactive web UI built with Streamlit.
- **Wide Range of Emotions**: Capable of detecting emotions such as:
  - Happiness 😊
  - Sadness 😢
  - Anger 😠
  - Love ❤️
  - Surprise 😲
  - And many more!

## 📂 Project Structure

```
Emotion_Prediction/
│
├── CSV/
│   └── emotion_text.csv       # Dataset used for training
│
├── Model/
│   ├── logreg_model.pkl       # Trained Logistic Regression model
│   └── svm_model.pkl          # (Optional) SVM model
│
├── app.py                     # Main Streamlit application file
├── requirements.txt           # Python dependencies
├── LICENSE                    # Project License
└── README.md                  # Project Documentation
```

## 🛠️ Tech Stack

- **Language**: Python
- **Web Framework**: Streamlit
- **Machine Learning**: Scikit-Learn (Logistic Regression)
- **Natural Language Processing**: NLTK (Stopwords, WordNet Lemmatizer)
- **Data Handling**: Pandas, NumPy

## 💿 Installation

Follow these steps to set up the project locally:

1. **Clone the repository**
   ```bash
   git clone https://github.com/Deven14125/Emotion_Prediction.git
   cd Emotion_Prediction
   ```

2. **Create a Virtual Environment (Optional but Recommended)**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Usage

1. **Run the Streamlit App**
   ```bash
   streamlit run app.py
   ```

2. **Interact with the App**
   - The application will open in your default web browser (usually at `http://localhost:8501`).
   - Enter a sentence or paragraph in the text box.
   - Click the **Predict** button.
   - The app will display the predicted emotion along with a corresponding emoji.

## 🧠 Model & Preprocessing

The application uses a **Logistic Regression** model trained on the `emotion_text.csv` dataset. Before prediction, the input text undergoes the following preprocessing steps:
1. **Lowercasing**: Converting all text to lowercase.
2. **Cleaning**: Removing special characters and numbers.
3. **Tokenization**: Splitting text into individual words.
4. **Stopword Removal**: Removing common words (e.g., "the", "is", "and") using NLTK.
5. **Lemmatization**: Reducing words to their base form (e.g., "running" -> "run").

## 📝 Example

**Input:**
> "I am finally going on vacation tomorrow!"

**Output:**
> **Prediction:** Happiness 😊

---

**Input:**
> "I feel so lonely and tired of everything."

**Output:**
> **Prediction:** Sadness 😢

## 🤝 Contributing

Contributions are welcome! If you'd like to improve the model or add new features:
1. Fork the repository.
2. Create a new branch (`git checkout -b feature-branch`).
3. Commit your changes.
4. Push to the branch and open a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Deven14125 (Deven Machchhar)**