# Fake-News-Detection
https://colab.research.google.com/drive/1LHkDK2xcEztHvL50_aeHxiMwkL24qay0?usp=sharing
Perfect 👍 You’ve shared a **Fake News Detection** project that uses **Machine Learning** and a **Gradio interface** for live predictions. Below is a ready-to-use `README.md` file you can directly add to your GitHub repository.

---

## 📰 Fake News Detection using Machine Learning

### 📌 Project Overview

This project aims to **detect fake news articles** using Natural Language Processing (NLP) and Machine Learning techniques.
The model analyzes the textual content of news and classifies it as **Real** or **Fake**.
A user-friendly **Gradio web interface** allows real-time prediction by simply typing or pasting a news article.

---

### 🚀 Features

* Preprocessing of news text using:

  * Lowercasing, punctuation removal, stopword removal, and lemmatization.
* **TF-IDF Vectorization** for converting text into numerical features.
* **Random Forest Classifier** trained for binary classification (Fake or Real).
* **Gradio App Interface** for easy real-time predictions.
* **Model Evaluation** using Accuracy, Classification Report, and Confusion Matrix.

---

### 🧠 Technologies & Libraries Used

* **Python**
* **Pandas**, **NumPy** – Data handling
* **NLTK** – Text preprocessing
* **Scikit-learn** – Model building and evaluation
* **Matplotlib**, **Seaborn** – Visualization
* **Gradio** – Web-based user interface
* **Pickle** – Model serialization

---

### 📂 Dataset

The project uses a dataset named:

```
large_news_dataset.csv
```

* Columns used:

  * `text` → News content
  * `label` → `FAKE` or `REAL`

*(Dataset is stored in your Google Drive path: `/content/drive/MyDrive/MLPROJECT/large_news_dataset.csv`)*

---

### ⚙️ Steps in the Project

1. **Load Dataset**

   ```python
   df = pd.read_csv("large_news_dataset.csv")
   ```
2. **Preprocess the Data**

   * Remove digits, punctuation, and stopwords.
   * Apply lemmatization.
   * Convert all text to lowercase.
3. **Feature Extraction**

   * Use **TfidfVectorizer** with bigrams and a 10,000-word vocabulary.
4. **Train-Test Split**

   * 80% training and 20% testing.
5. **Model Training**

   * **RandomForestClassifier** with 300 trees and max depth of 50.
6. **Evaluation**

   * Generate classification report and confusion matrix.
7. **Model Saving**

   ```python
   pickle.dump(model, open("fake_news_model.pkl", "wb"))
   pickle.dump(vectorizer, open("df_vectorizer.pkl", "wb"))
   ```
8. **Gradio Interface**

   * Real-time prediction with a clean interface.
9. **Visualization**

   * Confusion Matrix heatmap using Seaborn.

---

### 🧩 How to Run the Project

#### Option 1 – Run in Google Colab

1. Open your Colab notebook.
2. Upload the dataset to your Google Drive.
3. Mount your drive:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
4. Run all cells sequentially.
5. The Gradio interface will launch with a public sharing link.

#### Option 2 – Run Locally

1. Install dependencies:

   ```bash
   pip install pandas numpy nltk scikit-learn gradio matplotlib seaborn
   ```
2. Run the script:

   ```bash
   python fake_news_detection.py
   ```
3. Open the local Gradio link in your browser.

---

### 📊 Model Performance

* **Algorithm:** Random Forest Classifier
* **Accuracy:** (Varies based on dataset)
* **Evaluation Metrics:** Precision, Recall, F1-score
* **Visualization:** Confusion Matrix (Real vs. Fake predictions)

---

### 💾 Saved Files

| File Name                | Description                 |
| ------------------------ | --------------------------- |
| `fake_news_model.pkl`    | Trained Random Forest model |
| `df_vectorizer.pkl`      | TF-IDF Vectorizer           |
| `large_news_dataset.csv` | Dataset used for training   |

---

### 🌐 Gradio App Interface

* **Input:** News article text
* **Output:** Predicted label — *“Real News”* or *“Fake News”*
* **Description:** “Enter a news article and the model will predict if it's real or fake.”

---

### 📈 Sample Visualization

Confusion matrix showing model predictions:

```python
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=['Fake','Real'], yticklabels=['Fake','Real'])
```

---

### 🧩 Future Enhancements

* Use deep learning models like **LSTM** or **BERT** for better accuracy.
* Add a web dashboard to visualize dataset statistics.
* Deploy on **Streamlit**, **Hugging Face Spaces**, or **Heroku**.

---


