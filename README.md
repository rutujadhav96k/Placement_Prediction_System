# 🎓 Student Placement Prediction System

A professional, web-based tool designed to predict the likelihood of a student being placed based on their academic and professional profile. This project utilizes **Logistic Regression** to provide accurate predictions and actionable feedback.

---

## 🚀 Features

-   **Instant Predictions**: Enter your CGPA, number of internships, and communication skill rating to get an immediate placement status.
-   **Confidence Score**: See the model's confidence level for each prediction.
-   **Smart Tips**: Receive personalized recommendations on how to improve your profile if the prediction is "Not Placed".
-   **Deep Analysis**: Dedicated analysis dashboard featuring:
    -   **Scatter Plots**: Visualize the correlation between academic performance and placement.
    -   **Sigmoid Curve**: Understand how the Logistic Regression model makes its decisions.
    -   **Confusion Matrix**: Evaluate the accuracy and performance of the trained model.

---

## 🛠️ Technology Stack

-   **Backend**: Python, Flask
-   **Machine Learning**: Scikit-learn, Pandas, NumPy, Matplotlib
-   **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
-   **Persistence**: Pickle (Model Serialization)

---

## 📂 Project Structure

```text
Placement_Prediction/
├── app.py                # Main Flask application
├── dataset.csv           # Training data
├── model.pkl             # Trained ML model
├── backend/
│   └── ml/
│       └── train.py      # ML training & evaluation script
├── static/
│   └── plots/            # Generated visualization images
└── templates/
    ├── index.html        # Main prediction page
    └── analysis.html     # Analysis & Metrics dashboard
```

---

## 🚦 Getting Started

### 1. Installation
Ensure you have Python installed. Then, install the required dependencies:
```bash
pip install flask pandas scikit-learn matplotlib numpy
```

### 2. Training the Model
Before running the app, you need to train the model and generate the analysis plots:
```bash
python backend/ml/train.py
```

### 3. Running the Application
Launch the Flask development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

---

## 📊 Model Evaluation
The system uses a **Logistic Regression** model trained on a curated dataset. The `train.py` script automatically evaluates the model using:
-   **Accuracy**: Percentage of correct predictions.
-   **Error Rate**: Inverse of accuracy.
-   **Confusion Matrix**: Detailed breakdown of true/false positives and negatives.

---

## 💡 How It Works
1.  The user inputs data via the web interface.
2.  The Flask backend receives the data and passes it to the pre-trained `model.pkl`.
3.  The model calculates the probability and predicts the outcome.
4.  Results are sent back to the frontend and displayed with a premium UI.

---

*Developed with ❤️ as a Machine Learning Project.*
