from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import pickle
import os

app = Flask(__name__)

# --- MACHINE LEARNING LOGIC ---
MODEL_FILE = 'model.pkl'

def get_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file {MODEL_FILE} not found. Please run backend/ml/train.py first.")
    return pickle.load(open(MODEL_FILE, 'rb'))

# Load model when app starts
ml_model = get_model()

# --- BACKEND SERVER LOGIC ---

@app.route('/')
def home():
    # Show the HTML file
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    # Show the analysis plots and metrics
    return render_template('analysis.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from frontend
        data = request.json
        features = np.array([[
            float(data['cgpa']), 
            int(data['internships']), 
            int(data['communication_skills'])
        ]])
        
        # Predict using our ML model
        prediction = ml_model.predict(features)[0]
        probabilities = ml_model.predict_proba(features)[0]
        
        # Get the probability of the predicted class
        confidence = round(probabilities[prediction] * 100, 2)
        
        tips = []
        if prediction == 0:
            if float(data['internships']) < 2:
                tips.append("Try to get at least 2 internships to boost your profile.")
            if float(data['cgpa']) < 7.5:
                tips.append("Focus on improving your CGPA above 7.5.")
            if int(data['communication_skills']) < 4:
                tips.append("Work on your communication skills.")
        
        return jsonify({
            'status': 'success',
            'prediction': 'Placed' if prediction == 1 else 'Not Placed',
            'probability': confidence,
            'tips': tips
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    # Run the Web App
    app.run(debug=True)
