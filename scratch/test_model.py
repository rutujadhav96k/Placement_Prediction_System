import pickle
import os

MODEL_FILE = 'model.pkl'

try:
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        print("Model loaded successfully")
        print(f"Model type: {type(model)}")
    else:
        print("Model file not found")
except Exception as e:
    print(f"Error loading model: {e}")
