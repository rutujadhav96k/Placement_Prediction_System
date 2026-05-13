import pandas as pd
import pickle
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

def train_model():
    print("--- Step 1: Loading Data ---")
    # Path to your dataset
    dataset_path = os.path.join(os.path.dirname(__file__), '../../dataset.csv')
    df = pd.read_csv(dataset_path)
    
    # X = Input Features (CGPA, Internships, Skills)
    # y = Output (Placed or Not)
    X = df[['cgpa', 'internships', 'communication_skills']]
    y = df['placed']
    
    print("--- Step 2: Splitting Data ---")
    # 80% data for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("--- Step 3: Training the Model ---")
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    print("--- Step 4: Checking Performance ---")
    # Test the model on the 20% test data
    y_pred = model.predict(X_test)
    
    # 1. Accuracy
    acc = accuracy_score(y_test, y_pred)
    # 2. Error Rate
    error = 1 - acc
    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Error Rate: {error * 100:.2f}%")
    print("Confusion Matrix:\n", cm)
    
    print("--- Step 5: Creating Graphs ---")
    import numpy as np
    # Create folder for plots
    plots_dir = os.path.join(os.path.dirname(__file__), '../../static/plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Graph 1: Simple Scatter Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df['cgpa'], df['placed'], color='purple', alpha=0.3, label='Actual Data')
    plt.title('Relationship between CGPA and Placement')
    plt.xlabel('CGPA')
    plt.ylabel('Placed (1=Yes, 0=No)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(plots_dir, 'scatter_plot.png'))
    plt.close()

    # Graph 2: The Sigmoid Curve (Probability)
    plt.figure(figsize=(10, 6))
    # Create a range of CGPA values from 5 to 10
    x_test_range = np.linspace(5, 10, 100).reshape(-1, 1)
    # For the curve, we assume average values for other features (Internships=2, Skills=3)
    test_inputs = np.column_stack([x_test_range, np.full((100, 1), 2), np.full((100, 1), 3)])
    prob_curve = model.predict_proba(test_inputs)[:, 1]
    
    plt.plot(x_test_range, prob_curve, color='red', linewidth=3, label='Sigmoid Curve')
    plt.axhline(y=0.5, color='black', linestyle='--', label='Threshold (0.5)')
    plt.title('Logistic Regression: The Sigmoid Curve')
    plt.xlabel('CGPA')
    plt.ylabel('Probability of being Placed')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(plots_dir, 'sigmoid_plot.png'))
    plt.close()

    # Graph 3: Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Guesses vs Reality)')
    plt.colorbar()
    
    # Add labels to the boxes
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", 
                     color="white" if cm[i, j] > cm.max()/2 else "black")
            
    plt.xticks([0, 1], ['Predicted NO', 'Predicted YES'])
    plt.yticks([0, 1], ['Actual NO', 'Actual YES'])
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'))
    plt.close()

    print("--- Step 6: Saving the Model ---")
    model_path = os.path.join(os.path.dirname(__file__), '../../model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print("All steps completed successfully!")

if __name__ == "__main__":
    train_model()
