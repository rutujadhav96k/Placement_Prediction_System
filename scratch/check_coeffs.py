import pickle
import numpy as np

model = pickle.load(open('model.pkl', 'rb'))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
