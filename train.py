import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Load data from the data directory
data_path = os.path.join('data', 'load_data.csv')
df = pd.read_csv(data_path)

# Features and target
X = df[['income', 'loan_amount']]
y = df['default']

# Train the model
model = LogisticRegression()
model.fit(X, y)

# Save the model into the models directory
model_path = os.path.join('models', 'credit_model.pkl')
joblib.dump(model, model_path)

print(f"Step 1 success: Data loaded from path {data_path} and model saved at path {model_path}")