import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

print("📊 Starting Model Benchmarking Pipeline...")

# 1. Load Data
try:
    df = pd.read_csv('data/processed/clean_ecommerce_data.csv')
except FileNotFoundError:
    print("Error: Could not find clean data. Run build_features.py first!")
    exit()

# 2. Target & Features (1 = Fast Delivery, 0 = Slow Delivery)
median_freight = df['freight_value'].median()
df['fast_delivery'] = np.where(df['freight_value'] < median_freight, 1, 0)

categorical_features = ['product_category_name', 'price_tier']
numerical_features = ['price_log']

X = df[categorical_features + numerical_features]
y = df['fast_delivery']

# 3. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. ENCODING & SCALING
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 5. Define the Models to Compete
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
}

# 6. Train, Predict, and Evaluate
print("\n=== CLASSIFICATION LEADERBOARD ===")
print(f"{'Model Name':<25} | {'Accuracy':<10} | {'F1 Score':<10}")
print("-" * 52)

for name, model in models.items():
    # Build the pipeline for this specific model
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    
    # Train
    pipeline.fit(X_train, y_train)
    
    # Predict
    preds = pipeline.predict(X_test)
    
    # Evaluate
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    
    # Print the leaderboard row
    print(f"{name:<25} | {acc:.4f}     | {f1:.4f}")

print("-" * 52)