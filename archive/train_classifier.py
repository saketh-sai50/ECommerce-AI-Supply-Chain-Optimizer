import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

print("🚀 Starting the Classification Pipeline...")

# 1. Load the EXACT SAME clean data from your pipeline
try:
    df = pd.read_csv('data/processed/clean_ecommerce_data.csv')
    print(f"Data loaded successfully: {len(df)} rows.")
except FileNotFoundError:
    print("Error: Could not find clean data. Run build_features.py first!")
    exit()

# 2. Create the Binary Target (1 = Fast Delivery, 0 = Slow Delivery)
# We calculate the median freight cost. Below median is fast, above is slow.
median_freight = df['freight_value'].median()
df['fast_delivery'] = np.where(df['freight_value'] < median_freight, 1, 0)

# 3. Define Features (X) and Target (y)
categorical_features = ['product_category_name', 'price_tier']
numerical_features = ['price_log'] # We use price to predict logistics this time

X = df[categorical_features + numerical_features]
y = df['fast_delivery'] 

# 4. Split the data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. ENCODING & SCALING
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 6. Build the Full Model Pipeline (Notice we use XGBClassifier here!)
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss'))
])

# 7. MLflow Tracking (New Experiment Name!)
mlflow.set_experiment("Delivery_Speed_Classification")

with mlflow.start_run():
    print("Training XGBoost Classifier...")
    
    # Train the pipeline
    model_pipeline.fit(X_train, y_train)
    
    # Make predictions
    predictions = model_pipeline.predict(X_test)
    
    # Calculate Classification Accuracy Metrics
    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    
    print(f"✅ Training Complete!")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Log metrics to MLflow
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    
    # Save the model using cloudpickle to bypass skops security flags
    mlflow.sklearn.log_model(model_pipeline, "xgboost_classifier_model", serialization_format="cloudpickle")
    print("Classification Model saved to MLflow!")