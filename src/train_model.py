import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

print("🚀 Starting the MLOps Pipeline...")

# 1. Load the clean data
try:
    df = pd.read_csv('data/processed/clean_ecommerce_data.csv')
    print(f"Data loaded successfully: {len(df)} rows.")
except FileNotFoundError:
    print("Error: Could not find clean data. Run build_features.py first!")
    exit()

# 2. Define Features (X) and Target (y)
categorical_features = ['product_category_name', 'price_tier']
numerical_features = ['freight_log']

X = df[categorical_features + numerical_features]
y = df['price_log'] 

# 3. Split the data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. ENCODING & SCALING
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 5. Build the Full Model Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))
])

# 6. MLflow Tracking
mlflow.set_experiment("Dynamic_Pricing_Regression")

with mlflow.start_run():
    print("Training XGBoost Model...")
    
    # Train the pipeline
    model_pipeline.fit(X_train, y_train)
    
    # Make predictions
    predictions = model_pipeline.predict(X_test)
    
    # Calculate Accuracy Metrics
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print(f"✅ Training Complete!")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Log metrics to MLflow
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    
    # Save the model
    #mlflow.sklearn.log_model(model_pipeline, "xgboost_pricing_model")
    mlflow.sklearn.log_model(model_pipeline, "xgboost_pricing_model", serialization_format="cloudpickle")
    print("Model saved to MLflow!")