import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("🚀 Saving and Registering Winning Spatial Classifier to MLflow...")

# 1. Load Data
df = pd.read_csv('data/processed/clean_spatial_ecommerce_data.csv')

# 2. Establish Target Vector
median_freight = df['freight_value'].median()
df['fast_delivery'] = np.where(df['freight_value'] < median_freight, 1, 0)

categorical_features = ['product_category_name']
numerical_features = ['distance_km', 'product_weight_g', 'product_volume_cm3', 'price']

X = df[categorical_features + numerical_features]
y = df['fast_delivery']

# 3. Partition Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Production Preprocessing Setup
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 5. Initialize the Champion Model (Random Forest based on leaderboard victory)
champion_rf = RandomForestClassifier(
    n_estimators=100, 
    max_depth=15, 
    random_state=42, 
    n_jobs=-1
)

# 6. Assemble Production Container Pipeline
production_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', champion_rf)
])

# 7. MLflow Tracking Session
mlflow.set_experiment("Delivery_Speed_Classification")

with mlflow.start_run():
    print("Training Champion Random Forest Classifier...")
    production_pipeline.fit(X_train, y_train)
    
    # Generate Evaluation Metrics
    preds = production_pipeline.predict(X_test)
    probs = production_pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    
    print("\n✅ Champion Model Metrics Verified:")
    print(f"Final Accuracy: {acc:.4f}")
    print(f"Final F1-Score: {f1:.4f}")
    print(f"Final ROC-AUC:  {auc:.4f}")
    
    # Log Parameters and Metrics
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("max_depth", 15)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", auc)
    
    # Log Model Pipeline with Cloudpickle Serialization
    mlflow.sklearn.log_model(
        sk_model=production_pipeline,
        artifact_path="random_forest_spatial_model",
        serialization_format="cloudpickle"
    )
    print("\n🎉 Success! The Champion Classifier is officially serialized and logged to MLflow.")