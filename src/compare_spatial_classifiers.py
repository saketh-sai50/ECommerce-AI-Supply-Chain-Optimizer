import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("📊 Initializing Spatial Feature Classification Competition...")

# 1. Load the brand new advanced spatial dataset
try:
    df = pd.read_csv('data/processed/clean_spatial_ecommerce_data.csv')
    print(f"Data loaded successfully: {len(df)} rows found.")
except FileNotFoundError:
    print("Error: Could not find clean spatial data. Run build_spatial_features.py first!")
    exit()

# 2. Define the Binary Target (1 = Fast Delivery, 0 = Slow Delivery)
# Quantifying operational logistics using the median baseline
median_freight = df['freight_value'].median()
df['fast_delivery'] = np.where(df['freight_value'] < median_freight, 1, 0)

# 3. Separate Features specialized for Logistics vs Target
# Notice we are using actual physical metrics that dictate shipping constraints
categorical_features = ['product_category_name']
numerical_features = ['distance_km', 'product_weight_g', 'product_volume_cm3', 'price']

X = df[categorical_features + numerical_features]
y = df['fast_delivery']

# 4. Stratified Split (80% training, 20% testing) to preserve target ratios
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Specialized Preprocessing Pipeline
# Tree models handle raw metrics beautifully, but scaling is included for standardizing baseline convergence
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 6. Define Production Classifier Competitors
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    "XGBoost Classifier": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='logloss')
}

# 7. Execute Benchmark Loop
print("\n🏆 SPATIAL LOGISTICS LEADERBOARD 🏆")
print(f"{'Model Name':<25} | {'Accuracy':<10} | {'F1 Score':<10} | {'ROC-AUC':<10}")
print("-" * 65)

for name, model in models.items():
    # Construct complete pipeline container
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    # Train model components
    pipeline.fit(X_train, y_train)
    
    # Evaluate performance vectors
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)
    
    print(f"{name:<25} | {acc:.4f}     | {f1:.4f}     | {roc:.4f}")

print("-" * 65)
print("Benchmarking execution complete.")