import duckdb
import pandas as pd
import numpy as np
import os

print("⚙️ Starting Automated Feature Engineering Pipeline...")

# 1. Ensure the processed data folder exists (Path fixed for terminal)
os.makedirs('data/processed', exist_ok=True)

# 2. Extract: Join the raw data using DuckDB
print("1/4: Joining Raw CSVs...")
con = duckdb.connect(database=':memory:')
query = """
    SELECT 
        o.order_id,
        o.order_status,
        o.order_purchase_timestamp,
        i.product_id,
        i.price,
        i.freight_value,
        p.product_category_name
    FROM read_csv_auto('data/raw/olist_orders_dataset.csv') AS o
    JOIN read_csv_auto('data/raw/olist_order_items_dataset.csv') AS i 
        ON o.order_id = i.order_id
    LEFT JOIN read_csv_auto('data/raw/olist_products_dataset.csv') AS p 
        ON i.product_id = p.product_id
    WHERE o.order_status = 'delivered'
"""
df = con.execute(query).df()

# 3. Transform: Clean and Engineer Features
print("2/4: Cleaning Data and Engineering Features...")
df = df.dropna(subset=['product_category_name'])

df['price_log'] = np.log1p(df['price'])
df['freight_log'] = np.log1p(df['freight_value'])

df['purchase_date'] = pd.to_datetime(df['order_purchase_timestamp'])
df['purchase_month'] = df['purchase_date'].dt.month
df['price_tier'] = pd.qcut(df['price'], q=3, labels=['Budget', 'Mid-Range', 'Premium'])

# 4. Transform: Remove Anomalies using IQR
print("3/4: Filtering Extreme Anomalies (IQR Method)...")
for col in ['price', 'freight_value']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

# 5. Load: Save the final dataset for the ML model
print("4/4: Saving Production Dataset...")
# (Path fixed for terminal)
output_path = 'data/processed/clean_ecommerce_data.csv'
df.to_csv(output_path, index=False)

print(f"✅ Pipeline Complete! Clean dataset saved with {len(df)} rows.")