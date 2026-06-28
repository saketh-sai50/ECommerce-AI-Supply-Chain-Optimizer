import duckdb
import pandas as pd
import numpy as np
import os

print("⚙️ Starting Advanced Geographic Feature Engineering Pipeline...")

# 1. Ensure the processed folder exists
os.makedirs('data/processed', exist_ok=True)

# 2. Extract & Aggregate Geolocation via DuckDB to prevent row explosion
print("1/4: Aggregating Geolocation and Joining 6 Tables...")
con = duckdb.connect(database=':memory:')

query = """
    -- Step A: Aggregate geolocation to unique zip code centerpoints
    WITH unique_geo AS (
        SELECT 
            geolocation_zip_code_prefix AS zip_prefix,
            AVG(geolocation_lat) AS mean_lat,
            AVG(geolocation_lng) AS mean_lng
        FROM read_csv_auto('data/raw/olist_geolocation_dataset.csv')
        GROUP BY geolocation_zip_code_prefix
    )
    
    -- Step B: Join core order logistics with customer and seller locations
    SELECT 
        o.order_id,
        o.order_status,
        i.product_id,
        i.price,
        i.freight_value,
        p.product_category_name,
        p.product_weight_g,
        p.product_length_cm,
        p.product_height_cm,
        p.product_width_cm,
        c_geo.mean_lat AS cust_lat,
        c_geo.mean_lng AS cust_lng,
        s_geo.mean_lat AS seller_lat,
        s_geo.mean_lng AS seller_lng
    FROM read_csv_auto('data/raw/olist_orders_dataset.csv') AS o
    JOIN read_csv_auto('data/raw/olist_order_items_dataset.csv') AS i ON o.order_id = i.order_id
    LEFT JOIN read_csv_auto('data/raw/olist_products_dataset.csv') AS p ON i.product_id = p.product_id
    LEFT JOIN read_csv_auto('data/raw/olist_customers_dataset.csv') AS c ON o.customer_id = c.customer_id
    LEFT JOIN read_csv_auto('data/raw/olist_sellers_dataset.csv') AS s ON i.seller_id = s.seller_id
    
    -- Spatial Mapping Joins
    LEFT JOIN unique_geo AS c_geo ON c.customer_zip_code_prefix = c_geo.zip_prefix
    LEFT JOIN unique_geo AS s_geo ON s.seller_zip_code_prefix = s_geo.zip_prefix
    WHERE o.order_status = 'delivered'
"""
df = con.execute(query).df()

# 3. Transform: Compute Vectorized Haversine Distance in Python
print("2/4: Calculating Haversine Distance between Buyers and Sellers...")

def haversine_np(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees) using NumPy vectors.
    """
    # Convert decimal degrees to radians
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6371 * c
    return km

# Handle missing coordinates by dropping rows where spatial mapping failed
df = df.dropna(subset=['cust_lat', 'cust_lng', 'seller_lat', 'seller_lng', 'product_category_name'])

df['distance_km'] = haversine_np(
    df['cust_lng'], df['cust_lat'],
    df['seller_lng'], df['seller_lat']
)

# 4. Transform: Clean Logistics features (No log transformations needed for classification trees)
print("3/4: Engineering Logistics Volume Features...")
# Fill missing product dimensions with medians
for col in ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']:
    df[col] = df[col].fillna(df[col].median())

# Calculate package physical volume (cuboid approximation)
df['product_volume_cm3'] = df['product_length_cm'] * df['product_height_cm'] * df['product_width_cm']

# Remove statistical outliers from spatial distances and weight
q_dist = df['distance_km'].quantile(0.99)
q_weight = df['product_weight_g'].quantile(0.99)
df = df[(df['distance_km'] <= q_dist) & (df['product_weight_g'] <= q_weight)]

# 5. Load: Save the advanced spatial dataset
print("4/4: Saving Advanced Spatial Dataset...")
output_path = 'data/processed/clean_spatial_ecommerce_data.csv'
df.to_csv(output_path, index=False)

print(f"✅ Pipeline Complete! Advanced dataset saved with {len(df)} rows.")