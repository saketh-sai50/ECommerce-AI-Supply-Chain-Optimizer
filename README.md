# 🚀 E-Commerce AI Supply Chain & Pricing Engine

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![React](https://img.shields.io/badge/React-18-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-green.svg)
![Random Forest](https://img.shields.io/badge/Random_Forest-Classification-green.svg)
![Flask](https://img.shields.io/badge/Flask-API-black.svg)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue.svg)

## 📌 Project Overview
This project is a full-stack, dual-model Machine Learning application designed to optimize e-commerce operations. Built using the Brazilian E-Commerce Public Dataset by Olist, the engine predicts the **optimal product pricing** to maximize conversions while simultaneously forecasting **logistics/delivery speeds** based on physical constraints and spatial routing.

## 🧠 Machine Learning Architecture

### 1. Pricing Optimization Engine (XGBoost)
* **Goal**: Predict the optimal selling price based on freight costs, product category, and market tier.
* **Algorithm**: XGBoost Regressor
* **Performance**: Achieved an **R² Score of 0.8491**, successfully mapping ~85% of human purchasing behavior.

### 2. Spatial Logistics Dispatch Engine (Random Forest)
* **Goal**: Predict whether a delivery will be "Fast/On-Time" or "Slow/Delayed".
* **Data Engineering**: Utilized **DuckDB** to aggregate millions of GPS pings, preventing row explosion. Engineered a vectorized **Haversine Formula** via NumPy to calculate the exact great-circle distance between fulfillment hubs and customers.
* **Algorithm**: Random Forest Classifier
* **Performance**: Achieved an **ROC-AUC Score of 0.93** and an accuracy of 85.16%.

## 💻 Tech Stack
* **Data Engineering:** Pandas, NumPy, DuckDB, SQL
* **Machine Learning:** Scikit-Learn, XGBoost, MLflow (Model Tracking & Serialization)
* **Backend API:** Flask, Flask-CORS
* **Frontend UI:** React.js, Lucide-React, custom CSS telemetry visualization
* **DevOps / MLOps:** Docker, Docker Compose

## 🐳 Quick Start (Docker - Recommended)
The entire dual-server architecture is fully containerized. You can run the machine learning API and the React dashboard simultaneously with a single command:

```bash
# 1. Clone the repository
git clone [https://github.com/saketh-sai50/ECommerce-AI-Supply-Chain-Optimizer.git](https://github.com/saketh-sai50/ECommerce-AI-Supply-Chain-Optimizer.git)
cd ECommerce-AI-Supply-Chain-Optimizer

# 2. Build and start all containers
docker-compose up --build
