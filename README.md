# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview
This project predicts house prices based on features like area, bedrooms, bathrooms, age, and parking using Machine Learning.

It also includes a FastAPI backend to provide real-time predictions via API.

---

## 🚀 Features
- Machine Learning model (Random Forest Regressor)
- Synthetic dataset generation
- Model evaluation (MAE, RMSE, R²)
- FastAPI REST API for predictions
- Interactive Swagger UI (/docs)
- Data visualization (graphs)

---

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- FastAPI
- Uvicorn

---

## 📊 Model Performance
- MAE: ...
- RMSE: ...
- R² Score: ...

---

## ▶️ How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Train model
python src/train.py

### 3. Run API
uvicorn serving.app:app --reload

### 4. Open in browser
http://127.0.0.1:8000/docs⁠

---

## 🧪 Sample Prediction
Input:
{ "area": 2000, "bedrooms": 3, "bathrooms": 2, "age": 20, "parking": 1 }

Output:
{ "predicted_price": 6165442.64 }

## 💼 Use Cases
- Real estate price estimation
- Property valuation
- Investment analysis

---

## 📚 Learning Outcomes
- End-to-end ML pipeline
- Model deployment using FastAPI
- API testing with Swagger UI
- Data visualization

---

## 👩‍💻 Author
Sreya Pal
