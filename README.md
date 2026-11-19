# 🚰 Water Potability Prediction

A machine learning web app that predicts whether a water sample is **safe to drink (potable)** or **not potable** from 9 chemical and physical measurements.

Built with Python, scikit-learn and Streamlit.

## Problem
Given water quality measurements such as pH, hardness, sulfate and turbidity, classify the sample as potable (1) or not potable (0).

## Dataset
- 3,276 water samples, 9 input features, 1 target (`Potability`)
- Features: pH, Hardness, Solids (TDS), Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity
- Missing values in pH, Sulfate and Trihalomethanes were filled with the column median

## Approach
1. **Data cleaning:** median imputation of missing values
2. **Exploratory data analysis:** class distribution, correlation heatmap, feature distributions
3. **Preprocessing:** 80/20 train-test split, StandardScaler
4. **Model comparison:** Logistic Regression, Decision Tree, SVM, Random Forest
5. **Hyperparameter tuning:** GridSearchCV (5-fold) on Random Forest
6. **Overfitting control:** regularized Random Forest (limited depth, minimum leaf size)
7. **Deployment:** Streamlit web app with prediction confidence

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 57.0% | 1.00 | 0.00 | 0.01 |
| Decision Tree | 59.3% | 0.53 | 0.47 | 0.50 |
| SVM (RBF) | 66.2% | 0.80 | 0.29 | 0.42 |
| Random Forest | 64.0% | 0.69 | 0.31 | 0.42 |
| Tuned Random Forest | 65.2% | 0.76 | 0.29 | 0.42 |

The tuned Random Forest overfitted, with 99.3% train accuracy against 65.2% test accuracy. The **deployed model is a regularized Random Forest** (73.97% train, 62.35% test), which closes most of that gap and generalizes better.

The most influential features were Sulfate, pH and Hardness.

## Project Structure
```
├── Water_Potability_Model.ipynb    # Full training notebook (EDA → models → tuning)
├── streamlit_app.py                # Web app
├── water_potability_rf_model.pkl   # Trained Random Forest model
├── scaler.pkl                      # Fitted StandardScaler
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/Menuka-Jeewantha/Water_potability_web_app.git
cd Water_potability_web_app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Tech Stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · joblib

## Disclaimer
This is an educational project. It is not a substitute for laboratory water testing.

## Author
**Menuka Jeewantha**, Electrical and Electronic Engineering undergraduate, University of Sri Jayewardenepura
