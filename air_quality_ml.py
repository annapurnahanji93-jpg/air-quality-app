# air_quality_ml.py
# ✅ Complete ML script for Air Quality Prediction

# 1️⃣ Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 2️⃣ Load dataset safely
df = pd.read_csv("air_quality.csv")

# 3️⃣ Clean data: remove rows with non-numeric values in important columns
numeric_cols = ['PM2.5', 'PM10', 'NO2', 'CO', 'Temperature', 'AQI']
for col in numeric_cols:
    df = df[pd.to_numeric(df[col], errors='coerce').notnull()]

# 4️⃣ Extract features and target
X = df[['PM2.5', 'PM10', 'NO2', 'CO', 'Temperature']].values
y = df['AQI'].values

# 5️⃣ Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6️⃣ Train Random Forest model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7️⃣ Test the model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"R² Score: {r2:.4f}")
print("Model training completed.")

# 8️⃣ Save the trained model
joblib.dump(model, "air_quality_model.pkl")
print("Model saved as air_quality_model.pkl ✅")