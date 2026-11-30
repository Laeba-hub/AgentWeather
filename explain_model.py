import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

print("---Generating EDA and SHAP Explanations ---")

# 1. Load data and model
df = pd.read_csv("historical_data.csv")
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values('timestamp')

# Recreate the features used in training
df['target_temp_24h'] = df['temperature_c'].shift(-24)
df['temp_lag_24h'] = df['temperature_c'].shift(24)
df['temp_lag_48h'] = df['temperature_c'].shift(48)
df['temp_lag_72h'] = df['temperature_c'].shift(72)
df['temp_rolling_24h'] = df['temperature_c'].rolling(window=24).mean()
df['temp_rolling_72h'] = df['temperature_c'].rolling(window=72).mean()
df['hour'] = df['timestamp'].dt.hour
df['month'] = df['timestamp'].dt.month
df = df.dropna()

features = ['humidity', 'wind_speed', 'precipitation_mm', 'temp_lag_24h', 'temp_lag_48h', 'temp_lag_72h', 'temp_rolling_24h', 'temp_rolling_72h', 'hour', 'month']
X = df[features]

model = joblib.load("models/best_temperature_model.pkl")

# 2. EDA Plot (Temperature over time)
print("Generating EDA chart...")
plt.figure(figsize=(10, 4))
plt.plot(df['timestamp'].tail(24*30), df['temperature_c'].tail(24*30)) # Last 30 days
plt.title("Karachi Temperature - Last 30 Days (EDA)")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig("eda_temperature.png")
print("Saved EDA chart to eda_temperature.png")

# 3. SHAP Explanation
print("Generating SHAP explanation (this may take a moment)...")
X_sample = X.tail(100) 

# Create the SHAP explainer 
explainer = shap.KernelExplainer(model.predict, X_sample)
shap_values = explainer.shap_values(X_sample)

# Create the SHAP summary plot
plt.figure()
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig("shap_explanation.png")
print("Saved SHAP chart to shap_explanation.png")