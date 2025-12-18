import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# --------------------
# DATASET
# --------------------
print("Loading dataset...")
df = pd.read_csv("carbon_impact.csv")

print("Initial Shape:", df.shape)
print(df.head())

# --------------------
# DATA CLEANING
# --------------------
print("\nCleaning data...")

# Remove duplicates and the rows with missing values
df = df.drop_duplicates()
df = df.dropna()

print("Cleaned Shape:", df.shape)

# --------------------
# 4. FEATURE ENGINEERING
# --------------------
print("\nFeature engineering...")

def count_list_items(x):
    try:
        return len(ast.literal_eval(x))
    except:
        return 0

df["Recycling_count"] = df["Recycling"].apply(count_list_items)
df["Cooking_count"] = df["Cooking_With"].apply(count_list_items)

df = df.drop(columns=["Recycling", "Cooking_With"])

# --------------------
# 5. DEFINE FEATURES & TARGET
# --------------------
X = df.drop(columns=["CarbonEmission"])
y = df["CarbonEmission"]

# Identify categorical & numerical columns
categorical_features = X.select_dtypes(include="object").columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns

# --------------------
# 6. PREPROCESSING PIPELINE
# --------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# --------------------
# 7. MODEL DEFINITION
# --------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# --------------------
# 8. TRAIN / TEST SPLIT
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------
# 9. TRAIN MODEL
# --------------------
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# --------------------
# 10. EVALUATE MODEL
# --------------------
print("\nEvaluating model...")
y_pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# --------------------
# 11. PLOT PREDICTIONS
# --------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual Carbon Emission")
plt.ylabel("Predicted Carbon Emission")
plt.title("Actual vs Predicted Carbon Emissions")
plt.show()

# --------------------
# 12. FEATURE IMPORTANCE
# --------------------
print("\nCalculating feature importance...")

result = permutation_importance(
    pipeline, X_test, y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = result.importances_mean

# Top 10 features
indices = np.argsort(importances)[-10:]

plt.figure(figsize=(8, 5))
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), feature_names[indices])
plt.xlabel("Permutation Importance")
plt.title("Top 10 Features Influencing Carbon Emissions")
plt.show()

# --------------------
# 13. SCENARIO SIMULATION: DIET CHANGE
# --------------------
print("\nRunning scenario simulation (diet change)...")

sample = X_test.sample(200, random_state=42)

# Baseline prediction
baseline = pipeline.predict(sample)

# Change diet to vegetarian
scenario = sample.copy()
scenario["Diet"] = "vegetarian"
scenario_pred = pipeline.predict(scenario)

reduction = baseline.mean() - scenario_pred.mean()
percent = reduction / baseline.mean() * 100

print(f"Average CO2 reduction if vegetarian: {reduction:.1f}")
print(f"Percentage reduction: {percent:.1f}%")

# Plot scenario comparison
plt.figure()
plt.bar(["Baseline", "Vegetarian"], [baseline.mean(), scenario_pred.mean()])
plt.ylabel("Average Carbon Emission")
plt.title("Diet Change Scenario Simulation")
plt.show()

print("\nProgram finished successfully.")
