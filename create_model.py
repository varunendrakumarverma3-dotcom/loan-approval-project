import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
data = pd.read_csv("loan_data.csv")  # place CSV in same folder
print("Loaded dataset:", data.shape)

# -------------------------------
# 2️⃣ Preprocess Data
# -------------------------------
target_col = "Loan_Status"
data[target_col] = data[target_col].map({'Y':1, 'N':0})

if 'Loan_ID' in data.columns:
    data = data.drop('Loan_ID', axis=1)

cat_cols = data.select_dtypes(include=['object']).columns.tolist()
num_cols = data.select_dtypes(include=['int64','float64']).columns.tolist()
if target_col in num_cols:
    num_cols.remove(target_col)

encoders = {}
defaults = {}
for col in cat_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))
    defaults[col] = 0

data[num_cols] = data[num_cols].fillna(data[num_cols].median())

# -------------------------------
# 3️⃣ Split Features and Target
# -------------------------------
X = data.drop(target_col, axis=1)
y = data[target_col].astype(int)
feature_columns = X.columns.tolist()

# -------------------------------
# 4️⃣ Scale Numeric Features
# -------------------------------
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# -------------------------------
# 5️⃣ Train Model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))

# -------------------------------
# 6️⃣ Save Artifacts
# -------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/loan_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoders.pkl")
joblib.dump(defaults, "models/defaults.pkl")
joblib.dump(feature_columns, "models/feature_columns.pkl")
print("Artifacts saved in 'models/' folder.")
