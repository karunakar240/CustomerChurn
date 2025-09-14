import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


df = pd.read_csv("Churn_Modelling.csv")


df.drop(columns=["RowNumber", "CustomerId", "Surname"], inplace=True)


le_gender = LabelEncoder()
df["Gender"] = le_gender.fit_transform(df["Gender"])
joblib.dump(le_gender, "label_encoder_gender.pkl")

le_geo = LabelEncoder()
df["Geography"] = le_geo.fit_transform(df["Geography"])
joblib.dump(le_geo, "label_encoder_geo.pkl")


X = df.drop("Exited", axis=1)
y = df["Exited"]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")


model = RandomForestClassifier()
model.fit(X_scaled, y)
joblib.dump(model, "churn_model.pkl")
