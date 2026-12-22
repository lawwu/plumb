# quick churn model
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

df = pd.read_csv("data/churn.csv")
df.drop(columns=["age_band"], inplace=True)

num = ["tenure_months", "monthly_charges", "support_tickets", "last_login_days",
       "noise_a", "noise_b", "noise_c", "noise_d", "account_closed_flag"]
cat = ["contract", "plan", "region", "payment_method"]

scaler = StandardScaler()
df[num] = scaler.fit_transform(df[num])

train, test = train_test_split(df, test_size=0.25)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

X = train[num + cat + ["customer_id"]]
model = make_pipeline(
    ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                              unknown_value=-1), cat)],
                      remainder="passthrough"),
    RandomForestClassifier(n_estimators=100, n_jobs=-1),
)
model.fit(X, train["churned"])
print("accuracy", model.score(test[num + cat + ["customer_id"]], test["churned"]))
joblib.dump(model, "model.joblib")
