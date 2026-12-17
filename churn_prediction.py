import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay

Path("outputs").mkdir(exist_ok=True)

# 1. Load and clean
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df = df.drop(columns="customerID")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print(df.shape)
print("Churn rate:", round(df["Churn"].mean(), 3))

# 2. EDA
for col in ["Contract", "InternetService", "PaymentMethod"]:
    df.groupby(col)["Churn"].mean().plot(kind="bar", title=f"Churn rate by {col}")
    plt.tight_layout()
    plt.savefig(f"outputs/churn_by_{col}.png")
    plt.close()

df.boxplot(column="MonthlyCharges", by="Churn")
plt.savefig("outputs/monthly_charges.png")
plt.close()

# 3. Split and encode
X = df.drop(columns="Churn")
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols)],
    remainder="passthrough", verbose_feature_names_out=False)

# 4. Train and tune with cross-validation
models = {
    "Decision Tree": (DecisionTreeClassifier(random_state=42), {
        "model__max_depth": [3, 5, 7],
        "model__min_samples_leaf": [1, 20, 50]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3]}),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, (model, grid) in models.items():
    search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]),
                          grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    results[name] = search
    print(f"{name}: CV ROC-AUC = {search.best_score_:.3f} | {search.best_params_}")

best_name = max(results, key=lambda n: results[n].best_score_)
best = results[best_name].best_estimator_

# 5. Evaluate and visualize
pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]
print("\nBest model:", best_name)
print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print(classification_report(y_test, pred))

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.savefig("outputs/confusion_matrix.png")
plt.close()

importance = pd.Series(best.named_steps["model"].feature_importances_,
                       index=best.named_steps["prep"].get_feature_names_out())
importance.sort_values().tail(15).plot(kind="barh", figsize=(9, 6),
                                       title=f"Top features ({best_name})")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()
