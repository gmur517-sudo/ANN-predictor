import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def train():
    # Generate dataset inline if not present
    if not os.path.exists("dataset.xlsx"):
        np.random.seed(42)
        n = 500
        attendance = np.random.randint(40, 100, n)
        assignment = np.random.randint(30, 100, n)
        quiz = np.random.randint(30, 100, n)
        mid = np.random.randint(30, 100, n)
        study_hours = np.random.randint(1, 12, n)
        score = (attendance * 0.2 + assignment * 0.15 + quiz * 0.15 + mid * 0.35 + study_hours * 1.5)
        result = (score > 55).astype(int)
        df = pd.DataFrame({
            'attendance': attendance,
            'assignment': assignment,
            'quiz': quiz,
            'mid': mid,
            'study_hours': study_hours,
            'result': result
        })
        df.to_excel("dataset.xlsx", index=False)
        print("✅ Dataset generated")

    df = pd.read_excel("dataset.xlsx")
    print("Dataset loaded:", df.shape)

    X = df[['attendance', 'assignment', 'quiz', 'mid', 'study_hours']]
    y = df['result']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, "model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    print("\n✅ model.joblib and scaler.joblib saved!")

if __name__ == "__main__":
    train()
