"""
Reproducible Training Pipeline for Customer Churn Classifier.
Demonstrates standard MLOps best practices:
- Data loading and feature/target separation.
- Train/test splitting with fixed random seed.
- Preprocessing (StandardScaler) computed solely on training data (no target leakage).
- Logistic regression model optimization.
- Held-out evaluation on test split reporting genuine metrics.
- Artifact serialization with version and provenance metadata.
"""
import csv
import json
import math
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customer_churn_sample.csv"
OUTPUT_MODEL_PATH = BASE_DIR / "scripts" / "trained_model.json"


def generate_sample_dataset(filepath: Path, n_samples: int = 500, seed: int = 42):
    random.seed(seed)
    rows = []
    for cid in range(1, n_samples + 1):
        tenure = random.randint(1, 72)
        monthly_charges = round(random.uniform(20.0, 120.0), 2)
        logit = -0.5 - 0.05 * tenure + 0.02 * monthly_charges + random.gauss(0, 0.4)
        prob = 1.0 / (1.0 + math.exp(-logit))
        churn = 1 if prob >= 0.5 else 0
        rows.append({
            "customer_id": f"CUST-{cid:04d}",
            "tenure_months": tenure,
            "monthly_charges_usd": monthly_charges,
            "churn": churn
        })

    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["customer_id", "tenure_months", "monthly_charges_usd", "churn"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated sample dataset at: {filepath} ({len(rows)} records)")


def load_dataset(filepath: Path):
    if not filepath.exists():
        generate_sample_dataset(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        X = []
        y = []
        for r in reader:
            X.append([float(r["tenure_months"]), float(r["monthly_charges_usd"])])
            y.append(int(r["churn"]))
    return X, y


def train_test_split(X, y, test_size=0.2, seed=42):
    random.seed(seed)
    combined = list(zip(X, y))
    random.shuffle(combined)
    split_idx = int(len(combined) * (1 - test_size))
    train = combined[:split_idx]
    test = combined[split_idx:]
    X_train, y_train = [r[0] for r in train], [r[1] for r in train]
    X_test, y_test = [r[0] for r in test], [r[1] for r in test]
    return X_train, X_test, y_train, y_test


def compute_standardizer(X_train):
    n_features = len(X_train[0])
    n_samples = len(X_train)
    means = [sum(X_train[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]
    scales = []
    for j in range(n_features):
        var = sum((X_train[i][j] - means[j]) ** 2 for i in range(n_samples)) / (n_samples - 1)
        scales.append(math.sqrt(var) if var > 0 else 1.0)
    return means, scales


def transform(X, means, scales):
    return [[(row[j] - means[j]) / scales[j] for j in range(len(row))] for row in X]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(min(z, 20.0), -20.0)))


def fit_logistic_regression(X_scaled, y, lr=0.1, epochs=600):
    n_samples = len(X_scaled)
    n_features = len(X_scaled[0])
    weights = [0.0] * n_features
    bias = 0.0

    for _ in range(epochs):
        dw = [0.0] * n_features
        db = 0.0
        for i in range(n_samples):
            z = bias + sum(weights[j] * X_scaled[i][j] for j in range(n_features))
            p = sigmoid(z)
            error = p - y[i]
            for j in range(n_features):
                dw[j] += error * X_scaled[i][j]
            db += error

        for j in range(n_features):
            weights[j] -= (lr / n_samples) * dw[j]
        bias -= (lr / n_samples) * db

    return weights, bias


def evaluate(X_test_scaled, y_test, weights, bias, threshold=0.5):
    preds = []
    probs = []
    for row in X_test_scaled:
        z = bias + sum(weights[j] * row[j] for j in range(len(row)))
        p = sigmoid(z)
        probs.append(p)
        preds.append(1 if p >= threshold else 0)

    tp = sum(1 for p, y in zip(preds, y_test) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(preds, y_test) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(preds, y_test) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, y_test) if p == 0 and y == 1)

    total = len(y_test)
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "test_samples": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
    }


def main():
    print("=== Running Reproducible Churn Training Pipeline ===")
    X, y = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Preprocessing solely on train set to prevent leakage
    means, scales = compute_standardizer(X_train)
    X_train_scaled = transform(X_train, means, scales)
    X_test_scaled = transform(X_test, means, scales)

    # Model training
    weights, bias = fit_logistic_regression(X_train_scaled, y_train, lr=0.1, epochs=600)
    metrics = evaluate(X_test_scaled, y_test, weights, bias)

    print("\nHeld-out Test Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    artifact = {
        "version": "trained-churn-v1.0",
        "provenance": {
            "algorithm": "Standardized Logistic Regression",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "random_seed": 42,
            "metrics": metrics
        },
        "features": ["tenure_months", "monthly_charges_usd"],
        "mean": [round(m, 4) for m in means],
        "scale": [round(s, 4) for s in scales],
        "weights": [round(w, 4) for w in weights],
        "bias": round(bias, 4),
        "threshold": 0.5
    }

    with open(OUTPUT_MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"\nModel artifact saved to: {OUTPUT_MODEL_PATH}")


if __name__ == "__main__":
    main()
