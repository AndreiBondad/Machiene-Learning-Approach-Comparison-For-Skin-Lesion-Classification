
import numpy as np
from medmnist import DermaMNIST
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

# Load dataset
train_data = DermaMNIST(split="train", download=True)
val_data = DermaMNIST(split="val", download=True)

# Preprocess images
X_train = train_data.imgs.reshape(len(train_data), -1) / 255.0
y_train = train_data.labels.ravel()

X_val = val_data.imgs.reshape(len(val_data), -1) / 255.0
y_val = val_data.labels.ravel()

# Shuffle once so subsets are nested and reproducible
indices, _ = train_test_split(
    np.arange(len(y_train)),
    train_size=0.75,
    random_state=42,
    stratify=y_train
)

# Use a single reproducible ordering of all training images
remaining = np.setdiff1d(np.arange(len(y_train)), indices)
rng = np.random.default_rng(42)
rng.shuffle(remaining)
order = np.concatenate([indices, remaining])

# Train with different dataset sizes
for percentage in [0.25, 0.50, 0.75, 1.00]:
    size = int(len(X_train) * percentage)
    selected = order[:size]

    model = SVC(kernel="linear")

    print(f"Training with {int(percentage * 100)}% of data...")

    model.fit(X_train[selected], y_train[selected])

    predictions = model.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)
    

    print(f"Validation Accuracy: {accuracy:.4f}")
    f1 = f1_score(y_val, predictions, average="macro")
    balanced_acc = balanced_accuracy_score(y_val, predictions)

    print(f"Macro F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print()
