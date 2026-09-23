"""
COMP3710 Lab 2 - Part 2
=======================

PCA / Eigenfaces + Random Forest classifier on the LFW dataset.

This version is designed to run locally on a normal CPU.
No Rangpur, CUDA, or GPU is required.
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. Load the LFW dataset
# ============================================================

print("Loading LFW dataset...")

lfw_people = fetch_lfw_people(
    min_faces_per_person=70,
    resize=0.4
)


# ============================================================
# 2. Get dataset information
# ============================================================

n_samples, h, w = lfw_people.images.shape

# Flattened image data
X = lfw_people.data

n_features = X.shape[1]

# Labels
y = lfw_people.target

# Names of people
target_names = lfw_people.target_names

n_classes = target_names.shape[0]


print()
print("Total dataset size:")
print("n_samples :", n_samples)
print("n_features:", n_features)
print("n_classes :", n_classes)
print("Image size :", h, "x", w)


# ============================================================
# 3. Split into training and testing sets
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


print()
print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ============================================================
# 4. PCA / Eigenfaces
# ============================================================

# Number of PCA components
n_components = 150


# ------------------------------------------------------------
# Center the data
# ------------------------------------------------------------

mean = np.mean(
    X_train,
    axis=0
)

X_train = X_train - mean
X_test = X_test - mean


# ------------------------------------------------------------
# Singular Value Decomposition
# ------------------------------------------------------------

print()
print("Computing PCA using SVD...")

U, S, V = np.linalg.svd(
    X_train,
    full_matrices=False
)


# ------------------------------------------------------------
# Select the first 150 components
# ------------------------------------------------------------

components = V[:n_components]


# ------------------------------------------------------------
# Convert PCA components into Eigenfaces
# ------------------------------------------------------------

eigenfaces = components.reshape(
    (n_components, h, w)
)


# ============================================================
# 5. Project training data into PCA space
# ============================================================

X_transformed = np.dot(
    X_train,
    components.T
)

print(
    "Training PCA shape:",
    X_transformed.shape
)


# ============================================================
# 6. Project testing data into PCA space
# ============================================================

X_test_transformed = np.dot(
    X_test,
    components.T
)

print(
    "Testing PCA shape :",
    X_test_transformed.shape
)


# ============================================================
# 7. Display Eigenfaces
# ============================================================

def plot_gallery(
    images,
    titles,
    h,
    w,
    n_row=3,
    n_col=4
):
    """
    Display a gallery of Eigenfaces.
    """

    plt.figure(
        figsize=(1.8 * n_col, 2.4 * n_row)
    )

    plt.subplots_adjust(
        bottom=0,
        left=0.01,
        right=0.99,
        top=0.90,
        hspace=0.35
    )

    for i in range(n_row * n_col):

        plt.subplot(
            n_row,
            n_col,
            i + 1
        )

        plt.imshow(
            images[i].reshape((h, w)),
            cmap=plt.cm.gray
        )

        plt.title(
            titles[i],
            size=12
        )

        plt.xticks([])
        plt.yticks([])


# Create Eigenface titles
eigenface_titles = [
    "Eigenface %d" % i
    for i in range(n_components)
]


# Display first 12 Eigenfaces
plot_gallery(
    eigenfaces,
    eigenface_titles,
    h,
    w,
    n_row=3,
    n_col=4
)

plt.suptitle(
    "First 12 Eigenfaces",
    fontsize=16
)

plt.show()


# ============================================================
# 8. Calculate explained variance
# ============================================================

explained_variance = (
    S ** 2
) / (
    X_train.shape[0] - 1
)

total_var = explained_variance.sum()

explained_variance_ratio = (
    explained_variance / total_var
)

ratio_cumsum = np.cumsum(
    explained_variance_ratio
)


print()
print(
    "Explained variance array shape:",
    ratio_cumsum.shape
)


# ============================================================
# 9. Plot cumulative explained variance
# ============================================================

eigenvalue_count = np.arange(
    n_components
)

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    eigenvalue_count,
    ratio_cumsum[:n_components]
)

plt.title(
    "Compactness - Cumulative Explained Variance"
)

plt.xlabel(
    "Number of PCA Components"
)

plt.ylabel(
    "Cumulative Explained Variance"
)

plt.grid(True)

plt.show()


# ============================================================
# 10. Train Random Forest
# ============================================================

print()
print("Training Random Forest...")

estimator = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    max_features=150,
    random_state=42
)

estimator.fit(
    X_transformed,
    y_train
)


# ============================================================
# 11. Make predictions
# ============================================================

print("Making predictions...")

predictions = estimator.predict(
    X_test_transformed
)


# ============================================================
# 12. Calculate accuracy
# ============================================================

correct = (
    predictions == y_test
)

total_test = len(
    X_test_transformed
)

total_correct = np.sum(
    correct
)

accuracy = (
    total_correct / total_test
)


# ============================================================
# 13. Print results
# ============================================================

print()
print("========================================")
print("Random Forest Results")
print("========================================")

print(
    "Total Testing:",
    total_test
)

print(
    "Total Correct:",
    total_correct
)

print(
    "Accuracy:",
    accuracy
)

print(
    "Accuracy (%):",
    accuracy * 100
)


# ============================================================
# 14. Classification report
# ============================================================

print()
print("========================================")
print("Classification Report")
print("========================================")

print(
    classification_report(
        y_test,
        predictions,
        target_names=target_names
    )
)