import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Your confusion matrix values
cm = np.array([
    [14546, 1656,  798],
    [1554,  14990, 456],
    [1040,  1002, 14958]
])

# Class labels
labels = ["Happy", "Sad", "Neutral"]

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("IMAGE-ONLY Confusion Matrix")

plt.tight_layout()
plt.show()