"""Final evaluation on the test set: predictions, metrics and confusion matrix."""
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix)


def predict(model, loader, device):
    """Return (y_true, y_pred) as numpy arrays for all images in `loader`."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            y_true.append(labels.numpy())
            y_pred.append(outputs.argmax(dim=1).cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def compute_metrics(y_true, y_pred, class_names):
    """Return a dict with accuracy, macro F1, per-class precision/recall/F1/support and the confusion matrix."""
    labels = list(range(len(class_names)))
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion_matrix": cm
    }


def plot_confusion_matrix(cm, class_names, ax=None):
    """Plot a confusion matrix, normalised per true class (each row sums to 1), with counts in the cells."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_normalized, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color=color)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.colorbar(im, ax=ax)
    return ax