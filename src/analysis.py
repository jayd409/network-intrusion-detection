import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.features import get_feature_names

def evaluate(y_true, y_pred):
    """Calculate evaluation metrics."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'fpr': fpr,
        'cm': np.array([[tn, fp], [fn, tp]])
    }

def plot_confusion_matrix(cm):
    """Create confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'],
                cbar_kws={'label': 'Count'})
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    ax.set_title('Confusion Matrix')
    return fig

def plot_feature_importance(importance, top_n=10):
    """Create feature importance bar chart."""
    feature_names = get_feature_names()
    indices = np.argsort(importance)[-top_n:][::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), importance[indices], color='steelblue')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importance Score')
    ax.set_title('Top 10 Feature Importance')
    ax.invert_yaxis()
    return fig

def plot_attack_distribution(labels):
    """Create attack type distribution chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    sorted_labels = sorted(counts.keys())
    sorted_counts = [counts[l] for l in sorted_labels]

    ax.bar(sorted_labels, sorted_counts, color=['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#e67e22'])
    ax.set_ylabel('Count')
    ax.set_title('Network Traffic Distribution by Attack Type')
    plt.xticks(rotation=45)
    return fig

def plot_detection_by_category(df_test, y_pred):
    """Create accuracy by attack category chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    categories = df_test['label'].unique()
    accuracies = []

    for cat in sorted(categories):
        mask = df_test['label'] == cat
        if mask.sum() > 0:
            acc = (y_pred[mask] == df_test.loc[mask, 'target'].values).mean()
            accuracies.append(acc)

    ax.bar(sorted(categories), accuracies, color='teal', alpha=0.8)
    ax.set_ylabel('Accuracy')
    ax.set_title('Detection Accuracy by Attack Category')
    plt.xticks(rotation=45)
    ax.set_ylim([0, 1])
    return fig
