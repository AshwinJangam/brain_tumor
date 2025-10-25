import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(acc)
    plt.plot(val_acc)
    plt.title("Accuracy")
    plt.legend(["train", "val"])

    plt.subplot(1, 2, 2)
    plt.plot(loss)
    plt.plot(val_loss)
    plt.title("Loss")
    plt.legend(["train", "val"])

    plt.savefig("assets/training_plots.png")
    plt.show()

def evaluate_model(model, X_test, y_test, labels):
    preds = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)

    print(f"Test Accuracy: {np.mean(preds == y_true) * 100:.2f}%")
    print(classification_report(y_true, preds))

    cm = confusion_matrix(y_true, preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.savefig("assets/confusion_matrix.png")
    plt.show()