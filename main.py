from config import *
from data_utils import load_data, preprocess_data, create_datagen
from model_utils import build_cnn_model
from train_utils import train_model
from visualize import plot_history, evaluate_model

def main():
    X_train, y_train = load_data(DATA_DIR_TRAIN, LABELS, IMAGE_SIZE)
    X_test, y_test = load_data(DATA_DIR_TEST, LABELS, IMAGE_SIZE)

    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
        X_train, y_train, X_test, y_test, LABELS, SEED
    )

    datagen = create_datagen(X_train)

    model = build_cnn_model((IMAGE_SIZE, IMAGE_SIZE, 3), num_classes=len(LABELS))

    history = train_model(model, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)

    plot_history(history)
    evaluate_model(model, X_test, y_test, LABELS)


if __name__ == "__main__":
    main()