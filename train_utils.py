from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint, ReduceLROnPlateau

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size):
    callbacks = [
        TensorBoard(log_dir='logs'),
        ModelCheckpoint('models/cnn_best_model.h5', monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_accuracy', factor=0.3,
                          patience=2, verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    model.save('models/cnn_model.h5')
    return history