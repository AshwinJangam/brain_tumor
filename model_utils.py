from tensorflow.keras.models import Sequential
from keras.utils.vis_utils import plot_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D,
    Dense, Dropout, Flatten,
    Activation, BatchNormalization
)

def build_cnn_model(input_shape, num_classes=4):
    model = Sequential([
        Conv2D(64, (3, 3), padding='same', input_shape=input_shape),
        Activation('relu'), BatchNormalization(),

        Conv2D(64, (3, 3)),
        Activation('relu'), MaxPooling2D(pool_size=(2, 2)),
        BatchNormalization(), Dropout(0.35),

        Conv2D(64, (3, 3), padding='same'),
        Activation('relu'), BatchNormalization(),

        Conv2D(64, (3, 3)),
        Activation('relu'), MaxPooling2D(pool_size=(2, 2)),
        BatchNormalization(), Dropout(0.35),

        Conv2D(64, (3, 3), padding='same'),
        Activation('relu'), BatchNormalization(),

        Flatten(), Dropout(0.5),
        Dense(512, activation='relu'), BatchNormalization(),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()
    plot_model(model, to_file='model_architecture.png', show_shapes=True)
    return model