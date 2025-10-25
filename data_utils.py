import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(data_dir, labels, image_size):
    X, y = [], []
    for label in labels:
        folder = os.path.join(data_dir, label)
        for img_file in tqdm(os.listdir(folder), desc=f"Loading {label}"):
            img_path = os.path.join(folder, img_file)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (image_size, image_size))
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

def preprocess_data(X_train, y_train, X_test, y_test, labels, seed):
    X_train, y_train = shuffle(X_train, y_train, random_state=seed)
    y_train = tf.keras.utils.to_categorical([labels.index(i) for i in y_train])
    y_test = tf.keras.utils.to_categorical([labels.index(i) for i in y_test])
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed
    )
    return X_train/255., X_val/255., X_test/255., y_train, y_val, y_test

def create_datagen(X_train):
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )
    datagen.fit(X_train)
    return datagen