import time

import tensorflow as tf
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import Model
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, GlobalMaxPool2D, ZeroPadding2D, Flatten, Dense, Add, BatchNormalization, Activation
from tensorflow.keras.utils import to_categorical

ROWS = 256
COLS = 256
CHANNELS = 1
imtransform = False
# set to true to do full train, set to false to load model from save
# do not set to true unless you have training data
initial_train = False

def load_data():
    # code pulled from https://pylessons.com/Keras-ResNet-tutorial
    # if you get a memory error try to change the rows and columns


    def read_image(file_path):

        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE) 
        if imtransform:
            return cv2.resize(img, (ROWS, COLS), interpolation=cv2.INTER_CUBIC)
        else:
            return img

    def prepare_data(images):
        m = len(images)
        if CHANNELS == 1:
            X = np.zeros((m, ROWS, COLS), dtype=np.uint8)
        else:
            X = np.zeros((m, ROWS, COLS, CHANNELS), dtype=np.uint8)
        y = np.zeros((m, 1), dtype=np.uint8)
        for i, image_file in enumerate(images):  # had to edit this from the website because the shape of the arrays didn't match up
            X[i,:] = read_image(image_file)
            if 'normal' in image_file.lower():
                y[i, 0] = 0
            elif 'bacteria' in image_file.lower():
                y[i, 0] = 1
            elif 'virus' in image_file.lower():
                y[i, 0] = 2
        return X, y

    
    if imtransform:
        traindir = ''
    else:
        traindir = 'training_data/'
    TRAIN_DIR = [traindir + 'trimmeddata/train/NORMAL/', traindir + 'trimmeddata/train/PNEUMONIA/']
    TEST_DIR = [traindir + 'trimmeddata/test/NORMAL/', traindir + 'trimmeddata/test/PNEUMONIA/']
    train_images = []
    test_images = []

    if initial_train:
        for path in TRAIN_DIR:
            train_folder = [path+i for i in os.listdir(path)]
            train_images.extend(train_folder)
        train_set_x, train_set_y = prepare_data(train_images)
        print('train data loaded')

    for path in TEST_DIR:
        test_folder =  [path+i for i in os.listdir(path)]
        test_images.extend(test_folder)

    test_set_x, test_set_y = prepare_data(test_images)
    print('test data loaded')
    if initial_train:
        return((train_set_x, train_set_y), (test_set_x, test_set_y))
    else:
        return((0, 0), (test_set_x, test_set_y))

# Define the residual block
def residual_block(x, filters, strides=1):
    res = Conv2D(filters, kernel_size=3, strides=strides, padding='same')(x)
    res = BatchNormalization()(res)
    res = Activation('relu')(res)
    res = Conv2D(filters, kernel_size=3, strides=1, padding='same')(res)
    res = BatchNormalization()(res)

    if strides != 1 or x.shape[-1] != filters:
        shortcut = Conv2D(filters, kernel_size=1, strides=strides, padding='same')(x)
        shortcut = BatchNormalization()(shortcut)
    else:
        shortcut = x

    x = Add()([res, shortcut])
    x = Activation('relu')(x)
    return x


# Define the ResNet model
def resnet_model(input_shape=(28, 28, 1), num_classes=3):
    input_tensor = Input(shape=input_shape)
    x = ZeroPadding2D((3, 3))(input_tensor)
    x = Conv2D(64, kernel_size=7, strides=2, padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPool2D(pool_size=3, strides=2, padding='same')(x)

    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = residual_block(x, 128, strides=2)
    x = residual_block(x, 128)
    x = residual_block(x, 256, strides=2)
    x = residual_block(x, 256)

    x = Flatten()(x)
    x = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=input_tensor, outputs=x)
    return model


def main():

    # Model training parameters
    batch_size = 50
    epochs = 20

    # Train and Test Resnet Model

    (xtrain, ytrain), (xtest, ytest) = load_data()
    if initial_train:
        x_train = xtrain
        y_train = ytrain
    x_test = xtest
    y_test = ytest

    if initial_train:
        x_train = x_train.astype('float32') / 255.0
        x_train = x_train.reshape(-1, ROWS, COLS, 1)
    x_test = x_test.astype('float32') / 255.0
    x_test = x_test.reshape(-1, ROWS, COLS, 1)
    if initial_train:
        y_train = to_categorical(y_train, num_classes=3)
    y_test = to_categorical(y_test, num_classes=3)

    # Create and compile the ResNet model
    resnet = resnet_model(input_shape=(ROWS, COLS, CHANNELS))
    resnet.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # model saving implemented via code from https://www.tensorflow.org/tutorials/keras/save_and_load
    checkpoint_path = "training_data/checkpoint.weights.h5"

    if initial_train:
        # Create a callback that saves the model's weights
        checkpoint = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                        save_weights_only=True,
                                                        verbose=1)
        start = time.time()
        # Train the model
        resnet.fit(x_train, y_train, batch_size, epochs, validation_data=(x_test, y_test), callbacks = [checkpoint])
        end = time.time()
    else:
        resnet.load_weights(checkpoint_path)

    # Evaluate the model
    loss, accuracy = resnet.evaluate(x_test, y_test, verbose=0)
    print(f'Test loss for ResNet: {loss:.4f}')
    print(f'Test accuracy for ResNet: {accuracy:.4f}')
    if initial_train:    
        print(f'Time taken for ResNet: {end - start:.4f} seconds')
    predictions = resnet.predict(x_test)
    num_rows = 10
    num_cols = 20
    num_images = [(0, 75), (234, 309), (476, 526)]  # trying to get relatively even distribution of classes in the final plot
    plt.figure(figsize=(2*2*num_cols, 2*num_rows))
    j = 1
    for (x, y) in num_images:
        for i in range(x, y):
            plt.subplot(num_rows, 2*num_cols, 2*j)
            j += 1
            plt.imshow(x_test[i], cmap=plt.cm.gray)
            predicted_label = np.argmax(predictions[i])
            k = 0
            while k < y_test.shape[1]:
                if y_test[i, k] == 1:
                    true_label = k
                k += 1
            if predicted_label == true_label:
                color = 'blue'
            else:
                color = 'red'
            plt.xlabel("Pred: {} True: {}".format(predicted_label, true_label), color=color)
            plt.xticks([])
            plt.yticks([])
    plt.tight_layout()
    plt.savefig(fname = 'training_data/predictionfig.png')
    plt.show()

if __name__ == "__main__":
    main()
