import cv2
import os
import tensorflow as tf
from tensorflow import keras
from PIL import Image
image_directory = "datasets/"
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import normalize
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, Activation

no_tumor_images = os.listdir(image_directory + 'no/')
yes_tumor_images = os.listdir(image_directory + 'yes/')

# print(no_tumor_images)
# path = 'no0.jpg'
# print(path.split('.')[1])

dataset = [] 
label = []

for i , imageName in  enumerate(no_tumor_images):
    if (imageName.split('.')[1] == 'jpg'):
        image = cv2.imread(image_directory + 'no/' + imageName)
        image = Image.fromarray(image, 'RGB')
        image = image.resize((64, 64))
        dataset.append(np.array(image))
        label.append(0)

for i , imageName in  enumerate(yes_tumor_images):
    if (imageName.split('.')[1] == 'jpg'):
        image = cv2.imread(image_directory + 'yes/' + imageName)
        image = Image.fromarray(image, 'RGB')
        image = image.resize((64, 64))
        dataset.append(np.array(image))
        label.append(1)


dataset = np.array(dataset)
label = np.array(label)

x_train, x_test, y_train, y_test = train_test_split(dataset, label, test_size=0.2, random_state=42)

# Reshape = (n, image_width, image_heigth, n_channels)

x_train = normalize(x_train, axis = 1)
x_test = normalize(x_test, axis = 1)

# Model Building

# Model Building

model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3),
                 kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(64))
model.add(Activation('relu'))
model.add(Dropout(0.5))

model.add(Dense(1))
model.add(Activation('sigmoid'))

model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.fit(x_train, y_train,
          batch_size=16,
          verbose=1,
          epochs=20,
          validation_data=(x_test, y_test),
          shuffle=False)

model.save('brain_tumor_classifier.h5')