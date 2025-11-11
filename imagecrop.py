import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def crop_img(img):
    y = round(img.shape[0] *(5/6))
    img_cropped = img[0:y, 0:int(img.shape[1])]
    return img_cropped

def read_image(file_path):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE) 
    img2 = crop_img(img)
    return cv2.resize(img2, (256, 256), interpolation=cv2.INTER_CUBIC)

def prepare_data(images):
    for file in images:
        img = read_image(file)
        finalpath = 'training_data/' + file
        print(cv2.imwrite(finalpath, img))

def main():
    TRAIN_DIR = ['trimmeddata/train/NORMAL/', 'trimmeddata/train/PNEUMONIA/', 'trimmeddata/test/NORMAL/', 'trimmeddata/test/PNEUMONIA/']
    train_images = []

    for path in TRAIN_DIR:
        train_folder = [path+i for i in os.listdir(path)]
        train_images.extend(train_folder)

    prepare_data(train_images)

if __name__ == "__main__":
    main()