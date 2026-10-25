import matplotlib.pyplot as plt
import numpy as np
import PIL
import tensorflow as tf

import keras
from keras import layers
from keras.models import Sequential
import pathlib

# dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
# data_dir = tf.keras.utils.get_file('flower_photos.tar', origin=dataset_url, extract=True)
DATA_DIR = "datasets/flower_photos_extracted/flower_photos"
DATA_DIR = pathlib.Path(DATA_DIR).with_suffix('')

print(DATA_DIR)

image_count = len(list(DATA_DIR.glob('*/*.jpg')))
print(image_count)

BATCH = 32
HEIGHT = 180
WIDTH = 180

train_ds = keras.utils.image_dataset_from_directory(
  DATA_DIR,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(HEIGHT, WIDTH),
  batch_size=BATCH)

test_ds = keras.utils.image_dataset_from_directory(
  DATA_DIR,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(HEIGHT, WIDTH),
  batch_size=BATCH)

class_names = train_ds.class_names
print(class_names)
