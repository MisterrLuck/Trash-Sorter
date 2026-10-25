import keras
from keras.preprocessing import image
from keras.preprocessing import image_dataset_from_directory
import numpy as np
# import PIL


# from keras.models import load_model
# import tensorflow as tf

MODEL_FILE = "models/ver_3/model-ver3-12.keras"
# model = torch.load(model_file)

model = keras.models.load_model(MODEL_FILE, compile=True)
# model = tf.keras.models.load_model(model_file, compile=True)
# model = h5py.File(model_file, 'r')

# print(model.summary())


# get an image that you want to test this on,
# img = image.load_img("metal100.jpg", target_size=(128, 128))  # Adjust if needed
# img2 = image.load_img("cardboard100.jpg", target_size=(128, 128))  # Adjust if needed


img_dataset = image_dataset_from_directory("dataset/",
                                   labels=None,
                                   label_mode=None,
                                   image_size=(180, 180),
                                   shuffle=False)

img_array = 0

for img in img_dataset.as_numpy_iterator():
    if img_array == 0:
        img_array = img
    else:
        img_array = np.append(img_array, img)

img_array = np.reshape(img_array, (-1, 180, 180, 3))

prediction = model.predict(img_array, verbose=1)
print(type(prediction))
for i in prediction:
    lst = i.tolist()
    ind = lst.index(max(lst))
    print(ind, end="   ")
    for j in i:
        tmp = round(j, 2)
        if tmp < 0:
            print(tmp, end=" ")
        else:
            print(" " + str(tmp), end=" ")
    print()

# for i in range(4, 12):
#   model = keras.models.load_model(f"model-ver2-{i}.keras", compile=True)
#   print(f"model ver2-{i}")
#   model.evaluate(train_ds)
#   model.evaluate(val_ds)
#   model.evaluate(test_ds)

# //* {'battery': 0,
# //*  'biological': 1,
# //*  'brown-glass': 2,
# //*  'cardboard': 3,
# //*  'green-glass': 4,
# //*  'metal': 5,
# //*  'paper': 6,
# //*  'plastic': 7,
# //*  'trash': 8,
# //*  'white-glass': 9
