import urllib.request as urllib
import cv2
import numpy as np
import time
from PIL import Image
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
import threading
import os
import socket
import pathlib

from cv2_enumerate_cameras import enumerate_cameras
cam = enumerate_cameras()[0]


# path = pathlib.Path().resolve()
# target_path = ""
# if path != target_path:
#     os.chdir(target_path)

ip = "192.168.0.139"
port = 8000

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((ip, port))

def send_message(message):
    sock.sendto(message.encode(), (ip, port))
    print(f"Message sent: {message}")

classes = ['battery',
           'biological',
           'brown-glass',
           'cardboard',
           'green-glass',
           'metal',
           'paper',
           'plastic',
           'trash',
           'white-glass']

found = False
working = False
guesses = []

def isRecycling(class_name):
    trash = ["biological", "trash", "battery"]
    recycling = ["paper", "plastic", "cardboard", "white-glass", "green-glass", "metal", "brown-glass"]
    if class_name in trash:
        print("tra name")
        return False
    elif class_name in recycling:
        print("rec name")
        return True
    return False
    
def predict(image, count):
    # global found, guesses
    # //* roboflow model
    # image = np.reshape(image, (-1, 180, 180, 3))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(image)
    im.save(f"saved_images/image{count}.jpg", subsampling=0)
    confidence = InferenceConfiguration(confidence_threshold=0.8)
    CLIENT.use_configuration(confidence)
    result = CLIENT.infer(f"saved_images/image{count}.jpg", model_id="garbage-ver-2/2")
    print(f"{count} is finished: {result['top']}")
    os.remove(f"saved_images/image{count}.jpg")
    if result['top'] != "":
        return isRecycling(result['top'])

def zoomAt(img, zoom=1, coord=None):
    
    cy, cx = [ i/2 for i in img.shape[:-1] ] if coord is None else coord[::-1]
    
    rot_mat = cv2.getRotationMatrix2D((cx,cy), 0, zoom)
    result = cv2.warpAffine(img, rot_mat, img.shape[1::-1], flags=cv2.INTER_LINEAR)
    
    return result

# initialize the client
print("start client")
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="kwwYXMwk8C9bDxagt554"
)
print("end client")

frame_rate = 1
count = 1
prev = 0
zoom = 1
# conf = 0.75
print("start video")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("end video")
MODEL_FILE = "models/ver_4/model-ver4-3.keras"

while True:
    time_elapsed = time.time() - prev

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    res, image = cap.read()
    image = zoomAt(image, zoom)
    cv2.imshow('Webcam', image)

    # if time_elapsed > 1./frame_rate:
    #     if not found:
    #         thread = threading.Thread(None, predict, args=(image, count))
    #         print(f"{count}: start")
    #         thread.start()
    #         prev = time.time()
    #         count += 1
    #     else:
    #         if len(threading.enumerate()) == 1:
    #             print("Gueses", guesses)
    #             rec = guesses.count(True)
    #             trash = guesses.count(False)
    #             if trash >= rec:
    #                 print("trash")
    #                 # send_message("trash")
    #             else:
    #                 print("recycling")
    #                 # send_message("recycling")
    #             guesses = []
    #             time.sleep(1)
    #             found = False
        
    
    # esc key
    key = cv2.waitKey(1)
    
    if key & 0xFF == 27:
        print("esc")
        break

    # w key
    if key & 0xFF == 119:
        zoom += .1
        print(zoom)

    # s key
    if key & 0xFF == 115:
        zoom -= .1
        zoom = max(zoom, 1)
        print(zoom)

    # space key
    if key & 0xFF == 32:
        rec = predict(image, count)
        count += 1
        print(rec)
        print(f"now working {working}")
        
        if not rec:
            print("trash")
            send_message("trash")
        else:
            print("recycling")
            send_message("recycling")

    # q key
    # if key & 0xFF == 113:
    #     conf += 0.01
    #     print(conf)

    # # a key
    # if key & 0xFF == 97:
    #     conf -= 0.01
    #     print(conf)

cap.release()
cv2.destroyAllWindows()
