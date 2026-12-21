[README.md](https://github.com/user-attachments/files/36632545/README.md)
# Trash-Sorter

A camera-based trash sorter. Place an item on the platform and press the spacebar. An overhead webcam takes a snapshot, a Roboflow-trained image classification model predicts which of 10 waste types it is, and a stepper-motor arm sweeps the item into either the **recycling** or the **trash** bin.

![Full setup](testing/process/full-setup-with-laptop.jpg)

**Final model accuracy: ~92%** (Roboflow classification model `garbage-ver-2/2`)

---

## Waste categories

| Recycling | Trash |
|---|---|
| paper, cardboard, plastic, metal, white-glass, green-glass, brown-glass | biological, battery, trash |

The model predicts one of the 10 specific classes. `isRecycling()` in `src/screenshot_guess.py` then maps that class to one of the two bins above.

---

## How the project developed

### 1. Testing trainable models (Kaggle dataset, custom CNNs)

We started from the TensorFlow [image classification tutorial](https://www.tensorflow.org/tutorials/images/classification). `src/classification.py` is that first pipeline test, run on TensorFlow's sample flower dataset. From there we trained our own Keras models on garbage images. Every checkpoint is in `models/`:

| Version | Dates (2025) | Classes | Architecture | Size |
|---|---|---|---|---|
| `ver_1` (18 checkpoints) | Jul 16–17 | 12 | 3× Conv (16/32/64) + MaxPool → Flatten → Dense(128) → Dense(12) | ~46 MB |
| `ver_2` (18 checkpoints) | Jul 17–18 | 10 | Same CNN plus Dropout(0.4) after each conv block | ~46 MB |
| `ver_3` (20 checkpoints) | Jul 18–21 | 10 | 4× Conv (32/64/128/256) + BatchNorm + Dropout → GlobalAveragePooling → Dense(128) → Dense(10) | 1.4–5 MB |
| `ver_4` | Jul 22 | 10 | Transfer learning on MobileNetV3Small (ImageNet weights), fine-tuned | ~7 MB |

- **ver_1** used the 12-class Kaggle garbage classification dataset. That dataset includes `clothes` and `shoes`, which is why sample `clothes` images are still in `dataset/images/`.
- **ver_2 onward** dropped to the 10 classes listed above, using the Roboflow `garbage-ver-2` dataset (17,208 train / 1,230 validation images, 180×180).
- **ver_3** replaced `Flatten` with `GlobalAveragePooling2D`. That cut model size about 10× while making the network deeper.
- **ver_4** (`model-ver4-3.keras`) is the MobileNetV3Small model trained in Colab. It is two-stage: the base is frozen at first, then the last 20 layers are fine-tuned at a learning rate of 1e-4. It uses label smoothing 0.1, ReduceLROnPlateau and EarlyStopping.

`src/tens.py` loads a saved local model and runs it on the sample images in `dataset/` to spot-check predictions.

### 2. Switching to a Roboflow-trained model

Our own models never matched what Roboflow could train on the same data. Roboflow trained faster and reached **~92% accuracy**, so the final system calls Roboflow's hosted classifier (`garbage-ver-2`, model version 2) through the `inference_sdk` serverless API instead of a local `.keras` file.

### 3. Snapshot on a keypress, then sort

`src/screenshot_guess.py` is the main program:

1. Opens a live webcam feed. **W** / **S** zoom in and out.
2. Pressing **Space** saves the current frame and sends it to the Roboflow model, with a confidence threshold of 0.8.
3. The top predicted class is mapped to **trash** or **recycling**.
4. That word goes over a TCP socket to the Arduino controlling the sorter (`192.168.0.139:8000` in the current code).
5. **Esc** quits.

6. The Arduino drives a NEMA 17 stepper motor through a stepper driver, which rotates the sweeper arm across the platform. The arm pushes the item off one side into the recycling bin or off the other side into the trash bin.

#### Earlier attempt: continuous video

`src/video_guess.py` tried classifying the stream continuously: one frame per second, each on its own thread, with majority vote over the guesses. It's unreliable because it never stops guessing, even when nothing is in frame. That's why we moved to a manual snapshot trigger.

---

## Hardware

| Part | Role |
|---|---|
| USB webcam on a vertical rod | Looks straight down at the platform |
| Black platform spanning both bins | Where the item sits while it's photographed |
| Laser-cut plywood sweeper arm | Mounted on the stepper shaft at the back edge of the platform; sweeps the item into a bin |
| NEMA 17 stepper motor | Rotates the arm left (recycling) or right (trash) |
| Stepper motor driver | Switches the NEMA 17's coil current based on step/direction signals from the Arduino |
| Arduino | Receives "trash" / "recycling" from the laptop and sends step/direction signals to the driver |
| 12 V bench DC power supply | Powers the stepper driver and motor |
| Blue bin / black bin | Recycling / trash |
| Laptop | Runs `screenshot_guess.py` and calls the Roboflow model |

## Testing / process media

Everything is in [`testing/process/`](testing/process/):

| File | What it shows |
|---|---|
| [`demo-cardboard-to-recycling.mov`](testing/process/demo-cardboard-to-recycling.mov) | Full run: a cardboard cup is classified and swept into the recycling bin |
| [`arm-sweep-test.mov`](testing/process/arm-sweep-test.mov) | Sweeper arm motion test over the recycling bin |
| [`full-setup-with-laptop.jpg`](testing/process/full-setup-with-laptop.jpg) | Complete setup with the laptop running the classifier; the terminal shows "Message sent: trash/recycling" output |
| [`hardware-stepper-driver-and-arm.jpg`](testing/process/hardware-stepper-driver-and-arm.jpg) | Platform, arm mount, stepper driver and bench supply |
| [`mounting-camera.jpg`](testing/process/mounting-camera.jpg) | Attaching the overhead webcam during the build |

![Hardware close-up](testing/process/hardware-stepper-driver-and-arm.jpg)

---

## Repository structure

```
Trash-Sorter/
├── src/
│   ├── screenshot_guess.py   # main app: keypress → Roboflow prediction → send trash/recycling
│   ├── video_guess.py        # continuous-video version (unreliable)
│   ├── tens.py               # test a local .keras model on sample images
│   └── classification.py     # early TensorFlow tutorial pipeline test
├── testing/process/         # build photos and demo videos
├── models/
│   ├── ver_1/ … ver_3/       # custom CNN checkpoints
│   └── ver_4/                # MobileNetV3Small transfer-learning model
└── dataset/images/           # sample test images
```

## Setup

```bash
pip install opencv-python pillow numpy inference-sdk cv2-enumerate-cameras
# only needed for the local Keras models:
pip install tensorflow
```

Put your Roboflow API key in an environment variable. Don't commit it:

```python
import os
from inference_sdk import InferenceHTTPClient
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ["ROBOFLOW_API_KEY"],
)
```

Then run from the repo root:

```bash
mkdir saved_images   # the script writes temporary frames here
python src/screenshot_guess.py
```

Change `ip` and `port` in the script to match your Arduino. The script also opens the camera with `cv2.CAP_DSHOW`, which only works on Windows. Remove that flag on macOS or Linux.

## Known issues

- `video_guess.py` contains a leftover `quit()` after the first prediction, and its `MODEL_FILE` path is hard-coded to one person's computer.
- `screenshot_guess.py` exits on startup if the Arduino isn't reachable, because it connects to the socket before opening the camera.
- `tens.py` only works while `dataset/` holds 32 images or fewer (one batch). With more, `if img_array == 0` compares a whole NumPy array to 0, and Python raises an "ambiguous truth value" error.

## Acknowledgments

- [TensorFlow image classification tutorial](https://www.tensorflow.org/tutorials/images/classification)
- [Roboflow](https://roboflow.com): dataset hosting, model training and serverless inference
- Kaggle *Garbage Classification (12 classes)* dataset
