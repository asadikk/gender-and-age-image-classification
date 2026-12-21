# Gender and Age Detection

Predicts a person's gender and age from a photo. One neural network, a MobileNetV2 fine-tuned with Keras, makes both predictions. It works on image files and a live webcam.

## Results

Measured on 3,433 labelled images that were not used for training or for choosing the best epoch:

| Model | Gender accuracy | Balanced gender accuracy | Average age error |
|---|---|---|---|
| Always "male", median age | 75.3% | 50.0% | 13.0 years |
| Baseline CNN, 96 px | 82.3% | 69.3% | 11.0 years |
| **Fine-tuned MobileNetV2, 160 px** | **94.8%** | **91.8%** | **6.7 years** |

Balanced accuracy is the average of the accuracy on women and on men. It matters here because 75% of the images are of men. The two networks also use different image sizes, so the gap between them is not only due to architecture.

For MobileNetV2, half of the age predictions are within 5 years of the label and 78% are within 10.

![Training curve and age errors](results/mobilenet.png)

## Setup

Run all commands from the project folder. Developed with Python 3.11, TensorFlow 2.21 and Keras 3.15 on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset and trained models are not tracked by git. The dataset goes here:

```
face_datasets/
  train.csv    id, full_path, gender, age    (34,708 images)
  test.csv     id, full_path                 (8,677 images, no labels)
  train/  test/
```

`gender` is `0` for female and `1` for male. The dataset does not document this; it was confirmed by looking at samples.

## Usage

Prediction needs a trained model at `my_models/mobilenet.keras`.

```bash
# Photos: prints predictions and saves photo_predicted.jpg beside each one
python -m gender_age.predict photo.jpg

# Webcam: press q to quit
python -m gender_age.predict --webcam

# Unlabelled test set: writes results/test_predictions.csv
python -m gender_age.predict --test-set
```

The first photo or webcam run downloads the YuNet face detector (230 KB). On macOS, your terminal needs camera permission for the webcam.

### Train and evaluate

```bash
python -m gender_age.train                       # MobileNetV2
python -m gender_age.evaluate

python -m gender_age.train --model baseline --image-size 96 --epochs 10
python -m gender_age.evaluate --model baseline

python -m gender_age.train --limit 1000 --epochs 1 --name trial   # quick check
python -m unittest discover tests
```

Training again overwrites the saved model of the same name; use `--name` to keep both. The MobileNetV2 run took about 80 minutes on an Apple M4 CPU that was also running other jobs.

## How it works

1. **Clean:** 202 groups of training images are byte-for-byte identical. The 156 groups with contradictory labels are dropped, and one copy is kept from each of the others.
2. **Split:** `train.csv` is split 80/10/10 into training, validation and holdout sets, with matching gender and age proportions. `test.csv` has no labels, so it cannot be used for validation.
3. **Train:** the new output layers train for 2 epochs with the pretrained network frozen. Its upper layers are then fine-tuned for up to 8 epochs at a lower learning rate, with random flips, rotation, zoom and contrast.
4. **Predict:** YuNet finds each face, which is cropped with the same framing as the training images and passed to the model.

## Project layout

| Path | Contents |
|---|---|
| `gender_age/` | Data, model, training, evaluation and prediction code |
| `gender_age_detection.ipynb` | Walkthrough of the data and results |
| `experiment.ipynb` | Original experiment, kept for reference; it does not run to completion |
| `my_models/`, `my_models_history/` | Trained models and per-epoch metrics |
| `results/` | Scores, plots and test-set predictions |
| `tests/` | Unit tests |

## Limitations

- **Women are misclassified more often:** 85.9% of women are classified correctly, against 97.7% of men.
- **Ages are pulled towards the middle:** children are predicted too old and elderly people too young. Average error is 4.5 years for ages 20-29 but 15.4 for 70+. It is 18.4 for 12 and under, based on only 13 images.
- **Some labels are wrong:** the contradictory duplicates show this, and other errors probably remain in both the training and holdout sets.
- **The holdout score may be optimistic:** the dataset does not identify people, so different photos of one person can appear in both training and holdout sets.
- **The labels have only two genders.** The model guesses a label from appearance and cannot know someone's gender identity.

Do not use it to make decisions about people, such as age verification, hiring or security.
