# PPE Detection with YOLO11

Personal protective equipment (PPE) detection on construction-site images. A YOLO11n
detector is fine-tuned to find the five classes that matter for a site-safety check:
**helmet, vest, gloves, shoes and person**.

This is my graduation project for the B.Sc. in Computer Science, Modern Academy (2026).

![PPE detection output](docs/predictions.jpg)

*Output of `models/ppe_yolo11_best.pt` on a site photo, confidence 0.55. Photo: Deborah Verwey, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0), via Wikimedia Commons.*

## What it does

Given a photo (or a video frame), the model draws a box around every person and every
piece of safety equipment it finds, with the class and a confidence score for each box.
The practical use is an automated safety check: flag the workers who are on site without
a helmet or without a vest, instead of relying on a supervisor watching every frame.

## Repository layout

```
notebooks/
  PPE_Detection_YOLO11.ipynb    main pipeline: data download, augmentation, training, validation, inference
  Face_Recognition_KNN.ipynb    second module of the project: face recognition (dlib encodings + KNN)
models/
  ppe_yolo11_best.pt            trained YOLO11n weights (5.4 MB)
  face_recognition_knn.joblib   trained KNN model for the face module
requirements.txt
```

## Data

PPE dataset from Roboflow Universe, project `ppe-detection-public`, version 2, exported
in YOLOv8 format:

| Split | Images | Labelled instances |
| --- | --- | --- |
| train | 1,383 | n/a |
| valid | 293 (50 of them background images, no objects) | 1,299 |

Five classes: `Gloves`, `Helmet`, `Person`, `Shoes`, `Vest`. Validation-set instances per
class: Shoes 336, Vest 303, Gloves 302, Helmet 188, Person 170.

Before training, every training image was augmented offline with albumentations
(horizontal flip, random brightness/contrast, shift-scale-rotate), three augmented copies
per image plus the original: **1,383 → 5,532 training images**.

## Model

* YOLO11n, COCO-pretrained, head resized to 5 classes (2.58 M parameters, 6.3 GFLOPs)
* 40 epochs, image size 640, batch 16, Tesla T4 in Colab
* training time: about 21 minutes (0.349 h)

## Results

Validation on the held-out split (293 images, 1,299 instances), from
`model.val()` at the end of training:

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| **all** | 293 | 1,299 | **0.946** | **0.959** | **0.975** | **0.761** |
| Gloves | 161 | 302 | 0.990 | 0.955 | 0.989 | 0.671 |
| Helmet | 180 | 188 | 0.963 | 0.976 | 0.990 | 0.735 |
| Person | 162 | 170 | 0.865 | 0.965 | 0.960 | 0.835 |
| Shoes | 170 | 336 | 0.965 | 0.981 | 0.991 | 0.770 |
| Vest | 232 | 303 | 0.945 | 0.921 | 0.947 | 0.795 |

Inference runs at about 3.5 ms per image on a T4 (0.4 ms preprocess, 3.1 ms postprocess,
measured in the validation cell of the notebook).

Where the model is weakest, from the same table: precision on `Person` (0.865) and the
tight-box score (mAP@50-95) on `Gloves` (0.671) and `Helmet` (0.735). Gloves and shoes are
small objects, so the boxes are found reliably at a 0.5 IoU threshold but drift on the
stricter 0.5-0.95 measure. On a real site a `Person` false positive means a worker is
flagged for a check that was not needed, which is the safe direction to be wrong in.

The notebook also runs the trained model on stock site photos at several confidence
thresholds (0.05-0.50) and shows the annotated output for each.

## Face recognition module

The second notebook covers the other part of the project: recognising people from a photo
of their face.

* Data: 2,562 images of 31 people, 30-120 images each (public celebrity face dataset)
* Feature extraction: `face_recognition` (dlib), HOG face detector, 128-d encoding per
  face; images without exactly one detected face were dropped, leaving 2,499 encodings
* Split: 80/20, stratified, `random_state=42` → 500 test images
* Model: KNN, `n_neighbors=5`, distance weighting, Euclidean metric, trained on the
  training split plus 5 noise-perturbed copies (11,994 samples)
* Results: **99.60 % test accuracy**, 100 % training accuracy, every class at F1 ≥ 0.95
* Unknown-person handling: nearest-neighbour distance above 0.6 is labelled `Unknown`
  instead of being forced into a known class
* The last cell adds a new person at runtime from a few uploaded photos without retraining

Caveat worth stating plainly: 99.6 % is on a clean, well-lit dataset with one face per
image. It is a measure of the pipeline, not a claim about accuracy on webcam footage.

## How to run

The notebooks were built for Google Colab with a GPU runtime.

1. Open `notebooks/PPE_Detection_YOLO11.ipynb` in Colab (GPU → T4 is enough).
2. Export a Roboflow API key before the download cell, e.g.
   `os.environ["ROBOFLOW_API_KEY"] = "..."` or `%env ROBOFLOW_API_KEY=...`.
   The key is not in the notebook; the dataset project is public, so a free Roboflow key
   is enough to download it.
3. Run the cells in order. The download cell fetches dataset version 2, the augmentation
   cell builds `train_aug/`, and training writes to `runs/detect/ppe_yolo11_aug/`.

To use the trained weights directly:

```python
from ultralytics import YOLO

model = YOLO("models/ppe_yolo11_best.pt")
results = model.predict("site.jpg", imgsz=640, conf=0.5)

for r in results:
    r.save("site_annotated.jpg")
```

For the face module, open `notebooks/Face_Recognition_KNN.ipynb`, put the dataset archive
(`archive.zip`) in the Drive root or change the path in the second cell, and run. Loading
the saved model:

```python
import joblib

model = joblib.load("models/face_recognition_knn.joblib")
name = model.predict([encoding])[0]     # encoding from face_recognition.face_encodings()
```

`face_recognition` needs `dlib`; on Colab the notebook's `pip install face_recognition==1.3.0`
cell handles it.

## Notes and limitations

* Trained and validated on a public Roboflow dataset, not on footage from a specific site.
  A deployment would need a few hundred labelled frames from the actual cameras.
* 50 of the 293 validation images contain no objects at all, so the mAP figures include
  the model's ability to stay quiet on empty scenes.
* Small-object classes (gloves, shoes) are the first to lose accuracy when the input
  resolution drops below 640 or when the camera is far from the workers.
* The model detects missing equipment only indirectly: a `Person` box with no `Helmet` or
  `Vest` box inside it is the signal, and that rule is not implemented in this repo.

## License

MIT, see [LICENSE](LICENSE).
