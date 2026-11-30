# EdgePlantX

A light plant-disease checker that works offline. From one leaf photo it
tells the disease, how much of the leaf is damaged, where the model looked
(Grad-CAM), and what organic steps to take.

## What it does
1. **Detect**: MobileNetV3-Small picks the disease from 22 classes
   (apple, corn, potato, soybean, tomato).
2. **Measure**: a small U-Net estimates severity (% of the leaf damaged).
3. **Explain**: Grad-CAM heat-map shows where the model looked.
4. **Advise**: a rule table gives organic steps from 14 university
   extension sources. It gives no advice when confidence is under 60%.

## Results
| Part | Result |
|---|---|
| Disease detection | 99.2% accuracy, macro-F1 0.989 (test photos) |
| Severity | 2.6 points average error, 87% correct level |
| Model size | 6.2 MB (disease) + 4.9 MB (severity), ONNX |
| Speed (laptop CPU) | about 6 ms (disease), 15 to 42 ms (severity) |

8-bit (INT8) compression was tried but dropped accuracy to 28%, so the
full-precision ONNX models are used.

## Run the laptop app
    pip install -r requirements.txt
    cd app
    python export_app_models.py     (once, makes the ONNX files)
    python app.py

Then open http://127.0.0.1:5000 . Works with no internet.
To open it from a phone on the same Wi-Fi: `python app.py --host 0.0.0.0`
and visit `http://<laptop-ip>:5000`.

## Folders
- `app/` laptop web app
- `models/` trained models and ONNX files
- `notebooks/` Colab notebooks (training, severity, export, comparison)
- `reports/` result tables and charts
- `docs/` browser-only phone version (coming soon)

## Limits
- Severity masks come from colour rules checked by eye, not experts.
- Photos are mostly plain-background; field photos are not tested yet.
- Soybean has only a healthy class.
- Advice is general guidance, not a diagnosis.

## Data
The dataset is not included. Add the source name and download link here.

## License
MIT