# Akatsuki CV

Classroom project: Python 3.11, MediaPipe Hands, OpenCV, Random Forest. Four independent binary classifiers; one shared webcam demo. Gestures are simplified for recognition, not exact anime sequences.

## Setup

Clone the repository on each laptop. Create a Python 3.11 virtual environment, activate it, and run:

```bash
pip install -r requirements.txt
```

On Mac use `python3.11 -m venv .venv` then `source .venv/bin/activate`; on Windows use `py -3.11 -m venv .venv` then `.venv\Scripts\Activate.ps1` (or use its Python executable).

## Roles

- Kisame: two horizontal hands, separated like open shark jaws.
- Itachi: two hands in a tiger seal.
- Pain: one open palm forward.
- Deidara: one hand, index and middle fingers extended together and pointing up (not a V sign).
- Neutral: everyday hand positions and no gesture.

All four use the same feature extractor (128 values: 2 presence flags + 2 × 21 × 3 normalized coordinates). Each person uses an assigned pseudonym p1, p2, p3, p4, not their real name.

## Capture and train

Collect every class with multiple participants. Space toggles recording; rotate hands slightly, vary distance and lighting, and release/reform the gesture between examples. Q exits and saves. Aim for 150 samples per participant per label. Record other characters' gestures so they are negatives for your own classifier. Files contain only numerical landmark features, not RGB images.

Example:
```bash
python akatsuki.py collect kisame --person p1
python akatsuki.py collect neutral --person p1
python akatsuki.py collect kisame --person p2
python akatsuki.py collect neutral --person p2
python akatsuki.py train kisame --test-person p2
python akatsuki.py run
```

For strong training, collect all five labels on all four people. Exchange only the numerical files privately with the consent of participants, and keep one participant entirely held out. Each teammate trains a different character using the same training data and reports held-out precision/recall and confusion matrix. Do not merge the test data back into the model before reporting results.

## Combine

Transfer the four trusted `.joblib` model files into one machine's `local_models/` directory, then run `python akatsuki.py run`. Never load joblib files from strangers. The demo uses a confidence threshold, a margin, five consecutive frames, and cooldown. Only load models from your team. It draws prototype visual effects, not original anime assets.

The repository is public. Keep `local_data/` and `local_models/` private; do not force-add them to Git. No webcam video is saved by the script. The data and trained models are still potentially personal and should not be publicly uploaded without permission. Camera functionality and accuracy must be tested by the team; no real training results are included.
