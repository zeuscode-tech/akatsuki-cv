# AKATSUKI — Hand Seal Lab

One shared camera interface for four separate hand-gesture classifiers. The hideout/cave is an original generated background; no manga frames or anime audio are included.

## Demo

```bash
pip install -r requirements.txt
python akatsuki.py run
```

Copy the team's trusted trained files into local_models/ (private, gitignored): itachi.pkl or .joblib, pain.pkl or .joblib, deidara.joblib, kisame.joblib. The four cards indicate which models actually loaded. Do not share raw landmark datasets or personal voice recordings publicly. Never load strangers' pickle/joblib files.

Click a card or use 1–4 to select a character; A is automatic detection across all loaded models. B toggles the cave behind the subject; H toggles hand landmarks; M mutes subsequent casts; F fullscreen; Q exit. Wait for READY then perform the trained seal. This app requires genuine model files; no fake recognition is substituted for missing models.

- Itachi: Fireball + Sharingan visual.
- Pain: Shinra Tensei pressure wave.
- Deidara: clay bird and explosion; optional crossed-palms mouths effect based on hand geometry.
- Kisame: rising water, frontal shark, splash and voice. Optional personal voice in local_models/kisame_voice.m4a is local only.

Training instructions: [TRAINING.md](TRAINING.md). [Deidara experiments](deidara/README.md) include a synthetic baseline, distinct from real training data. Feature schema v1 is unchanged: 2 slots × (presence + 21 xyz landmarks), normalized consistently.

Visual integration uses team code from branches deidara and feature/pain-itachi-effects. Any reported accuracy must come from actual held-out-participant test results; the repository does not contain personal trained models.
