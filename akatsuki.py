"""Akatsuki CV classroom demo. Record landmarks, train your own model, run live."""
import argparse
from pathlib import Path
import time
import uuid
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "local_data"
MODELS = ROOT / "local_models"
CHARACTERS = ("itachi", "pain", "deidara", "kisame")
LABELS = (*CHARACTERS, "neutral")
FEATURE_VERSION = 1

def model_path(character):
    extension = ".pkl" if character in ("pain", "itachi") else ".joblib"
    return MODELS / f"{character}{extension}"

def features(hands):
    """Sort by wrist x; preserve relative position of both hands."""
    arrays = [np.asarray(h, dtype=np.float32) for h in hands]
    arrays = sorted(arrays, key=lambda a: a[0, 0])[:2]
    result = np.zeros((2, 64), dtype=np.float32)
    if arrays:
        origin = np.mean([a[0] for a in arrays], axis=0)
        scale = max(float(np.linalg.norm(a[9] - a[0])) for a in arrays)
        for i, a in enumerate(arrays):
            result[i, 0] = 1
            result[i, 1:] = ((a - origin) / max(scale, 1e-5)).reshape(-1)
    return result.reshape(-1)

def frames(camera, draw_landmarks=True):
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError("Camera unavailable: grant camera permission or try --camera 1")
    try:
        with mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=.6,
                                       min_tracking_confidence=.6) as tracker:
            while True:
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped")
                image = cv2.flip(image, 1)
                tracked = tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                points = []
                for hand in tracked.multi_hand_landmarks or []:
                    points.append([[p.x, p.y, p.z] for p in hand.landmark])
                    if draw_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            image, hand, mp.solutions.hands.HAND_CONNECTIONS)
                yield image, points
    finally:
        cap.release()
        cv2.destroyAllWindows()

def collect(args):
    import cv2
    directory = DATA / args.split
    directory.mkdir(parents=True, exist_ok=True)
    samples, recording, last = [], False, 0.0
    stream = frames(args.camera)
    try:
        for image, points in stream:
            now = time.monotonic()
            if recording and (points or args.label == "neutral") and now-last >= .12:
                if args.label not in ("kisame", "itachi") or len(points) == 2:
                    samples.append(features(points))
                    last = now
            cv2.putText(image, f"{args.label}: {len(samples)}/{args.samples} | SPACE start/pause | Q quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2)
            cv2.imshow("Akatsuki - data collection", image)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                recording = not recording
            if key in (27, ord("q")) or len(samples) >= args.samples:
                break
    finally:
        stream.close()
    if samples:
        path = directory / f"{args.label}-{args.person}-{uuid.uuid4().hex[:8]}.npz"
        np.savez_compressed(path, X=np.asarray(samples), label=args.label, person=args.person)
        print(f"Saved {len(samples)} landmark samples locally: {path.relative_to(ROOT)}")
    else:
        print("No samples saved")

def train(args):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    import joblib
    parts = []
    for p in sorted(DATA.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            label, person = str(d["label"]), str(d["person"])
            x = d["X"]
            if x.ndim != 2 or x.shape[1] != 128 or label not in LABELS:
                raise ValueError(f"Incompatible dataset {p.name}")
            parts.append((x, int(label == args.character), person))
    def group(test):
        selected = [(x, y) for x,y,p in parts if (p == args.test_person) == test]
        if not selected or len({y for _,y in selected}) != 2:
            raise SystemExit("Need positive + negative recordings for training and held-out person. See TRAINING.md.")
        return np.concatenate([x for x,y in selected]), np.concatenate([np.full(len(x),y) for x,y in selected])
    x_train,y_train = group(False)
    x_test,y_test = group(True)
    model = RandomForestClassifier(n_estimators=160,max_depth=16,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(x_train,y_train)
    predictions = model.predict(x_test)
    print(f"Train: {len(x_train)} | Held-out participant: {len(x_test)}")
    print(classification_report(y_test,predictions,labels=[0,1],target_names=["other",args.character],zero_division=0))
    print("Confusion matrix:", confusion_matrix(y_test,predictions,labels=[0,1]).tolist())
    MODELS.mkdir(exist_ok=True)
    path = model_path(args.character)
    joblib.dump({"version":FEATURE_VERSION,"character":args.character,"model":model}, path)
    print(f"Model saved locally: {path.name}")

def render(image, character, points, elapsed):
    import cv2
    h,w = image.shape[:2]
    progress = min(1., elapsed/1.2)
    color = {"itachi":(0,110,255),"pain":(230,140,200),"deidara":(0,210,255),"kisame":(255,190,40)}[character]
    overlay = image.copy()
    anchors = [p[9] for p in points]
    x = int(np.mean([p[0] for p in anchors])*w) if anchors else w//2
    y = int(np.mean([p[1] for p in anchors])*h) if anchors else h//2
    if character == "kisame":
        cx,cy = int(x+(w-x)*progress), y
        r = max(20, int(35+progress*65))
        shark = np.array([[cx-r,cy],[cx+r,cy-r//3],[cx+r*2,cy],[cx+r,cy+r//3],[cx-r,cy],[cx-r*2,cy-r//2],[cx-r*2,cy+r//2]],np.int32)
        cv2.fillPoly(overlay,[shark],color)
        cv2.polylines(overlay,[shark],True,(255,255,255),3)
        for k in range(3):
            cv2.ellipse(overlay,(cx-k*35,cy),(r+k*15,r//2+k*10),0,90,270,color,3)
    else:
        r = max(5,int(progress*min(w,h)*.65))
        cv2.circle(overlay,(x,y),r,color,8 if character=="pain" else -1)
        cv2.circle(overlay,(x,y),max(1,r//2),(240,240,240),3)
    cv2.addWeighted(overlay,.65,image,.35,0,image)
    if character == "pain":
        amplitude = 12 * (1 - progress)
        offset = np.float32([[1, 0, amplitude * np.sin(elapsed * 85)],
                             [0, 1, amplitude * np.cos(elapsed * 71)]])
        image[:] = cv2.warpAffine(image, offset, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    title = {"kisame":"SUITON: WATER SHARK","itachi":"KATON: FIREBALL","pain":"SHINRA TENSEI","deidara":"KATSU!"}[character]
    cv2.putText(image,title,(20,h-30),cv2.FONT_HERSHEY_DUPLEX,.8,color,2)

def frame_scores(models, points):
    if not points:
        return []
    x = features(points).reshape(1, -1)
    scores = []
    for name, model in models.items():
        if name == "itachi" and len(points) != 2:
            continue
        probability = model.predict_proba(x)[0, list(model.classes_).index(1)]
        scores.append((float(probability), name))
    return sorted(scores, reverse=True)

def run(args):
    import cv2
    import joblib
    from effects.audio import Audio
    from effects.compositor import Compositor
    models = {}
    for name in args.characters:
        p = model_path(name)
        if not p.exists():
            p = MODELS/f"{name}.joblib"
        if p.exists():
            # Only load models you trained yourself or received from trusted teammates.
            item = joblib.load(p)
            if item["version"] != FEATURE_VERSION or item["character"] != name:
                raise ValueError(f"Bad model {name}")
            models[name] = item["model"]
    if not models:
        raise SystemExit("Train at least one model first.")
    stable, count, armed, effect, start = None, 0, True, None, 0.
    compositor = Compositor()
    audio = Audio()
    window = "Akatsuki CV"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    hud, fullscreen = True, False
    visual, visual_start = None, 0.
    previous, fps = time.monotonic(), 0.
    stream = frames(args.camera, draw_landmarks=False)
    try:
        for image, points in stream:
            now=time.monotonic()
            fps = .85*fps + .15/max(.001, now-previous)
            previous = now
            compositor.track(points)
            scores=frame_scores(models, points)
            confidence,candidate=scores[0] if scores else (0.,None)
            if confidence < .80 or (len(scores)>1 and confidence-scores[1][0]<.15):
                candidate=None
            count=count+1 if candidate==stable else 1
            stable=candidate
            if candidate is None and count>=5:
                armed=True
            if candidate and count>=5 and armed and now-start>2:
                effect,start,armed=candidate,now,False
                visual, visual_start = effect, start
                compositor.start(visual)
                audio.play(visual)
            age = now-visual_start
            if visual in ("pain","itachi") and age<2.2:
                image = compositor.render(image,visual,age)
            elif visual and age<1.2:
                render(image,visual,points,age)
            if hud:
                scores_text = "  ".join(f"{name} {score:.2f}" for score,name in scores)
                status = f"{fps:.0f} FPS   {scores_text}   {'MUTE' if audio.muted else ''}"
                panel = image[8:37,8:min(image.shape[1],360)]
                panel[:] = panel*.53
                cv2.putText(image,status,(16,28),cv2.FONT_HERSHEY_SIMPLEX,.47,(227,234,241),1,cv2.LINE_AA)
            cv2.imshow(window,image)
            key = cv2.waitKey(1)&0xFF
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (ord("1"),ord("2")):
                visual = "pain" if key==ord("1") else "itachi"
                visual_start = time.monotonic()
                compositor.start(visual)
                audio.play(visual)
            elif key in (ord("m"),ord("M")):
                audio.toggle()
            elif key in (ord("h"),ord("H")):
                hud = not hud
            elif key in (ord("f"),ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window,cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        stream.close()
        audio.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    c=sub.add_parser("collect")
    c.add_argument("label",choices=LABELS)
    c.add_argument("--person",required=True,choices=("p1","p2","p3","p4"))
    c.add_argument("--samples",type=int,default=150)
    c.add_argument("--split", choices=("eval",), default="", help="Reserve this recording for evaluation")
    c.add_argument("--camera",type=int,default=0)
    t=sub.add_parser("train")
    t.add_argument("character",choices=CHARACTERS)
    t.add_argument("--test-person",required=True,choices=("p1","p2","p3","p4"))
    r=sub.add_parser("run")
    r.add_argument("--characters", nargs="+", choices=CHARACTERS, default=CHARACTERS)
    r.add_argument("--camera",type=int,default=0)
    args=parser.parse_args()
    {"collect":collect,"train":train,"run":run}[args.command](args)
