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

def frames(camera):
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
                    mp.solutions.drawing_utils.draw_landmarks(
                        image, hand, mp.solutions.hands.HAND_CONNECTIONS)
                yield image, points
    finally:
        cap.release()
        cv2.destroyAllWindows()

def collect(args):
    import cv2
    DATA.mkdir(exist_ok=True)
    samples, recording, last = [], False, 0.0
    stream = frames(args.camera)
    try:
        for image, points in stream:
            now = time.monotonic()
            if recording and (points or args.label == "neutral") and now-last >= .12:
                # A clasped hand seal can hide one hand from MediaPipe.
                # Never label a missing-hand detection as a positive gesture.
                samples.append(features(points))
                last = now
            state = "RECORDING" if recording else "PAUSED"
            cv2.putText(image, f"{args.label}: {len(samples)}/{args.samples} | {state} | SPACE toggle | Q quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2)
            cv2.putText(image, f"Detected hands: {len(points)}" + (" - change angle" if not points and args.label != "neutral" else ""),
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
            cv2.imshow("Akatsuki - data collection", image)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                recording = not recording
            if key in (27, ord("q")) or len(samples) >= args.samples:
                break
    finally:
        stream.close()
    if samples:
        path = DATA / f"{args.label}-{args.person}-{uuid.uuid4().hex[:8]}.npz"
        np.savez_compressed(path, X=np.asarray(samples), label=args.label, person=args.person)
        print(f"Saved {len(samples)} landmark samples locally: {path.name}")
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
    joblib.dump({"version":FEATURE_VERSION,"character":args.character,"model":model}, MODELS/f"{args.character}.joblib")
    print("Model saved locally.")

def render_water_shark(image, x, y, elapsed):
    """Hand-drawn, animated water shark; original vector art, no asset downloads."""
    import cv2
    import math
    h,w = image.shape[:2]
    p = min(1., elapsed/1.8)
    grow = min(1., p*3.0)
    grow = 1-(1-grow)**2
    s = min(h,w)*(.08+.24*grow)
    # Swim forward from the gesture, then exit the picture.
    cx = x + (w*.61-x)*min(1., p/.7) + max(0., p-.7)*w*.85
    cy = max(h*.28,min(h*.68,y)) + math.sin(p*8)*h*.035
    def pt(a,b):
        return (int(cx+a*s),int(cy+b*s))
    def poly(coords):
        return np.array([pt(a,b) for a,b in coords],np.int32)
    def fill(canvas,coords,color):
        cv2.fillPoly(canvas,[poly(coords)],color,lineType=cv2.LINE_AA)
    def line(canvas,coords,color,width=2,closed=False):
        cv2.polylines(canvas,[poly(coords)],closed,color,width,cv2.LINE_AA)
    layer=image.copy()
    # Water vortex and streaming wake behind the shark.
    for k in range(5):
        shift=p*1.1+k*.25
        coords=[(-1.0-shift-j*.14,
                 .34*math.sin(j*.6+p*15+k)+(.1*k-.2)) for j in range(16)]
        line(layer,coords,(235,145+16*k,35+14*k),max(1,int(s*.025)))
    for k in range(4):
        rr=max(1,int(s*(.48+k*.17+p*.3)))
        cv2.ellipse(layer,pt(-.65-k*.18,0),(rr,max(1,rr//2)),0,65,295,
                    (255,190,80),max(1,int(s*.014)),cv2.LINE_AA)
    # Main silhouette: distinct forked tail, dorsal fin, pectoral fin and jaws.
    outline=[(-1.45,-.48),(-1.05,-.13),(-.76,-.22),(-.33,-.36),
             (-.10,-.82),(.16,-.37),(.53,-.32),(.94,-.20),(1.17,-.03),
             (1.13,.05),(.57,.09),(.51,.19),(.99,.34),(.79,.43),
             (.34,.49),(.08,.46),(-.26,.78),(-.33,.35),(-.78,.22),
             (-1.06,.13),(-1.45,.51),(-1.25,.02)]
    fill(layer,outline,(178,95,8))
    fill(layer,[(-1.22,-.03),(-.75,-.17),(-.28,-.29),(.17,-.32),(.72,-.22),
                (1.13,-.02),(.56,.08),(.34,.20),(-.32,.14),(-.9,.08)],
         (245,185,42))
    fill(layer,[(-.85,.12),(-.31,.18),(.34,.2),(.54,.19),(.98,.34),(.76,.41),
                (.31,.45),(-.29,.32)],(255,230,160))
    fill(layer,[(-.30,-.35),(-.10,-.82),(.16,-.37),(-.03,-.38)],(225,155,36))
    fill(layer,[(-.33,.34),(.08,.46),(-.26,.78)],(220,149,26))
    line(layer,outline,(255,246,211),max(2,int(s*.025)),True)
    # Open mouth, contrasting jaw and pointed teeth.
    fill(layer,[(.52,.08),(1.11,.055),(.85,.19),(.99,.34),(.52,.19),(.39,.16)],(48,27,12))
    for i in range(5):
        a=.57+i*.095
        fill(layer,[(a,.08),(a+.075,.075),(a+.042,.16)],(255,255,245))
    for i in range(4):
        a=.59+i*.085
        b=.22+i*.025
        fill(layer,[(a,b),(a+.07,b+.016),(a+.045,b-.08)],(255,255,245))
    # Eye, gills and reflected water lines.
    cv2.circle(layer,pt(.70,-.12),max(2,int(s*.044)),(15,20,25),-1,cv2.LINE_AA)
    cv2.circle(layer,pt(.71,-.135),max(1,int(s*.015)),(255,255,255),-1,cv2.LINE_AA)
    for k in range(3):
        line(layer,[(.12+k*.09,-.11),(.07+k*.09,.00),(.10+k*.09,.15)],(150,80,12),max(1,int(s*.014)))
    line(layer,[(-.74,-.18),(-.28,-.27),(.13,-.28),(.47,-.24)],(255,255,190),max(2,int(s*.025)))
    # Deterministic spray: no visual flicker from frame-to-frame random numbers.
    for i in range(44):
        a=i*2.39996
        radius=(.45+(i%8)*.10)*s
        px=int(cx+math.cos(a)*radius-(i%4)*s*.35-p*s*.7)
        py=int(cy+math.sin(a)*radius*.78+math.sin(p*8+i)*s*.05)
        rr=max(1,int(s*(.009+(i%4)*.006)))
        cv2.circle(layer,(px,py),rr,(255,225,155),-1,cv2.LINE_AA)
    opacity=.91*min(1.,(1-p)*6)
    cv2.addWeighted(layer,opacity,image,1-opacity,0,image)
    cv2.putText(image,"SUITON: SUPER SHARK BOMB",(16,h-26),
                cv2.FONT_HERSHEY_DUPLEX,max(.52,min(.95,w/720)),(255,235,170),2,cv2.LINE_AA)

def render(image, character, points, elapsed):
    import cv2
    h,w = image.shape[:2]
    anchors=[p[9] for p in points]
    x=int(np.mean([p[0] for p in anchors])*w) if anchors else w//2
    y=int(np.mean([p[1] for p in anchors])*h) if anchors else h//2
    if character == "kisame":
        render_water_shark(image,x,y,elapsed)
        return
    progress=min(1.,elapsed/1.2)
    color={"itachi":(0,110,255),"pain":(230,140,200),"deidara":(0,210,255)}[character]
    overlay=image.copy()
    r=max(5,int(progress*min(w,h)*.65))
    cv2.circle(overlay,(x,y),r,color,8 if character=="pain" else -1)
    cv2.circle(overlay,(x,y),max(1,r//2),(240,240,240),3)
    cv2.addWeighted(overlay,.65,image,.35,0,image)
    title={"itachi":"KATON: FIREBALL","pain":"SHINRA TENSEI","deidara":"KATSU!"}[character]
    cv2.putText(image,title,(20,h-30),cv2.FONT_HERSHEY_DUPLEX,.8,color,2)

def run(args):
    import cv2
    import joblib
    models = {}
    for name in CHARACTERS:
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
    effect_points = []
    stream = frames(args.camera)
    try:
        for image, points in stream:
            now=time.monotonic()
            x=features(points).reshape(1,-1)
            scores=sorted(((float(m.predict_proba(x)[0,list(m.classes_).index(1)]),name)
                           for name,m in models.items()), reverse=True) if points else []
            confidence,candidate=scores[0] if scores else (0.,None)
            if confidence < .80 or (len(scores)>1 and confidence-scores[1][0]<.15):
                candidate=None
            count=count+1 if candidate==stable else 1
            stable=candidate
            if candidate is None and count>=5:
                armed=True
            if candidate and count>=5 and armed and now-start>2:
                effect,start,armed=candidate,now,False
                effect_points = points
            if effect and now-start < (1.8 if effect == 'kisame' else 1.2):
                render(image,effect,effect_points,now-start)
            cv2.putText(image,f"{candidate or 'neutral'} {confidence:.2f} | Q quit",(10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            cv2.imshow("Akatsuki CV",image)
            if cv2.waitKey(1)&0xFF in (27,ord("q")):
                break
    finally:
        stream.close()

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    c=sub.add_parser("collect")
    c.add_argument("label",choices=LABELS)
    c.add_argument("--person",required=True,choices=("p1","p2","p3","p4"))
    c.add_argument("--samples",type=int,default=150)
    c.add_argument("--camera",type=int,default=0)
    t=sub.add_parser("train")
    t.add_argument("character",choices=CHARACTERS)
    t.add_argument("--test-person",required=True,choices=("p1","p2","p3","p4"))
    r=sub.add_parser("run")
    r.add_argument("--camera",type=int,default=0)
    args=parser.parse_args()
    {"collect":collect,"train":train,"run":run}[args.command](args)
