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
    """Water shark launches toward the camera, with perspective and splash."""
    import cv2
    import math
    h,w=image.shape[:2]
    p=min(1.,max(0.,elapsed/1.8))
    charge=min(1.,p/.16)
    flight=max(0.,min(1.,(p-.16)/.65))
    depth=flight**1.9
    # Begin at hand position, arc upward, grow rapidly as it approaches camera.
    cx=x+(w*.5-x)*min(1.,flight*1.6)
    cy=y+(h*.49-y)*min(1.,flight*1.6)-math.sin(flight*math.pi)*h*.12
    r=min(w,h)*(.07+.085*charge+.85*depth)
    def pt(a,b):
        return (int(cx+a*r),int(cy+b*r))
    def polygon(canvas,coords,color):
        cv2.fillPoly(canvas,[np.array([pt(a,b) for a,b in coords],np.int32)],color,lineType=cv2.LINE_AA)
    def ellipse(canvas,a,b,rx,ry,color,thickness=-1,angle=0,start=0,end=360):
        cv2.ellipse(canvas,pt(a,b),(max(1,int(rx*r)),max(1,int(ry*r))),angle,start,end,color,thickness,cv2.LINE_AA)
    layer=image.copy()
    # Spiral foam during the launch and radial motion trails during flight.
    for i in range(10):
        a=i*0.628+p*7
        dist=.82+i*.035+flight*.65
        u,v=math.cos(a),math.sin(a)
        cv2.line(layer,pt(u*dist,v*dist*.74),pt(u*(dist+.36+depth),v*(dist+.30+depth)*.78),
                 (255,190+i*5,105+i*9),max(1,int(r*.012)),cv2.LINE_AA)
    for i in range(4):
        ellipse(layer,0,0,.48+i*.19,.40+i*.15,(255,210,130),max(1,int(r*.018)),int(p*200),20,320)
    if p < .84:
        # Tail glimpsed behind the head and large swept pectoral/dorsal fins.
        polygon(layer,[(-.25,-.52),(-.48,-1.02),(-.08,-.84),(.28,-.95),(.16,-.47)],(161,111,52))
        polygon(layer,[(-.65,.12),(-1.48,.50),(-1.25,.17),(-.92,-.16),(-.52,-.20)],(161,108,51))
        polygon(layer,[(.65,.12),(1.48,.50),(1.25,.17),(.92,-.16),(.52,-.20)],(161,108,51))
        polygon(layer,[(-.25,-.56),(.04,-1.23),(.36,-.51)],(175,125,67))
        polygon(layer,[(-.58,.16),(-1.23,.42),(-.90,.14),(-.50,-.02)],(224,188,112))
        polygon(layer,[(.58,.16),(1.23,.42),(.90,.14),(.50,-.02)],(224,188,112))
        # Layered elliptical gradient gives the shark a rounded, 3D head.
        for k in range(18):
            q=k/17
            ellipse(layer,0,-.05-.08*q, .88-.18*q,.94-.20*q,
                    (int(166+59*q),int(100+85*q),int(45+104*q)))
        ellipse(layer,0,.23,.78,.62,(240,218,174))
        ellipse(layer,0,-.39,.74,.43,(196,155,102))
        ellipse(layer,0,-.49,.57,.30,(212,183,135))
        ellipse(layer,0,-.57,.43,.16,(232,207,161))
        # Light catches the upper forehead and outer edge of the jaw.
        ellipse(layer,0,-.02,.87,.92,(252,237,193),max(1,int(r*.012)),0,190,350)
        # Mouth is dark and deep; lips, inner throat and teeth are separate layers.
        ellipse(layer,0,.23,.69,.64,(155,102,65))
        ellipse(layer,0,.23,.62,.57,(25,20,23))
        ellipse(layer,0,.27,.43,.39,(42,30,45))
        ellipse(layer,0,.35,.25,.24,(20,13,20))
        # Teeth follow curved upper/lower rows and taper towards the corners.
        for i in range(11):
            a=-1.22+i*2.44/10
            xx=.56*math.sin(a)
            yy=.23-.51*math.cos(a)
            sz=.08+.055*math.cos(a)
            polygon(layer,[(xx-.038,yy),(xx+.038,yy),(xx*.88,yy+sz)],(250,250,231))
            yy=.23+.51*math.cos(a)
            polygon(layer,[(xx-.038,yy),(xx+.038,yy),(xx*.88,yy-sz)],(255,248,223))
        for side in (-1,1):
            # Eyes sit outside the open jaw and point at the viewer.
            ellipse(layer,side*.66,-.30,.13,.088,(43,46,48),angle=side*16)
            ellipse(layer,side*.65,-.30,.064,.060,(180,175,112))
            ellipse(layer,side*.64,-.30,.036,.053,(9,14,17))
            ellipse(layer,side*.65,-.325,.019,.018,(255,255,250))
            ellipse(layer,side*.30,-.30,.052,.022,(106,78,49),angle=-side*12)
            for k in range(3):
                ellipse(layer,side*(.76+k*.039),.02+k*.055,.08,.22,(110,93,70),
                        max(1,int(r*.009)),side*10,80 if side<0 else 260,245 if side<0 else 425)
        ellipse(layer,0,.23,.64,.59,(232,210,170),max(1,int(r*.014)),0,10,170)
        # Flecks on the semi-translucent water body.
        for i in range(28):
            a=i*2.39996
            d=.52+(i%6)*.07
            ellipse(layer,math.cos(a)*d,math.sin(a)*d-.09,.012,.008,(247,241,205))
    # Water droplets fly outwards and end in a blue-white screen splash.
    for i in range(70):
        a=i*2.39996
        dist=.75+(i%9)*.07+flight*.5
        rr=.012+(i%5)*.008+depth*.012
        dx=math.cos(a)*dist
        dy=math.sin(a)*dist*.85 + .12*flight*flight
        ellipse(layer,dx,dy,rr,rr*.65,(255,214+int((i%5)*8),155+int((i%5)*15)))
    if p>.78:
        splash=min(1.,(p-.78)/.10)
        fade=min(1.,(1-p)/.10)
        tint=np.full_like(image,(255,215,142))
        cv2.addWeighted(tint,.48*splash*fade,layer,1-.48*splash*fade,0,layer)
        for i in range(30):
            a=i*2.39996
            rad=.12+((i%7)*.06)+splash*.65
            xx=int(w/2+math.cos(a)*w*rad)
            yy=int(h/2+math.sin(a)*h*rad)
            cv2.circle(layer,(xx,yy),max(2,int(min(w,h)*(.012+i%5*.006))), (255,247,218),-1,cv2.LINE_AA)
    alpha=.94*min(1.,(1-p)*9)
    cv2.addWeighted(layer,alpha,image,1-alpha,0,image)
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
