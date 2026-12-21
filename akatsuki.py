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
                points, clean = [], image.copy()
                sides = [c.classification[0].score * (1 if c.classification[0].label == 'Right' else -1)
                         for c in tracked.multi_handedness or []]
                for hand in tracked.multi_hand_landmarks or []:
                    points.append([[p.x, p.y, p.z] for p in hand.landmark])
                    mp.solutions.drawing_utils.draw_landmarks(
                        image, hand, mp.solutions.hands.HAND_CONNECTIONS)
                yield image, points, sides, clean
    finally:
        cap.release()
        cv2.destroyAllWindows()

def collect(args):
    import cv2
    DATA.mkdir(exist_ok=True)
    samples, recording, last = [], False, 0.0
    stream = frames(args.camera)
    try:
        for image, points, sides, clean in stream:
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

def render_water_shark_fallback(image, x, y, elapsed):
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

_VFX = {}
_SEGMENTER = None
_AUDIO_FILE = None

def vfx_asset(name, flags):
    import cv2
    if name not in _VFX:
        _VFX[name] = cv2.imread(str(ROOT / "assets" / name), flags)
    return _VFX[name]

def soft_person_mask(image):
    """Keep webcam subject in front of the rising background wave."""
    global _SEGMENTER
    import cv2
    import mediapipe as mp
    try:
        if _SEGMENTER is None:
            _SEGMENTER = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        mask = _SEGMENTER.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).segmentation_mask
        if mask is not None:
            return np.clip((mask-.18)/.64,0,1).astype(np.float32)[...,None]
    except Exception:
        pass
    return np.zeros((*image.shape[:2],1),np.float32)

def overlay_sprite(frame, sprite, cx, cy, width, opacity):
    import cv2
    h,w=frame.shape[:2]
    width=max(2,int(width))
    height=max(2,int(width*sprite.shape[0]/sprite.shape[1]))
    resized=cv2.resize(sprite,(width,height),interpolation=cv2.INTER_AREA if width<sprite.shape[1] else cv2.INTER_LINEAR)
    x=int(cx-width/2)
    y=int(cy-height/2)
    left,right=max(0,x),min(w,x+width)
    top,bottom=max(0,y),min(h,y+height)
    if left>=right or top>=bottom:
        return
    patch=resized[top-y:bottom-y,left-x:right-x]
    if patch.shape[2]==4:
        alpha=patch[:,:,3:4].astype(np.float32)/255
    else:
        # Blend any opaque fallback softly at its outer edges.
        xx=np.linspace(-1,1,width,dtype=np.float32)[None,:]
        yy=np.linspace(-1,1,height,dtype=np.float32)[:,None]
        alpha=np.clip((1-(xx*xx+yy*yy)*.58)*3,0,1)[top-y:bottom-y,left-x:right-x,None]
    alpha=alpha*opacity
    roi=frame[top:bottom,left:right]
    roi[:]=np.clip(roi*(1-alpha)+patch[:,:,:3]*alpha,0,255).astype(np.uint8)

def smooth(value):
    t=max(0.,min(1.,value))
    return t*t*(3-2*t)

def render_water_shark(image,x,y,elapsed):
    """Cinematic generated assets; live person mask, perspective, splash."""
    import cv2
    import math
    h,w=image.shape[:2]
    p=min(1.,max(0.,elapsed/2.65))
    shark=vfx_asset("water_shark.png",cv2.IMREAD_UNCHANGED)
    wave=vfx_asset("tsunami.png",cv2.IMREAD_COLOR)
    if shark is None or wave is None:
        render_water_shark_fallback(image,x,y,min(elapsed,1.79))
        return
    person=soft_person_mask(image)
    # Wave rises over the room but stays behind the foreground person.
    rise=smooth(p/.40)
    shift=int(h*(1-rise))
    resized=cv2.resize(wave,(w,h),interpolation=cv2.INTER_AREA)
    if shift<h:
        alpha=(1-person[shift:])*min(.96,smooth(p/.16))*min(1.,(1-p)*7)
        roi=image[shift:]
        roi[:]=np.clip(roi*(1-alpha)+resized[:h-shift]*alpha,0,255).astype(np.uint8)
    # A moving ring of water prepares the launch at the hands.
    if p<.30:
        rr=int(10+min(w,h)*.16*smooth(p/.30))
        for k in range(3):
            cv2.ellipse(image,(x,y),(rr+k*5,max(1,rr//2+k*4)),int(p*260),30+k*40,290,
                        (255,225,160),max(1,3-k),cv2.LINE_AA)
    # Move a frontal shark from the hand position toward center / lens.
    if .19 <= p < .86:
        t=(p-.19)/.67
        motion=smooth(t*1.7)
        depth=t**1.8
        width=w*(.13+2.10*depth)
        cx=x+(w*.50-x)*motion
        cy=y+(h*.50-y)*motion-math.sin(t*math.pi)*h*.13
        opacity=min(1.,t*12)*min(1.,(1-t)*9)
        overlay_sprite(image,shark,cx,cy,width,opacity)
        # Directional water streaks emphasize rapid approach rather than side movement.
        for i in range(32):
            a=i*2.39996
            d=(.10+.33*depth+(i%7)*.035)*w
            sx=int(w*.50+math.cos(a)*d)
            sy=int(h*.50+math.sin(a)*d*.80)
            length=(.012+depth*.04)*w
            ex=int(sx+math.cos(a)*length)
            ey=int(sy+math.sin(a)*length)
            cv2.line(image,(sx,sy),(ex,ey),(245,224,186),max(1,int(w/500)),cv2.LINE_AA)
    # Lens splash, camera jolt, then the original webcam scene returns.
    if p>.68:
        impact=smooth((p-.68)/.12)*min(1.,(1-p)*5)
        if impact>0:
            intensity=int(5*impact)
            transform=np.float32([[1,0,math.sin(elapsed*53)*intensity],[0,1,math.cos(elapsed*47)*intensity]])
            image[:]=cv2.warpAffine(image,transform,(w,h),borderMode=cv2.BORDER_REFLECT)
            splash=cv2.resize(wave,(w,h),interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(splash,.47*impact,image,1-.47*impact,0,image)
            for i in range(55):
                a=i*2.39996
                d=(.12+(i%9)*.055+impact*.20)*w
                px=int(w*.5+math.cos(a)*d)
                py=int(h*.5+math.sin(a)*d*.8)
                rr=max(1,int((i%5+1)*impact))
                cv2.circle(image,(px,py),rr,(255,242,222),-1,cv2.LINE_AA)

def prepare_water_audio():
    """Generate an original, non-licensed water rush + low impact sound."""
    global _AUDIO_FILE
    import tempfile
    import wave
    import atexit
    if _AUDIO_FILE is not None:
        return
    rate=22050
    t=np.arange(int(rate*2.65),dtype=np.float32)/rate
    rng=np.random.default_rng(117)
    def noise(step):
        indices=np.arange(0,len(t)+step,step)
        return np.interp(np.arange(len(t)),indices,rng.normal(0,1,len(indices)))
    rumble=noise(290)
    wash=noise(28)
    spray=noise(3)
    rise=np.clip(t/.7,0,1)*np.clip((2.5-t)/.65,0,1)
    surge=np.exp(-((t-2.32)/.18)**2)
    impact=np.exp(-np.maximum(t-2.23,0)*7)*(t>=2.23)
    signal=(.12*wash+.15*rumble+.065*spray)*rise
    signal+=surge*(.22*wash+.14*spray)+impact*.25*np.sin(2*np.pi*(57*t-4*t*t))
    # Duck water strongly during the spoken Japanese technique; restore for final splash.
    duck=.10+.72*np.clip((t-2.1)/.35,0,1)
    samples=np.clip(signal*duck,-.82,.82)
    handle=tempfile.NamedTemporaryFile(prefix="akatsuki-water-",suffix=".wav",delete=False)
    handle.close()
    _AUDIO_FILE=Path(handle.name)
    with wave.open(str(_AUDIO_FILE),"wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((samples*32767).astype("<i2").tobytes())
    atexit.register(lambda: _AUDIO_FILE.unlink(missing_ok=True))

def play_water_audio():
    import shutil
    import subprocess
    import sys
    if _AUDIO_FILE is None:
        return
    try:
        if sys.platform=="win32":
            import winsound
            winsound.PlaySound(str(_AUDIO_FILE),winsound.SND_FILENAME|winsound.SND_ASYNC)
        else:
            player=shutil.which("afplay") or shutil.which("aplay")
            if player:
                subprocess.Popen([player,str(_AUDIO_FILE)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except (OSError,RuntimeError):
        pass

_JAPANESE_VOICE = None
_VOICE_CHECKED = False
_VOICE_AUDIO = None

def prepare_jutsu_voice():
    """Use a built-in Japanese system voice, not anime audio or a voice clone."""
    global _JAPANESE_VOICE, _VOICE_CHECKED
    import subprocess
    import shutil
    import re
    _VOICE_CHECKED=True
    if not shutil.which("say"):
        print("Japanese TTS requires a supported system voice. Water sound still plays.")
        return
    try:
        result=subprocess.run(["say","-v","?"],capture_output=True,text=True,timeout=4)
        names=[]
        for line in result.stdout.splitlines():
            match=re.match(r"^(.*?)\s+ja[_-]JP\s+",line)
            if match:
                names.append(match.group(1).strip())
        if names:
            _JAPANESE_VOICE=next((n for n in names if n.startswith("Otoya")),names[0])
            print("Japanese voice:",_JAPANESE_VOICE)
        else:
            print("No Japanese voice installed. Using romanized pronunciation. Add a Japanese voice in macOS Accessibility > Spoken Content.")
    except (OSError,subprocess.SubprocessError):
        print("Could not enumerate Japanese voices.")

def voice_command():
    if _JAPANESE_VOICE:
        return ["say","-v",_JAPANESE_VOICE,"-r","220","すいとん！ だいこうだんのじゅつ！"]
    return ["say","-r","220","Swee ton! Die koh dan no joot soo!"]

def prepare_voice_audio():
    global _VOICE_AUDIO
    import tempfile
    import atexit
    import shutil
    import subprocess
    # An optional local recording takes precedence over synthesized speech.
    for extension in (".m4a", ".wav", ".mp3", ".aiff"):
        custom = MODELS / ("kisame_voice" + extension)
        if custom.is_file():
            _VOICE_AUDIO = custom
            print("Using custom Kisame voice:", custom.name)
            return
    if not shutil.which("say") or not shutil.which("afplay"):
        return
    handle=tempfile.NamedTemporaryFile(prefix="akatsuki-voice-",suffix=".aiff",delete=False)
    handle.close()
    path=Path(handle.name)
    command=voice_command()
    try:
        result=subprocess.run(command[:-1]+["-o",str(path),command[-1]],capture_output=True,timeout=8)
        if result.returncode==0 and path.stat().st_size>100:
            _VOICE_AUDIO=path
            atexit.register(lambda: path.unlink(missing_ok=True))
            return
    except (OSError,subprocess.SubprocessError):
        pass
    path.unlink(missing_ok=True)

def play_jutsu_voice():
    import shutil
    import subprocess
    if not _VOICE_CHECKED:
        prepare_jutsu_voice()
    if _VOICE_AUDIO and shutil.which("afplay"):
        command=["afplay","-v","1.25",str(_VOICE_AUDIO)]
    elif shutil.which("say"):
        command=voice_command()
    else:
        return
    try:
        subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except OSError:
        pass

def manga_caption(image):
    import cv2
    h,w=image.shape[:2]
    lines=["WATER STYLE!","SUPER","SHARK","BOMB!!!"]
    font=cv2.FONT_HERSHEY_DUPLEX|cv2.FONT_ITALIC
    base=max(cv2.getTextSize(s,font,1,2)[0][0] for s in lines)
    scale=max(.45,min(1.35,w*.33/base))
    thickness=max(2,int(scale*3))
    line_height=max(22,int(34*scale))
    x_right=w-max(12,int(w*.035))
    y=max(line_height+15,int(h*.20))
    for line in lines:
        tw,th=cv2.getTextSize(line,font,scale,thickness)[0]
        origin=(x_right-tw,y)
        # Dark outer stroke, brilliant white edge and red manga lettering.
        cv2.putText(image,line,origin,font,scale,(25,15,15),thickness+8,cv2.LINE_AA)
        cv2.putText(image,line,origin,font,scale,(255,255,255),thickness+5,cv2.LINE_AA)
        cv2.putText(image,line,origin,font,scale,(18,24,212),thickness,cv2.LINE_AA)
        y+=line_height

def render(image, character, points, elapsed):
    import cv2
    h,w = image.shape[:2]
    anchors=[p[9] for p in points]
    x=int(np.mean([p[0] for p in anchors])*w) if anchors else w//2
    y=int(np.mean([p[1] for p in anchors])*h) if anchors else h//2
    if character == "kisame":
        render_water_shark(image,x,y,elapsed)
        manga_caption(image)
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
    from effects.audio import Audio
    from effects.compositor import Compositor
    from deidara import katsu as deidara
    from deidara.mouths import PalmMouths
    from hideout import Hideout
    models={}
    for name in args.characters:
        available=[MODELS/f"{name}.joblib", MODELS/f"{name}.pkl"]
        p=next((path for path in available if path.is_file()),None)
        if p is None:
            print(f"Missing {name}: copy your teammate's trusted model into local_models.")
            continue
        # Only load models from yourself or trusted teammates.
        try:
            item=joblib.load(p)
            if item["version"] != FEATURE_VERSION or item["character"] != name:
                raise ValueError("Incompatible model metadata")
            model=item["model"]
            if model.n_features_in_ != 128 or set(model.classes_) != {0,1}:
                raise ValueError("Incompatible feature schema")
            model.n_jobs=1
            models[name]=model
            print(f"Loaded {name}: {p.name}")
        except Exception as error:
            print(f"Could not load {name}: {error}")
    if 'kisame' in models:
        prepare_water_audio()
        prepare_jutsu_voice()
        prepare_voice_audio()
    compositor=Compositor()
    audio=Audio()
    palms=PalmMouths()
    ui=Hideout(ROOT/"assets"/"hideout.png")
    stable,count,armed,effect,start=None,0,True,None,0.
    effect_points=[]
    selected="auto"
    show_landmarks=False
    cave=True
    muted=False
    fullscreen=False
    window="AKATSUKI | HIDEOUT"
    cv2.namedWindow(window,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window,1280,720)
    cv2.setMouseCallback(window,ui.click)
    stream=frames(args.camera)
    durations={"deidara":deidara.DURATION,"kisame":2.65,"itachi":2.2,"pain":2.2}
    previous=time.monotonic()
    fps=0.
    try:
        for tracked,points,sides,clean in stream:
            now=time.monotonic()
            fps=.85*fps+.15/max(.001,now-previous)
            previous=now
            if ui.requested:
                selected=ui.requested
                ui.requested=None
                stable,count,armed=None,0,True
            compositor.track(points)
            x=features(points).reshape(1,-1)
            scores=[]
            for name,model in models.items():
                if not points or (name=="itachi" and len(points)!=2) or (name=="pain" and len(points)!=1):
                    continue
                if name=="deidara" and not deidara.seal_ok(points,clean.shape[1],clean.shape[0]):
                    continue
                scores.append((float(model.predict_proba(x)[0,list(model.classes_).index(1)]),name))
            scores.sort(reverse=True)
            eligible=[(prob,name) for prob,name in scores if selected=="auto" or selected==name]
            confidence,candidate=eligible[0] if eligible else (0.,None)
            if confidence<.80 or (selected=="auto" and len(eligible)>1 and confidence-eligible[1][0]<.15):
                candidate=None
            active=effect is not None and now-start<durations.get(effect,1.2)
            image=clean.copy()
            if cave and not (active and effect=="kisame"):
                person=soft_person_mask(clean)
                image=ui.cave_scene(clean,person)
            if show_landmarks:
                ui.draw_hands(image,points)
            clean_scene=image.copy()
            mouth_active=False
            if not active and selected in ("auto","deidara") and "deidara" in models:
                mouth_active=palms(image,clean_scene,points,sides,now)
                if mouth_active or palms.held:
                    candidate=None
            count=count+1 if candidate==stable else 1
            stable=candidate
            if candidate is None and count>=5:
                armed=True
            cooldown=5.1 if effect=="kisame" and (MODELS/"kisame_voice.m4a").exists() else max(2.2,durations.get(effect,0)+.25)
            if candidate and count>=5 and armed and now-start>cooldown and not active:
                effect,start,armed=candidate,now,False
                effect_points=points
                active=True
                ui.casts+=1
                if effect=="kisame":
                    image=clean.copy()
                    if not muted:
                        play_water_audio()
                        play_jutsu_voice()
                elif effect in ("itachi","pain"):
                    compositor.start(effect)
                    if not muted:
                        audio.play(effect)
            if active:
                age=now-start
                if effect in ("itachi","pain"):
                    image=compositor.render(image,effect,age)
                elif effect=="deidara":
                    deidara.katsu(image,effect_points,age)
                elif effect=="kisame":
                    render(image,effect,effect_points,age)
            display=ui.draw(image,selected,models,scores,candidate,confidence,
                            effect if active else ("palm mouths" if mouth_active else None),
                            fps,muted,cave,show_landmarks)
            cv2.imshow(window,display)
            key=cv2.waitKey(1)&0xFF
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)==0:
                break
            if key in (ord("1"),ord("2"),ord("3"),ord("4")):
                ui.requested=CHARACTERS[key-ord("1")]
            elif key in (ord("a"),ord("A")):
                ui.requested="auto"
            elif key in (ord("m"),ord("M")):
                muted=not muted
                if muted: audio.stop()
            elif key in (ord("b"),ord("B")):
                cave=not cave
            elif key in (ord("h"),ord("H")):
                show_landmarks=not show_landmarks
            elif key in (ord("f"),ord("F")):
                fullscreen=not fullscreen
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
    c.add_argument("--camera",type=int,default=0)
    t=sub.add_parser("train")
    t.add_argument("character",choices=CHARACTERS)
    t.add_argument("--test-person",required=True,choices=("p1","p2","p3","p4"))
    r=sub.add_parser("run")
    r.add_argument("--camera",type=int,default=0)
    r.add_argument("--characters",nargs="+",choices=CHARACTERS,default=CHARACTERS)
    args=parser.parse_args()
    {"collect":collect,"train":train,"run":run}[args.command](args)
