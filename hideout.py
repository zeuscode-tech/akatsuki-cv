"""OpenCV cave-themed HUD for the four-way Akatsuki live demo."""
from pathlib import Path
import cv2
import numpy as np

SIZE=(1280,720)
CARDS=("itachi","pain","deidara","kisame")
TITLES={"itachi":"KATON / FIREBALL","pain":"SHINRA TENSEI","deidara":"KATSU / CLAY BOMB","kisame":"SUITON / SHARK BOMB"}
COLORS={"itachi":(45,95,250),"pain":(205,120,225),"deidara":(25,195,255),"kisame":(245,185,65)}
FONT=cv2.FONT_HERSHEY_DUPLEX

def label(frame,text,origin,scale=.55,color=(229,229,238),thickness=1):
    cv2.putText(frame,text,origin,FONT,scale,color,thickness,cv2.LINE_AA)

def fit(image,w,h):
    ih,iw=image.shape[:2]
    ratio=min(w/iw,h/ih)
    result=np.zeros((h,w,3),np.uint8)
    resized=cv2.resize(image,(max(1,int(iw*ratio)),max(1,int(ih*ratio))),
                       interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
    sy=(h-resized.shape[0])//2
    sx=(w-resized.shape[1])//2
    result[sy:sy+resized.shape[0],sx:sx+resized.shape[1]]=resized
    return result

def panel(frame,box,color=(20,17,25),alpha=.91,line=(70,61,85)):
    x,y,w,h=box
    roi=frame[y:y+h,x:x+w]
    cv2.addWeighted(roi,1-alpha,np.full_like(roi,color),alpha,0,roi)
    cv2.rectangle(frame,(x,y),(x+w,y+h),line,1,cv2.LINE_AA)

class Hideout:
    def __init__(self,background):
        source=cv2.imread(str(background))
        self.cave=source if source is not None else np.full((720,1280,3),(20,17,25),np.uint8)
        self.background=cv2.resize(self.cave,SIZE,interpolation=cv2.INTER_AREA)
        self.background=(self.background*.60).astype(np.uint8)
        self.cached={}
        self.requested=None
        self.casts=0
        self.cards=[(940,132+i*110,306,98) for i in range(4)]
        self.auto=(940,584,306,44)

    def click(self,event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN: return
        for name,box in zip(CARDS,self.cards):
            bx,by,w,h=box
            if bx<=x<=bx+w and by<=y<=by+h:
                self.requested=name
        bx,by,w,h=self.auto
        if bx<=x<=bx+w and by<=y<=by+h:
            self.requested="auto"

    def cave_scene(self,frame,person):
        h,w=frame.shape[:2]
        if (w,h) not in self.cached:
            self.cached[w,h]=cv2.resize(self.cave,(w,h),interpolation=cv2.INTER_AREA)
        if not np.any(person>.35):
            return frame.copy()
        return np.clip(frame*person+self.cached[w,h]*(1-person),0,255).astype(np.uint8)

    @staticmethod
    def draw_hands(frame,points):
        h,w=frame.shape[:2]
        links=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20))
        for hand in points:
            positions=np.int32(np.asarray(hand)[:,:2]*[w,h])
            for a,b in links: cv2.line(frame,tuple(positions[a]),tuple(positions[b]),(115,225,255),2,cv2.LINE_AA)
            for p in positions: cv2.circle(frame,tuple(p),3,(70,90,230),-1,cv2.LINE_AA)

    def draw(self,image,selected,models,scores,candidate,confidence,active,fps,muted,cave,landmarks):
        frame=self.background.copy()
        # Thin crimson accents and a clean, compact visual hierarchy.
        cv2.rectangle(frame,(30,25),(35,89),(49,43,205),-1)
        label(frame,"AKATSUKI", (52,57),1.12,(245,245,249),2)
        label(frame,"HIDEOUT   /   HAND SEAL LAB", (54,81),.48,(175,175,192))
        label(frame,f"MODELS  {len(models)}/4   |   CASTS  {self.casts}",(930,50),.55,(225,225,235))
        label(frame,f"LIVE   {fps:.0f} FPS",(1086,80),.48,(118,220,166))
        panel(frame,(34,107,884,520),alpha=.90)
        label(frame,"01  /  LIVE CHAKRA FEED",(49,130),.47,(205,185,212))
        view=fit(image,854,465)
        frame[144:609,49:903]=view
        cv2.rectangle(frame,(48,143),(904,610),(85,67,105),1)
        if active:
            title=TITLES.get(active,active.upper())
            panel(frame,(64,157,325,39),color=(22,16,25),alpha=.90,line=COLORS.get(active,(80,150,220)))
            label(frame,"CASTING: "+title,(75,182),.51,(235,232,248),1)
        else:
            label(frame,"READY" if candidate else "WAITING FOR HAND SEAL",(65,169),.49,(150,220,185) if candidate else (235,235,240),1)
        label(frame,"02  /  SELECT SHINOBI",(943,115),.47,(198,185,211))
        scoremap={name:score for score,name in scores}
        for i,(name,box) in enumerate(zip(CARDS,self.cards)):
            x,y,cw,ch=box
            ready=name in models
            chosen=selected==name
            color=COLORS[name]
            panel(frame,box,alpha=.95,line=color if chosen else (78,62,88))
            cv2.rectangle(frame,(x+1,y+1),(x+5,y+ch-1),color,-1)
            cv2.circle(frame,(x+30,y+29),17,(48,33,55),-1,cv2.LINE_AA)
            label(frame,str(i+1),(x+24,y+35),.55,color,2)
            label(frame,name.upper(),(x+57,y+29),.75,(250,245,250),2)
            label(frame,TITLES[name],(x+57,y+49),.40,(166,167,184))
            status="MODEL READY" if ready else "MODEL MISSING"
            label(frame,status,(x+16,y+73),.40,(125,207,162) if ready else (89,132,240))
            prob=scoremap.get(name,0)
            cv2.rectangle(frame,(x+16,y+81),(x+cw-16,y+85),(62,52,72),-1)
            if prob>0:
                cv2.rectangle(frame,(x+16,y+81),(x+16+int((cw-32)*prob),y+85),color,-1)
            if ready: label(frame,f"{prob:.0%}",(x+cw-56,y+73),.42,color)
        panel(frame,self.auto,color=(46,24,45) if selected=="auto" else (20,17,25),
              line=(72,66,210) if selected=="auto" else (79,62,99))
        label(frame,"A   AUTO / ALL TECHNIQUES",(955,611),.54,(238,231,247),1)
        panel(frame,(34,646,1212,45),alpha=.94)
        label(frame,f"B  CAVE {'ON' if cave else 'OFF'}    H  LANDMARKS {'ON' if landmarks else 'OFF'}    M  {'MUTED' if muted else 'SOUND ON'}    F  FULLSCREEN    Q  EXIT",
              (49,675),.52,(205,205,220),1)
        return frame
