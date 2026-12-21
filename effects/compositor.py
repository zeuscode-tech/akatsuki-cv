"""Layered camera-space effects. All light fields use linear additive float buffers."""
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def ramp(x):
    return np.clip(x, 0, 1)


def titles():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    jp = None
    for file in ("YuGothB.ttc", "meiryo.ttc", "msgothic.ttc"):
        if (fonts/file).exists():
            from fontTools.ttLib import TTFont
            with TTFont(fonts/file, fontNumber=0) as face:
                if all(ord(c) in face.getBestCmap() for c in "神羅天征豪火球の術"):
                    jp = ImageFont.truetype(str(fonts/file), 34)
                    break
    latin = fonts / "arialbi.ttf"
    font = ImageFont.truetype(str(latin), 28) if latin.exists() else ImageFont.load_default(size=28)
    result = {}
    for name, en, kanji in (("pain","SHINRA TENSEI","神羅天征"),("itachi","KATON: GOKAKYU","豪火球の術")):
        mask = Image.new("L", (290, 90))
        draw = ImageDraw.Draw(mask)
        if jp:
            draw.text((8, 0), kanji, font=jp, fill=230)
        draw.text((8,45), en, font=font, fill=255)
        draw.polygon([(8,80),(208,80),(174,83),(5,84)], fill=215)
        result[name] = np.asarray(mask)
    return result


def eye_sprite():
    # Supersampled pigment mask with three hooked comma-shaped tomoe.
    eye = np.zeros((256,256,4),np.uint8)
    cv2.circle(eye,(128,128),120,(18,15,100,195),-1)
    cv2.circle(eye,(128,128),109,(33,29,240,220),-1)
    cv2.circle(eye,(128,128),73,(25,12,48,220),3)
    cv2.circle(eye,(128,128),24,(16,8,26,245),-1)
    for i in range(3):
        a = i*2*math.pi/3
        rot = np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        tail = np.array([[0,-90],[21,-91],[37,-83],[49,-69],[30,-75],[15,-70],[1,-58]])
        cv2.fillPoly(eye,[np.int32(tail@rot.T+128)],(17,9,28,255))
        cv2.circle(eye,tuple(np.int32(np.array([0,-74])@rot.T+128)),16,(17,9,28,255),-1)
    return cv2.resize(eye,(96,96),interpolation=cv2.INTER_AREA)


class Compositor:
    def __init__(self):
        rng = np.random.default_rng(673)
        self.noise = np.zeros((256,256),np.float32)
        for n,weight in ((5,.5),(11,.26),(25,.14),(57,.07),(125,.03)):
            tile = rng.random((n,n),dtype=np.float32)
            # Periodic padding keeps the seam continuous during scrolling.
            large = cv2.resize(np.pad(tile,1,mode="wrap"), ((n+2)*48,)*2, interpolation=cv2.INTER_CUBIC)
            self.noise += weight*cv2.resize(large[48:-48,48:-48],(256,256))
        a = rng.uniform(0,2*math.pi,128)
        self.directions = np.column_stack((np.cos(a),np.sin(a)))
        self.speed = rng.uniform(.35,1.6,128)
        self.offset = rng.random(128)
        self.ink = eye_sprite()
        sy,sx = np.mgrid[-1:1:25j,-1:1:25j]
        self.puff = (np.exp(-4*(sx*sx+sy*sy)) *
                     (.48+cv2.resize(self.noise[:48,:48],(25,25)))).astype(np.float32)
        self.titles = titles()
        self.palette = np.array([np.interp(np.arange(256),[0,23,58,98,146,199,255],v)
                                 for v in ([1,8,15,6,9,101,231],[0,1,6,33,135,240,255],
                                           [2,45,142,251,255,255,255])],np.float32).T.copy()
        self.last = {}
        self.shape = None

    def track(self, points):
        if points:
            palm = lambda hand: np.mean(np.asarray(hand)[[0,5,9,13,17],:2],axis=0)
            self.last["pain"] = palm(points[0])
            if len(points)==2:
                self.last["itachi"] = (palm(points[0])+palm(points[1]))*.5

    def start(self, name):
        self.anchor = self.last.get(name,np.array([.5,.5])).copy()
        self.freeze = None
        self.hits = 0

    def geometry(self, shape):
        if shape != self.shape:
            h,w = shape
            self.size = (min(256,w),max(1,round(h*min(256,w)/w)))
            self.y,self.x = np.indices(self.size[::-1],dtype=np.float32)
            self.fy,self.fx = np.indices(shape,dtype=np.float32)
            self.vignette = ramp(((self.x/self.size[0]-.5)**2+(self.y/self.size[1]-.5)**2)*2)
            self.shape = shape

    def field(self, angle, radius, t):
        first = cv2.remap(self.noise,angle*40.744+26*t,radius*92-63*t,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        detail = cv2.remap(self.noise,angle*122.23-first*46,radius*190-100*t,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        return first*.68+detail*.32

    def render(self, image, name, t):
        original_size = image.shape[1::-1]
        if original_size[0]>480:
            image = cv2.resize(image,(480,round(original_size[1]*480/original_size[0])),
                               interpolation=cv2.INTER_AREA)
        h,w = image.shape[:2]
        self.geometry((h,w))
        sw,sh = self.size
        fire = name=="itachi"
        if t<.2 and name in self.last:
            self.anchor = .7*self.anchor+.3*self.last[name]
        drift = ramp((t-.2)/1.05)
        anchor = self.anchor*(1-drift*.92)+.5*drift*.92
        cx,cy = anchor*[sw,sh]
        dx,dy = self.x-cx,self.y-cy
        radius,angle = cv2.cartToPolar(dx,dy)
        radius /= sh
        u = max(0,t-.2)
        fade = float(ramp((2.2-t)/.9))
        charge = min(t/.2,1)
        impact = t>=.2 and self.hits<2 and t<.55
        if impact:
            if self.freeze is None:
                self.freeze = image.copy()
            image = self.freeze
            self.hits += 1
        base = image
        wavefront = .055+u*.95
        if not fire and t>1.3:
            wavefront = .16+(t-1.3)*.84
        if not fire and u:
            front = np.exp(-((radius-wavefront)/.066)**2)*fade
            shift = front*(.075*sh)/np.maximum(radius*sh,1)
            mx = self.fx+cv2.resize(dx*shift,(w,h))*(w/sw)
            my = self.fy+cv2.resize(dy*shift,(w,h))*(h/sh)
            base = cv2.remap(base,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        shake = math.exp(-u*3.4)*charge if u else 0
        zoom = 1+.06*charge if not u else 1+.15*fade
        matrix = cv2.getRotationMatrix2D((w*.5,h*.5),shake*math.sin(83*t)*(1 if fire else 3),zoom)
        matrix[:,2] += shake*np.array([w*.022*math.sin(99*t),h*.024*math.cos(71*t)])
        base = cv2.warpAffine(base,matrix,(w,h),borderMode=cv2.BORDER_REFLECT_101)
        if not fire and shake>.06:
            split = max(1,round(w*.009*shake))
            base[:,:,0] = cv2.copyMakeBorder(base[:,:,0],0,0,split,0,cv2.BORDER_REPLICATE)[:,:w]
            base[:,:,2] = cv2.copyMakeBorder(base[:,:,2],0,0,0,split,cv2.BORDER_REPLICATE)[:,split:]
        emission = np.zeros((sh,sw,3),np.float32)
        shade = (1-(.13+.46*self.vignette)*fade*charge).astype(np.float32)
        tint = np.array([.01,.05,.10] if fire else [.09,.04,.06],np.float32)
        emission += tint*charge*fade*65
        noise = self.field(angle,radius,t)
        if fire:
            size = .025+.83*min(u/1.12,1)**1.28
            skin = (size-radius)/max(.04,size*.64)+(noise-.5)*2.65
            heat = ramp(skin*.86)*fade
            flame = self.palette[(heat*255).astype(np.uint8)]
            smoke = ramp(1-abs(radius-size)/.30)*ramp((noise-.25)*2)*fade
            shade *= 1-.65*smoke
            emission += flame*fade
            emission += (ramp(1-radius/1.45)*min(u*4,1)*fade*(.85+.15*math.sin(39*t)))[:,:,None]*[3,19,53]
        else:
            for lag,width,power in ((0,.007,1),(.047,.012,.57),(.10,.018,.32)):
                d = abs(radius-wavefront+lag+(noise-.5)*.025)
                ring = np.exp(-d/width)+.30*np.exp(-d/(width*4))
                emission += (ring*fade*charge*power)[:,:,None]*[248,212,196 if not lag else 255]
        pos = np.array([cx,cy])
        travel = (u*self.speed+.02) if u else (1-charge)*self.speed*.48+.03
        for i,(direction,dist) in enumerate(zip(self.directions,travel)):
            tip = pos+direction*dist*sh
            if fire and u:
                tip[1] -= u*u*sh*.09*self.offset[i]
            if not (-15<tip[0]<sw+15 and -15<tip[1]<sh+15):
                continue
            length = (2+11*self.offset[i])*(1 if fire else 1.6)
            color = (20,138,255) if fire else (210,184,164)
            if i%4==0:
                color = (80,224,255) if fire else (100,85,78)
            if i%5==0 and u:
                # Soft dust and soot drift more slowly than ballistic sparks.
                cloud = np.int32(pos+(tip-pos)*.64)-12
                x0,y0 = cloud
                if 0<=x0<=sw-25 and 0<=y0<=sh-25:
                    patch = shade[y0:y0+25,x0:x0+25]
                    patch *= 1-self.puff*fade*(.55 if fire else .33)
            cv2.line(emission,tuple(np.int32(tip)),tuple(np.int32(tip-direction*length)),
                     tuple(c*fade*charge for c in color),1+(i%7==0))
        if impact:
            shade *= .46
            emission += (ramp(1-radius/1.2)**2)[:,:,None]*[180,202,239]
            for i, direction in enumerate(self.directions[::2]):
                dist = sh*(.26+.5*self.offset[i])
                pts = [pos+dist*direction,pos+direction*sw*2+direction[::-1]*5,pos+direction*sw*2]
                cv2.fillConvexPoly(emission,np.int32(pts),(8,6,8) if i%2 else (245,245,245))
        if fire and .12<t<.4:
            k = min(1,(t-.12)/.07,(.4-t)/.07)
            left,top = np.int32(pos)-48
            padded = cv2.copyMakeBorder(emission,96,96,96,96,cv2.BORDER_CONSTANT)
            roi = padded[top+96:top+192,left+96:left+192]
            if roi.shape[:2]==(96,96):
                alpha = self.ink[:,:,3:4]*(k/255)
                roi[:] = roi*(1-alpha)+self.ink[:,:,:3]*alpha
            emission = padded[96:-96,96:-96].copy()
        small = cv2.resize(emission,None,fx=.5,fy=.5)
        glow = .40*cv2.GaussianBlur(small,(0,0),1.8)+.24*cv2.GaussianBlur(small,(0,0),5)
        emission += cv2.resize(glow,self.size)
        out = base.astype(np.float32)*cv2.resize(shade,(w,h))[:,:,None]+cv2.resize(emission,(w,h))
        if .34<t<1.24:
            mask = cv2.resize(self.titles[name],(max(1,w*34//100),max(1,h*15//100)))
            mh,mw = mask.shape
            x0,y0 = w//28,h-mh-h//16
            roi = out[y0:y0+mh,x0:x0+mw]
            alpha = mask[:,:,None]*(min(1,(t-.34)/.12,(1.24-t)/.24)*.83/255)
            roi[:] = roi*(1-alpha)+np.array([239,246,255])*alpha
        result = np.clip(out,0,255).astype(np.uint8)
        return cv2.resize(result,original_size) if original_size!=(w,h) else result
