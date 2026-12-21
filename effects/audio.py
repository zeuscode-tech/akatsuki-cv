"""Offline sound design and asynchronous WAV playback on Windows."""
from pathlib import Path
import wave

import numpy as np

SOUNDS = Path(__file__).resolve().parents[1] / "assets" / "sounds"
FILES = {"pain": "pain_shinra.wav", "itachi": "itachi_katon.wav"}


def generate():
    from scipy.signal import butter, sosfilt
    rate = 44100
    rng = np.random.default_rng(428)
    SOUNDS.mkdir(parents=True, exist_ok=True)
    for name, duration in (("pain", 2.0), ("itachi", 2.3)):
        t = np.arange(round(rate * duration)) / rate
        u = np.maximum(t - .2, 0)
        noise = rng.normal(size=len(t))
        def band(low, high):
            return sosfilt(butter(3, (low, high), fs=rate, btype="bandpass", output="sos"), noise)
        if name == "pain":
            phase = 2*np.pi*(35*u + 125*.15*(1-np.exp(-u/.15)))
            intake = band(480, 3600) * np.minimum(t/.2, 1)**3 * np.exp(-u*90)
            body = np.sin(phase) + .35*np.sin(2*phase) + .15*np.sin(3*phase)
            sound = intake + body*np.exp(-u*2.3) + (t>=.2)*band(800, 9000)*np.exp(-u*45)
            sound += band(60, 400)*np.exp(-u*2)*(t>=.2)
        else:
            env = (1-np.exp(-t*15))*np.clip((duration-t)/.85, 0, 1)
            sound = (band(55, 620)*3 + band(450, 2700)*.8)*(1+.18*np.sin(t*32))*env
            sound += band(900, 9000)*np.exp(-abs(t-.2)*55)
            for onset in rng.uniform(.18, 2.15, 55):
                age = t-onset
                sound += noise*(age>=0)*np.exp(-np.maximum(age, 0)*320)*env*.32
        sound *= np.minimum(t/.005, 1)*np.minimum((duration-t)/.06, 1)
        pcm = np.rint(sound*(.9*32767/np.max(np.abs(sound)))).astype("<i2")
        with wave.open(str(SOUNDS / FILES[name]), "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", ""))
            out.writeframes(pcm.tobytes())


class Audio:
    def __init__(self):
        import shutil
        try:
            import winsound
        except ImportError:
            winsound=None
        self.driver=winsound
        self.player=shutil.which("afplay") or shutil.which("aplay")
        self.process=None
        self.muted=False
        self.paths={}
        for name,filename in FILES.items():
            custom=SOUNDS/f"{name}_custom.wav"
            self.paths[name]=custom if custom.is_file() else SOUNDS/filename

    def play(self,name):
        import subprocess
        if self.muted or name not in self.paths or not self.paths[name].is_file():
            return
        try:
            if self.driver:
                self.driver.PlaySound(str(self.paths[name]),self.driver.SND_FILENAME|self.driver.SND_ASYNC|self.driver.SND_NODEFAULT)
            elif self.player:
                self.stop()
                self.process=subprocess.Popen([self.player,str(self.paths[name])],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (OSError,RuntimeError) as error:
            print(f"Audio {name}: {error}")

    def stop(self):
        if self.driver:
            self.driver.PlaySound(None,0)
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.process=None

    def toggle(self):
        self.muted=not self.muted
        if self.muted:
            self.stop()

if __name__ == "__main__":
    generate()
