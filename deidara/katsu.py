"""Техника Дейдары: глиняная птица взлетает с руки и взрывается по слову «Кацу»."""
import cv2
import numpy as np

DURATION = 1.9          # весь эффект, секунд
FLIGHT = .55            # птица летит
BLAST = .72             # после короткой вспышки начинается взрыв
MAX_FINGER_ANGLE = 9    # градусов между указательным и средним пальцами

CLAY, SHADE, LINE = (226, 236, 240), (176, 192, 202), (52, 58, 66)


def seal_ok(points, width, height):
    """Печать делают одной рукой, указательный и средний пальцы вместе.
    Отсекает «пис»: там те же два пальца, но разведены."""
    if len(points) != 1:
        return False
    hand = np.asarray(points[0], dtype=float)[:, :2] * (width, height)
    a, b = hand[8] - hand[5], hand[12] - hand[9]
    cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6)
    return bool(np.degrees(np.arccos(np.clip(cos, -1, 1))) < MAX_FINGER_ANGLE)


def _ease(t):
    t = min(1., max(0., t))
    return t * t * (3 - 2 * t)


def _noise(rng, size=256):
    """Клубящаяся текстура 0..1 для огня и дыма."""
    total = np.zeros((size, size), np.float32)
    for cells, weight in ((6, 1.), (12, .7), (24, .5), (48, .3)):
        grid = rng.random((cells, cells), dtype=np.float32)
        total += weight * cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.normalize(total, None, 0, 1, cv2.NORM_MINMAX)


def _fire_table():
    """Жар 0..255 -> цвет BGR: тёмный дым, красный, оранжевый, жёлтый, белый."""
    stops = [0, 60, 120, 175, 220, 255]
    colors = np.array([(20, 22, 30), (18, 40, 130), (15, 95, 235),
                       (40, 180, 255), (150, 240, 255), (255, 255, 255)])
    return np.stack([np.interp(np.arange(256), stops, colors[:, c]) for c in range(3)],
                    axis=1).astype(np.uint8)


class Katsu:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.noise = _noise(rng)
        self.table = _fire_table()
        angle = rng.uniform(0, 2 * np.pi, 46)
        self.sparks = np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(.5, 1.5, (46, 1))
        self.chips = rng.uniform(.5, 1, 46)
        self.last = None

    def __call__(self, image, points, elapsed):
        """Рисует кадр эффекта прямо на image. elapsed - секунды от начала."""
        h, w = image.shape[:2]
        if self.last is None or elapsed <= self.last:   # новый запуск: запомнить руку
            tip = np.asarray(points[0], dtype=float)[8, :2] if points else np.array([.5, .6])
            self.start = np.clip(tip, .05, .95) * (w, h)
            # Летит туда, где больше места, чтобы взрыв не закрывал лицо и руку
            side = 1 if self.start[0] < w / 2 else -1
            self.target = np.array([w / 2 + side * w * .24, h * .36])
            self.side = side
        self.last = elapsed
        if elapsed < BLAST:
            self._bird(image, elapsed)
        else:
            self._blast(image, elapsed - BLAST)

    def _bird(self, image, t):
        h, w = image.shape[:2]
        k = _ease(t / FLIGHT)
        pos = self.start + (self.target - self.start) * k
        pos[1] -= np.sin(k * np.pi) * h * .10          # дуга полёта
        size = h * (.05 + .10 * k)
        charge = _ease((t - FLIGHT) / (BLAST - FLIGHT))  # перед взрывом раздувается
        size *= 1 + .35 * charge
        flap = np.sin(t * 26) * (1 - charge) + .8 * charge

        def put(shape):
            shape = np.asarray(shape, float) * (self.side, 1) * size + pos
            return np.round(shape * 16).astype(np.int32)

        def fill(shape, color):
            cv2.fillPoly(image, [put(shape)], color, cv2.LINE_AA, 4)
            cv2.polylines(image, [put(shape)], True, LINE, max(1, h // 300), cv2.LINE_AA, 4)

        turn = np.linspace(0, 2 * np.pi, 28)
        lift = 1.1 * flap                               # взмах: 1.1 вверх, -1.1 вниз

        def wing(x):                                    # изогнутое крыло с тремя перьями
            return [(x + .28, -.12), (x + .22, -.12 - lift * .55), (x - .12, -.15 - lift * 1.15),
                    (x - .62, -.10 - lift * 1.45), (x - .52, -.05 - lift * 1.05),
                    (x - .72, -.02 - lift * .95), (x - .52, .02 - lift * .62),
                    (x - .62, .06 - lift * .45), (x - .32, .10)]

        fill(wing(.22), SHADE)
        fill([(-.6, -.05), (-1.3, -.3), (-1.12, -.02), (-1.32, .2), (-.6, .15)], SHADE)
        fill(np.stack([np.cos(turn) * .75, np.sin(turn) * .36], 1), CLAY)
        fill(np.stack([np.cos(turn) * .3 + .78, np.sin(turn) * .27 - .26], 1), CLAY)
        fill([(1.03, -.36), (1.42, -.18), (1.02, -.12)], SHADE)
        fill(wing(0), CLAY)
        eye = put([(.86, -.33)])[0]
        cv2.circle(image, tuple(int(v) for v in eye), int(size * .05 * 16), LINE, -1, cv2.LINE_AA, 4)

        if charge > 0:                                  # трещины светятся, затем вспышка
            for crack in ([(-.5, .1), (-.2, -.1), (.05, .12), (.35, -.12)],
                          [(.05, .12), (.1, .33)]):
                cv2.polylines(image, [put(crack)], False, (60, 190, 255),
                              max(2, h // 160), cv2.LINE_AA, 4)
            cv2.addWeighted(image, 1 - .75 * charge, np.full_like(image, 255), .75 * charge, 0, image)

    def _blast(self, image, t):
        h, w = image.shape[:2]
        life = DURATION - BLAST
        p = min(1., t / life)
        fade = 1 - _ease((p - .6) / .4)
        cx, cy = self.target
        shake = h * .018 * max(0., 1 - t / .45)
        if shake > .5:
            shift = np.float32([[1, 0, shake * np.sin(t * 95)], [0, 1, shake * np.cos(t * 80)]])
            image[:] = cv2.warpAffine(image, shift, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # Огонь и дым считаем в четверть размера, чтобы не терять кадры
        q = 4
        sw, sh = w // q, h // q
        x, y = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        radius = h / q * (.12 + .40 * (1 - np.exp(-5 * p)))
        dx, dy = (x - cx / q) / radius, (y - (cy - h * .10 * p) / q) / radius
        dist = np.sqrt(dx * dx + dy * dy)
        # Клубы расходятся от центра и поднимаются; за краем текстура зеркалится
        spread = 95 / (1 + p)
        roll = cv2.remap(self.noise, dx * spread + 128, dy * spread + 128 + 70 * p,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        body = np.clip((1.0 - dist + (roll - .5) * 1.1) * 4, 0, 1)
        heat = np.clip((1.45 - dist * .95 + (roll - .5) * 1.7) * (1 - p * 1.15), 0, 1)
        color = self.table[(heat * 255).astype(np.uint8)]
        color = cv2.resize(color, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(body * fade, (w, h), interpolation=cv2.INTER_LINEAR)
        image[:] = cv2.blendLinear(color, image, alpha, 1 - alpha)

        centre = (int(cx), int(cy))
        if p < .45:                                     # ударная волна
            ring = image.copy()
            for lag in (0, .06):
                r = int(h * 1.5 * max(0., p - lag))
                if r > 0:
                    cv2.circle(ring, centre, r, (225, 245, 255), max(2, h // 70), cv2.LINE_AA)
            cv2.addWeighted(ring, 1 - p / .45, image, p / .45, 0, image)
        for (vx, vy), chip in zip(self.sparks, self.chips):  # искры и осколки глины
            reach = h * .55 * (1 - np.exp(-3.5 * p))
            px, py = cx + vx * reach, cy + vy * reach + h * .45 * p * p
            if p < .75 * chip:
                tail = (int(px - vx * h * .03), int(py - vy * h * .03))
                paint = CLAY if chip > .85 else (70, 200, 255)
                cv2.line(image, tail, (int(px), int(py)), paint, max(1, h // 200), cv2.LINE_AA)
        if t < .16:                                     # белая вспышка в момент взрыва
            k = .75 * (1 - t / .16)
            cv2.addWeighted(image, 1 - k, np.full_like(image, 255), k, 0, image)

        size = h / 480 * (2.2 + 1.2 * np.exp(-t * 14))
        font, thick = cv2.FONT_HERSHEY_TRIPLEX, max(2, int(h / 160))
        (tw, th), _ = cv2.getTextSize("KATSU!", font, size, thick)
        if fade > .05:
            text = image.copy()
            at = (int(np.clip(cx - tw / 2, 5, max(5, w - tw - 5))), int(h * .86))
            cv2.putText(text, "KATSU!", at, font, size, (15, 20, 40), thick * 4, cv2.LINE_AA)
            cv2.putText(text, "KATSU!", at, font, size, (90, 225, 255), thick, cv2.LINE_AA)
            cv2.addWeighted(text, fade, image, 1 - fade, 0, image)


katsu = Katsu()
