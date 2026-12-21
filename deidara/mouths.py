"""Рты в ладонях Дейдары: руки скрещены, ладони к камере - изо ртов выходят языки."""
import cv2
import numpy as np

HOLD = .25              # сколько секунд держать позу, чтобы рты открылись
LOST = .15              # через сколько секунд без руки её рот исчезает
PATCH_W, PATCH_H = 144, 120
DETAIL = 100            # ладонь крупнее этого (в пикселях) рисуется уменьшенной
UP = np.array([0., -1.])


def crossed_palms(points, sides, width, height):
    """points - руки MediaPipe, sides - их стороны: +1 правая, -1 левая
    (дробное число - уверенность). Кадр зеркальный, как в akatsuki.py."""
    if len(points) != 2:
        return False
    hands = [np.asarray(p, dtype=float)[:, :2] * (width, height) for p in points]
    order = sorted((0, 1), key=lambda i: hands[i][[0, 5, 17], 0].mean())
    left, right = hands[order[0]], hands[order[1]]
    for hand, sign in ((left, 1), (right, -1)):
        palm = np.linalg.norm(hand[9] - hand[0])
        index, pinky = hand[5] - hand[0], hand[17] - hand[0]
        # Большие пальцы наружу и ладонь не ребром
        turn = (index[0] * pinky[1] - index[1] * pinky[0]) / max(palm * palm, 1e-6)
        if turn * sign < .25:
            return False
        if (hand[9] - hand[0]) @ UP < .4 * palm:            # пальцы смотрят вверх
            return False
        for tip, joint in ((8, 6), (12, 10), (16, 14), (20, 18)):   # пальцы выпрямлены
            if np.linalg.norm(hand[tip] - hand[0]) < np.linalg.norm(hand[joint] - hand[0]):
                return False
    # Две руки тыльной стороной без скрещивания выглядят так же, их отличает
    # только сторона: при скрещивании правая рука оказывается слева.
    return sides[order[0]] - sides[order[1]] > 0


def _smooth(x, a=0., b=1.):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


class PalmMouths:
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        grain = rng.random((256, 128), dtype=np.float32)
        self.bumps = cv2.GaussianBlur(grain, (0, 0), 1.1) - cv2.GaussianBlur(grain, (0, 0), 3)
        self.bumps /= self.bumps.std()
        self.held = 0.          # сколько секунд поза видна
        self.active = False
        self.open = 0.          # 0 - ртов нет, 1 - языки полностью снаружи
        self.last = None
        self.palms = []         # сглаженные точки двух рук
        self.lag = [0., 0.]     # отставание кончика языка при движении руки
        self.speed = [0., 0.]
        self.missing = [0., 0.] # сколько секунд руки не видно

    @property
    def visible(self):
        return self.open > 0

    def __call__(self, image, clean, points, sides, now):
        """Обновить состояние и, если рты видны, нарисовать кадр поверх clean."""
        h, w = image.shape[:2]
        dt = 0. if self.last is None else min(.1, max(0., now - self.last))
        self.last = now
        pose = crossed_palms(points, sides, w, h)
        self.held = float(np.clip(self.held + (dt if pose else -dt), 0, HOLD))
        if self.held >= HOLD:
            self.active = True
        elif self.held <= 0:
            self.active = False
        hands = sorted((np.asarray(p, dtype=np.float64)[:, :2] * (w, h) for p in points),
                       key=lambda p: p[9, 0])
        if not self.visible and self.active and len(hands) == 2:
            self.palms = hands
            self.lag, self.speed, self.missing = [0., 0.], [0., 0.], [0., 0.]
        if not self.palms:
            return False
        self.open = float(np.clip(self.open + (dt / 1.3 if self.active else -dt / .6), 0, 1))
        if not self.visible:
            self.palms = []
            return False
        self._follow(hands, pose, dt)
        if min(self.missing) > LOST:                    # обе руки убрали
            self.open, self.held, self.active, self.palms = 0., 0., False, []
            return False
        image[:] = clean
        for i, palm in enumerate(self.palms):
            if self.missing[i] <= LOST:
                self._draw(image, palm, self.lag[i], now + i * .9)
        return True

    def _follow(self, hands, pose, dt):
        """Привязать рты к ладоням; если рука на миг потерялась, рот ждёт на месте."""
        for i, palm in enumerate(self.palms):
            size = np.linalg.norm(palm[9] - palm[0])
            near = [hands[i]] if pose else \
                [p for p in hands if np.linalg.norm(p[9] - palm[9]) < 1.5 * size]
            self.missing[i] = 0. if near else self.missing[i] + dt
            move = 0.
            if near:
                new = min(near, key=lambda p: np.linalg.norm(p[9] - palm[9]))
                k = 1 - np.exp(-dt / .05)
                move = (new[9, 0] - palm[9, 0]) * k / max(size, 1)
                self.palms[i] = palm + (new - palm) * k
            # Язык как маятник: рука дёрнулась - кончик отстал и вернулся
            self.speed[i] += (-60 * self.lag[i] - 6 * self.speed[i]) * dt
            self.lag[i] = float(np.clip(self.lag[i] + self.speed[i] * dt - move, -.7, .7))

    def _mouth(self, gape, skin):
        """Рот в своих координатах: BGR, прозрачность и маска полости."""
        y, x = np.mgrid[-1:1:PATCH_H * 1j, -1:1:PATCH_W * 1j].astype(np.float32)
        x = x * 1.15
        arch = np.sqrt(np.clip(1 - (x / .80) ** 2, 0, 1))
        top = -.40 * gape * arch ** 1.2                         # края полости
        bottom = .52 * gape * arch ** 1.1
        full = np.sqrt(np.clip(1 - (x / .93) ** 2, 0, 1))
        bow = 1 - .22 * np.exp(-(x / .13) ** 2) + .12 * np.exp(-((np.abs(x) - .26) / .15) ** 2)
        upper = top - .20 * full * bow                          # внешние края губ
        lower = bottom + .25 * full ** .8
        soft = .025
        cavity = _smooth(y - top, 0, soft) * _smooth(bottom - y, 0, soft) * (arch > 0)
        lips = _smooth(y - upper, 0, .05) * _smooth(lower - y, 0, .05) * (full > 0)

        # Губы: выпуклый валик со складками и влажным бликом
        t_up = np.clip((y - upper) / np.maximum(top - upper, 1e-3), 0, 1)
        t_low = np.clip((y - bottom) / np.maximum(lower - bottom, 1e-3), 0, 1)
        t = np.where(y < (top + bottom) / 2, t_up, t_low)
        folds = cv2.resize(self.bumps[:3], (PATCH_W, PATCH_H), interpolation=cv2.INTER_CUBIC)
        shade = .62 + .45 * np.sin(np.pi * np.clip(t, .02, .98)) + .045 * folds
        shade = np.where(y < (top + bottom) / 2, shade * .86, shade)
        lip = skin * np.array([.66, .62, .92], np.float32)      # темнее и краснее кожи
        color = lip * shade[..., None]
        gleam = np.exp(-((t_low - .38) / .13) ** 2) * (y > bottom) * np.exp(-(x / .42) ** 2)
        color += (gleam * (.55 + .25 * folds) * 75 * skin.mean() / 150)[..., None]

        # Полость: глубже - темнее; сверху и снизу ряд зубов
        light = float(skin.mean()) / 170
        depth = np.clip(np.minimum(y - top, bottom - y) / max(.45 * gape, .05), 0, 1)
        inside = np.array([24, 18, 62], np.float32) * (1.15 - .85 * depth)[..., None] * light
        for edge, size, count in ((y - top, .17, 5.2), (bottom - y, .11, 6.2)):
            phase = np.abs((x * count) % 1 - .5) * 2            # 1 на стыке зубов
            length = size * (1 - .45 * phase ** 4) * arch
            tooth = _smooth(length - edge, 0, .03) * _smooth(edge, -.01, .02)
            ivory = np.array([176, 208, 222], np.float32) * light * (
                (1 - .45 * phase ** 6) * (.55 + .45 * arch) * np.clip(.55 + edge / size, 0, 1))[..., None]
            inside += (ivory - inside) * tooth[..., None]
        color += (inside - color) * cavity[..., None]

        # Кожа вокруг чуть втянута: мягкая тень без резкой границы
        away = np.maximum(np.maximum(upper - y, y - lower), 0) + np.maximum(np.abs(x) - .93, 0)
        crease = .38 * np.exp(-(away / .10) ** 2) * (1 - _smooth(np.abs(x), .95, 1.15))
        alpha = np.maximum(lips, cavity)
        out = alpha + crease * (1 - alpha)
        color = (color * alpha[..., None] + skin * .35 * (crease * (1 - alpha))[..., None]) \
            / np.maximum(out, 1e-3)[..., None]
        return np.clip(color, 0, 255), out, cavity

    def _draw(self, image, palm, lag, t):
        h, w = image.shape[:2]
        wrist, knuckles = palm[0], palm[[5, 9, 13, 17]].mean(0)
        axis = wrist - knuckles                                 # к запястью
        size = float(np.linalg.norm(axis))
        if size < 12:
            return
        centre = knuckles + axis * .42
        across = palm[17] - palm[5]
        if across[0] < 0:
            across = -across
        width = float(np.linalg.norm(across)) * 1.12
        gape = float(_smooth(self.open, .12, .5)) * (.92 + .08 * np.sin(t * 2.3))
        reach = float(_smooth(self.open, .35, 1.))
        reach *= 1 + .07 * np.sin(t * 1.7)

        # Цвет кожи и освещение берём с самой ладони
        r = max(3, int(size * .22))
        x0, y0 = int(centre[0]) - r, int(centre[1]) - r
        patch = image[max(0, y0):max(0, y0 + 2 * r), max(0, x0):max(0, x0 + 2 * r)]
        if patch.size == 0:
            return
        skin = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        light = float(np.clip(skin.mean() / 125, .35, 1.25))

        # Область кадра, куда поместятся рот и язык
        length = size * 1.4 * max(reach, .01)
        spread = .62 * width + .35 * size
        low = np.clip(centre - (spread, .8 * size), 0, (w, h)).astype(int)
        high = np.clip(centre + (spread, max(.8 * size, length + .15 * size)), 0, (w, h)).astype(int)
        if (high - low).min() < 8:
            return
        k = min(1., DETAIL / size)
        shape = tuple(int(v) for v in np.ceil((high - low) * k))
        k = np.array(shape) / (high - low)
        centre, axis, across = (centre - low) * k, axis * k, across * k
        size, width, length = size * k[0], width * k[0], length * k[0]

        # Слой копим отдельно: кадр = кадр * keep + paint
        keep = np.ones(shape[::-1], np.float32)
        paint = np.zeros((*shape[::-1], 3), np.float32)

        # Рот ложится на ладонь с её наклоном и поворотом
        color, alpha, cavity = self._mouth(gape, skin)
        alpha = alpha * float(_smooth(self.open, 0, .15))
        half_w, half_h = across / np.linalg.norm(across) * width * .5, axis * .42
        src = np.float32([[PATCH_W / 2, PATCH_H / 2], [PATCH_W, PATCH_H / 2], [PATCH_W / 2, PATCH_H]])
        affine = cv2.getAffineTransform(src, np.float32([centre, centre + half_w, centre + half_h]))
        color = cv2.warpAffine(color.astype(np.float32), affine, shape, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(alpha.astype(np.float32), affine, shape)
        cavity = cv2.warpAffine(cavity.astype(np.float32), affine, shape)
        paint += color * alpha[..., None]
        keep *= 1 - alpha
        if reach > .02:
            self._tongue(paint, keep, centre, axis / size, width, size, length, cavity, light, lag, t)

        full = tuple(int(v) for v in high - low)
        paint = cv2.resize(paint, full, interpolation=cv2.INTER_CUBIC)
        keep = cv2.resize(keep, full, interpolation=cv2.INTER_LINEAR)
        roi = image[low[1]:high[1], low[0]:high[0]]
        roi[:] = np.clip(roi * keep[..., None] + paint, 0, 255).astype(np.uint8)

    def _tongue(self, paint, keep, centre, down, width, size, length, cavity, light, lag, t):
        """Язык: осевая линия с волной, объём через нормали, влажные блики и тень."""
        rows, cols = keep.shape
        y, x = np.mgrid[0:rows, 0:cols].astype(np.float32)
        hang = down * .45 + np.array([0, .55])                  # сила тяжести тянет вниз
        hang = hang / max(np.linalg.norm(hang), 1e-6)
        side = np.array([hang[1], -hang[0]])
        root = centre - hang * size * .03
        px, py = x - root[0], y - root[1]
        s = (px * hang[0] + py * hang[1]) / length              # 0 у корня, 1 на кончике
        q = np.clip(s, 0, 1)
        wave = .11 * np.sin(t * 3.1 - q * 3.6) + .05 * np.sin(t * 5.3 - q * 6 + 1)
        bend = (wave * q ** 1.3 + lag * q ** 2) * length
        half = width * .235 * (.92 + .16 * np.sin(np.pi * q ** 1.3)) * (1 - .22 * q)
        tip = np.clip((s - .74) / .26, 0, 1)
        half = half * np.sqrt(np.clip(1 - tip ** 2.4, 0, 1)) + 1e-3
        u = (px * side[0] + py * side[1] - bend) / half         # -1..1 поперёк языка
        edge = np.clip((1 - np.abs(u)) * half / 1.5, 0, 1)      # сглаженный край ~1.5 px
        mask = edge * (s < 1) * _smooth(s * length, 0, size * .10)
        # Верхняя губа и зубы закрывают корень: выше середины язык виден только в полости
        below = _smooth((x - centre[0]) * down[0] + (y - centre[1]) * down[1], 0, size * .05)
        mask = mask * np.maximum(cavity, below)
        if mask.max() <= 0:
            return

        shadow = cv2.GaussianBlur(mask, (0, 0), max(1., size * .05))
        shift = np.float32([[1, 0, size * .05], [0, 1, size * .06]])
        shadow = cv2.warpAffine(shadow, shift, (cols, rows)) * (1 - mask)
        keep *= 1 - .42 * shadow
        paint *= (1 - .42 * shadow)[..., None]

        # Рельеф: округлая спинка, бороздка посередине, волны вдоль, сосочки
        v = np.clip(u, -1, 1)
        relief = np.sqrt(np.clip(1 - v ** 2, 0, 1)) * .62
        relief -= .13 * np.exp(-(v / .13) ** 2) * _smooth(q, .02, .2) * (1 - _smooth(q, .72, .95))
        relief += .06 * np.sin(q * 11 - t * 3.1) * (1 - v ** 2)
        height = relief * half
        grain = cv2.remap(self.bumps, (v * 50 + 64).astype(np.float32),
                          (q * length / max(width, 1) * 100).astype(np.float32) % 255,
                          cv2.INTER_LINEAR)
        height = cv2.GaussianBlur(height, (0, 0), max(.8, size * .012))
        height += grain * size * .0009
        gy, gx = np.gradient(height)
        norm = np.sqrt(gx * gx + gy * gy + 1)
        nx, ny, nz = -gx / norm, -gy / norm, 1 / norm
        diffuse = np.clip(nx * -.35 + ny * -.5 + nz * .79, 0, 1)
        half_vec = np.clip(nx * -.185 + ny * -.264 + nz * .947, 0, 1)
        wet = .42 * half_vec ** 70 + .13 * half_vec ** 14

        pale = _smooth(1 - np.abs(v), .1, .9) * .5 + .25 * q
        base = np.array([84, 74, 196], np.float32) + pale[..., None] * np.array([54, 58, 46], np.float32)
        base = base * (1 + .05 * grain)[..., None]
        base = base * (1 - .30 * np.exp(-(v / .09) ** 2) * (1 - _smooth(q, .6, .9)))[..., None]
        inner = .25 + .75 * _smooth(s * length, 0, size * .32)  # в глубине рта темно
        color = base * ((.30 + .85 * diffuse) * inner * light)[..., None]
        color += (wet * inner * light * 235)[..., None]
        paint += (color - paint) * mask[..., None]
        keep *= 1 - mask


palms = PalmMouths()
