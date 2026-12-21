"""Стартовая модель Дейдары на синтетических руках.

Рука строится как 3D-скелет из 21 точки, пальцы сгибаются в суставах, затем
скелет поворачивается, проецируется в кадр и проходит через общую функцию
features() из akatsuki.py. Записей людей здесь нет, это только старт:
итоговую модель нужно обучать на своих записях (см. deidara/README.md).

    python -m deidara.synthetic    # обучить local_models/deidara.joblib
"""
import argparse

import numpy as np

from akatsuki import FEATURE_VERSION, MODELS, features

FINGERS = ("index", "middle", "ring", "pinky")
# Основания пальцев и длины фаланг в долях длины ладони (запястье - точка 9).
BASES = np.array([[-.26, .95, 0], [0, 1, 0], [.21, .94, 0], [.40, .82, 0]])
BONES = np.array([[.46, .28, .22], [.52, .32, .23], [.48, .30, .23], [.37, .22, .20]])
# Сгиб трёх суставов в градусах (от, до).
STRAIGHT = ((-8, 22), (0, 16), (0, 12))
CURLED = ((55, 95), (75, 112), (30, 75))
HALF = ((10, 50), (35, 75), (20, 50))

# Какие пальцы выпрямлены в обычных жестах (указательный, средний, безымянный, мизинец).
OTHER_POSES = {
    "palm": "1111", "fist": "0000", "one": "1000", "middle": "0100", "pinky": "0001",
    "rock": "1001", "three": "1110", "three_low": "0111", "ring_middle": "0110",
    "gun": "1000", "grab": "hhhh", "hook_two": "hh00", "one_half": "1h00", "half_one": "h100",
}


def rot(axis, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                     "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def skeleton(rng, state, spread, thumb):
    """Рука ладонью к +z, пальцы вверх по +y. spread - разворот пальцев в градусах."""
    pts = np.zeros((21, 3))
    scale = rng.normal(1, .05, (4, 1))
    for i in range(4):
        bends = {"1": STRAIGHT, "0": CURLED, "h": HALF}[state[i]]
        base = BASES[i] * rng.normal(1, .03, 3)
        side = rot("z", -spread[i])
        pts[5 + 4 * i] = p = base
        angle = 0
        for j, length in enumerate(BONES[i] * scale[i]):
            angle += rng.uniform(*bends[j])
            p = p + side @ rot("x", angle) @ np.array([0, length, 0])
            pts[6 + 4 * i + j] = p
    # Большой палец задаём опорными точками: прижат к согнутым, вдоль ладони или в сторону.
    path = {
        "folded": [[-.22, .22, .10], [-.36, .48, .24], [-.18, .70, .42], [.05, .78, .46]],
        "along": [[-.22, .22, .05], [-.40, .50, .10], [-.42, .78, .14], [-.38, 1.0, .16]],
        "out": [[-.24, .18, .04], [-.50, .40, .08], [-.76, .58, .08], [-.98, .74, .06]],
    }[thumb]
    pts[1:5] = np.array(path) + rng.normal(0, .06, (4, 3))
    return pts


def project(rng, pts, view, mirror):
    """Поворот руки и перевод в координаты MediaPipe: x, y от 0 до 1, z от запястья."""
    yaw, pitch, roll = view
    if mirror:
        pts = pts * [-1, 1, 1]
    pts = pts @ (rot("z", roll) @ rot("x", pitch) @ rot("y", yaw)).T
    depth = rng.uniform(4, 9)                       # расстояние до камеры в ладонях
    pts = pts.copy()
    pts[:, :2] *= (depth / (depth - pts[:, 2]))[:, None]
    pts[:, :2] += rng.normal(0, .018, (21, 2))      # шум детектора
    pts[:, 2] = pts[:, 2] * rng.uniform(.5, 1.2) + rng.normal(0, .04, 21)
    pts[:, 2] -= pts[0, 2]
    return pts


def to_frame(rng, hands):
    """Руки в общих координатах -> списки точек, как отдаёт MediaPipe."""
    size = rng.uniform(.10, .26)                    # ладонь в долях ширины кадра
    aspect = rng.choice([4 / 3, 16 / 9])
    centre = rng.uniform(.3, .7, 2)
    return [np.stack([centre[0] + h[:, 0] * size,
                      centre[1] - h[:, 1] * size * aspect,
                      -h[:, 2] * size], axis=1) for h in hands]


def random_view(rng, max_roll=25, max_yaw=60):
    """Ладонь или тыльная сторона к камере. Ребром пальцы сливаются, и печать
    не отличить от «пис», поэтому для них разворот ограничен max_yaw."""
    yaw = rng.uniform(-max_yaw, max_yaw) + rng.choice([0, 180])
    return yaw, rng.normal(0, 12), rng.uniform(-max_roll, max_roll)


def katsu(rng, view=None):
    """Печать: указательный и средний вместе вверх, остальные прижаты."""
    gap = rng.uniform(-5, 5)
    tilt = rng.normal(0, 4)
    spread = [tilt - gap / 2, tilt + gap / 2, rng.normal(2, 4), rng.normal(5, 5)]
    pts = skeleton(rng, "1100", spread, rng.choice(["folded", "along"], p=[.6, .4]))
    return project(rng, pts, view or random_view(rng), rng.random() < .5)


def other(rng):
    """Одна рука, не печать. «Пис» сюда не входит: по сырым координатам лес
    путает его с печатью, поэтому его отсекает seal_ok() в katsu.py."""
    kind = rng.random()
    if kind < .12:                                  # два пальца вбок или вниз
        view = (rng.uniform(-60, 60) + rng.choice([0, 180]), rng.normal(0, 12),
                rng.choice([-1, 1]) * rng.uniform(60, 180))
        return katsu(rng, view)
    if kind < .28:                                  # два пальца и отставленный большой
        gap = rng.uniform(0, 30)
        pts = skeleton(rng, "1100", [-gap / 2, gap / 2, 3, 6], "out")
    else:
        name = rng.choice(list(OTHER_POSES))
        gap = rng.uniform(0, 12)
        thumb = "out" if name == "gun" else rng.choice(["folded", "along", "out"])
        pts = skeleton(rng, OTHER_POSES[name], np.array([-1, 0, 1, 2]) * gap, thumb)
    # Остальные жесты бывают под любым наклоном
    view = random_view(rng, 180 if rng.random() < .3 else 45, 90)
    return project(rng, pts, view, rng.random() < .5)


def two_hands(rng):
    """Две руки: печать тигра Итачи, челюсти Кисаме или случайные позы."""
    kind = rng.random()
    if kind < .4:                                   # ладони рядом, пальцы вверх
        state = rng.choice(["1100", "1000", "1111"])
        turn = rng.uniform(50, 100)
        left = project(rng, skeleton(rng, state, rng.normal(0, 3, 4), "along"),
                       (turn, rng.normal(0, 10), rng.normal(0, 10)), False)
        right = project(rng, skeleton(rng, state, rng.normal(0, 3, 4), "along"),
                        (-turn, rng.normal(0, 10), rng.normal(0, 10)), True)
        shift = np.array([rng.uniform(.1, .7), rng.normal(0, .1), 0])
    elif kind < .7:                                 # горизонтальные ладони друг над другом
        left = project(rng, skeleton(rng, "1111", rng.normal(0, 4, 4), "along"),
                       (rng.uniform(-90, 90), rng.normal(0, 15), 90 + rng.normal(0, 15)), False)
        right = project(rng, skeleton(rng, "1111", rng.normal(0, 4, 4), "along"),
                        (rng.uniform(-90, 90), rng.normal(0, 15), -90 + rng.normal(0, 15)), True)
        shift = np.array([rng.uniform(-1, 1), rng.uniform(.6, 2), 0])
    else:
        left, right = other(rng), other(rng)
        shift = np.array([rng.uniform(1, 4), rng.normal(0, .7), 0])
    return [left, right + shift]


def dataset(count=12000, seed=42):
    """X, y, где y=1 - печать Дейдары. Печати - треть набора."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(count):
        if i % 3 == 0:
            hands = [katsu(rng)]
        else:
            hands = two_hands(rng) if rng.random() < .25 else [other(rng)]
        X.append(features(to_frame(rng, hands)))
        y.append(int(i % 3 == 0))
    return np.asarray(X), np.asarray(y)


def main():
    parser = argparse.ArgumentParser(description="Train the starter Deidara model on synthetic hands")
    parser.add_argument("--count", type=int, default=12000)
    parser.add_argument("--force", action="store_true", help="overwrite an existing model")
    args = parser.parse_args()
    path = MODELS / "deidara.joblib"
    if path.exists() and not args.force:
        raise SystemExit(f"{path.name} already exists. Use --force to replace it.")
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    X, y = dataset(args.count)
    # Параметры те же, что в akatsuki.py train
    model = RandomForestClassifier(n_estimators=160, max_depth=16, class_weight="balanced",
                                   random_state=42, n_jobs=-1).fit(X, y)
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"version": FEATURE_VERSION, "character": "deidara", "source": "synthetic",
                 "model": model}, path)
    print("Starter model saved: local_models/deidara.joblib (synthetic hands, no real people)")


if __name__ == "__main__":
    main()
