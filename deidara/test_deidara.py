"""python -m unittest deidara.test_deidara"""
import unittest

import numpy as np

import akatsuki
from deidara import synthetic
from deidara.katsu import DURATION, Katsu, seal_ok
from deidara.mouths import PalmMouths, crossed_palms


def hand(angle):
    """Плоская рука, где между указательным и средним пальцами angle градусов."""
    points = np.full((21, 3), .5)
    a = np.radians(angle)
    points[5], points[8] = (.45, .5, 0), (.45, .3, 0)
    points[9], points[12] = (.5, .5, 0), (.5 + .2 * np.sin(a), .5 - .2 * np.cos(a), 0)
    return points.tolist()


def palm(x, thumb, tilt=0):
    """Раскрытая ладонь в точке x, thumb: -1 большой палец слева, +1 справа."""
    points = np.zeros((21, 3))
    points[1:5] = [[.05, -.04, 0], [.10, -.08, 0], [.13, -.12, 0], [.16, -.15, 0]]
    for i, side in enumerate((.06, .02, -.02, -.06)):
        points[5 + 4 * i:9 + 4 * i] = [[side, -.15 - .05 * j, 0] for j in range(4)]
    points[:, 0] *= thumb
    a = np.radians(tilt)
    points[:, :2] = points[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return (points + [x, .7, 0]).tolist()


CROSSED = [palm(.3, -1), palm(.7, 1)]


class DeidaraTest(unittest.TestCase):
    def test_seal_needs_one_hand_with_joined_fingers(self):
        self.assertTrue(seal_ok([hand(3)], 480, 480))
        self.assertFalse(seal_ok([hand(15)], 480, 480))
        self.assertFalse(seal_ok([hand(3), hand(3)], 480, 480))
        self.assertFalse(seal_ok([], 480, 480))

    def test_synthetic_uses_team_format(self):
        x, y = synthetic.dataset(60)
        self.assertEqual(x.shape, (60, 128))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[y == 1, 64] == 0).all())     # у печати нет второй руки
        self.assertTrue(np.array_equal(x, synthetic.dataset(60)[0]))

    def test_effect_draws_every_frame(self):
        for size in ((480, 640, 3), (720, 1280, 3), (477, 635, 3)):
            effect = Katsu()
            for t in np.arange(0, DURATION, .1):
                image = np.full(size, 90, np.uint8)
                effect(image, [hand(3)] if t < .5 else [], t)   # рука может пропасть
                self.assertEqual(image.shape, size)
                if t < 1.7:
                    self.assertTrue((image != 90).any(), t)

    def test_new_launch_starts_from_new_hand(self):
        effect, image = Katsu(), np.zeros((480, 640, 3), np.uint8)
        effect(image, [hand(3)], 0)
        first = effect.start.copy()
        effect(image, [hand(3)], 1)
        effect(image, [(np.array(hand(3)) + [.3, 0, 0]).tolist()], 0)
        self.assertGreater(effect.start[0], first[0])

    def test_crossed_palms(self):
        size = (480, 480)
        self.assertTrue(crossed_palms(CROSSED, [.9, -.9], *size))
        self.assertTrue(crossed_palms(CROSSED[::-1], [-.9, .9], *size))      # порядок рук любой
        self.assertTrue(crossed_palms([palm(.3, -1, -35), palm(.7, 1, 35)], [.9, -.9], *size))
        self.assertFalse(crossed_palms(CROSSED, [-.9, .9], *size))           # тыльные стороны
        self.assertFalse(crossed_palms([palm(.3, 1), palm(.7, -1)], [-.9, .9], *size))  # без скрещивания
        self.assertFalse(crossed_palms([palm(.3, -1, 90), palm(.7, 1, -90)], [.9, -.9], *size))
        self.assertFalse(crossed_palms(CROSSED[:1], [.9], *size))

    def test_mouths_open_and_close(self):
        mouths, clean = PalmMouths(), np.full((480, 640, 3), 120, np.uint8)
        shown = []
        for i in range(120):
            points, sides = (CROSSED, [.9, -.9]) if i < 60 else ([], [])
            image = clean.copy()
            shown.append(mouths(image, clean, points, sides, i / 30))
            self.assertEqual(shown[-1], mouths.visible)
            self.assertEqual(shown[-1], bool((image != clean).any()) or 0 < mouths.open < .06)
        self.assertFalse(any(shown[:6]))
        self.assertTrue(all(shown[12:60]))
        self.assertFalse(any(shown[100:]))

    def test_mouths_follow_fast_hands(self):
        mouths, clean = PalmMouths(), np.full((480, 640, 3), 120, np.uint8)
        moved = (np.array(CROSSED) - [0, .3, 0]).tolist()
        for i in range(100):
            points = CROSSED if i < 50 else [] if i < 53 else moved
            mouths(clean.copy(), clean, points, [.9, -.9][:len(points)], i / 30)
        self.assertTrue(mouths.visible)
        self.assertAlmostEqual(mouths.palms[0][9, 1], moved[0][9][1] * 480, delta=2)

    def test_mouths_survive_edges(self):
        clean = np.full((477, 635, 3), 120, np.uint8)
        for shift in ((-.35, 0), (.4, 0), (0, .35), (0, -.6)):
            mouths = PalmMouths()
            points = (np.array(CROSSED) + [*shift, 0]).tolist()
            for i in range(60):
                mouths(clean.copy(), clean, points, [.9, -.9], i / 30)

    def test_other_effects_still_work(self):
        for name in akatsuki.CHARACTERS:
            image = np.zeros((480, 640, 3), np.uint8)
            akatsuki.render(image, name, [hand(3)], .5)
            self.assertTrue(image.any(), name)


if __name__ == "__main__":
    unittest.main()
