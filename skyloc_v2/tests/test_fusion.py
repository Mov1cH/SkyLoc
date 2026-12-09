"""Tests du couplage radar <-> camera (sans carte, sans camera, sans ecran)."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyloc import fusion, sim  # noqa: E402

W, H, HFOV = 1280, 720, 70.0


class FakeTrack:
    def __init__(self, x, y, sl=0.3):
        self.x, self.y, self.sl = x, y, sl

    @property
    def range(self):
        return math.hypot(self.x, self.y)

    @property
    def azimuth_deg(self):
        return math.degrees(math.atan2(self.x, self.y))

    def sigma_radial_lateral(self):
        return 0.05, self.sl


def person_box(x, y, height=1.7, width=0.5):
    """Cadre YOLO d'une personne debout en (x, y), camera a hauteur de poitrine."""
    fx = fusion.focal_px(W, HFOV)
    u = W / 2 + fx * x / y
    hh, ww = fx * height / y, fx * width / y
    return ('person', 0.9, u - ww / 2, H / 2 - hh / 2, u + ww / 2, H / 2 + hh / 2)


class TestFusion(unittest.TestCase):
    def test_points_et_signe_x(self):
        p = fusion.to_skyloc_points(np.array([[1.0, 2.0, 0.1, -0.5]]), np.array([20.0]), x_sign=-1)
        self.assertEqual(p.shape, (1, 5))
        self.assertAlmostEqual(p[0, 0], -1.0)
        self.assertAlmostEqual(p[0, 4], 20.0)
        self.assertEqual(fusion.to_skyloc_points(np.zeros((0, 4)), None).shape, (0, 5))
        self.assertEqual(fusion.to_skyloc_points(np.zeros((2, 4)), None)[0, 4], 99.0)

    def test_periode_lue_dans_le_cfg(self):
        path = fusion.profile_cfg_path('humain')
        self.assertIsNotNone(path)
        with open(path) as f:
            self.assertAlmostEqual(fusion.frame_period_from_cfg(f.read().splitlines()), 0.05)

    def test_chaine_radar_identique_a_la_v2(self):
        frames, truth = sim.simulate('couloir', seed=0)
        rt = fusion.RadarTracking('humain', roi_x=(-1.0, 1.3))
        seen, err = 0, []
        for fr, tr in zip(frames, truth):
            conf = rt.step(fr['frame'], fr['points'])
            if conf:
                seen += 1
                _, tx, ty, _ = tr[0]
                err.append(min(math.hypot(t.pos[0] - tx, t.pos[1] - ty) for t in conf))
        self.assertGreater(seen / len(frames), 0.9)
        self.assertLess(np.median(err), 0.4)

    def test_association_cadre_piste(self):
        tracks = [FakeTrack(1.0, 4.0), FakeTrack(-1.5, 2.5)]
        dets = [person_box(-1.5, 2.5), ('drone', 0.8, 0, 0, 10, 10), person_box(1.0, 4.0)]
        m = fusion.match_boxes(dets, tracks, W, H, HFOV)
        self.assertIs(m[0], tracks[1])
        self.assertIs(m[2], tracks[0])
        self.assertNotIn(1, m)

    def test_cadre_trop_petit_ou_hors_angle_refuse(self):
        t = [FakeTrack(0.0, 2.0)]
        self.assertEqual(fusion.match_boxes([person_box(0.0, 8.0)], t, W, H, HFOV), {})  # 4x trop loin
        self.assertEqual(fusion.match_boxes([person_box(2.5, 2.0)], t, W, H, HFOV), {})  # 50 deg a cote

    def test_personne_coupee_par_le_bord(self):
        _, c, x1, y1, x2, y2 = person_box(0.0, 1.0)          # tres pres : le cadre deborde
        box = ('person', c, x1, max(y1, 0), x2, min(y2, H))
        self.assertEqual(len(fusion.match_boxes([box], [FakeTrack(0.0, 1.0)], W, H, HFOV)), 1)

    def test_projection(self):
        u, v, ok = fusion.project([[0, 3, 0], [1, 3, 0], [0, -1, 0]], W, H, HFOV)
        self.assertAlmostEqual(u[0], W / 2)
        self.assertGreater(u[1], W / 2)               # a droite dans le repere reel = a droite a l'image
        self.assertFalse(ok[2])


if __name__ == '__main__':
    unittest.main()
