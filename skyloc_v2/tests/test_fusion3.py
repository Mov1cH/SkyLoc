"""Tests de la fusion radar + camera + audio (sans carte, sans camera, sans ecran)."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyloc import fusion3 as f3  # noqa: E402

W, H, HFOV = 1280, 720, 70.0


class FakeTrack:
    def __init__(self, tid, x, y, alt=0.0, sl=0.3):
        self.id, self.x, self.y, self.alt, self.sl = tid, x, y, alt, sl

    @property
    def pos(self):
        return self.x, self.y

    @property
    def range(self):
        return math.hypot(self.x, self.y)

    @property
    def azimuth_deg(self):
        return math.degrees(math.atan2(self.x, self.y))

    def sigma_radial_lateral(self):
        return 0.05, self.sl


def person_box(t, height=1.7, width=0.5):
    fx = f3.fusion.focal_px(W, HFOV)
    u = W / 2 + fx * t.x / t.y
    hh, ww = fx * height / t.y, fx * width / t.y
    return ('person', 0.9, u - ww / 2, H / 2 - hh / 2, u + ww / 2, H / 2 + hh / 2)


def run(fu, tracks, dets, p_audio, seconds=5.0, dt=0.05):
    res, t = None, 0.0
    while t < seconds:
        audio = f3.AudioEvent(t, int(t / dt), p_audio, -30.0) if p_audio is not None else None
        res = fu.update(tracks, dets, audio, t, W, H, HFOV)
        t += dt
    return res


class TestParse(unittest.TestCase):
    def test_ligne_valide(self):
        ev = f3.parse_audio_line(b'$AUD,12,87,-31.5,182\r\n', now=3.0)
        self.assertEqual((ev.seq, ev.p_drone, ev.level_db, ev.f0_hz, ev.t), (12, 0.87, -31.5, 182.0, 3.0))

    def test_lignes_invalides(self):
        for line in ('', '$AUD,1,50,-3', '$XYZ,1,50,-3,0', '$AUD,a,50,-3,0', '$AUD,1,150,-3,0',
                     '$AUD,1,50,-3,-5'):
            self.assertIsNone(f3.parse_audio_line(line), line)


class TestFusion3(unittest.TestCase):
    def test_audio_seul_alerte_acoustique(self):
        res = run(f3.ThreeWayFusion(), [], [], 0.95)
        self.assertEqual(res.state, 'ACOUSTIQUE')
        self.assertTrue(res.audio_ok)

    def test_silence_ras(self):
        res = run(f3.ThreeWayFusion(), [], [], 0.05)
        self.assertEqual(res.state, 'RAS')

    def test_trois_capteurs_mieux_que_radar_seul(self):
        drone = FakeTrack(1, 0.5, 3.0, alt=1.8)
        seul = run(f3.ThreeWayFusion(), [drone], [], None).scores[0].p
        dets = [f3.drone_box(drone, W, H, HFOV, conf=0.7)]
        trois = run(f3.ThreeWayFusion(), [drone], dets, 0.9)
        self.assertGreater(trois.scores[0].p, seul)
        self.assertEqual(trois.scores[0].verdict, 'DRONE')
        self.assertEqual(trois.state, 'DRONE')
        self.assertLess(seul, f3.VERDICT_DRONE)        # l'altitude seule ne suffit pas

    def test_personne_vue_par_la_camera_pas_drone(self):
        humain = FakeTrack(2, -0.4, 3.0, alt=0.2)
        res = run(f3.ThreeWayFusion(), [humain], [person_box(humain)], 0.9)
        self.assertEqual(res.scores[0].verdict, 'cible')
        self.assertEqual(res.scores[0].parts['audio'], 0.0)   # l'audio ne va pas sur un humain

    def test_audio_partage_va_au_drone_pas_a_l_humain(self):
        humain, drone = FakeTrack(1, -1.0, 3.0, alt=0.2), FakeTrack(2, 1.0, 3.0, alt=1.8)
        res = run(f3.ThreeWayFusion(), [humain, drone], [person_box(humain)], 0.9)
        s = {x.id: x for x in res.scores}
        self.assertGreater(s[2].p, s[1].p)
        self.assertEqual(s[1].verdict, 'cible')

    def test_audio_perdu(self):
        fu = f3.ThreeWayFusion()
        old = f3.AudioEvent(0.0, 1, 0.95, -20.0)
        res = None
        for i in range(100):
            res = fu.update([], [], old, 0.05 * i + 3.0)
        self.assertFalse(res.audio_ok)
        self.assertEqual(res.state, 'RAS')

    def test_score_retombe_quand_les_preuves_disparaissent(self):
        drone = FakeTrack(1, 0.5, 3.0, alt=1.8)
        fu = f3.ThreeWayFusion()
        haut = run(fu, [drone], [f3.drone_box(drone, W, H, HFOV)], 0.9).scores[0].p
        drone.alt = 0.2
        bas = run(fu, [drone], [], 0.05).scores[0].p
        self.assertLess(bas, haut)

    def test_simulation_complete(self):
        out = f3.run_sim(verbose=False)
        # le drone simule vole a hauteur du radar (essai du 05/11) : le radar seul ne tranche pas,
        # c'est l'audio + la camera (14-34 s) qui doivent donner l'alarme
        self.assertIn('DRONE', [r.state for t, r in out if 14 <= t <= 34])
        self.assertEqual({r.state for t, r in out if t < 3}, {'RAS'})   # pas d'alarme au demarrage
        self.assertIn('ACOUSTIQUE', [r.state for t, r in out if 9 <= t < 14])


if __name__ == '__main__':
    unittest.main()
