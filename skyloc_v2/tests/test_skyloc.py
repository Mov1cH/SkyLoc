"""Tests : python -m unittest discover tests   (sans la carte)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyloc import evaluate, pipeline, profiles, radar_config, recording, sim, uart  # noqa: E402
from skyloc import tracker as trk  # noqa: E402


class TestUart(unittest.TestCase):
    def test_encode_decode_et_flux_coupe(self):
        pts = np.array([[1.0, 2.0, 0.1, -0.5, 20.0], [0.0, 4.0, 0.0, 1.0, 15.5]])
        raw = b'\x00junk' + uart.encode_frame(pts, 7) + uart.encode_frame(pts[:1], 8)
        frames, rest = uart.split_frames(raw[:30])                 # trame incomplete
        self.assertEqual(frames, [])
        frames, rest = uart.split_frames(rest + raw[30:])
        self.assertEqual([f['frame'] for f in frames], [7, 8])
        np.testing.assert_allclose(frames[0]['points'], pts, atol=0.06)
        f = uart.decode_frame(uart.encode_frame(pts, 1)[40:], 1, 2, x_sign=-1)
        self.assertAlmostEqual(f['points'][0, 0], -1.0, places=4)


class TestRadarConfig(unittest.TestCase):
    def test_profils_respectent_le_besoin_et_les_limites(self):
        for p in (profiles.HUMAN, profiles.DRONE):
            d = radar_config.design(p.radar)
            self.assertGreaterEqual(d.max_range, p.radar.max_range * 0.99)
            self.assertGreaterEqual(d.max_velocity, p.radar.max_velocity * 0.95)
            self.assertLessEqual(d.fs_ksps, radar_config.FS_MAX_KSPS)
            self.assertLessEqual(d.slope, radar_config.SLOPE_MAX)
            self.assertLessEqual(d.slope * d.ramp_us, radar_config.SWEEP_MAX_MHZ)
            self.assertLessEqual(d.n_samples * 12 * d.n_loops * 4, radar_config.CUBE_MAX_BYTES)
            self.assertLess(d.duty, 0.6)
            txt = radar_config.cfg_text(p.radar)
            self.assertIn('sensorStart', txt)
            self.assertIn(f'profileCfg 0 77 7 5 {d.ramp_us:g}', txt)


class TestRecording(unittest.TestCase):
    def test_aller_retour_npz(self):
        frames, _ = sim.simulate('couloir', duration=2.0)
        with tempfile.TemporaryDirectory() as d:
            p = recording.save(os.path.join(d, 's.npz'), frames, {'profil': 'humain'})
            back, meta = recording.load(p)
        self.assertEqual(len(back), len(frames))
        self.assertEqual(meta['profil'], 'humain')
        np.testing.assert_allclose(back[5]['points'], frames[5]['points'], atol=1e-4)


class TestPipeline(unittest.TestCase):
    def test_decor_appris_et_masque(self):
        prof = profiles.HUMAN
        fe = pipeline.Frontend(prof)
        wall = np.array([[1.0, 5.0, 0.2, 0.0, 20.0]])
        for _ in range(60):
            fe.process(wall, 0.05)
        self.assertFalse(fe.kept.any())
        self.assertTrue(fe.is_clutter.all())
        moving = np.array([[1.0, 5.0, 0.2, 0.8, 20.0]])
        fe.process(moving, 0.05)
        self.assertTrue(fe.kept.all())                  # ce qui bouge n'est jamais masque


class TestSuivi(unittest.TestCase):
    """Garde-fous : un changement qui degrade ces chiffres doit etre justifie."""

    def score(self, scenario, prof, seeds=(0, 1)):
        r = [evaluate.score(evaluate.run_chain(*[sim.simulate(scenario, seed=s)[0]], prof),
                            sim.simulate(scenario, seed=s)[1]) for s in seeds]
        return {k: np.mean([x[k] for x in r]) for k in ('couverture_%', 'fausses_pistes_trames',
                                                        'ids_par_cible')}

    def test_couloir_humain(self):
        s = self.score('couloir', profiles.get('humain', roi_x=(-1.0, 1.3)))
        self.assertGreater(s['couverture_%'], 95)
        self.assertLess(s['fausses_pistes_trames'], 50)
        self.assertLessEqual(s['ids_par_cible'], 1.5)

    def test_drone_proche(self):
        s = self.score('drone', profiles.DRONE)
        self.assertGreater(s['couverture_%'], 60)

    def test_precision_distance(self):
        frames, truth = sim.simulate('couloir', seed=0)
        s = evaluate.score(evaluate.run_chain(frames, profiles.HUMAN), truth)
        for lo, hi, n, er, el in s['erreur_par_distance']:
            self.assertLess(er, 0.25)                    # distance : quelques cm

    def test_piste_figee_seulement_si_lente(self):
        prof = profiles.HUMAN
        tr = trk.Tracker(prof)
        c = {'x': 0.0, 'y': 3.0, 'r': 3.0, 'az': 0.0, 'vr': 1.5, 'alt': 0, 'n': 3, 'snr': 30,
             'v_abs': 1.5, 'spread': 0.5}
        for f in range(10):
            c = dict(c, y=3.0 + 0.075 * f, r=3.0 + 0.075 * f)
            tr.step([c], f)
        self.assertTrue(tr.tracks[0].confirmed)
        for f in range(10, 10 + int(prof.lost_after_s / trk.FRAME_PERIOD) + 2):
            tr.step([], f)
        self.assertEqual(tr.tracks, [])                  # perdue en mouvement : pas figee 4 s


if __name__ == '__main__':
    unittest.main()
