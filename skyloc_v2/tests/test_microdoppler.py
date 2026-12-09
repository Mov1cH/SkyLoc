"""Carte distance-vitesse de l'AWR1843 et signature des helices (sans carte radar)."""
import contextlib
import io
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyloc import fusion3 as f3  # noqa: E402
from skyloc import microdoppler as md  # noqa: E402
from skyloc import profiles, radar_config as rc, recording, sim, uart  # noqa: E402

GEO = md.geometry_from_cfg(rc.cfg_text(profiles.get('drone_doppler').radar))


class FakeTrack:
    def __init__(self, tid, r, vr, alt=0.0, az_deg=0.0):
        self.id, self.r, self.vr, self.alt = tid, r, vr, alt
        self.x, self.y = r * math.sin(math.radians(az_deg)), r * math.cos(math.radians(az_deg))

    @property
    def range(self):
        return self.r

    @property
    def pos(self):
        return self.x, self.y

    @property
    def azimuth_deg(self):
        return math.degrees(math.atan2(self.x, self.y))

    def vr_pred(self):
        return self.vr

    def sigma_radial_lateral(self):
        return 0.05, 0.3


def signatures(targets, seeds=30):
    out = []
    for s in range(seeds):
        raw = md.sim_heatmap(GEO, targets, np.random.default_rng(s))
        _, r, vr, _ = targets[0]
        out.append(md.prop_signature(md.to_matrix(raw, GEO), GEO, r, vr))
    return np.array(out)


class TestConfig(unittest.TestCase):
    def test_profil_drone_inchange(self):
        lines = rc.cfg_text(profiles.get('drone').radar).splitlines()
        self.assertIn('guiMonitor -1 1 0 0 0 0 1', lines)
        self.assertIn('frameCfg 0 2 64 0 50 1 0', lines)
        self.assertIsNone(md.geometry_from_cfg('\n'.join(lines)))

    def test_profil_drone_doppler(self):
        d = rc.design(profiles.get('drone_doppler').radar)
        text = rc.cfg_text(profiles.get('drone_doppler').radar)
        self.assertIn('guiMonitor -1 1 0 0 0 1 1', text.splitlines())
        self.assertEqual(d.n_loops, 32)
        self.assertGreaterEqual(d.frame_ms, rc.min_frame_ms_for_heatmap(d.n_samples, d.n_loops))
        # la carte passe sur la liaison serie dans la duree d'une trame
        self.assertLess((rc.heatmap_bytes(d.n_samples, d.n_loops) + rc.POINTS_BYTES) * 10 / rc.DATA_BAUD,
                        d.frame_ms / 1000)

    def test_geometrie_lue_dans_la_cfg(self):
        d = rc.design(profiles.get('drone_doppler').radar)
        self.assertEqual((GEO.n_range, GEO.n_doppler), (d.n_samples, d.n_loops))
        self.assertAlmostEqual(GEO.range_res, d.range_res, places=4)
        self.assertAlmostEqual(GEO.vel_res, d.vel_res, places=4)


class TestTrames(unittest.TestCase):
    def test_tlv5_aller_retour(self):
        pts = np.array([[0.5, 3.0, 0.2, -0.4, 15.0]])
        hm = md.sim_heatmap(GEO, [('drone', 3.0, 0.0, 15)], np.random.default_rng(1))
        raw = uart.encode_frame(pts, 9, heatmap=hm) + uart.encode_frame(pts, 10)
        frames, _ = uart.split_frames(raw)
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0]['heatmap'], hm)
        self.assertNotIn('heatmap', frames[1])
        np.testing.assert_allclose(frames[0]['points'][:, :4], pts[:, :4], atol=1e-5)

    def test_enregistrement_garde_les_cartes(self):
        hm = md.sim_heatmap(GEO, [], np.random.default_rng(2))
        frames = [{'frame': 1, 'points': np.zeros((0, 5))},
                  {'frame': 2, 'points': np.ones((2, 5)), 'heatmap': hm}]
        with tempfile.TemporaryDirectory() as d:
            p = recording.save(os.path.join(d, 's.npz'), frames, {'profil': 'drone_doppler'})
            back, meta = recording.load(p)
        self.assertNotIn('heatmap', back[0])
        np.testing.assert_array_equal(back[1]['heatmap'], hm)
        self.assertEqual(meta['profil'], 'drone_doppler')


class TestSignature(unittest.TestCase):
    def test_orientation_de_la_carte(self):
        raw = md.sim_heatmap(GEO, [('point', 4.0, 2.0, 30)], np.random.default_rng(3))
        m = md.to_matrix(raw, GEO)
        i, k = np.unravel_index(np.argmax(m), m.shape)
        self.assertAlmostEqual(i * GEO.range_res, 4.0, delta=GEO.range_res)
        self.assertAlmostEqual(GEO.velocities()[k], 2.0, delta=GEO.vel_res)

    def test_drone_au_snr_mesure_le_05_11(self):
        s = signatures([('drone', 3.0, 0.0, 14)])
        self.assertGreater(np.mean(s > f3.PROP_HI - 0.2), 0.9)

    def test_personne_et_bruit(self):
        for tg in ([('personne', 3.0, 1.2, 20)], [('personne', 2.5, 2.5, 30)], [('point', 3.0, 0.5, 35)]):
            s = signatures(tg)
            self.assertGreater(np.mean(s < f3.PROP_HI - 0.2), 0.9, tg)

    def test_signature_par_piste(self):
        raw = md.sim_heatmap(GEO, [('drone', 2.5, 0.2, 16), ('personne', 5.0, 1.0, 22)],
                             np.random.default_rng(4))
        sig = md.track_signatures(raw, GEO, [FakeTrack(1, 2.5, 0.2), FakeTrack(2, 5.0, 1.0),
                                             FakeTrack(3, 20.0, 0.0)])
        self.assertGreater(sig[1], sig[2])
        self.assertNotIn(3, sig)                                   # hors de la carte
        self.assertEqual(md.track_signatures(None, GEO, [FakeTrack(1, 2.5, 0.2)]), {})
        self.assertEqual(md.track_signatures(raw[:-1], GEO, [FakeTrack(1, 2.5, 0.2)]), {})


class TestFusionHelices(unittest.TestCase):
    def run_fu(self, track, prop, p_audio=None, seconds=4.0, dt=0.17):
        fu, t, res = f3.ThreeWayFusion(), 0.0, None
        while t < seconds:
            audio = f3.AudioEvent(t, 0, p_audio, -30.0) if p_audio is not None else None
            res = fu.update([track], [], audio, t, prop={track.id: prop})
            t += dt
        return res.scores[0]

    def test_drone_a_hauteur_du_radar(self):
        # le cas du 05/11 : sans altitude, le radar seul reconnait maintenant les helices
        s = self.run_fu(FakeTrack(1, 3.0, 0.0, alt=0.1), prop=1.8)
        self.assertIn(s.verdict, ('PROBABLE', 'DRONE'))
        self.assertGreater(s.parts['helices'], 2.0)
        self.assertEqual(self.run_fu(FakeTrack(1, 3.0, 0.0, alt=0.1), prop=1.8, p_audio=0.9).verdict, 'DRONE')

    def test_personne_sans_helices(self):
        s = self.run_fu(FakeTrack(1, 3.0, 1.2, alt=0.1), prop=0.3)
        self.assertEqual(s.verdict, 'cible')
        self.assertLess(s.parts['helices'], 0)


class TestCommandeHeatmap(unittest.TestCase):
    def setUp(self):
        from skyloc import tracker
        self._fp = tracker.FRAME_PERIOD        # la commande le regle sur 170 ms : a remettre

    def tearDown(self):
        from skyloc import tracker
        tracker.FRAME_PERIOD = self._fp

    def test_rejeu_et_image(self):
        frames, _ = sim.simulate('drone', duration=12.0, seed=0)
        rng = np.random.default_rng(5)
        for f in frames:
            f['heatmap'] = md.sim_heatmap(GEO, [('drone', 3.5, 0.0, 15)], rng)
        import run
        with tempfile.TemporaryDirectory() as d:
            p = recording.save(os.path.join(d, 'session_test.npz'), frames,
                               {'profil': 'drone_doppler', 'cfg': rc.cfg_text(profiles.get('drone_doppler').radar)})
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                run.main(['heatmap', p, '--image', '3'])
            self.assertTrue(any(n.endswith('.png') for n in os.listdir(d)))
        self.assertIn('avec carte distance-vitesse', out.getvalue())


if __name__ == '__main__':
    unittest.main()
