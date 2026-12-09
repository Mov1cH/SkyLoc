"""Chaine carte -> PC sans carte : un faux port serie (pty) remplace l'USB de la STWIN.

Si le test C du firmware est compile (firmware/stwin_audio/test, `make`), ses vraies lignes $AUD
sont envoyees ; sinon des lignes ecrites a la main. macOS / Linux uniquement (pty).
"""
import os
import subprocess
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyloc import fusion3 as f3  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_TEST = os.path.join(HERE, 'firmware', 'stwin_audio', 'test', 'test_drone_audio')


def firmware_lines(scenario):
    if os.path.isfile(C_TEST) and os.access(C_TEST, os.X_OK):
        out = subprocess.run([C_TEST, '--lines', scenario], capture_output=True, check=True).stdout
        return out.splitlines(keepends=True)
    p = 98 if 'drone' in scenario else 1
    return [f'$AUD,{i},{p if i > 15 else 0},-30.0,{180 if p > 50 else 0}\r\n'.encode() for i in range(60)]


@unittest.skipIf(os.name != 'posix', 'pty indisponible')
class TestAudioLink(unittest.TestCase):
    def _feed(self, lines, drop=()):
        master, slave = os.openpty()
        link = f3.AudioLink(os.ttyname(slave)).start()
        time.sleep(0.3)
        for i, line in enumerate(lines):
            if i not in drop:
                os.write(master, line)
        os.write(master, b'ligne cassee\r\n$AUD,1,2\r\n')
        deadline = time.time() + 3
        while time.time() < deadline and (link.last is None or link.last.seq < len(lines) - 1):
            time.sleep(0.05)
        link.stop()
        time.sleep(0.6)
        os.close(master)
        os.close(slave)
        return link

    def test_drone_depuis_le_firmware(self):
        lines = firmware_lines('drone')
        self.assertTrue(all(f3.parse_audio_line(x) for x in lines), 'ligne du firmware illisible')
        link = self._feed(lines, drop={30, 31, 32})
        self.assertEqual(link.last.seq, len(lines) - 1)
        self.assertGreater(link.last.p_drone, 0.8)
        self.assertGreater(link.last.f0_hz, 150)
        self.assertEqual(link.lost, 3)          # trous dans la numerotation detectes
        self.assertEqual(link.bad, 2)           # lignes invalides ignorees

    def test_fond_puis_fusion(self):
        link = self._feed(firmware_lines('fond'))
        self.assertLess(link.last.p_drone, 0.1)
        ev = link.last
        res = f3.ThreeWayFusion().update([], [], ev, ev.t + 0.1)
        self.assertEqual(res.state, 'RAS')


if __name__ == '__main__':
    unittest.main()
