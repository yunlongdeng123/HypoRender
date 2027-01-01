"""CPU self-test. Uses a synthetic camera and generated fixtures in a temporary folder."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff as h
from handoff import cv2, np


def fixture():
    box = dict(center_m=[0, 0, 10], half_m=[1, 1, 2], axes=np.eye(3).tolist(),
               K=[[200, 0, 240], [0, 200, 160], [0, 0, 1]])
    g = np.zeros((4, *h.SHAPE), 'f')
    g[1:3] = 1.
    g[3] = 20.
    identity = g.copy()
    identity[:, 146:175, 220:261] = np.array([1, 0, 1, 8.])[:, None, None]
    g[3, 160, 240] = 10.   # Opaque material inside the former volume.
    g[3, 160, 248] = 6.    # Existing foreground in front of that volume.
    g[1:3, 154, 240] = .3  # Weak background.
    g[1:3, 10, 10] = 0.    # Outside this edit.
    g[1, 166, 245] = 0.    # A second visible actor.
    moved = g.copy()
    moved[0, 160, 240] = 1.
    moved[1, 160, 240] = 0.
    return box, identity, g, moved


class HandoffTest(unittest.TestCase):
    def test_masks(self):
        b, src, d, moved = fixture()
        near, far = h.source_volume(b, src[0] >= .5)
        self.assertEqual((near[160, 240], far[160, 240]), (8., 12.))
        m = h.masks(src, d, d, b)
        self.assertEqual(int(m['repair'].sum()), 2)
        self.assertTrue(m['inside'][160, 240] and m['low_mass'][154, 240])
        self.assertTrue(m['foreground'][160, 248] and m['foreground'][166, 245])
        self.assertTrue(m['protect'][10, 10] and m['protect'][160, 232])
        self.assertTrue((m['repair'] ^ m['protect']).all())
        self.assertEqual(m['confidence'][160, 240], 0)
        self.assertFalse(np.any(m['foreground'] & m['repair']))
        shift = h.masks(src, d, moved, b)
        self.assertTrue(shift['protect'][160, 240] and shift['foreground'][160, 241])
        self.assertEqual(int(shift['repair'].sum()), 1)
        self.assertFalse(h.masks(d, d, d, b)['repair'].any())

    def test_roundtrip(self):
        b, src, d, moved = fixture()
        with tempfile.TemporaryDirectory() as t:
            source, out = Path(t) / 'edits', Path(t) / 'sidecars'
            row = dict(actor='a1', raw=0, camera='CAM_FRONT', ops={})
            folder = source / h.relative(row)
            folder.mkdir(parents=True)
            for op, geometry in zip(('identity', *h.OPS), (src, d, moved, d)):
                # Contrasting RGB and a completely gray frame with identical geometry.
                rgb = np.full((640, 960, 3), 128, 'u1')
                if op == 'delete':
                    rgb[:, :, 0] = 22
                blob = geometry.astype('<f2').tobytes()
                png = cv2.imencode('.png', rgb[:, :, ::-1])[1].tobytes()
                (folder / (op + '.png')).write_bytes(png)
                (folder / (op + '.bin')).write_bytes(blob)
                row['ops'][op] = dict(png=h.digest(png), bin=h.digest(blob), camera_box=b)
            doc = dict(status='PASS', model='F25', step=25000, checkpoint='synthetic',
                       optimizer_updates=0, rows=[row])
            (source / 'manifest.json').write_text(json.dumps(doc))
            index = h.export(source, out)
            self.assertEqual(index, h.export(source, out, verify=True))
            self.assertEqual(len(index['files']), 3)
            q = h.load_packet(source, out, row, 'delete')
            gray = h.load_packet(source, out, row, 'right')
            np.testing.assert_array_equal(q['repair'], gray['repair'])
            np.testing.assert_array_equal(q['rgb'][0, 0], [22, 128, 128])
            keep, hole, mask = h.condition(q, 'keep'), h.condition(q, 'hole'), h.image_mask(q)
            self.assertEqual(int(mask.sum()), 8)
            np.testing.assert_array_equal(mask[::2, ::2], q['repair'])
            np.testing.assert_array_equal(q['rgb'], keep)
            np.testing.assert_array_equal(hole[~mask], keep[~mask])
            self.assertFalse(hole[mask].any())
            pred = h.composite(q, np.full_like(keep, 255))
            self.assertTrue((pred[mask] == 255).all())
            np.testing.assert_array_equal(pred[~mask], keep[~mask])
            np.testing.assert_array_equal(q['rgb'], keep)
            with self.assertRaises(ValueError):
                h.composite(q, pred[::2])
            (folder / 'delete.png').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                h.export(source, out, verify=True)


if __name__ == '__main__':
    unittest.main()
