import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geometry_aware_pilot import matched_heads, build_features, extract, observed_geometry_check
from action_representation_study import losses


class GeometryTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)

    def test_information_scale_and_translation(self):
        rng = np.random.default_rng(20)
        fields = {'object': rng.normal(size=(4, 3)), 'eef': rng.normal(size=(4, 3)), 'xyz': rng.normal(size=(4, 5, 24))}
        means = {k: rng.normal(size=n) for k, n in [('object', 3), ('eef', 3), ('nominal', 24)]}
        context = rng.normal(size=(4, 64))
        x = build_features(context, fields, means)
        a, g = x['absolute'], x['object_centered']
        np.testing.assert_allclose(g[..., 67:70]+g[..., 64:67], a[..., 67:70], atol=3e-5, rtol=1e-6)
        np.testing.assert_allclose(g[..., 70:94]+np.tile(g[..., 64:67], (1, 1, 8)), a[..., 70:94], atol=3e-5, rtol=1e-6)
        np.testing.assert_array_equal(a[..., 94:], g[..., 94:])
        np.testing.assert_array_equal(g[:, 0, 94:], np.zeros((4, 24)))
        shift = np.array([.15, -.23, .31])
        shifted = {k: v + (np.tile(shift, 8) if k == 'xyz' else shift) for k, v in fields.items()}
        h = build_features(context, shifted, means)['object_centered']
        np.testing.assert_allclose(h[..., 67:], g[..., 67:], atol=3e-5, rtol=1e-6)
        np.testing.assert_allclose(h[..., 64:67]-g[..., 64:67], np.broadcast_to(shift/.01, g[..., 64:67].shape), atol=3e-5, rtol=1e-6)

    def test_initial_function_capacity_and_gradient_chain(self):
        heads = matched_heads(11); a = heads['absolute'].double(); g = heads['object_centered'].double()
        with torch.no_grad():
            w = a.net[0].weight
            g.net[0].weight[:, 64:67].copy_(w[:, 64:67]+w[:, 67:70]+w[:, 70:94].reshape(64, 8, 3).sum(1))
        torch.manual_seed(29); x = torch.randn(7, 5, 118, dtype=torch.double)
        z = x.clone(); z[..., 67:70] -= x[..., 64:67]; z[..., 70:94] -= x[..., 64:67].repeat(1, 1, 8)
        torch.testing.assert_close(a(x), g(z), atol=1e-12, rtol=1e-12)
        self.assertEqual(sum(p.numel() for p in a.parameters()), 11841)
        self.assertEqual(sum(p.numel() for p in g.parameters()), 11841)
        y = torch.randint(0, 2, (7, 5, 8)).double()
        losses(a(x), y)[0].backward(); losses(g(z), y)[0].backward()
        da, dg = a.net[0].weight.grad, g.net[0].weight.grad
        torch.testing.assert_close(da[:, 64:67], dg[:, 64:67], atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(da[:, 67:70], dg[:, 67:70]+dg[:, 64:67], atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(da[:, 70:94], dg[:, 70:94]+dg[:, 64:67].repeat(1, 8), atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(da[:, 94:], dg[:, 94:], atol=1e-12, rtol=1e-10)

    def test_physical_observation_layout_and_causal_guard(self):
        rng = np.random.default_rng(15)
        frames = rng.normal(size=(3, 2, 23))
        rot = Rotation.from_rotvec(rng.normal(size=(6, 3)))
        flat = frames.reshape(6, 23); flat[:, 17:21] = rot.as_quat()
        flat[:, 7:10] = rot.inv().apply(flat[:, :3]-flat[:, 14:17])
        self.assertLess(observed_geometry_check(frames), 1e-12)
        raw = np.zeros((3, 5, 6, 127)); raw[:, :, -1, :46] = frames.reshape(3, 1, 46)
        xyz = rng.normal(size=(3, 5, 8, 3))
        chunk = raw[:, :, -1, 46:126].reshape(3, 5, 8, 10); chunk[..., :3] = xyz
        f = extract(raw)
        np.testing.assert_array_equal(f['object'], frames[:, -1, :3])
        np.testing.assert_array_equal(f['eef'], frames[:, -1, 14:17])
        np.testing.assert_array_equal(f['xyz'], xyz.reshape(3, 5, 24))
        raw[0, 1, 0, 0] = 1
        with self.assertRaises(AssertionError): extract(raw)


if __name__ == '__main__': unittest.main()
