"""Release assets, sequence boundaries, and independent-filter checks."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from ktcal_paper.image_refinement import (
    load_cnn,
    load_heatmap,
    post_smooth,
    refine_coordinates,
)
from scripts.verify_3et import filter_refined_records


class CapturePatches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.seen = None

    def forward(self, patches):
        self.seen = patches.detach().clone()
        return patches.new_zeros((len(patches), 2))


class ImageRefinementTests(unittest.TestCase):
    def test_context_stays_inside_each_input_sequence(self):
        frames = torch.ones(2, 2, 2, 60, 80)
        for record, values in enumerate(((1.0, 2.0), (10.0, 20.0))):
            for frame, value in enumerate(values):
                frames[record, frame].fill_(value)
        coordinates = np.tile([40.0, 30.0], (2, 2, 1)).astype(np.float32)
        model = CapturePatches()
        with torch.inference_mode():
            output = refine_coordinates(frames, coordinates, model)
        np.testing.assert_array_equal(output, coordinates)
        expected = np.array([[1, 1, 2], [1, 2, 2], [10, 10, 20], [10, 20, 20]])
        expected = np.repeat(
            np.log1p(expected).astype(np.float16).astype(np.float32), 2, axis=1
        )
        np.testing.assert_allclose(
            model.seen[:, :, 16, 16].numpy(), expected, atol=1e-6
        )

    def test_published_checkpoint_hashes_and_cpu_forward(self):
        manifest = json.loads(Path("weights/3et/refinement_manifest.json").read_text())
        for name, loader in [
            ("local_heatmap.pt", load_heatmap),
            ("local_cnn.pt", load_cnn),
        ]:
            entry = manifest["checkpoints"][name]
            path = Path(entry["path"])
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"]
            )
            with torch.inference_mode():
                output = loader(path, "cpu")(torch.zeros(2, 6, 33, 33))
            self.assertEqual(tuple(output.shape), (2, 2))
            self.assertTrue(torch.isfinite(output).all().item())

    def test_independent_filter_and_record_separation(self):
        raw = np.random.default_rng(3).normal(size=(2, 100, 2)).astype(np.float32)
        raw[1] += 100
        np.testing.assert_allclose(
            post_smooth(raw), filter_refined_records(raw, 15, 2.0), atol=2e-5
        )
        constant = np.stack([np.zeros((100, 2)), np.ones((100, 2)) * 100])
        np.testing.assert_allclose(post_smooth(constant), constant, atol=1e-10)

    def test_invalid_options_rejected_before_data_access(self):
        from scripts.evaluate_3et import main

        for options in [
            ("--heatmap-weight", "nan"),
            ("--cnn-weight", "-1"),
            ("--median-window", "4"),
            ("--gaussian-sigma", "0"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                main([*options, "--h5", "/missing/test_aug.h5"])


if __name__ == "__main__":
    unittest.main()
