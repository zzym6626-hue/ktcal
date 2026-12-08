"""Check data isolation and numerical equivalence to the historical recipes."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
from torch import nn

from ktcal_paper import reproduction as r
from ktcal_paper.image_refinement import refine_coordinates, load_cnn, load_heatmap
from ktcal_paper.stnet_sequence import FlatH5ChunkDataset, train_stnet_3et
from models.local_refinement import LocalCNNResidual, LocalHeatmapResidual

ROOT = Path(__file__).resolve().parents[2]


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_seet_split_preserves_sequence_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'input.h5'
            with h5py.File(source, 'w') as f:
                f.create_dataset('frames', shape=(4, 100, 2, 60, 80), dtype='f4', fillvalue=.25)
                f.create_dataset('label', data=np.stack([np.full((100, 2), i / 4, np.float32) for i in range(4)]))
            train, val = r.split_seet(source, Path(tmp) / 'split', expected_sequences=4, boundary=3)
            with h5py.File(train) as f:
                np.testing.assert_array_equal(f['label'][:, 0, 0], [0, .25, .5])
            with h5py.File(val) as f:
                self.assertEqual(f['label'][0, 0, 0], .75)
            self.assertFalse(json.loads((Path(tmp) / 'split/split.json').read_text())['official_test_used_for_selection'])

    def test_seet_training_parser_has_no_test_input(self):
        actions = r.build_parser('seet')._actions
        self.assertNotIn('test_h5', [a.dest for a in actions])
        self.assertNotIn('val_h5', [a.dest for a in actions])

    def test_seet_historical_epoch_budget_is_explicit(self):
        args = ['--train-h5', 'train.h5', '--output', 'new_run']
        self.assertEqual(r.build_parser('seet').parse_args(args).refiner_epochs, 8)
        self.assertEqual(r.build_parser('seet').parse_args(
            args + ['--refiner-epochs', '1']).refiner_epochs, 1)
        with self.assertRaisesRegex(ValueError, 'Refiner epochs must be positive'):
            r.run('seet', args + ['--refiner-epochs', '0'])

    def test_prediction_cache_preserves_subpixel_tracker_precision(self):
        # Kalman coordinates need not be exactly representable in float32.
        tracked = np.array([[[31.123456789, 24.987654321],
                             [31.234567891, 24.876543219]]], dtype=np.float64)
        self.assertFalse(np.array_equal(tracked, tracked.astype(np.float32)))

        class Tracker:
            def track(self, frames, predicted):
                return tracked.copy(), {}

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'input.h5'
            with h5py.File(p, 'w') as f:
                f.create_dataset('frames', data=np.zeros((1, 2, 2, 60, 80), np.float32))
                f.create_dataset('label', data=np.full((1, 2, 2), .5, np.float32))
            with patch.object(r, 'predict_views', return_value=None), patch.object(
                    r, 'average_views', return_value=tracked.astype(np.float32)):
                path = Path(tmp) / 'tracked.npz'
                actual = r.prediction_cache(p, None, 1., 'cpu', path,
                                            tracker_instance=Tracker())
                np.testing.assert_array_equal(actual['predicted'], tracked)
                self.assertEqual(actual['predicted'].dtype, np.dtype('float64'))
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved['predicted'], tracked)
                plain = r.prediction_cache(p, None, 1., 'cpu', Path(tmp) / 'plain.npz')
                self.assertEqual(plain['predicted'].dtype, np.dtype('float32'))

    def test_cached_dataset_matches_lazy_including_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'frames.h5'
            with h5py.File(p, 'w') as f:
                f.create_dataset('frames', data=np.random.default_rng(3).random((2, 3, 2, 60, 80), dtype=np.float32))
                f.create_dataset('label', data=np.full((2, 3, 2), .5, dtype=np.float32))
            a = FlatH5ChunkDataset(p, window=2, input_divisor=2)
            b = FlatH5ChunkDataset(p, window=2, input_divisor=2, cache_frames=True)
            for i in range(len(a)):
                for x, y in zip(a[i], b[i]):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            # Reading and dividing a cached item must not mutate future reads.
            torch.testing.assert_close(b[0][0], b[0][0], rtol=0, atol=0)
            a.close()

    def test_patch_cache_matches_inference_crops_without_labels(self):
        class Capture(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(()))
                self.crops = []

            def forward(self, x):
                self.crops.append(x.detach().clone())
                return torch.zeros(len(x), 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'frames.h5'
            x = np.random.default_rng(4).random((2, 3, 2, 60, 80), dtype=np.float32)
            centers = np.tile(np.array([31.3, 25.1], np.float32), (2, 3, 1))
            with h5py.File(p, 'w') as f:
                f.create_dataset('frames', data=x)  # intentionally no labels
            crops = r.patch_cache(p, centers, Path(tmp) / 'patches.npy', 'cpu', batch_size=4)
            capture = Capture()
            refine_coordinates(torch.from_numpy(x), centers, capture)
            try:
                np.testing.assert_array_equal(crops, torch.cat(capture.crops).numpy().astype(np.float16))
            finally:
                crops._mmap.close()

    def test_backbone_cached_and_lazy_training_updates_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('train', 'val'):
                with h5py.File(root / (name + '.h5'), 'w') as f:
                    f.create_dataset('frames', data=np.full((1, 2, 2, 60, 80), .2, np.float32))
                    f.create_dataset('label', data=np.full((1, 2, 2), .5, np.float32))
            for cached in (False, True):
                with contextlib.redirect_stdout(io.StringIO()):
                    train_stnet_3et(root / 'train.h5', root / 'val.h5',
                        initialize_from=ROOT / 'weights/3et/stnet_best.pt',
                        output=root / str(cached), epochs=1, patience=1, window=2,
                        batch_size=1, lr=5e-5, min_lr=5e-6, readout='attention',
                        device='cpu', threads=2, cache_frames=cached, dataset_name='SEET')
            a = torch.load(root / 'False/last.pt', weights_only=False)
            b = torch.load(root / 'True/last.pt', weights_only=False)
            self.assertEqual(b['config']['dataset'], 'SEET')
            for key, value in a['model_state_dict'].items():
                torch.testing.assert_close(value, b['model_state_dict'][key], rtol=0, atol=0)

    def original_3et(self, kind, trainpatch, valpatch, tx, ty, vx, vy, output):
        name = 'cnn_training_original.py' if kind == 'cnn' else 'heatmap_training_original.py'
        source = (ROOT / 'docs/experiments/3et_image_refinement_20261130' / name).read_text()
        # Execute the preserved model/loss/loop on CPU and tiny fixtures only.
        source = source.replace('.cuda()', ".to('cpu')").replace('range(1,13)', 'range(1,2)').replace('range(1,9)', 'range(1,2)')
        parsed = ast.parse(source)
        parsed.body = [n for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ('SpatialResidual', 'metric', 'main')]
        scope = dict(torch=torch, np=np, nn=nn, json=json, time=time,
                     uniform_filter1d=uniform_filter1d, P=output)
        exec(compile(parsed, name, 'exec'), scope)
        scope['patches'] = lambda path, centers: trainpatch if 'train_aug' in path else valpatch
        def cache(path):
            return dict(predicted=tx, labels=ty) if 'train_predictions' in str(path) else dict(stnet_raw=vx, labels=vy)
        with patch.object(np, 'load', side_effect=cache), contextlib.redirect_stdout(io.StringIO()):
            scope['main']()

    def test_3et_losses_batch_order_and_updates_match_original_scripts(self):
        rng = np.random.default_rng(5)
        # 300 creates two np.array_split batches of 150, unlike range(...,256).
        trainpatch = rng.random((300, 6, 33, 33), dtype=np.float32).astype(np.float16)
        valpatch = trainpatch[:4]
        tx = np.full((3, 100, 2), [40, 30], dtype=np.float32)
        ty = np.full((3, 100, 2), [.51, .51], dtype=np.float32)
        vx, vy = tx[:1, :4], ty[:1, :4]
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ('cnn', 'heatmap'):
                old, new = Path(tmp) / (kind + '_old'), Path(tmp) / (kind + '_new')
                old.mkdir()
                self.original_3et(kind, trainpatch, valpatch, tx, ty, vx, vy, old)
                with contextlib.redirect_stdout(io.StringIO()):
                    r.fit_3et_head(kind, trainpatch, valpatch, tx, ty, vx, vy, new, 'cpu', epochs=1)
                original = torch.load(old / 'last.pt', weights_only=False)['state']
                actual = torch.load(new / 'last.pt', weights_only=True)['model_state_dict']
                for key in original:
                    torch.testing.assert_close(original[key], actual[key], rtol=0, atol=0)
                oldlog = json.loads((old / 'history.json').read_text())[-1]
                newlog = json.loads((new / 'history.json').read_text())[-1]
                self.assertEqual(oldlog['loss'], newlog['loss'])
                self.assertEqual(oldlog['metrics'], newlog['metrics'])
                (load_cnn if kind == 'cnn' else load_heatmap)(new / 'best.pt', 'cpu')

    def test_seet_joint_updates_match_original_script(self):
        rng = np.random.default_rng(6)
        tr = torch.from_numpy(rng.random((270, 6, 33, 33), dtype=np.float32)).half()
        va = tr[:4]
        ty = torch.from_numpy(rng.random((270, 2), dtype=np.float32))
        raw = np.full((1, 4, 2), [40, 30], dtype=np.float32)
        y = raw + .2
        source = (ROOT / 'docs/experiments/seet_finetune_20261207/refiner_training_original.py').read_text()
        source = source[source.index('opt=torch.optim.AdamW'):].replace('.cuda()', ".to('cpu')").replace('range(1,9)', 'range(1,2)')
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / 'old', Path(tmp) / 'new'
            old.mkdir()
            torch.manual_seed(42)
            h, c = LocalHeatmapResidual(), LocalCNNResidual()
            h2, c2 = LocalHeatmapResidual(), LocalCNNResidual()
            h2.load_state_dict(h.state_dict())
            c2.load_state_dict(c.state_dict())
            state = torch.get_rng_state()
            scope = dict(torch=torch, nn=nn, np=np, json=json, h=h, c=c, tr=tr, ty=ty, va=va,
                raw=raw, y=y, r=old, post_smooth=r.post_smooth, summarize_pixel_errors=r.summarize_pixel_errors, SCALE=r.SCALE)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source, 'original_seet', 'exec'), scope)
                torch.set_rng_state(state)
                r.fit_seet_heads(tr.numpy(), ty, va.numpy(), raw, y, h2, c2, new, 'cpu', epochs=1)
            for original, actual in [(h, h2), (c, c2)]:
                for key, value in original.state_dict().items():
                    torch.testing.assert_close(value, actual.state_dict()[key], rtol=0, atol=0)
            history = json.loads((new / 'history.json').read_text())
            self.assertEqual(scope['hist'][-1]['loss'], history[-1]['loss'])
            self.assertEqual(scope['hist'][-1]['validation'], history[-1]['validation'])

    def test_complete_cpu_recipes_export_loadable_weights(self):
        """Shrink sample counts/epochs, but execute every real stage and export."""
        real_backbone, real_single, real_joint, real_split = (
            r.train_stnet_3et, r.fit_3et_head, r.fit_seet_heads, r.split_seet)

        def backbone(*args, **kw):
            return real_backbone(*args, **dict(kw, epochs=1, patience=1))

        def single(*args, **kw):
            return real_single(*args, **dict(kw, epochs=1))

        def joint(*args, **kw):
            return real_joint(*args, **dict(kw, epochs=1))

        def split(*args, **kw):
            return real_split(*args, **dict(kw, expected_sequences=2, boundary=1))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, count in [('train', 2), ('val', 1)]:
                with h5py.File(root / (name + '.h5'), 'w') as f:
                    f.create_dataset('frames', shape=(count, 100, 2, 60, 80), dtype='f4', fillvalue=.2)
                    f.create_dataset('label', data=np.full((count, 100, 2), .5, np.float32))
            for dataset in ('3et', 'seet'):
                args = ['--train-h5', str(root / 'train.h5'), '--output', str(root / dataset),
                        '--initial-weights', str(ROOT / 'weights/3et'), '--device', 'cpu']
                if dataset == '3et':
                    args += ['--val-h5', str(root / 'val.h5')]
                else:
                    args += ['--refiner-epochs', '1']
                with patch.object(r, 'check_h5', side_effect=lambda path, n: Path(path).resolve()), \
                     patch.object(r, 'train_stnet_3et', side_effect=backbone), \
                     patch.object(r, 'fit_3et_head', side_effect=single), \
                     patch.object(r, 'fit_seet_heads', side_effect=joint), \
                     patch.object(r, 'split_seet', side_effect=split), \
                     contextlib.redirect_stdout(io.StringIO()):
                    weights = r.run(dataset, args)
                self.assertEqual(len(list(weights.glob('*.pt'))), 4)
                if dataset == 'seet':
                    recipe = json.loads((root / dataset / 'recipe.json').read_text())
                    self.assertEqual(recipe['args']['refiner_epochs'], 1)
                    history = json.loads((root / dataset / 'heads/history.json').read_text())
                    self.assertEqual(history[-1]['epoch'], 1)
                r.load_stnet_checkpoint(weights / 'stnet_best.pt', 'cpu')
                r.load_matcher_checkpoint(weights / 'matcher_best.pt', 'cpu')
                load_heatmap(weights / 'local_heatmap.pt', 'cpu')
                load_cnn(weights / 'local_cnn.pt', 'cpu')


if __name__ == '__main__':
    unittest.main()
