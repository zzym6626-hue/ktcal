"""Portable recipes for the released 3ET image heads and SEET adaptation.

Training/selection only: official SEET test labels are never opened here.
The published pretrained STNet is an input, not a claim of training from scratch.
"""
import argparse
import json
import platform
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn

from .combined_3et import SCALE, _sha256, load_matcher_checkpoint, load_stnet_checkpoint
from .image_refinement import load_cnn, load_heatmap, post_smooth
from .offline_batch import OfflineBatchTracker
from .offline_experiment import average_views, predict_views
from .evaluation_protocol import summarize_pixel_errors
from .stnet_sequence import train_stnet_3et
from models.local_refinement import LocalCNNResidual, LocalHeatmapResidual

VIEWS = [(x, y, bool(f)) for x, y in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
         for f in (0, 1)]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def check_h5(path, sequences):
    path = Path(path).resolve()
    if path.name.lower() == 'test_200_200.h5':
        raise ValueError('The final 3ET holdout cannot be used for reproduction training')
    with h5py.File(path, 'r') as f:
        if f['frames'].shape != (sequences, 100, 2, 60, 80):
            raise ValueError(f'Expected {sequences}x100x2x60x80: {path}')
        key = 'label' if 'label' in f else 'labels'
        y = f[key][:, :, :2]
        if y.shape != (sequences, 100, 2) or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise ValueError('Expected finite normalized labels')
    return path


def split_seet(source, output, *, expected_sequences=320, boundary=256):
    """Copy contiguous sequences, preserving order; no test-file parameter."""
    source = check_h5(source, expected_sequences)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with h5py.File(source, 'r') as src:
        key = 'label' if 'label' in src else 'labels'
        for name, begin, end in [('train', 0, boundary), ('val', boundary, expected_sequences)]:
            with h5py.File(output / (name + '.h5'), 'w') as dst:
                dst.create_dataset('frames', data=src['frames'][begin:end], compression='gzip', compression_opts=1)
                dst.create_dataset('label', data=src[key][begin:end, :, :2])
    write_json(output / 'split.json', dict(source=str(source), source_sha256=_sha256(source),
               train_indices=list(range(boundary)), validation_indices=list(range(boundary, expected_sequences)),
               recording_ids_available=False, official_test_used_for_selection=False))
    return output / 'train.h5', output / 'val.h5'


def tracker(matcher, device):
    return OfflineBatchTracker(matcher, device=device, search_size=(37, 32),
        confidence_threshold=.28, min_psr=2.55, q_pos=.05, q_vel=.2, r_px=32.,
        medium_policy='state', fusion_alpha=.75, tolerance_px=1., template_refresh=0,
        reset_velocity_scale=1., cuda_graph=torch.device(device).type == 'cuda')


@torch.inference_mode()
def prediction_cache(h5, model, divisor, device, path, *, batch_size=8, tracker_instance=None):
    """Stream complete sequences. Never smooth centers used for patch fitting."""
    centers, labels = [], []
    with h5py.File(h5, 'r') as f:
        key = 'label' if 'label' in f else 'labels'
        for begin in range(0, len(f['frames']), batch_size):
            if begin % 256 == 0:
                print(f'Prediction cache: {begin}/{len(f["frames"])} sequences', flush=True)
            frames = torch.from_numpy(f['frames'][begin:begin + batch_size].astype(np.float32))
            if not bool(torch.isfinite(frames).all()) or frames.min() < 0 or frames.max() > 1:
                raise ValueError('Expected the released normalized BinaRep frames in [0,1]')
            views = predict_views(model, frames, VIEWS, device, divisor, batch_size, .65)
            predicted = average_views(views, list(range(10)), method='median')
            if tracker_instance is not None:
                predicted = np.concatenate([tracker_instance.track(frames[i:i + 1], predicted[i:i + 1])[0]
                                            for i in range(len(frames))])
            # The historical SEET tracker keeps float64 Kalman coordinates through
            # jitter and target construction. Rounding here changes the crops and
            # subsequent training trajectory. STNet-only 3ET predictions stay f32.
            centers.append(predicted.copy() if tracker_instance is not None
                           else predicted.astype(np.float32))
            labels.append(f[key][begin:begin + len(frames), :, :2].astype(np.float32))
    result = dict(predicted=np.concatenate(centers), labels=np.concatenate(labels))
    np.savez_compressed(path, **result)
    return result


def jitter_centers(predicted, rng):
    noise = rng.uniform(-3, 3, predicted.shape).astype(np.float32)
    noise[rng.random(predicted.shape[:2]) < .5] = 0
    return predicted + noise


@torch.inference_mode()
def patch_cache(h5, centers, output, device, *, batch_size=512):
    """Disk-backed float16 crops, with neighbors clamped to their own sequence."""
    centers = np.asarray(centers, dtype=np.float32)
    n, t, _ = centers.shape
    result = np.lib.format.open_memmap(output, mode='w+', dtype=np.float16, shape=(n * t, 6, 33, 33))
    offset = torch.arange(-16, 17, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(offset, offset, indexing='ij')
    base = torch.stack((xx, yy), -1)
    with h5py.File(h5, 'r') as f:
        if f['frames'].shape[:2] != (n, t):
            raise ValueError('Patch centers do not match HDF5 sequences')
        for begin in range(0, n * t, batch_size):
            if begin % 32768 == 0:
                print(f'Patch cache: {begin}/{n * t} frames', flush=True)
            ids = np.arange(begin, min(begin + batch_size, n * t))
            records, times = ids // t, ids % t
            # Load each involved sequence once, instead of rereading a large HDF5 chunk per frame.
            unique, inverse = np.unique(records, return_inverse=True)
            images = np.stack([f['frames'][int(r)] for r in unique]).astype(np.float32)
            images = np.concatenate([images[inverse, np.clip(times + d, 0, t - 1)] for d in (-1, 0, 1)], 1)
            image = torch.from_numpy(images).to(device)
            center = torch.from_numpy(centers.reshape(-1, 2)[ids]).to(device)
            grid = (base[None] + center[:, None, None]) / center.new_tensor([79., 59.]) * 2 - 1
            crop = nn.functional.grid_sample(image, grid, align_corners=True, padding_mode='zeros')
            result[ids] = torch.log1p(crop.clamp_min(0)).cpu().numpy().astype(np.float16)
    result.flush()
    return result


def crop_tensor(patches, ids, device):
    return torch.from_numpy(np.asarray(patches[ids], dtype=np.float32).copy()).to(device)


@torch.inference_mode()
def corrections(model, patches, device, batch_size):
    model.eval()
    return np.concatenate([model(crop_tensor(patches, slice(i, i + batch_size), device)).cpu().numpy()
                           for i in range(0, len(patches), batch_size)])


def metric_3et(predicted, labels_px):
    errors = np.linalg.norm(uniform_filter1d(predicted, 7, axis=1, mode='nearest') - labels_px, axis=-1)
    return dict(p3=float((errors < 3).mean()), p5=float((errors < 5).mean()),
                p10=float((errors < 10).mean()), mean_error_px=float(errors.mean()))


def save_head(path, model, architecture, epoch, dataset):
    torch.save(dict(schema=1, architecture=architecture, model_state_dict=model.state_dict(),
                    training_epoch=epoch, dataset=dataset, selection_split='validation',
                    test_used_for_selection=False if dataset == 'SEET' else None), path)


def fit_3et_head(kind, trainpatch, valpatch, train_centers, train_labels, val_centers,
                 val_labels, output, device, *, epochs=None):
    """Keep the historical RNG draws, np.array_split batches and MA7 selection."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    centers = jitter_centers(train_centers, rng)  # consume the same RNG draws, even when crops are cached
    target = torch.from_numpy(((train_labels * [80, 60] - centers).reshape(-1, 2)).astype(np.float32)).to(device)
    model = (LocalCNNResidual() if kind == 'cnn' else LocalHeatmapResidual()).to(device)
    architecture = 'local_cnn_v1' if kind == 'cnn' else 'local_heatmap_v1'
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    max_epochs = epochs if epochs is not None else (12 if kind == 'cnn' else 8)
    base = metric_3et(val_centers, val_labels * [80, 60])
    best, best_epoch = base, 0
    history = [dict(epoch=0, metrics=base)]
    save_head(output / 'best.pt', model, architecture, 0, '3ET+2025')
    for epoch in range(1, max_epochs + 1):
        if kind == 'heatmap':
            for group in optimizer.param_groups:
                group['lr'] = 2e-5 + .5 * (3e-4 - 2e-5) * (1 + np.cos(np.pi * (epoch - 1) / 7))
        model.train()
        losses = []
        for ids in np.array_split(rng.permutation(len(trainpatch)), (len(trainpatch) + 255) // 256):
            x, gt = crop_tensor(trainpatch, ids, device), target[ids]
            if kind == 'heatmap':
                delta, logp = model(x, True)
                dense = (-((model.xy[None] - gt.clamp(-15, 15)[:, :, None, None]) ** 2).sum(1) / 4.5).flatten(1).softmax(-1)
                extra = -.05 * (dense * logp).sum(-1).mean()
            else:
                delta = model(x)
                extra = 0.
            loss = nn.functional.smooth_l1_loss(delta, gt) + .005 * delta.square().mean() + extra
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(loss.item())
        delta = corrections(model, valpatch, device, 512).reshape(val_centers.shape)
        metrics = metric_3et(val_centers + (1. if kind == 'cnn' else .5) * delta, val_labels * [80, 60])
        selected = metrics['p3'] > best['p3'] and metrics['mean_error_px'] <= base['mean_error_px']
        if selected:
            best, best_epoch = metrics, epoch
            save_head(output / 'best.pt', model, architecture, epoch, '3ET+2025')
        save_head(output / 'last.pt', model, architecture, epoch, '3ET+2025')
        row = dict(epoch=epoch, loss=float(np.mean(losses)), metrics=metrics, selected=selected)
        history.append(row)
        write_json(output / 'history.json', history)
        print(json.dumps(row), flush=True)
    write_json(output / 'summary.json', dict(best_epoch=best_epoch, metrics=best))
    return output / 'best.pt'


def fit_seet_heads(trainpatch, target, valpatch, raw, labels_px, heatmap, cnn, output, device, *, epochs=8):
    """RNG is intentionally supplied by the caller's model-loading sequence."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(list(heatmap.parameters()) + list(cnn.parameters()), lr=1e-4, weight_decay=1e-3)

    def score():
        dh = corrections(heatmap, valpatch, device, 256)
        dc = corrections(cnn, valpatch, device, 256)
        pred = post_smooth(raw + (.5 * dh + .25 * dc).reshape(raw.shape), 15, 2)
        return summarize_pixel_errors(pred / SCALE, labels_px / SCALE)

    def save(epoch, suffix):
        save_head(output / ('local_heatmap' + suffix + '.pt'), heatmap, 'local_heatmap_v1', epoch, 'SEET')
        save_head(output / ('local_cnn' + suffix + '.pt'), cnn, 'local_cnn_v1', epoch, 'SEET')

    best, best_epoch = score(), 0
    history = [dict(epoch=0, validation=best, selected=True)]
    save(0, '')  # baseline is a valid fallback if every fine-tuning epoch is worse
    for epoch in range(1, epochs + 1):
        heatmap.train()
        cnn.train()
        losses = []
        for ids in torch.randperm(len(trainpatch)).split(256):
            x = crop_tensor(trainpatch, ids.numpy(), device)
            gt = target[ids].to(device)
            dh, dc = heatmap(x), cnn(x)
            loss = nn.functional.smooth_l1_loss(.5 * dh + .25 * dc, gt) + .005 * (dh.square().mean() + dc.square().mean())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(heatmap.parameters()) + list(cnn.parameters()), 5)
            optimizer.step()
            losses.append(loss.item())
        metrics = score()
        selected = metrics['p3'] > best['p3'] or (metrics['p3'] == best['p3'] and metrics['mean_error_px'] < best['mean_error_px'])
        if selected:
            best, best_epoch = metrics, epoch
            save(epoch, '')
        save(epoch, '_last')
        row = dict(epoch=epoch, loss=float(np.mean(losses)), validation=metrics, selected=selected)
        history.append(row)
        write_json(output / 'history.json', history)
        print(json.dumps(row), flush=True)
    write_json(output / 'summary.json', dict(best_epoch=best_epoch, validation=best))


def build_parser(dataset):
    parser = argparse.ArgumentParser(description='Reproduce released ' + dataset + ' adaptation from provided pretrained weights')
    parser.add_argument('--train-h5', required=True)
    if dataset == '3et':
        parser.add_argument('--val-h5', required=True)
    else:
        parser.add_argument('--refiner-epochs', type=int, default=8,
                            help='Joint image-head epochs; use 1 to replay the historical published checkpoint budget')
    parser.add_argument('--initial-weights', default='weights/3et')
    parser.add_argument('--output', required=True, help='New experiment directory; never overwrites an existing run')
    parser.add_argument('--device', default='cuda')
    return parser


def run(dataset, argv=None):
    args = build_parser(dataset).parse_args(argv)
    if dataset == 'seet' and args.refiner_epochs < 1:
        raise ValueError('Refiner epochs must be positive')
    torch.set_num_threads(4)
    # Historical image-head scripts were separate processes with these defaults.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use --device cpu only for functional checks')
    train = check_h5(args.train_h5, 2608 if dataset == '3et' else 320)
    val = check_h5(args.val_h5, 93) if dataset == '3et' else None
    if train == val:
        raise ValueError('Training and validation files must differ')
    output, initial = Path(args.output).resolve(), Path(args.initial_weights).resolve()
    required = ['stnet_best.pt', 'matcher_best.pt'] + (['local_heatmap.pt', 'local_cnn.pt'] if dataset == 'seet' else [])
    for name in required:
        if not (initial / name).is_file():
            raise FileNotFoundError(initial / name)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'recipe.json', dict(dataset=dataset, args=vars(args), seed=42,
        training_sha256=_sha256(train), validation_sha256=_sha256(val) if val else None,
        initial_sha256={n: _sha256(initial / n) for n in required},
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        implementation_sha256={n: _sha256(Path(__file__).resolve().parents[1] / n) for n in
            ('ktcal_paper/reproduction.py', 'ktcal_paper/stnet_sequence.py',
             'models/local_refinement.py', 'models/STNet.py', 'ktcal_paper/offline_experiment.py')},
        external_test_read=False if dataset == 'seet' else None,
        scope='adaptation from released STNet/matcher; not backbone training from scratch'))
    cache = output / 'cache'
    cache.mkdir()
    weights = output / 'weights'
    weights.mkdir()
    backbone = initial / 'stnet_best.pt'
    if dataset == 'seet':
        train, val = split_seet(train, output / 'data')
        backbone = train_stnet_3et(str(train), str(val), initialize_from=str(backbone),
            output=str(output / 'backbone'), epochs=20, patience=6, window=100, batch_size=8,
            lr=5e-5, min_lr=5e-6, weight_decay=1e-4, readout='attention',
            selection_metric='offline_soft_ma11', temporal_spatial_kernel=1, input_divisor=1.,
            device=args.device, threads=4, seed=42, cache_frames=True, dataset_name='SEET')
    # Reset after backbone training to match the fresh-process refiner script.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    np.random.seed(42)
    model, _, divisor = load_stnet_checkpoint(backbone, args.device)
    matcher = load_matcher_checkpoint(initial / 'matcher_best.pt', args.device)[0] if dataset == 'seet' else None
    tracking = tracker(matcher, args.device) if matcher is not None else None
    tr = prediction_cache(train, model, divisor, args.device, cache / 'train_predictions.npz', tracker_instance=tracking)
    if dataset == '3et':
        va = prediction_cache(val, model, divisor, args.device, cache / 'val_predictions.npz', batch_size=1)
        centers = jitter_centers(tr['predicted'], np.random.default_rng(42))
    else:
        # Original SEET order: train jitter, then validation predictions/crops.
        noise = np.random.uniform(-3, 3, tr['predicted'].shape).astype(np.float32)
        noise[np.random.rand(*tr['predicted'].shape[:2]) < .5] = 0
        centers = tr['predicted'] + noise
        va = None
    trainpatch = patch_cache(train, centers, cache / 'train_patches.npy', args.device)
    if va is None:
        va = prediction_cache(val, model, divisor, args.device, cache / 'val_predictions.npz', tracker_instance=tracking)
    valpatch = patch_cache(val, va['predicted'], cache / 'val_patches.npy', args.device)
    del model, matcher, tracking
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if dataset == '3et':
        for kind in ('cnn', 'heatmap'):
            head = fit_3et_head(kind, trainpatch, valpatch, tr['predicted'], tr['labels'],
                    va['predicted'], va['labels'], output / kind, args.device)
            shutil.copy2(head, weights / ('local_' + kind + '.pt'))
        shutil.copy2(backbone, weights / 'stnet_best.pt')
    else:
        h = load_heatmap(initial / 'local_heatmap.pt', args.device)
        c = load_cnn(initial / 'local_cnn.pt', args.device)
        target = torch.from_numpy((tr['labels'] * SCALE - centers).reshape(-1, 2)).float()
        fit_seet_heads(trainpatch, target, valpatch, va['predicted'], va['labels'] * SCALE,
                       h, c, output / 'heads', args.device, epochs=args.refiner_epochs)
        for name in ('local_heatmap.pt', 'local_cnn.pt'):
            shutil.copy2(output / 'heads' / name, weights / name)
        checkpoint = torch.load(backbone, map_location='cpu', weights_only=False)
        checkpoint.pop('optimizer_state_dict', None)
        checkpoint['config']['official_test_used_for_selection'] = False
        torch.save(checkpoint, weights / 'stnet_best.pt')
    shutil.copy2(initial / 'matcher_best.pt', weights / 'matcher_best.pt')
    # Explicitly release Windows file mappings even if a caller retains argument references.
    trainpatch.flush()
    valpatch.flush()
    trainpatch._mmap.close()
    valpatch._mmap.close()
    write_json(weights / 'manifest.json', dict(dataset=dataset, files={p.name: _sha256(p) for p in weights.glob('*.pt')},
               source_recipe='../recipe.json', final_filter=dict(heatmap_weight=.5, cnn_weight=.25, median_window=15, gaussian_sigma=2)))
    print('Training complete. Evaluate the four checkpoints in ' + str(weights), flush=True)
    return weights
