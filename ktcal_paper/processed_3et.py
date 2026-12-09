"""Real-frame scoring for the two released packings of the same 3ET recordings.

Lengths/order follow rhwxmx/TDTracker test.py, not prediction errors. No real
frame is discarded. These files are not independent validation/test splits.
"""
from pathlib import Path

import h5py
import numpy as np

RECORDING_IDS = ('1_1', '2_2', '3_1', '4_2', '5_2', '6_4', '7_5', '8_2', '8_3', '10_2', '12_4')
RECORDING_LENGTHS = (699, 565, 672, 412, 669, 905, 1039, 736, 1160, 645, 1238)
LENGTH_SOURCE = 'https://github.com/rhwxmx/TDTracker/blob/main/test.py'
METHOD = 'offline_image_refined_real_frames_v2'
PROCESSED_METHOD = 'offline_image_refined_processed_frames_v3'


def select_scoring_scope(real_mask, protocol, scope):
    """Select the declared denominator without changing inference or real-frame metadata."""
    if scope not in ('processed', 'real'):
        raise ValueError('Scoring scope must be processed or real')
    mask = np.ones_like(real_mask, dtype=bool) if scope == 'processed' else real_mask.copy()
    metadata = dict(protocol, scoring_scope=scope, real_frames=int(real_mask.sum()),
                    scored_frames=int(mask.sum()),
                    included_padding_frames=int((mask & ~real_mask).sum()),
                    excluded_padding_frames=int((~mask & ~real_mask).sum()),
                    mask_rule=('Score every stored processed frame, including repeated tail padding'
                               if scope == 'processed' else protocol['mask_rule']))
    return mask, metadata


def real_frame_mask(shape, lengths=RECORDING_LENGTHS):
    """Mask only deterministic repeat-last-frame padding in each recording."""
    if len(shape) != 5 or shape[2:] != (2, 60, 80) or shape[1] not in (100, 200):
        raise ValueError('Expected 100- or 200-frame processed 3ET input')
    window = shape[1]
    rows = []
    for length in lengths:
        if length < 1:
            raise ValueError('Positive recording lengths required')
        capacity = ((length + window - 1) // window) * window
        rows.append(np.arange(capacity) < length)
    mask = np.concatenate(rows)
    if mask.size != shape[0] * window:
        raise ValueError('Container does not match the declared recording lengths/order')
    return mask.reshape(-1, 100)


def assert_repeat_padding(frames, labels, lengths, source_window):
    flat_x = np.asarray(frames).reshape(-1, 2, 60, 80)
    flat_y = np.asarray(labels).reshape(-1, 2)
    begin = 0
    for length in lengths:
        capacity = ((length + source_window - 1) // source_window) * source_window
        if capacity > length:
            x = flat_x[begin + length:begin + capacity]
            y = flat_y[begin + length:begin + capacity]
            if (not np.array_equal(x, np.broadcast_to(flat_x[begin + length - 1], x.shape))
                    or not np.array_equal(y, np.broadcast_to(flat_y[begin + length - 1], y.shape))):
                raise ValueError('Tail is not repeated padding; check data version/order before scoring')
        begin += capacity
    if begin != len(flat_x):
        raise ValueError('Incomplete or reordered recording layout')


def load_processed_3et(path):
    path = Path(path).resolve()
    with h5py.File(path, 'r') as f:
        shape = tuple(f['frames'].shape)
        if shape not in ((93, 100, 2, 60, 80), (50, 200, 2, 60, 80)):
            raise ValueError('Only the released 93x100 or 50x200 3ET packings are supported')
        key = 'label' if 'label' in f else 'labels'
        frames = f['frames'][:].astype(np.float32)
        labels = f[key][:, :, :2].astype(np.float32)
    if labels.shape != shape[:2] + (2,):
        raise ValueError('Frame/label shapes do not match')
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
        raise ValueError('Expected normalized finite BinaRep frames')
    if not np.isfinite(labels).all() or labels.min() < 0 or labels.max() > 1:
        raise ValueError('Expected normalized finite x/y labels')
    mask = real_frame_mask(shape)
    assert_repeat_padding(frames, labels, RECORDING_LENGTHS, shape[1])
    metadata = dict(original_shape=list(shape), inference_window=100,
        processed_frames=int(mask.size), scored_frames=int(mask.sum()),
        excluded_padding_frames=int((~mask).sum()), recording_ids=list(RECORDING_IDS),
        recording_lengths=list(RECORDING_LENGTHS), length_source=LENGTH_SOURCE,
        same_recordings_as_other_packing=True, independent_holdout=False,
        selection_history='These public evaluation recordings were used for head/configuration selection',
        mask_rule='Keep first original-length frames of each recording; exclude only repeat-last padding',
        inference_mapping='Each source 200-frame block becomes two consecutive 100-frame windows; reset/filter per window')
    return path, frames.reshape(-1, 100, 2, 60, 80), labels.reshape(-1, 100, 2), mask, metadata
