"""Verify raw frame/label overlap and deterministic padding without a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ktcal_paper.combined_3et import _sha256
from ktcal_paper.processed_3et import load_processed_3et


def chunk_hash(frame, label):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(frame).tobytes())
    h.update(np.ascontiguousarray(label).tobytes())
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--packing100', default='data/3et/test_aug.h5')
    p.add_argument('--packing200', default='data/3et/test_200_200.h5')
    p.add_argument('--output', default='local_run/3et_packing_audit.json')
    args = p.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    a, x, y, mask_a, meta_a = load_processed_3et(args.packing100)
    b, xx, yy, mask_b, meta_b = load_processed_3et(args.packing200)
    if meta_a['original_shape'][1] != 100 or meta_b['original_shape'][1] != 200:
        raise ValueError('Expected 100-frame then 200-frame packing')
    lookup = {}
    for i in range(len(xx)):
        lookup.setdefault(chunk_hash(xx[i], yy[i]), []).append(i)
    mapping = []
    for frame, label in zip(x, y):
        indices = lookup.get(chunk_hash(frame, label), [])
        if len(indices) != 1:
            raise ValueError('Expected one byte-identical counterpart per 100-frame window')
        mapping.append(indices[0])
    if len(set(mapping)) != 93:
        raise ValueError('Non-unique window correspondence')
    np.testing.assert_array_equal(mask_a, mask_b[mapping])
    extra = sorted(set(range(len(xx))) - set(mapping))
    if mask_b[extra].any():
        raise ValueError('Extra windows contain real frames')
    report = dict(packing100_sha256=_sha256(a), packing200_sha256=_sha256(b),
        identical_frame_and_label_chunks=len(mapping), validation_to_test_chunk=mapping,
        extra_test_chunks=extra, extra_windows_have_zero_real_frames=True,
        real_frames=int(mask_a.sum()), padding100=int((~mask_a).sum()),
        padding200=int((~mask_b).sum()), independent_splits=False, passed=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    main()
