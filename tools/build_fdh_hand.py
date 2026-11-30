"""Copy frames of the FDH hand scenarios (a hand moving in front of the face; no labels) into a folder for labelling.

    python tools/build_fdh_hand.py --src V:/FDH_converted --out data/fdh_hand [--per-clip 40] [--scenarios 008 009]

    data/fdh_hand/images/train/<person>_<scenario>_<timestamp>.png     people 001-003
                  images/val/...                                       person 004 (kept apart so it can still serve as a test)
The clips are 30 fps video with long stretches of near-identical frames, so --per-clip frames (default 40) are taken
from each clip, spread evenly over how much the picture changes (not over time): still stretches give few frames,
movement gives many. There is no annotation file: the labelling tool then proposes face, hand and head boxes from
its model. Read-only on the source.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

CAM = 'li_vg5761_mono_dms'
SCENARIOS = ('008', '009')           # 005 is left out: mostly the same pose
VAL_PEOPLE = {'004'}


def spread_by_change(folder, frames, count):
    """count frames at equal steps of accumulated picture change (mean absolute difference of small thumbnails)."""
    thumbs = [cv2.resize(cv2.imdecode(np.fromfile(folder / f, np.uint8), cv2.IMREAD_GRAYSCALE), (96, 60), interpolation=cv2.INTER_AREA).astype(np.float32)
              for f in frames]
    travelled = np.concatenate([[0.0], np.cumsum([np.abs(a - b).mean() for a, b in zip(thumbs, thumbs[1:])])])
    targets = np.linspace(0, travelled[-1], min(count, len(frames)))
    return [frames[i] for i in sorted({int(np.searchsorted(travelled, t)) for t in targets})]


def reviewed(folder):
    """Stems of the images marked as checked in a label_work folder."""
    out = set()
    for f in folder.glob('*.json'):
        if json.loads(f.read_text(encoding='utf-8')).get('reviewed'):
            out.add(f.stem)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='V:/FDH_converted')
    p.add_argument('--out', required=True)
    p.add_argument('--per-clip', type=int, default=40)
    p.add_argument('--scenarios', nargs='+', default=list(SCENARIOS))
    p.add_argument('--labelled', default='', help='label_work/fdh_hand folder: where a split already has reviewed labels, '
                   'only those frames are candidates (nothing new to label)')
    args = p.parse_args()
    src, out = Path(args.src), Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    report = {}
    for person in sorted(os.listdir(src)):
        for scenario in args.scenarios:
            folder = src / person / scenario / CAM
            if not folder.is_dir():
                continue
            split = 'val' if person in VAL_PEOPLE else 'train'
            target = out / 'images' / split
            target.mkdir(parents=True, exist_ok=True)
            frames = sorted(os.listdir(folder))
            done = reviewed(Path(args.labelled) / split) if args.labelled else set()
            if done:
                frames = [f for f in frames if f'{person}_{scenario}_{f[:-4]}' in done]
            chosen = spread_by_change(folder, frames, args.per_clip)
            for f in chosen:
                shutil.copyfile(folder / f, target / f'{person}_{scenario}_{f}')
            report[f'{person}/{scenario}'] = {'split': split, 'frames': len(frames), 'copied': len(chosen)}
            print(person, scenario, report[f'{person}/{scenario}'], flush=True)
    (out / 'build_report.json').write_text(json.dumps(report, indent=1))
    for split in ('train', 'val'):
        print(split, len(os.listdir(out / 'images' / split)), 'images')


if __name__ == '__main__':
    main()
