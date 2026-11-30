"""More in-cabin frames with hands: neighbours of the frames that were labelled with a hand.

    python tools/build_dms_hand_extra.py --src Y:/ --labels ../label_work/ai_hub_dms_sampling_small --out data/ai_hub_dms_hand_extra

For every reviewed image of ai_hub_dms_sampling_small that holds a hand box, up to 2 earlier and 2 later frames of the
same clip (20 consecutive frames) are taken, --step frames apart (default 4), never closer than --gap (3) to a frame
the dataset already has or to each other. When one side of the clip is too short the other side supplies the rest.
Face boxes come from the AI-Hub labels with the same filters as build_dms.py.
Same layout as the other datasets; read-only on the source.
"""
import argparse
import collections
import itertools
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dms import MIN_FACE, parse

SOURCE = {'train': 'Training', 'val': 'Validation'}


def clip_of(name):
    return name.rsplit('_', 1)[0]


def number(name):
    return int(name.rsplit('_', 1)[1])


def neighbours(frame, available, taken, step, gap, per_side=2):
    """Frame numbers to add around `frame`. available: frames of the clip, taken: frames nothing may be close to."""
    chosen = []

    def ok(n):
        return n in available and all(abs(n - t) >= gap for t in list(taken) + chosen)
    for side in (-1, 1):
        got, n = 0, frame + side * step
        while got < per_side and min(available) <= n <= max(available):
            if ok(n):
                chosen.append(n)
                got += 1
                n += side * step
            else:
                n += side
    for n in sorted(available, key=lambda n: abs(n - frame)):          # a short side is made up for on the other one
        if len(chosen) >= 2 * per_side:
            break
        if abs(n - frame) >= gap and ok(n):
            chosen.append(n)
    return sorted(chosen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='Y:/')
    p.add_argument('--labels', required=True, help='label_work/<dataset> folder of the labelling tool')
    p.add_argument('--out', required=True)
    p.add_argument('--step', type=int, default=4)
    p.add_argument('--gap', type=int, default=3)
    p.add_argument('--dry', action='store_true')
    args = p.parse_args()
    src, out = Path(args.src), Path(args.out)
    if not args.dry:
        shutil.rmtree(out, ignore_errors=True)
        (out / 'annotations').mkdir(parents=True)
    report = {}
    for split, source in SOURCE.items():
        records = [json.loads(f.read_text(encoding='utf-8')) for f in (Path(args.labels) / split).glob('*.json')]
        have = collections.defaultdict(set)                                          # clip -> frames the labelled dataset holds
        for r in records:
            have[clip_of(Path(r['image']).stem)].add(number(Path(r['image']).stem))
        hands = sorted(Path(r['image']).stem for r in records if r.get('reviewed') and any(b['cls'] == 'hand' for b in r['boxes']))
        folders = {'_'.join(n.split('_')[:4]) for n in hands}
        by_clip = collections.defaultdict(dict)                                      # clip -> frame number -> (folder, source name)
        for folder in folders:
            for f in os.listdir(src / source / 'BBox' / 'label' / folder):
                if f.endswith('.json'):
                    clean = f[:-5].replace(' ', '_')                        # a few source names hold a space instead of '_'
                    by_clip[clip_of(clean)][number(clean)] = (folder, f[:-5])
        picked, short, sizes = {}, 0, collections.Counter()
        for clip, names in itertools.groupby(hands, key=clip_of):
            frames = by_clip.get(clip, {})
            sizes[len(frames)] += 1
            added = set()
            for n in names:
                extra = neighbours(number(n), set(frames), have[clip] | added, args.step, args.gap) if frames else []
                short += len(extra) < 4
                added.update(extra)
                for e in extra:
                    picked[frames[e][1]] = (frames[e][0], n)
        jobs = [(split, folder, name, str(src / source / 'BBox' / 'label' / folder / (name + '.json'))) for name, (folder, _) in picked.items()]
        with ThreadPoolExecutor(32) as pool:
            rows = list(pool.map(parse, jobs))
        dropped = collections.Counter(r['drop'] for r in rows if r['drop'])
        good = sorted((r for r in rows if not r['drop']), key=lambda r: r['name'])
        print(split, 'hand images', len(hands), 'in', len(sizes) and sum(sizes.values()), 'clips, frames per clip', dict(sizes),
              '| neighbours', len(picked), 'usable', len(good), dict(dropped), '| hand images with fewer than 4 neighbours', short, flush=True)
        report[split] = {'hand_images': len(hands), 'neighbours': len(good), 'dropped': dict(dropped)}
        if args.dry:
            continue
        image_dir = out / 'images' / split
        image_dir.mkdir(parents=True)
        images, annotations, listed = [], [], []

        def fetch(r):
            return r, (src / source / 'BBox' / 'image' / r['folder'] / (r['name'] + '.jpg')).read_bytes()
        with ThreadPoolExecutor(16) as pool:
            for r, data in pool.map(fetch, good):
                file_name = r['name'].replace(' ', '_') + '.jpg'
                (image_dir / file_name).write_bytes(data)
                with Image.open(image_dir / file_name) as im:
                    width, height = im.size
                x1, y1 = max(0.0, r['box'][0]), max(0.0, r['box'][1])
                x2, y2 = min(float(width), r['box'][2]), min(float(height), r['box'][3])
                if x2 - x1 < MIN_FACE or y2 - y1 < MIN_FACE:
                    (image_dir / file_name).unlink()
                    continue
                images.append({'id': len(images) + 1, 'file_name': file_name, 'width': width, 'height': height})
                annotations.append({'id': len(annotations) + 1, 'image_id': len(images), 'category_id': 1,
                                    'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                                    'area': round((x2 - x1) * (y2 - y1), 2), 'iscrowd': 0})
                listed.append({'image': file_name, 'neighbour_of': picked[r['name']][1] + '.jpg'})
        (out / 'annotations' / f'{split}.json').write_text(json.dumps(
            {'images': images, 'annotations': annotations, 'categories': [{'id': 1, 'name': 'face', 'supercategory': 'face'}]}))
        (out / f'neighbours_{split}.json').write_text(json.dumps(listed, indent=0))
        report[split]['images'] = len(images)
        print(split, 'copied', len(images), flush=True)
    if not args.dry:
        (out / 'build_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
