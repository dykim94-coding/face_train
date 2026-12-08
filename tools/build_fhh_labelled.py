"""Turn the reviewed labels of the labelling tool into training datasets with face, hand and head boxes.

    python tools/build_fhh_labelled.py --labels ../label_work --data data

    data/ai_hub_dms_fhh    AI-Hub DMS one frame per clip + the neighbour frames of the hand images
                           (label_work/ai_hub_dms_sampling_small + ai_hub_dms_hand_extra)
    data/fdh_hand_fhh      own IR recordings with a hand in front of the face (label_work/fdh_hand)
    data/data_fph_fhh      room-mirror IR camera, front seats (label_work/data_fph), stored at half size as JPEG
    data/dms_ir_fhh        own DMS IR cameras OV2311 / VG5761, frames sampled from the full sequences
                           (label_work/dms_ir, train / val split by person), stored at half size as JPEG
Each: images/<train|val>/, annotations/<train|val>.json with categories 1 face, 2 hand, 3 head.
Only images marked as reviewed and not excluded are taken. Images are hard-linked where they are not resized.
"""
import argparse
import collections
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

CLASS_ID = {'face': 1, 'hand': 2, 'head': 3}
SETS = {                       # output name -> (label_work folders, scale, jpeg)
    'ai_hub_dms_fhh': (['ai_hub_dms_sampling_small', 'ai_hub_dms_hand_extra'], 1.0),
    'fdh_hand_fhh': (['fdh_hand'], 1.0),
    'data_fph_fhh': (['data_fph'], 0.5),
    'dms_ir_fhh': (['dms_ir'], 0.5),
}
MIN_SIDE = 2.0                 # px after scaling: smaller boxes are slips of the mouse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', default='../label_work')
    p.add_argument('--data', default='data')
    args = p.parse_args()
    labels, data = Path(args.labels), Path(args.data)
    report = {}
    for out_name, (sources, scale) in SETS.items():
        out = data / out_name
        shutil.rmtree(out, ignore_errors=True)
        (out / 'annotations').mkdir(parents=True)
        for split in ('train', 'val'):
            image_dir = out / 'images' / split
            image_dir.mkdir(parents=True)
            images, annotations, count = [], [], collections.Counter()
            for source in sources:
                for record_path in sorted((labels / source / split).glob('*.json')):
                    r = json.loads(record_path.read_text(encoding='utf-8'))
                    original = data / source / 'images' / split / Path(r['image']).name
                    if not r.get('reviewed') or r.get('excluded') or not original.exists():
                        continue
                    width, height = r['width'], r['height']
                    if scale == 1.0:
                        name = original.name
                        os.link(original, image_dir / name)
                    else:
                        name = original.stem + '.jpg'
                        width, height = round(width * scale), round(height * scale)
                        picture = cv2.imdecode(np.fromfile(original, np.uint8), cv2.IMREAD_GRAYSCALE)
                        picture = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
                        cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(image_dir / name)
                    images.append({'id': len(images) + 1, 'file_name': name, 'width': width, 'height': height})
                    count['images'] += 1
                    count['hand images'] += any(b['cls'] == 'hand' for b in r['boxes'])
                    for b in r['boxes']:
                        x1, y1, x2, y2 = (v * scale for v in b['box'])
                        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
                        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                            count['dropped tiny box'] += 1
                            continue
                        annotations.append({'id': len(annotations) + 1, 'image_id': len(images), 'category_id': CLASS_ID[b['cls']],
                                            'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                                            'area': round((x2 - x1) * (y2 - y1), 2), 'iscrowd': 0})
                        count[b['cls']] += 1
            (out / 'annotations' / f'{split}.json').write_text(json.dumps({
                'images': images, 'annotations': annotations,
                'categories': [{'id': i, 'name': c, 'supercategory': 'person'} for c, i in CLASS_ID.items()]}))
            report[f'{out_name}/{split}'] = dict(count)
            print(out_name, split, dict(count), flush=True)
        (out / 'build_report.json').write_text(json.dumps({k: v for k, v in report.items() if k.startswith(out_name)}, indent=1))


if __name__ == '__main__':
    main()
