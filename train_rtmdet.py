"""Train RTMDet (MMDetection 3.3, Apache 2.0) on the same data combinations as train.py, for comparison with YOLOX.

Local:    python train_rtmdet.py --dataset fhh_oi_aihub_fph_dmsir --data-root data --no-clearml     (needs mmdet installed)
Cluster:  python train_rtmdet.py --dataset fhh_oi_aihub_fph_dmsir --input-size 256 --queue slurm

On the cluster MMDetection is installed at the start of the job (the YOLOX image has a newer torch than the prebuilt
mmcv wheels, so this script uses its own image). The best checkpoint (EMA weights, by val mAP) is exported to ONNX with
rtmdet/export.py and both are uploaded as artifacts 'best_ckpt' and 'onnx'.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train import CLEARML_DATASET_NAME, DATASETS, PROJECT, TRAIN_VAL_SPLIT   # noqa: E402  (no heavy imports there)

DOCKER_IMAGE = 'pytorch/pytorch:2.1.2-cuda12.1-cudnn8-devel'
MMCV_WHEELS = 'https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html'
PACKAGES = ['clearml', 'boto3', 'numpy<2', 'pycocotools', 'onnx==1.16.2', 'onnxsim==0.4.36', 'protobuf<6', 'psutil', 'tqdm']   # newer onnx needs numpy 2
COCO_WEIGHTS = {'tiny': 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth',
                's': 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth'}
CLASS_ID = {'face': 1, 'hand': 2, 'head': 3}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=list(DATASETS), default='')
    p.add_argument('--data-root', default='')
    p.add_argument('--model', choices=list(COCO_WEIGHTS), default='tiny')
    p.add_argument('--classes', nargs='+', default=['face', 'hand', 'head'], choices=list(CLASS_ID))
    p.add_argument('--input-size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pretrained', default='coco', help="'coco' or 'none'")
    p.add_argument('--name', default='')
    p.add_argument('--output-dir', default='')
    p.add_argument('--limit-train', type=int, default=0)
    p.add_argument('--limit-eval', type=int, default=0)
    p.add_argument('--no-clearml', action='store_true')
    p.add_argument('--project', default=PROJECT)
    p.add_argument('--queue', default='')
    return p.parse_args()


def merge_coco(sources, out_path, limit, classes):
    """Like face_exp.merge_coco (absolute file names, classes renumbered 1..N), without importing YOLOX."""
    images, annotations = [], []
    remap = {CLASS_ID[c]: i + 1 for i, c in enumerate(classes)}
    for root, split in sources:
        data = json.loads((Path(root) / 'annotations' / f'{split}.json').read_text())
        picked = data['images']
        if limit and len(picked) > limit:
            picked = random.Random(0).sample(picked, limit)
        new_id = {}
        for image in picked:
            new_id[image['id']] = len(images) + 1
            images.append({**image, 'id': len(images) + 1,
                           'file_name': str((Path(root) / 'images' / split / image['file_name']).resolve())})
        for a in data['annotations']:
            if a['image_id'] in new_id and a['category_id'] in remap:
                annotations.append({**a, 'id': len(annotations) + 1, 'image_id': new_id[a['image_id']],
                                    'category_id': remap[a['category_id']], 'iscrowd': int(a.get('iscrowd', 0))})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'images': images, 'annotations': annotations,
                                    'categories': [{'id': i + 1, 'name': c} for i, c in enumerate(classes)]}))
    return len(images), len(annotations)


def install_mmdet():
    try:
        import mmdet  # noqa: F401
        from mmcv.ops import batched_nms  # noqa: F401
        return
    except ImportError:
        pass
    pip = [sys.executable, '-m', 'pip', 'install', '-q']
    subprocess.check_call(pip + ['mmcv==2.1.0', '-f', MMCV_WHEELS, 'mmdet==3.3.0', 'mmengine==0.10.5', 'numpy<2'])
    # mmcv pulls in opencv-python, which needs libGL (not in the image): replace it by the headless build
    subprocess.call([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'opencv-python', 'opencv-python-headless'])
    subprocess.check_call(pip + ['opencv-python-headless<4.12'])


def build_config(args, work, train_json, val_json, classes):
    import mmdet
    import torch
    from mmengine.config import Config
    cfg = Config.fromfile(str(Path(mmdet.__file__).parent / '.mim' / 'configs' / 'rtmdet' / f'rtmdet_{args.model}_8xb32-300e_coco.py'))
    size, epochs = args.input_size, args.epochs
    stage2 = max(1, round(epochs * 20 / 300 * 1.5))                 # last epochs without mosaic / mixup (300 -> 20; 50 -> 5)
    lr = 0.004 * args.batch_size / 256

    def at_size(pipeline):                                          # the reference pipelines are written for 640
        steps = []
        for step in pipeline:
            step = dict(step)
            step.pop('backend_args', None)
            for key in ('img_scale', 'scale', 'crop_size', 'size'):
                if key in step:
                    step[key] = tuple(int(v * size / 640) for v in step[key])
            if isinstance(step.get('pad_val'), (list, tuple)):
                step['pad_val'] = tuple(step['pad_val'])
            elif 'pad_val' in step and not isinstance(step['pad_val'], (int, float)):
                step['pad_val'] = dict(img=tuple(step['pad_val']['img']))
            steps.append(step)
        return steps
    pipeline1 = at_size(cfg.train_pipeline)
    pipeline2 = at_size(cfg.train_pipeline_stage2)
    test_pipeline = at_size(cfg.test_pipeline)
    meta = dict(classes=tuple(classes))

    def dataset(ann, pipeline, test):
        return dict(type='CocoDataset', metainfo=meta, data_root='', ann_file=str(ann), data_prefix=dict(img=''),
                    filter_cfg=None if test else dict(filter_empty_gt=False, min_size=8), test_mode=test, pipeline=pipeline)
    cfg.model.bbox_head.num_classes = len(classes)
    if args.pretrained == 'none':
        cfg.model.backbone.init_cfg = None
    else:
        cfg.model.backbone.init_cfg = None                           # everything comes from the COCO detector
        cfg.load_from = COCO_WEIGHTS[args.model]
    loader = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True)
    cfg.train_dataloader = dict(**loader, sampler=dict(type='DefaultSampler', shuffle=True), batch_sampler=None,
                                dataset=dataset(train_json, pipeline1, False))
    cfg.val_dataloader = dict(**loader, drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False),
                              dataset=dataset(val_json, test_pipeline, True))
    cfg.test_dataloader = cfg.val_dataloader
    cfg.val_evaluator = dict(type='CocoMetric', ann_file=str(val_json), metric='bbox', format_only=False, proposal_nums=(100, 1, 10))
    cfg.test_evaluator = cfg.val_evaluator
    cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=epochs, val_interval=5, dynamic_intervals=[(epochs - stage2, 1)])
    cfg.optim_wrapper = dict(type='AmpOptimWrapper' if torch.cuda.is_available() else 'OptimWrapper',
                             optimizer=dict(type='AdamW', lr=lr, weight_decay=0.05),
                             paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True))
    cfg.param_scheduler = [
        dict(type='LinearLR', start_factor=1.0e-5, by_epoch=False, begin=0, end=500),
        dict(type='CosineAnnealingLR', eta_min=lr * 0.05, begin=epochs // 2, end=epochs, T_max=epochs - epochs // 2,
             by_epoch=True, convert_to_iter_based=True)]
    cfg.default_hooks.checkpoint = dict(type='CheckpointHook', interval=5, max_keep_ckpts=2, save_best='coco/bbox_mAP', rule='greater')
    cfg.default_hooks.logger = dict(type='LoggerHook', interval=50)
    cfg.custom_hooks = [
        dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002, update_buffers=True, priority=49),
        dict(type='PipelineSwitchHook', switch_epoch=epochs - stage2, switch_pipeline=pipeline2)]
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=args.batch_size)
    cfg.work_dir = str(work)
    cfg.randomness = dict(seed=0)
    return cfg


def main():
    args = parse_args()
    task = None
    if not args.no_clearml:
        from clearml import Task
        task = Task.init(project_name=args.project, task_name=args.name or f'rtmdet_{args.model}_{args.dataset}', auto_connect_arg_parser=False)
        args = argparse.Namespace(**task.connect(vars(args), name='Args'))
        task.set_base_docker(docker_image=DOCKER_IMAGE, docker_arguments='--shm-size=8g')
        task.set_packages(PACKAGES)
        if args.queue:
            task.execute_remotely(queue_name=args.queue)
    if isinstance(args.classes, str):
        import ast
        args.classes = list(ast.literal_eval(args.classes)) if args.classes.strip().startswith('[') else args.classes.split()
    for key in ('input_size', 'epochs', 'batch_size', 'workers', 'limit_train', 'limit_eval'):
        setattr(args, key, int(getattr(args, key)))
    if args.dataset not in DATASETS:
        raise SystemExit(f'--dataset must be one of {list(DATASETS)}')
    name = args.name or f'rtmdet_{args.model}_{args.dataset}'
    # ---- everything below runs on the machine that trains ----
    install_mmdet()
    import torch
    from mmengine.runner import Runner, load_checkpoint
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from rtmdet.export import to_onnx
    register_all_modules()

    names = DATASETS[args.dataset]
    if args.data_root:
        roots = {n: Path(args.data_root).resolve() / n for n in names}
    else:
        from clearml import Dataset
        roots = {n: Path(Dataset.get(dataset_project=args.project, dataset_name=CLEARML_DATASET_NAME[n]).get_local_copy()) for n in names}
    work = Path(args.output_dir or ROOT / 'RTMDet_outputs') / name
    classes = list(args.classes)
    n_train = merge_coco([(roots[n], 'train') for n in names], work / 'lists' / 'train.json', args.limit_train, classes)
    n_val = merge_coco([(roots[n], TRAIN_VAL_SPLIT[n]) for n in names if n in TRAIN_VAL_SPLIT], work / 'lists' / 'val.json', args.limit_eval, classes)
    print(f'train: {n_train[0]} images / {n_train[1]} boxes | val: {n_val[0]} images / {n_val[1]} boxes', flush=True)

    cfg = build_config(args, work, work / 'lists' / 'train.json', work / 'lists' / 'val.json', classes)
    Runner.from_cfg(cfg).train()

    best = sorted(work.glob('best_coco_bbox_mAP_epoch_*.pth'), key=lambda p: p.stat().st_mtime)[-1]
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(best), map_location='cpu')            # 'state_dict' of a checkpoint saved with the EMA hook holds the EMA weights
    model.eval()
    onnx_path = to_onnx(model, args.input_size, work / f'{name}__best_ckpt.onnx')
    print('best checkpoint', best.name, '->', onnx_path, flush=True)
    if task is not None:
        task.upload_artifact('best_ckpt', str(best))
        task.upload_artifact('onnx', str(onnx_path))


if __name__ == '__main__':
    main()
