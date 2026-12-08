"""Train YOLOX-s face detection on kaggle / soloface / both / all (= both + AI-Hub DMS subset) /
all_small (= both + the one-frame-per-clip DMS subset) / all_small_noface (= all_small + our own IR frames
without a face: hands and objects close to the camera).

Local:    python train.py --dataset kaggle --data-root data --no-clearml
Cluster:  python train.py --dataset both --queue slurm          (data comes from ClearML Datasets)
Continue: python train.py --dataset all --pretrained clearml:<task id> --epochs 20 --lr-scale 0.2 --queue slurm

Whatever it trains on, the best checkpoint is finally scored on the same fixed benchmarks
(Kaggle val, SoloFace test, DMS val) so all models are directly comparable.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'third_party' / 'YOLOX'))

DATASETS = {                      # --dataset choice -> names used on disk / in ClearML
    'kaggle': ['kaggle'],
    'soloface': ['soloface'],
    'both': ['kaggle', 'soloface'],
    'all': ['kaggle', 'soloface', 'ai_hub_dms_sampling'],
    'all_small': ['kaggle', 'soloface', 'ai_hub_dms_sampling_small'],
    'all_small_noface': ['kaggle', 'soloface', 'ai_hub_dms_sampling_small', 'ir_no_face'],
    'open_images_fhh': ['open_images_fhh'],     # Open Images subset with face, hand and head boxes (see --classes)
    # in-cabin data labelled with face, hand and head (tools/build_fhh_labelled.py), alone and with Open Images
    'fhh_aihub': ['ai_hub_dms_fhh'],
    'fhh_oi_aihub': ['open_images_fhh', 'ai_hub_dms_fhh'],
    'fhh_incabin': ['ai_hub_dms_fhh', 'fdh_hand_fhh', 'data_fph_fhh'],
    'fhh_oi_incabin': ['open_images_fhh', 'ai_hub_dms_fhh', 'fdh_hand_fhh', 'data_fph_fhh'],
    'fhh_oi_aihub_fph': ['open_images_fhh', 'ai_hub_dms_fhh', 'data_fph_fhh'],        # without the own IR hand recordings
    'fhh_oi_aihub_fph_dmsir': ['open_images_fhh', 'ai_hub_dms_fhh', 'data_fph_fhh', 'dms_ir_fhh'],   # + own DMS cameras (OV2311, VG5761)
}
PROJECT = 'FD-FS (Face - object detection, feasibility study)'   # same in tools/upload_dataset.py
CLEARML_DATASET_NAME = {'kaggle': 'kaggle_face', 'soloface': 'soloface', 'ai_hub_dms_sampling': 'ai_hub_dms_sampling',
                        'ai_hub_dms_sampling_small': 'ai_hub_dms_sampling_small', 'ir_no_face': 'ir_no_face', 'open_images_fhh': 'open_images_fhh',
                        'ai_hub_dms_fhh': 'ai_hub_dms_fhh', 'fdh_hand_fhh': 'fdh_hand_fhh', 'data_fph_fhh': 'data_fph_fhh', 'dms_ir_fhh': 'dms_ir_fhh'}
TRAIN_VAL_SPLIT = {'kaggle': 'val', 'soloface': 'val', 'ai_hub_dms_sampling': 'val',
                   'ai_hub_dms_sampling_small': 'val', 'open_images_fhh': 'val',
                   'ai_hub_dms_fhh': 'val', 'fdh_hand_fhh': 'val', 'data_fph_fhh': 'val', 'dms_ir_fhh': 'val'}   # used during training (both DMS subsets share one val split)
TRAIN_REPEAT = {'ir_no_face': 10, 'fdh_hand_fhh': 5}   # tiny sets are listed this many times per epoch (ir_no_face: 253 images, train split only; fdh_hand_fhh: 141)
BENCHMARKS = {'kaggle_val': ('kaggle', 'val'), 'soloface_test': ('soloface', 'test'),
              'dms_val': ('ai_hub_dms_sampling', 'val')}
OWN_BENCHMARK = {'open_images_fhh': ('oi_test', 'open_images_fhh', 'test')}    # extra benchmark, also scored per class
COCO_YOLOX = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_{}.pth'
DOCKER_IMAGE = 'pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel'
PACKAGES = ['clearml', 'boto3', 'numpy<2', 'opencv-python-headless', 'loguru', 'tabulate',
            'pycocotools', 'thop', 'tensorboard', 'psutil', 'tqdm']   # torch comes with the image


def parse_args():
    p = argparse.ArgumentParser()
    # Not argparse-"required": on a ClearML agent the script starts with an empty command
    # line and the values arrive through task.connect() in main().
    p.add_argument('--dataset', choices=list(DATASETS), default='')
    p.add_argument('--data-root', default='', help='local folder holding kaggle/ and soloface/; '
                   'empty = fetch ClearML Datasets')
    p.add_argument('--epochs', type=int, default=50, help='0 = no training, only benchmark --pretrained')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--devices', type=int, default=1, help='number of GPUs')
    p.add_argument('--pretrained', default='coco', help="'coco', 'none', a .pth path, or 'clearml:<task id>' "
                   "(continue from that task's best_ckpt artifact)")
    p.add_argument('--lr-scale', type=float, default=1.0, help='multiplies the learning rate (e.g. 0.2 to fine-tune)')
    p.add_argument('--save-every', type=int, default=0, help='also keep and upload the checkpoint of every Nth epoch '
                   '(a multiple of 5: that is how often the model is evaluated and saved)')
    p.add_argument('--model', choices=['s', 'tiny', 'nano'], default='s', help='YOLOX size')
    p.add_argument('--classes', nargs='+', default=['face'], choices=['face', 'hand', 'head'],
                   help='classes of the model; boxes of other classes in the data are ignored')
    p.add_argument('--no-repeat', action='store_true', help='list every dataset once (ignore TRAIN_REPEAT)')
    p.add_argument('--input-size', type=int, default=640, help='square training / test size (multi-scale training spans about +-25%)')
    p.add_argument('--no-fp16', action='store_true')
    p.add_argument('--print-interval', type=int, default=50, help='log every N iterations')
    p.add_argument('--name', default='', help='experiment name (default: yolox_s_face_<dataset>)')
    # Empty = <repo>/YOLOX_outputs, resolved where the training actually runs (an absolute
    # default would be recorded on the submitting machine and reused on the GPU node).
    p.add_argument('--output-dir', default='')
    p.add_argument('--limit-train', type=int, default=0, help='debug: use only N training images per dataset')
    p.add_argument('--limit-eval', type=int, default=0, help='debug: use only N images per eval set')
    p.add_argument('--no-clearml', action='store_true')
    p.add_argument('--project', default=PROJECT)
    p.add_argument('--queue', default='', help='ClearML queue; empty = run here (still tracked)')
    return p.parse_args()


def resolve_roots(args, names):
    """name -> dataset root directory."""
    if args.data_root:
        return {n: Path(args.data_root).resolve() / n for n in names}
    if args.no_clearml:
        raise SystemExit('--no-clearml needs --data-root')
    from clearml import Dataset
    return {n: Path(Dataset.get(dataset_project=args.project,
                                dataset_name=CLEARML_DATASET_NAME[n]).get_local_copy()) for n in names}


def pretrained_path(args):
    if args.pretrained == 'none':
        return None
    if args.pretrained.startswith('clearml:'):
        from clearml import Task
        return Task.get_task(task_id=args.pretrained.split(':', 1)[1]).artifacts['best_ckpt'].get_local_copy()
    if args.pretrained != 'coco':
        return args.pretrained
    target = ROOT / 'weights' / f'yolox_{args.model}.pth'
    if not target.exists():
        import torch
        target.parent.mkdir(exist_ok=True)
        try:
            torch.hub.download_url_to_file(COCO_YOLOX.format(args.model), str(target))
        except Exception as exc:
            raise SystemExit(f'Could not download COCO weights ({exc}). '
                             'Pass --pretrained <file.pth> or --pretrained none.')
    return str(target)


def run_training(exp, trainer_args):
    import torch.backends.cudnn as cudnn
    from yolox.exp import check_exp_value
    from yolox.utils import configure_module
    configure_module()
    cudnn.benchmark = True
    check_exp_value(exp)
    exp.get_trainer(trainer_args).train()


def main():
    args = parse_args()

    task = None
    if not args.no_clearml:
        from clearml import Task
        task = Task.init(project_name=args.project,
                         task_name=args.name or f'yolox_s_face_{args.dataset}',
                         auto_connect_arg_parser=False)
        # Explicit two-way binding: stored on submit, and on the agent the stored values
        # replace the (empty-command-line) defaults.
        args = argparse.Namespace(**task.connect(vars(args), name='Args'))
        task.set_base_docker(docker_image=DOCKER_IMAGE, docker_arguments='--shm-size=8g')
        task.set_packages(PACKAGES)
        if args.queue:
            task.execute_remotely(queue_name=args.queue)   # local process ends here
    if isinstance(args.classes, str):            # a list can come back from the ClearML server as its text form
        import ast
        args.classes = list(ast.literal_eval(args.classes)) if args.classes.strip().startswith('[') else args.classes.split()
    if args.dataset not in DATASETS:
        raise SystemExit(f'--dataset must be one of {list(DATASETS)} (got {args.dataset!r})')
    name = args.name or f'yolox_s_face_{args.dataset}'
    args.output_dir = args.output_dir or str(ROOT / 'YOLOX_outputs')
    # ---- everything below runs on the machine that actually trains ----
    import torch
    from yolox.core import launch
    from face_exp import FaceExp, merge_coco

    train_names = DATASETS[args.dataset]
    roots = resolve_roots(args, sorted(set(train_names) | ({d for d, _ in BENCHMARKS.values()} if 'face' in args.classes else set())))
    work = Path(args.output_dir) / name
    lists = work / 'lists'
    classes = list(args.classes)
    n_train = merge_coco([(roots[n], 'train') for n in train_names
                          for _ in range(1 if str(args.no_repeat) == 'True' else TRAIN_REPEAT.get(n, 1))], lists / 'train.json',
                         limit=args.limit_train, classes=classes)
    n_val = merge_coco([(roots[n], TRAIN_VAL_SPLIT[n]) for n in train_names if n in TRAIN_VAL_SPLIT], lists / 'val.json',
                       limit=args.limit_eval, classes=classes)
    print(f'train: {n_train[0]} images / {n_train[1]} boxes | val: {n_val[0]} images / {n_val[1]} boxes')

    exp = FaceExp(lists / 'train.json', lists / 'val.json', exp_name=name, output_dir=args.output_dir,
                  epochs=args.epochs, workers=args.workers, size=args.model, num_classes=len(classes))
    exp.print_interval = args.print_interval
    exp.input_size = exp.test_size = (args.input_size, args.input_size)
    exp.multiscale_range = max(1, round(args.input_size / 32 / 4))     # 640 -> 5 (480..800, the YOLOX default), 256 -> 2 (192..320)
    exp.save_history_ckpt = args.save_every > 0
    exp.basic_lr_per_img *= args.lr_scale      # YOLOX then multiplies by the batch size
    start = pretrained_path(args)
    if start:
        # Our own checkpoints also hold numpy scalars (best_ap), which newer torch refuses to
        # unpickle inside YOLOX's loader. Hand it a weights-only copy.
        weights = torch.load(start, map_location='cpu', weights_only=False)['model']
        shapes = {k: v.shape for k, v in exp.get_model().state_dict().items()}
        dropped = [k for k, v in weights.items() if k in shapes and v.shape != shapes[k]]
        if dropped:                            # class layers of a model with another number of classes start fresh
            print(f'pretrained layers with a different shape are not loaded: {dropped}')
            weights = {k: v for k, v in weights.items() if k not in dropped}
        start = str(work / 'start_weights.pth')
        torch.save({'model': weights}, start)
    if args.epochs > 0:
        trainer_args = argparse.Namespace(
            experiment_name=name, batch_size=args.batch_size, fp16=not args.no_fp16, ckpt=start,
            resume=False, start_epoch=None, cache=None, occupy=False, logger='tensorboard', exp_file=None)
        launch(run_training, args.devices, 1, 0, backend='nccl', dist_url='auto', args=(exp, trainer_args))

    # ---- fixed benchmarks on the best checkpoint (or on --pretrained itself when --epochs 0) ----
    best = work / 'best_ckpt.pth' if args.epochs > 0 else Path(start)
    model = exp.get_model()
    model.load_state_dict(torch.load(best, map_location='cpu', weights_only=False)['model'])
    model.cuda().eval()
    results = {}
    benchmarks = {b: (d, s, ['face']) for b, (d, s) in BENCHMARKS.items() if 'face' in classes}   # face-only data: only the face class is scored
    if args.dataset in OWN_BENCHMARK:
        own, dataset, split = OWN_BENCHMARK[args.dataset]
        benchmarks[own] = (dataset, split, classes)                                                  # mean over the model's classes
        benchmarks.update({f'{own}_{c}': (dataset, split, [c]) for c in classes if len(classes) > 1})
    for bench, (dataset, split, scored) in benchmarks.items():
        # The json always lists every class of the model (so a prediction of any class maps to a category) but
        # holds only the boxes of the scored classes: classes without boxes do not enter the mean.
        merge_coco([(roots[dataset], split)], lists / f'{bench}.json', limit=args.limit_eval, classes=classes)
        data = json.loads((lists / f'{bench}.json').read_text())
        keep = {classes.index(c) + 1 for c in scored}
        data['annotations'] = [a for a in data['annotations'] if a['category_id'] in keep]
        (lists / f'{bench}.json').write_text(json.dumps(data))
        ap, ap50, summary = exp.make_evaluator(lists / f'{bench}.json', args.batch_size).evaluate(
            model, False, half=not args.no_fp16)
        results[bench] = {'AP50_95': float(ap), 'AP50': float(ap50)}
        print(f'[{bench}] AP50:95 = {ap:.4f}  AP50 = {ap50:.4f}\n{summary}')
    (work / 'benchmark.json').write_text(json.dumps({'trained_on': args.dataset, **results}, indent=1))
    print(json.dumps(results, indent=1))
    if task is not None:
        for bench, values in results.items():
            for metric, value in values.items():
                task.get_logger().report_single_value(f'{bench}/{metric}', value)
        if args.epochs > 0:
            task.upload_artifact('best_ckpt', str(best))
            for epoch in range(args.save_every, args.epochs + 1, args.save_every) if args.save_every > 0 else []:
                history = work / f'epoch_{epoch}_ckpt.pth'
                if history.exists():
                    task.upload_artifact(f'epoch_{epoch:02d}_ckpt', str(history))
        task.upload_artifact('benchmark', str(work / 'benchmark.json'))


if __name__ == '__main__':
    main()
