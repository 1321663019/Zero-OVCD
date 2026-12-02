"""Zero-OVCD Stage II LEVIR-CD / ChangerEx reproducibility example.

Run subcommands separately so that checkpoint selection is explicit. Original
training loops and numerical processing are retained in the packaged modules.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def images(folder):
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(p)
    return {f.name: f for f in sorted(p.iterdir()) if f.is_file() and f.suffix.lower()=='.png'}


def link_or_copy(src, dst):
    src, dst = Path(src),Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        raise FileExistsError(f'Output already exists (refusing to overwrite): {dst}')
    try:
        os.link(src,dst)
    except OSError:
        shutil.copy2(src,dst)


def matched_split(raw, split, require_label=True):
    root = Path(raw)/split
    a,b = images(root/'A'), images(root/'B')
    if not a or set(a)!=set(b):
        raise ValueError(f'{root}: A and B PNG filenames must match and be non-empty')
    label_dir = root/'pseudolabel'
    if not label_dir.is_dir():
        label_dir = root/'label'
    lab=images(label_dir) if label_dir.is_dir() else {}
    if require_label and set(a)!=set(lab):
        raise ValueError(f'{root}: A/B/pseudolabel (or label) filenames must match')
    return a,b,lab



def merge_train_val_for_prediction(raw, work):
    """Merge user-prepared train/val into all/ during warm-up checkpoint prediction.

    Only hard-link/copy existing image pairs and Stage I pseudo-labels; do not
    touch the original source directories or change image/mask contents.
    """
    raw = Path(raw).resolve()
    all_dir = work/'all'
    observed = set()
    for split in ('train', 'val'):
        a, b, lab = matched_split(raw, split)
        duplicates = observed.intersection(a)
        if duplicates:
            raise ValueError(f'train/val have duplicate filenames: {sorted(duplicates)[:10]}')
        observed.update(a)
        for name in a:
            for folder, source in (('A',a[name]), ('B',b[name]),
                                   ('Pseudo_label',lab[name])):
                destination=all_dir/folder/name
                if destination.exists():
                    # Allow an exact rerun but reject stale or conflicting masks.
                    import filecmp
                    if not filecmp.cmp(source,destination,shallow=False):
                        raise FileExistsError(f'Merged input differs from source: {destination}')
                else:
                    link_or_copy(source,destination)
    expected = observed
    for folder in ('A','B','Pseudo_label'):
        actual=set(images(all_dir/folder))
        if expected != actual:
            raise ValueError(f'{all_dir/folder} contains missing or stale filenames: '
                             f'missing={sorted(expected-actual)[:5]}, '
                             f'extra={sorted(actual-expected)[:5]}')
    print(f'Automatically merged train+val: {len(observed)} pairs -> {all_dir}')


def label_folder(data_root, split):
    """Use user-provided pseudo labels directly; support 'pseudolabel' or 'label'."""
    root=Path(data_root)/split
    for label_name in ('pseudolabel','label'):
        if (root/label_name).is_dir():
            return label_name
    raise FileNotFoundError(f'Missing {root}/pseudolabel (or label)')


def build_training_config(config_path, data_root, pretrained, work_dir, override_iters=None):
    from mmengine.config import Config
    cfg=Config.fromfile(str(config_path))
    cfg.model.pretrained=str(Path(pretrained).resolve())
    for split, key in [('train','train_dataloader'),('val','val_dataloader'),('test','test_dataloader')]:
        cfg[key].dataset.data_root=str(data_root.resolve())
        if (Path(data_root)/split).is_dir():
            cfg[key].dataset.data_prefix['seg_map_path'] = f'{split}/{label_folder(data_root, split)}'
    cfg.work_dir=str(work_dir.resolve())
    if override_iters is not None:
        cfg.train_cfg.max_iters=override_iters
    # Dump resolved inheritance so the generated file is self-contained.
    config_out = work_dir/'generated_config.py'
    work_dir.mkdir(parents=True,exist_ok=True)
    cfg.dump(str(config_out))
    return config_out


def training(config, data_root, pretrained, output, max_iters=None):
    # The bundled tools/train.py is always located beside demo_stage2.py.
    # Resolve internal code paths automatically; users only configure data/weights.
    stage2_root = Path(__file__).resolve().parent
    train_script = stage2_root / 'tools' / 'train.py'
    if not Path(pretrained).is_file():
        raise FileNotFoundError(pretrained)
    for label, location in (("Training config", config),
                            ("Training script", train_script)):
        path = Path(location)
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    for split in ('train', 'val'):
        matched_split(data_root, split)
    generated=build_training_config(config, data_root, pretrained, output, max_iters)
    env=os.environ.copy()
    env['PYTHONPATH']=str(stage2_root)+os.pathsep+env.get('PYTHONPATH','')
    cmd=[sys.executable,str(train_script),'--config',str(generated),'--work-dir',str(output)]
    print('Launching:', ' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=str(stage2_root),env=env,check=True)


def predict_many(config, checkpoints, root, splits, dest, device='cuda:0', checkpoint_num=3):
    from predict_checkpoints import predict
    if len(checkpoints) != checkpoint_num:
        raise ValueError(f'Expected {checkpoint_num} checkpoints, got {len(checkpoints)}')
    for idx,ckpt in enumerate(checkpoints,1):
        for split in splits:
            predict(config, ckpt, root, split, dest/f'all{idx}',device=device)


def build_high_dataset(work):
    raw_all=work/'all'
    high=work/'data/high'
    from postprocess import files
    for split, folder in [('train','train_label'),('val','val_label')]:
        label=files(raw_all/folder)
        for name,src in label.items():
            for part,source in [('A',raw_all/'A'/name),('B',raw_all/'B'/name),('label',src)]:
                if not source.exists():
                    raise FileNotFoundError(source)
                link_or_copy(source,high/split/part/name)
    print(f'High-agreement training dataset prepared: {high}')


def run_postprocess(work, checkpoint_num=3):
    from postprocess import vote_four,select_agreement,split_clean
    all_dir=work/'all'
    pred=[all_dir/f'all{i}' for i in range(1, checkpoint_num + 1)]
    vote_four(pred,all_dir/'Pseudo_label',all_dir/'allre')
    select_agreement(pred,all_dir/'Pseudo_label',all_dir/'allre',all_dir/'clean',all_dir/'noisy')
    split_clean(all_dir/'clean',all_dir/'Pseudo_label',all_dir/'train_label',all_dir/'val_label')
    build_high_dataset(work)


def parse_arguments() -> argparse.Namespace:
    """Central path configuration, matching the Stage I demo interface.

    Edit the defaults below once to fit your machine. Run a selected step
    with `--step`, or change its default for one-click IDE execution.
    """
    parser = argparse.ArgumentParser(description="Zero-OVCD Stage II LEVIR-CD Demo")

    # Select one of the six reproducible steps. Changing this default
    # lets you click Run in an IDE without typing a terminal command.
    parser.add_argument(
        "--step", type=str, default="train-warmup",
        choices=("train-warmup", "predict-warmup", "postprocess",
                 "train-high", "predict-final", "vote-final"),
        help="Stage II step to execute; intermediate results are reused",
    )

    # ================== Windows absolute paths: EDIT THESE ==================
    # The paths below are examples, not automatically detected real paths.
    # Change them to your actual dataset, weights and checkpoint locations.
    # Keeping work_dir unchanged across steps is required.
    # User-prepared LEVIR-CD: train/val/test with A, B and pseudolabel or label.
    parser.add_argument(
        "--source_data", type=str,
        default=r"D:\pyk\xm\ZeroOVCD_StageII\stage2\data\LEVIRCD",
        help="Original LEVIR-CD images + Stage I pseudo-labels for all steps",
    )
    # Holds checkpoint predictions, merged train+val, and high-agreement data.
    parser.add_argument(
        "--work_dir", type=str,
        default=r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2",
        help="Output workspace; keep the same path for all steps",
    )
    # The same ResNet-18 V1c *pretrained* initialization for both phases.
    parser.add_argument(
        "--pretrained", type=str,
        default=r"D:\pyk\xm\ZeroOVCD_StageII\stage2\checkpoint\resnet18_v1c.pth",
        help="ResNet-18 V1c pretrained weights (used in both training phases)",
    )

    # Training configuration paths. The bundled tools/train.py is found automatically.
    parser.add_argument(
        "--warmup_config", type=str,
        default=r"D:\pyk\xm\ZeroOVCD_StageII\stage2\configs\changer\changer_ex_r18_512x512_40k_levircd_RE.py",
        help="LEVIR-CD warm-up training configuration",
    )
    parser.add_argument(
        "--high_config", type=str,
        default=r"D:\pyk\xm\ZeroOVCD_StageII\stage2\configs\changer\train2\changer_ex_r18_512x512_40k_levircd_RE.py",
        help="LEVIR-CD high-agreement training configuration",
    )

    # The checkpoint filenames below are placeholders: after each phase,
    # enter the ACTUAL last three record-improving .pth filenames.
    # Number of record-improving checkpoints selected in EACH training phase.
    # The paper uses K=3. Both phases use the same K, but different .pth files.
    parser.add_argument(
        "--num_checkpoints", type=int, default=3,
        help="Shared checkpoint count K for both training phases (paper: K=3)",
    )
    parser.add_argument(
        "--warmup_checkpoints", nargs="+", type=str,
        default=[
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\warmup\warmup_ckpt_1.pth",
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\warmup\warmup_ckpt_2.pth",
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\warmup\warmup_ckpt_3.pth",
        ],
        metavar="WARMUP_CKPT",
        help="Warm-up checkpoint paths, used only for predict-warmup",
    )
    parser.add_argument(
        "--high_checkpoints", nargs="+", type=str,
        default=[
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\high_train\high_ckpt_1.pth",
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\high_train\high_ckpt_2.pth",
            r"D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2\high_train\high_ckpt_3.pth",
        ],
        metavar="HIGH_CKPT",
        help="High-agreement checkpoint paths, used only for predict-final",
    )
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device used when exporting checkpoint predictions")
    # ===================================================================
    return parser.parse_args()


def _require_checkpoints(checkpoints, flag, checkpoint_num):
    if checkpoint_num < 1:
        raise ValueError("--num_checkpoints must be at least 1")
    if len(checkpoints) != checkpoint_num:
        raise ValueError(
            f"Please configure exactly {checkpoint_num} checkpoint paths in {flag} "
            "inside parse_arguments(), or supply them on the command line."
        )
    return checkpoints


def main(args=None):
    if args is None:
        args = parse_arguments()
    if args.num_checkpoints < 1:
        raise ValueError("--num_checkpoints must be at least 1")
    work = Path(args.work_dir).resolve()
    source = Path(args.source_data).resolve()
    if args.step == "train-warmup":
        # Warm-up: 20,000 iterations, directly on user-prepared train/val.
        training(args.warmup_config, source, args.pretrained, work / "warmup")
    elif args.step == "predict-warmup":
        checkpoints = _require_checkpoints(
            args.warmup_checkpoints, "--warmup_checkpoints", args.num_checkpoints)
        merge_train_val_for_prediction(source, work)
        predict_many(args.warmup_config, checkpoints, source,
                     ("train", "val"), work / "all", args.device, args.num_checkpoints)
    elif args.step == "postprocess":
        run_postprocess(work, args.num_checkpoints)
    elif args.step == "train-high":
        # High-agreement: independent initialization, 60,000 iterations.
        training(args.high_config, work / "data/high", args.pretrained, work / "high_train")
    elif args.step == "predict-final":
        checkpoints = _require_checkpoints(
            args.high_checkpoints, "--high_checkpoints", args.num_checkpoints)
        matched_split(source, 'test')
        predict_many(args.high_config, checkpoints, source,
                     ("test",), work / "final", args.device, args.num_checkpoints)
    elif args.step == "vote-final":
        from postprocess import vote_four
        final = work / "final"
        vote_four([final / f"all{i}" for i in range(1, args.num_checkpoints + 1)],
                  source / "test" / label_folder(source,'test'), final / "prediction")
    else:
        raise ValueError(f"Unknown step: {args.step}")


if __name__ == "__main__":
    main()
