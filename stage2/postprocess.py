"""Stage II postprocessing. Implements the supplied 4-vote and agreement rules.

Uses the source script's exact PR/F1 eps, ranking, top-k and all-black policy.
Inputs and outputs are grayscale PNG files with foreground > 0 and outputs 0/255.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import cv2
import numpy as np


def files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return {p.name: p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() == '.png'}


def read_mask(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f'Cannot read image: {path}')
    return (img > 0).astype(np.uint8)


def save_binary(path, mask):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), (mask.astype(np.uint8) * 255)):
        raise IOError(f'Cannot write mask: {path}')


def check_matching(primary, *others):
    expected = set(files(primary))
    if not expected:
        raise ValueError(f'No PNGs in {primary}')
    for folder in others:
        got = set(files(folder))
        if got != expected:
            raise ValueError(f'Filename mismatch between {primary} and {folder}: '
                             f'missing={sorted(expected-got)[:5]}, extra={sorted(got-expected)[:5]}')
    return sorted(expected)


def vote_four(pred_dirs, pseudo_dir, out_dir):
    """Equal-weight vote from K checkpoint predictions plus one Stage I pseudo-label.

    Threshold is ceil((K+1)/2); with K=3 this is the original four-vote
    threshold of 2. Connected-component union in the original script is
    pixelwise identical to the binary vote mask.
    """
    if len(pred_dirs) < 1:
        raise ValueError('At least one checkpoint prediction is required')
    names = check_matching(pseudo_dir, *pred_dirs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    required_votes = (len(pred_dirs) + 2) // 2
    for name in names:
        paths = [Path(d)/name for d in pred_dirs] + [Path(pseudo_dir)/name]
        masks = [read_mask(path) for path in paths]
        if len(set(m.shape for m in masks)) != 1:
            raise ValueError(f'Shape mismatch for {name}')
        summed = sum(m.astype(np.uint8) for m in masks)
        save_binary(out_dir/name, summed >= required_votes)
    print(f'{len(pred_dirs)+1}-way voting: {len(names)} masks -> {out_dir}')
    return names


def compute_prf1(pred, pseudo, eps=1e-6):
    """Source formula in both selection scripts; do not simplify eps behavior."""
    tp = np.logical_and(pred == 1, pseudo == 1).sum()
    fp = np.logical_and(pred == 1, pseudo == 0).sum()
    fn = np.logical_and(pred == 0, pseudo == 1).sum()
    precision = tp/(tp+fp+eps)
    recall = tp/(tp+fn+eps)
    f1 = 2*precision*recall/(precision+recall+eps)
    return float(precision), float(recall), float(f1)


def ranked(pred_dir, pseudo_dir):
    names = check_matching(pred_dir, pseudo_dir)
    scored = []
    for name in names:
        pred = read_mask(Path(pred_dir)/name)
        pseudo = read_mask(Path(pseudo_dir)/name)
        if pred.shape != pseudo.shape:
            raise ValueError(f'Shape mismatch: {name}')
        if pred.sum() == 0 and pseudo.sum() == 0:
            continue
        precision, recall, f1 = compute_prf1(pred, pseudo)
        score = (precision+f1)/2.0
        if score > 0.0:
            scored.append((name, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def keep_first(scored, fraction):
    if not (0 < fraction <= 1):
        raise ValueError('fraction should be between 0 and 1')
    k = max(1, int(len(scored)*fraction)) if scored else 0
    return {name for name, _ in scored[:k]}, {name for name, _ in scored[k:]}


def select_agreement(pred_dirs, pseudo_dir, updated_dir, clean_dir, noisy_dir, fraction=0.6):
    """K decision noise sets, their intersection, applied to updated labels."""
    if len(pred_dirs) < 1:
        raise ValueError('At least one checkpoint prediction is required')
    for p in pred_dirs:
        check_matching(p, pseudo_dir)
    noise_sets = []
    for i, p in enumerate(pred_dirs):
        scored = ranked(p, pseudo_dir)
        keep, noise = keep_first(scored, fraction)
        noise_sets.append(noise)
        print(f'Checkpoint {i+1}: scored={len(scored)}, keep={len(keep)}, noise={len(noise)}')
    common_noise = set.intersection(*noise_sets)
    names = check_matching(updated_dir, pseudo_dir)
    clean_dir = Path(clean_dir)
    noisy_dir = Path(noisy_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        dst = noisy_dir if name in common_noise else clean_dir
        shutil.copy2(Path(updated_dir)/name, dst/name)
    print(f'Agreement: common noise={len(common_noise)}, clean={len(names)-len(common_noise)}')
    return common_noise


def ranked_subset(pred_dir, pseudo_dir):
    """Allow pseudo_dir to contain additional files, exactly as source split script."""
    pred_files = files(pred_dir)
    pseudo_files = files(pseudo_dir)
    scored = []
    for name in sorted(pred_files):
        if name not in pseudo_files:
            print(f'Warning: no source pseudo label for {name}, skipped')
            continue
        pred, pseudo = read_mask(pred_files[name]), read_mask(pseudo_files[name])
        if pred.shape != pseudo.shape:
            print(f'Warning: shapes differ for {name}, skipped')
            continue
        if pred.sum() == 0 and pseudo.sum() == 0:
            continue
        precision, recall, f1 = compute_prf1(pred, pseudo)
        score = (precision + f1) / 2.0
        if score > 0.0:
            scored.append((name, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def split_clean(clean_dir, pseudo_dir, train_label_dir, val_label_dir, fraction=0.1):
    scored = ranked_subset(clean_dir, pseudo_dir)
    val, train = keep_first(scored, fraction)
    if not train or not val:
        raise ValueError(f'Cannot build nonempty train and val from clean set: '
                         f'train={len(train)} val={len(val)}; use more data')
    for names, output in ((train, train_label_dir), (val, val_label_dir)):
        dst = Path(output)
        dst.mkdir(parents=True,exist_ok=True)
        for name in sorted(names):
            shutil.copy2(Path(clean_dir)/name, dst/name)
    print(f'Split: train={len(train)} val={len(val)}')
    return train, val
