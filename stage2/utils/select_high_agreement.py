"""Stage II utility 2: select high-agreement pseudo-labeled samples.

For each checkpoint, score valid predictions against the original Stage I
pseudo-labels with (precision + F1)/2; each checkpoint's bottom 40% of
positive-scoring samples forms its noisy set. The intersection of noisy
sets is excluded; allre/ is the UPDATED PSEUDO-LABEL directory, not a fourth
checkpoint. The implementation is shared with stage2/postprocess.py.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postprocess import select_agreement


def parse_arguments():
    parser = argparse.ArgumentParser(description='Stage II: select high-agreement samples')
    parser.add_argument('--work_dir', type=str,
                        default=r'D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2')
    parser.add_argument('--num_checkpoints', type=int, default=3)
    parser.add_argument('--top_ratio', type=float, default=0.6,
                        help='Kept portion for EACH checkpoint, applied to scores > 0')
    parser.add_argument('--pred_dirs', nargs='+', default=None,
                        help='K checkpoint predictions; default: work_dir/all/all1...allK')
    parser.add_argument('--pseudo_dir', type=str, default=None,
                        help='Original Stage I labels; default: work_dir/all/Pseudo_label')
    parser.add_argument('--updated_dir', type=str, default=None,
                        help='Previously voted labels; default: work_dir/all/allre')
    parser.add_argument('--clean_dir', type=str, default=None,
                        help='Selected labels; default: work_dir/all/clean')
    parser.add_argument('--noisy_dir', type=str, default=None,
                        help='Excluded labels; default: work_dir/all/noisy')
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.num_checkpoints < 1:
        raise ValueError('--num_checkpoints must be >= 1')
    all_dir = Path(args.work_dir) / 'all'
    predictions = [Path(p) for p in args.pred_dirs] if args.pred_dirs else [
        all_dir / f'all{i}' for i in range(1, args.num_checkpoints + 1)
    ]
    if len(predictions) != args.num_checkpoints:
        raise ValueError(f'Expected {args.num_checkpoints} prediction directories, got {len(predictions)}')
    pseudo = Path(args.pseudo_dir) if args.pseudo_dir else all_dir / 'Pseudo_label'
    updated = Path(args.updated_dir) if args.updated_dir else all_dir / 'allre'
    clean = Path(args.clean_dir) if args.clean_dir else all_dir / 'clean'
    noisy = Path(args.noisy_dir) if args.noisy_dir else all_dir / 'noisy'
    select_agreement(predictions, pseudo, updated, clean, noisy, fraction=args.top_ratio)


if __name__ == '__main__':
    main()
