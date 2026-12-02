"""Stage II utility 3: split high-agreement samples into train and val.

Samples are ranked against original Stage I pseudo-labels using the
(precision + F1)/2 score. The highest-scoring 10% are placed in val_label/,
and the rest of the valid positive-scoring samples in train_label/.
Shares its numerical implementation with demo_stage2.py in postprocess.py.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postprocess import split_clean


def parse_arguments():
    parser = argparse.ArgumentParser(description='Stage II: high-agreement train/val split')
    parser.add_argument('--work_dir', type=str,
                        default=r'D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='Validation fraction of positive-scoring high-agreement samples')
    parser.add_argument('--clean_dir', type=str, default=None,
                        help='Updated high-agreement labels; default: work_dir/all/clean')
    parser.add_argument('--pseudo_dir', type=str, default=None,
                        help='Original Stage I labels; default: work_dir/all/Pseudo_label')
    parser.add_argument('--train_dir', type=str, default=None,
                        help='Train pseudo-labels; default: work_dir/all/train_label')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Val pseudo-labels; default: work_dir/all/val_label')
    return parser.parse_args()


def main():
    args = parse_arguments()
    all_dir = Path(args.work_dir) / 'all'
    clean = Path(args.clean_dir) if args.clean_dir else all_dir / 'clean'
    pseudo = Path(args.pseudo_dir) if args.pseudo_dir else all_dir / 'Pseudo_label'
    train_dir = Path(args.train_dir) if args.train_dir else all_dir / 'train_label'
    val_dir = Path(args.val_dir) if args.val_dir else all_dir / 'val_label'
    split_clean(clean, pseudo, train_dir, val_dir, fraction=args.val_ratio)


if __name__ == '__main__':
    main()
