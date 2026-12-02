"""Stage II utility 1: update pseudo-labels by checkpoint + Stage I voting.

This is a separate runnable entry point sharing the numerical implementation
with demo_stage2.py through stage2/postprocess.py.

Expected default folders under work_dir/all:
    Pseudo_label/, all1/, all2/, all3/  ->  allre/
Other change detectors can be used if their binary PNG predictions are
spatially aligned and have the same filenames.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postprocess import vote_four


def parse_arguments():
    parser = argparse.ArgumentParser(description='Stage II: checkpoint vote and pseudo-label update')
    # Edit only this default for the usual Stage II workspace.
    parser.add_argument('--work_dir', type=str,
                        default=r'D:\pyk\xm\ZeroOVCD_StageII\stage2\outputs\stage2')
    parser.add_argument('--num_checkpoints', type=int, default=3,
                        help='Number of checkpoint prediction folders (default: 3)')
    # Optional overrides for predictions from another CD architecture.
    parser.add_argument('--pred_dirs', nargs='+', default=None,
                        help='K input prediction directories; default: work_dir/all/all1...allK')
    parser.add_argument('--pseudo_dir', type=str, default=None,
                        help='Stage I pseudo-labels; default: work_dir/all/Pseudo_label')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Updated labels; default: work_dir/all/allre')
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
    output = Path(args.output_dir) if args.output_dir else all_dir / 'allre'
    vote_four(predictions, pseudo, output)


if __name__ == '__main__':
    main()
