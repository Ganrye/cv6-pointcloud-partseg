"""Regenerate PNG figures from recorded CSV/JSON; no GPU or training required."""
import argparse
import csv
import json
from pathlib import Path

from partseg.experiment_utils import plot_training, plot_categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log_dir', required=True, help='experiment folder name under log/part_seg')
    parser.add_argument('--run_id', default=None, help='training session ID; default is latest recorded session')
    parser.add_argument('--eval_id', default=None, help='evaluation ID; default is latest recorded evaluation')
    args = parser.parse_args()
    experiment = Path(__file__).resolve().parents[2] / 'log/part_seg' / args.log_dir
    made = []
    history = experiment / 'metrics.csv'
    if history.is_file():
        with history.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        run_id = args.run_id or (rows[-1]['run_id'] if rows else None)
        selected = [row for row in rows if row['run_id'] == run_id]
        if not selected:
            raise ValueError(f'No epoch records for run {run_id}')
        figures = experiment / 'runs' / run_id / 'figures'
        figures.mkdir(parents=True, exist_ok=True)
        plot_training(selected, figures / 'learning_curves.png')
        made.append(figures / 'learning_curves.png')
    elif args.run_id:
        raise FileNotFoundError(history)
    evaluations = sorted(p for p in (experiment / 'evaluations').glob('*') if (p / 'metrics.json').is_file())
    if evaluations or args.eval_id:
        evaluation = experiment / 'evaluations' / args.eval_id if args.eval_id else evaluations[-1]
        metrics = json.loads((evaluation / 'metrics.json').read_text(encoding='utf-8'))
        plot_categories(metrics['categories'], evaluation / 'figures/test_category_iou.png', 'Test category IoU')
        made.append(evaluation / 'figures/test_category_iou.png')
    if not made:
        raise ValueError('No structured metrics found. Old text logs do not contain the missing losses or per-object predictions.')
    for path in made:
        print(path)


if __name__ == '__main__':
    main()
