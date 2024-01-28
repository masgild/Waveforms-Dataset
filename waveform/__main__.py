import argparse
import json
from pathlib import Path

from .figures import save_figures
from .study import REPEATS, SEED, run_study


def save_study(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    save_figures(results, output)


def main():
    parser = argparse.ArgumentParser(description='Run the Waveform k-NN experiments.')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--repeats', type=int, default=REPEATS, help='number of search timing repeats')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    save_study(run_study(seed=args.seed, repeats=args.repeats), args.output)
    print(f'Results written to {args.output}')


if __name__ == '__main__':
    main()
