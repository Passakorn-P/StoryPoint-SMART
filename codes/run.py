# ==================================================================
# run.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Command-line entry point to execute the pipeline stages (data, evaluate, stat tests, plots).
# ==================================================================

from __future__ import annotations

import argparse
import json

if __package__:
    from . import configs, data_handler, experiments, plots, stats
else:
    import configs
    import data_handler
    import experiments
    import plots
    import stats


def run_data() -> list[str]:
    written = data_handler.prepare_all()
    return [str(path) for path in written]


def run_experiment(args: argparse.Namespace):
    return experiments.run_experiments(
        text_only=args.text_only,
        seq_only=args.seq_only,
    )


def run_stats():
    return stats.run()


def run_plots(args: argparse.Namespace):
    force_recompute = args.recompute_stats and args.stage != 'all'
    return plots.run(force_recompute_stats=force_recompute)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='run.py', description='Run the StoryPoint-SMART publication package.')
    parser.add_argument('--stage', choices=['data', 'experiment', 'stats', 'plots', 'all'], required=True)
    parser.add_argument('--recompute-stats', action='store_true', help='Recompute cached statistical summaries from raw experiment outputs.')
    parser.add_argument('--text-only', action='store_true', help='Run only SMART text pipelines.')
    parser.add_argument('--seq-only', action='store_true', help='Run only sequence baselines.')
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configs.ensure_result_directories()
    configs.assert_manuscript_configuration()
    if args.text_only and args.seq_only:
        raise ValueError('Cannot combine --text-only and --seq-only.')
    outputs = {}
    if args.stage in {'data', 'all'}:
        outputs['data'] = run_data()
    if args.stage in {'experiment', 'all'}:
        outputs['experiment'] = run_experiment(args)
    if args.stage in {'stats', 'all'}:
        outputs['stats'] = run_stats()
    if args.stage in {'plots', 'all'}:
        outputs['plots'] = run_plots(args)
    print(json.dumps(outputs, indent=2, default=str))


if __name__ == '__main__':
    main()
