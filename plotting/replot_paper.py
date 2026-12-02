#!/usr/bin/env python3
"""Plot manuscript figures from the supplied benchmark CSVs."""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figure', choices=['all', '5', '6', '7', '9'], default='all')
    p.add_argument('--data', type=Path, default=ROOT / 'paper_data')
    p.add_argument('--out', type=Path, default=ROOT / 'analysis/paper_figures')
    p.add_argument('--dpi', type=int, default=300)
    a = p.parse_args()
    data, out = a.data.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    figures = ['5', '6', '7', '9'] if a.figure == 'all' else [a.figure]

    def need(path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing published result: {path}; see paper_data/README.md')
        return path

    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / 'plotting' / script), *map(str, args)], check=True)

    errors = []
    for fig in figures:
        try:
            if fig == '5':
                dst = out / 'kimberlina'
                dst.mkdir(exist_ok=True)
                shutil.copy2(need(data / 'kimberlina/kimberlina_compressible_metrics.csv'), dst)
                run('plot_figure5_spe_style.py', '--plot-only', '--out-dir', dst)
            elif fig == '6':
                from kimberlina_scalability_analysis_v3 import plot, num, GRIDS
                with need(data / 'scalability/kimberlina_scalability.csv').open(newline='') as f:
                    rows = list(csv.DictReader(f))
                if [r['grid_label'] for r in rows] != [label for label, _ in GRIDS]:
                    raise ValueError('Expected all five grid sizes in order')
                fields = ['speedup'] + [f'{s}_{k}' for s in ['mf', 'jutul'] for k in ['time_s', 'gpu_gib', 'host_gib']]
                for row in rows:
                    for k in fields:
                        row[k] = num(row[k])
                plot(rows, out / 'scalability', a.dpi)
            elif fig == '7':
                run('plot_workload_storage.py', '--runtime', need(data / 'workload/runtime_breakdown.csv'), '--blocks', need(data / 'workload/block_activity.csv'), '--out', out / 'fig07_workload_storage.pdf')
            elif fig == '9':
                dst = out / 'spe10'
                dst.mkdir(exist_ok=True)
                shutil.copy2(need(data / 'spe10/spe10_comparison_metrics.csv'), dst)
                run('spe10_analysis.py', '--outdir', dst, '--replot-metrics-only', '--dpi', a.dpi)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            errors.append(fig)
            print(f'Figure {fig}: {exc}', file=sys.stderr)
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
