"""Plot only measured base versus performant L40S throughput."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', default='reports/offline-l40s')
    args = parser.parse_args()
    out = Path(args.output)
    rows = json.loads((out / 'summary.json').read_text())['rows']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'reuse-base-performant'})
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, mode, label, color in ((-.19, 'base', 'Base · FP32', '#737373'),
                                        (.19, 'performant', 'Performant · BF16 + CUDA graphs', '#76b900')):
        values = [next(r['median_rtfx'] for r in rows if r['path'] == mode and r['seconds'] == s)
                  for s in (1, 5, 10)]
        bars = ax.bar([i + offset for i in range(3)], values, .36, label=label, color=color)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=10)
    ax.set_xticks(range(3), ['1 second\nPerformant B2', '5 seconds\nPerformant B1', '10 seconds\nPerformant B1'])
    ax.set_ylim(0, 58)
    ax.set_ylabel('RTFx · higher is faster')
    ax.set_title('RE-USE · NVIDIA L40S · 16 kHz offline', fontweight='bold', pad=16)
    ax.legend(frameon=False, loc='upper left')
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    fig.text(.5, .025, 'Median of 3 trials · full pipeline + transfers · setup, capture and file IO excluded',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'performance.png', dpi=180, facecolor='white')
    fig.savefig(out / 'performance.svg', facecolor='white', metadata={'Date': None})
    svg = out / 'performance.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)
    jobs = json.loads((out / 'variable_jobs.json').read_text())
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(['Base · FP32 eager', 'Performant · BF16 eager'],
                   [r['job_rtfx'] for r in jobs], color=['#737373', '#76b900'], height=.55)
    ax.bar_label(bars, fmt='%.2f', padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r['job_rtfx'] for r in jobs) * 1.17)
    ax.set_xlabel('Job RTFx · higher is faster')
    ax.set_title('NVIDIA L40S · 24 distinct lengths, 1–10 seconds', fontweight='bold', pad=16)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    fig.text(.5, .02, 'One job per path · after imports · setup, IO, inference and WAV export included',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'variable_jobs.png', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
