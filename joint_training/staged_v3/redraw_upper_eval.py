"""Read-only postprocessing of completed joint full-evaluation traces; no torch/GPU."""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

PLOT_VERSION = 2
OUTPUTS = ('upper_soc.png', 'upper_counts.png', 'upper_timeline.png', 'upper_frame_data.csv')


def source_stamp(path):
    stat = path.stat()
    return dict(version=PLOT_VERSION, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def completed(path, out):
    marker = out / '_upper_plot_status.json'
    try:
        return (all((out/name).is_file() for name in OUTPUTS)
                and json.loads(marker.read_text())['source_stamp'] == source_stamp(path))
    except (OSError, ValueError, KeyError):
        return False


def save(fig, path):
    tmp = path.with_suffix('.tmp.png')
    fig.savefig(tmp, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tmp.replace(path)


def draw(payload, out, label):
    frames, rows = payload['frames'], payload['rows']
    if not frames or not rows:
        raise ValueError('Empty evaluation')
    f = np.asarray([r['frame'] for r in frames], int)
    roles = np.asarray([r['roles'] for r in frames], int)
    soc = np.asarray([r['soc'] for r in frames], float)
    probabilities = np.asarray([r['probabilities'] for r in frames], float)
    requests = np.asarray([r['requests'] for r in frames], int)
    n = roles.shape[1]
    assert roles.shape == soc.shape == probabilities.shape == requests.shape
    assert np.isfinite(soc).all() and ((roles >= 0) & (roles <= 3)).all()
    x = np.r_[0, f]
    battery = np.vstack([rows[0]['soc_before'], soc]) * 100
    counts = np.stack([(roles == k).sum(axis=1) for k in range(4)], axis=1)
    service = np.zeros(len(f))
    physical_steps = np.zeros(len(f), int)
    for row in rows:
        # A regular upper frame contains 10 physical steps. Last frame may be partial.
        k = (int(row['step']) - 1) // 10
        if k >= len(f):
            raise ValueError('Physical step exceeds recorded upper frames')
        service[k] += len(row['action_ids'])
        physical_steps[k] += 1
    actual_mean = service / np.maximum(physical_steps, 1)
    out.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap('tab10').colors
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for u in range(n):
        ax.plot(x, battery[:, u], color=colors[u], label=f'U{u}', lw=1.1)
    ax.set(title=f'{label} | SOC at upper-frame boundaries', xlabel='Upper frame (0 = initial state)', ylabel='SOC (%)', ylim=(-2, 102), xlim=(0, max(1, int(f[-1]))))
    ax.legend(ncol=n, fontsize=8); ax.grid(alpha=.25)
    save(fig, out / 'upper_soc.png')

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for k, name in enumerate(['Serving', 'Waiting', 'Charging', 'Dead']):
        axes[0].step(f, counts[:, k], where='mid', label=f'{name}: allocation', lw=1)
    axes[0].plot(f, actual_mean, 'k--', label='Serving: actual low-step mean', lw=1)
    axes[0].plot(f, requests.sum(axis=1), color='purple', ls=':', label='Charging requests')
    axes[0].set(title=f'{label} | UAV counts', ylabel='UAV count', ylim=(-.2, n+.2))
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].plot(f, np.cumsum(counts[:, 0]), label='Cumulative allocated serving UAV-frames')
    axes[1].plot(f, np.cumsum(service) / 10, '--', label='Actual serving UAV-steps / 10')
    axes[1].set(xlabel='Upper frame', ylabel='Cumulative service', xlim=(.5, max(1.5, f[-1]+.5)))
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); save(fig, out / 'upper_counts.png')

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    extent = (.5, f[-1]+.5, -.5, n-.5)
    im = axes[0].imshow(probabilities.T, origin='lower', aspect='auto', extent=extent, vmin=0, vmax=1, cmap='viridis')
    fig.colorbar(im, ax=axes[0], label='P(request charging)')
    axes[0].set_title(f'{label} | Charging request probability')
    im = axes[1].imshow(roles.T, origin='lower', aspect='auto', extent=extent,
                        cmap=ListedColormap(['#b9e2e7','#f4d68c','#ada1db','#d54b45']), norm=BoundaryNorm(np.arange(-.5,4.5),4))
    cb = fig.colorbar(im, ax=axes[1], ticks=range(4)); cb.ax.set_yticklabels(['Serving','Waiting','Charging','Dead'])
    axes[1].set_title('Actual allocation at frame start (not end-of-frame physical status)')
    im = axes[2].imshow(soc.T*100, origin='lower', aspect='auto', extent=extent, vmin=0, vmax=100, cmap='viridis')
    fig.colorbar(im, ax=axes[2], label='SOC (%)')
    axes[2].set_title('SOC at frame end'); axes[2].set_xlabel('Upper frame')
    for ax in axes:
        ax.set_yticks(range(n), [f'U{u}' for u in range(n)])
    fig.tight_layout(); save(fig, out / 'upper_timeline.png')
    with (out / 'upper_frame_data.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['frame','physical_steps','serving_allocated','waiting_allocated','charging_allocated','dead_allocated','charging_requests','serving_actual_step_mean','cumulative_actual_uav_frames'] + [f'U{u}_soc_end' for u in range(n)])
        for k in range(len(f)):
            writer.writerow([int(f[k]), int(physical_steps[k]), *counts[k].tolist(), int(requests[k].sum()), actual_mean[k], service[:k+1].sum()/10, *soc[k].tolist()])
    report = dict(frames=len(f), physical_steps=len(rows), allocated_serving_uav_frames=int(counts[:,0].sum()), actual_serving_uav_frames=float(service.sum()/10))
    trace = out / 'trace.json.gz'
    if trace.is_file():
        marker = out / '_upper_plot_status.json'
        tmp = marker.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(source_stamp=source_stamp(trace), **report), indent=2))
        tmp.replace(marker)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--latest', action='store_true', help='Only latest complete full evaluation per seed')
    parser.add_argument('--output', type=Path, help='Optional separate output root; default: directly inside each eval/seed directory')
    parser.add_argument('--watch', type=float, default=0, metavar='SECONDS', help='Keep watching for newly completed traces; e.g. --watch 30')
    parser.add_argument('--force', action='store_true', help='Redraw existing current-version plots')
    args = parser.parse_args()
    if args.watch and args.watch < 5: parser.error('--watch must be at least5 seconds')
    if args.watch and args.latest: parser.error('Use --watch without --latest to backfill every full eval')
    root = args.run.resolve()
    if not root.is_dir(): parser.error(f'Run directory does not exist: {root}')
    try:
        while True:
            process(root, args)
            if not args.watch: break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print('Stopped plot watcher; training is unaffected.', flush=True)


def process(root, args):
    traces = sorted(root.glob('eval_*/seed_*/trace.json.gz'))
    complete = []; skipped = []
    for path in traces:
        destination = (args.output or root) / path.parent.relative_to(root)
        if completed(path, destination):
            complete.append(path)
            continue
        try:
            # A running writer can leave an incomplete gzip. Never draw partial data.
            with gzip.open(path, 'rt', encoding='utf-8') as fp: data = json.load(fp)
            if not data.get('frames') or not data.get('rows'): raise ValueError('empty trace')
            complete.append(path)
        except (EOFError, OSError, ValueError) as exc:
            skipped.append(dict(path=str(path), reason=str(exc)))
    if args.latest:
        latest = {p.parent.name: p for p in complete}
        complete = sorted(latest.values())
    output = args.output or root
    reports = []
    generated = 0
    for path in complete:
        relative = path.parent.relative_to(root)
        destination = output / relative
        if not args.force and completed(path, destination):
            reports.append(dict(source=str(path), status='already generated'))
            continue
        with gzip.open(path, 'rt', encoding='utf-8') as fp: data = json.load(fp)
        report = draw(data, destination, f'{relative.parts[0]} | {relative.parts[1]}')
        # Separate output mode also tracks the original source timestamp.
        if args.output:
            (destination/'_upper_plot_status.json').write_text(json.dumps(dict(source_stamp=source_stamp(path), **report)))
        reports.append(dict(source=str(path), **report))
        generated += 1
        print(f'{relative}: {report}', flush=True)
    if not reports:
        print('No completed full-evaluation traces yet; incomplete files will be retried.', flush=True)
    manifest = dict(source_run=str(root), evaluations=reports, skipped_incomplete=skipped,
                    note='Actual saved full evals only. Light summary-only evaluations cannot be reconstructed. No training/checkpoint access.')
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'upper_eval_plot_index.json'
    tmp = marker.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8'); tmp.replace(marker)
    if generated or not args.watch: print(f'Generated {generated}; complete evaluations {len(reports)}; output {output}', flush=True)


if __name__ == '__main__': main()
