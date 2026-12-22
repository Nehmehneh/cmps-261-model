"""Phase 0: inventory of required inputs, PNG metadata search, and CUDA/environment check."""
import argparse
import datetime
import json
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd

from common import ROOT, write_json

REQUIRED = {
    'annotations_csv': 'data/raw/train.csv',
    'png512_release_dir': 'data/png512',
    'partitions_csv': 'data/processed/image_partitions.csv',
    'processed_images_dir': 'data/processed/images',
    'frozen_features_cache': 'results/transfer/frozen_features.npz',
    'baseline_model': 'results/baseline/classical_baseline.joblib',
    'transfer_model': 'results/transfer/transfer_model.pt',
    'baseline_tuning_predictions': 'results/baseline/tuning_predictions.npz',
    'transfer_tuning_predictions': 'results/transfer/tuning_predictions.npz',
}


def inventory():
    rows = {}
    for key, rel in REQUIRED.items():
        path = ROOT / rel
        entry = dict(path=rel, exists=path.exists())
        if path.is_dir():
            entry['png_files'] = sum(1 for _ in path.rglob('*.png'))
        elif path.exists():
            entry['bytes'] = path.stat().st_size
        rows[key] = entry
    return rows


def png_metadata():
    """Look for the converted release's metadata (original DICOM dims) without using it."""
    folder = ROOT / 'data/png512'
    found = []
    if folder.exists():
        for path in folder.rglob('*.csv'):
            columns = list(pd.read_csv(path, nrows=5).columns)
            found.append(dict(path=str(path.relative_to(ROOT)), columns=columns,
                              has_dim0_dim1={'dim0', 'dim1'} <= set(columns)))
    return dict(searched=str(folder.relative_to(ROOT)), folder_exists=folder.exists(), csv_files=found)


def cuda_check():
    import torch
    info = dict(torch_version=torch.__version__, torch_cuda_build=torch.version.cuda,
                cuda_available=bool(torch.cuda.is_available()))
    if info['cuda_available']:
        props = torch.cuda.get_device_properties(0)
        info.update(device_name=props.name, total_memory_gb=round(props.total_memory / 1024 ** 3, 2))
    # OS-reported adapters, so a CPU-only torch build is not mistaken for missing hardware.
    try:
        import subprocess
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              'Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }'],
                             capture_output=True, text=True, timeout=60)
        info['os_video_adapters'] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except Exception as error:  # noqa: BLE001 - informational only
        info['os_video_adapters_error'] = str(error)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='results/phase0')
    args = parser.parse_args()
    start = time.perf_counter()
    report = dict(checked_on=datetime.date.today().isoformat(), inventory=inventory(), png_metadata=png_metadata())
    report['missing'] = [k for k, v in report['inventory'].items() if not v['exists']]
    cuda = cuda_check()
    try:
        import psutil  # optional
        ram = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        ram = None
    env_path = ROOT / 'results/environment.json'
    env = json.loads(env_path.read_text(encoding='utf-8'))
    # Keep the originally recorded (progress-report) environment; add today's check alongside it.
    env['phase0_check'] = dict(date=report['checked_on'], python=sys.version, platform=platform.platform(),
                               logical_cpus=os.cpu_count(), ram_gb=ram, **cuda)
    write_json(env_path, env)
    report['cuda'] = cuda
    report['wall_clock_seconds'] = time.perf_counter() - start
    write_json(Path(args.output) / 'inventory.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
