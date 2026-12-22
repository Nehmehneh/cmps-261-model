"""Package the locked models for a GitHub release: dist/locked_models_v1.zip (not committed; *.zip is git-ignored).

Contents, at their original paths so the zip unpacks into the project root:
  * the 5 model files listed in results/locked/manifest.json (model_files)
  * every results/locked/*.json (parameters: Platt scaling, thresholds, decoder settings, manifest, tune summary)
  * SHA256SUMS.txt and RELEASE_NOTES.txt
Every file listed in the manifest is hash-checked before packaging; any mismatch stops the script. No images,
annotations or predictions are included.

    python src\\make_release.py
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_MB = 100

NOTES = """Locked models: CMPS 261 Group 20, VinDr-CXR chest X-ray classification and localization

Unzip into the project root; files land at their original paths. SHA-256 hashes: SHA256SUMS.txt (and
results/locked/manifest.json). Decisions: results/phase3/selection.md; evaluation: results/final_eval/NOTES.md.

  results/baseline/classical_baseline.joblib   Classifier L1: HOG + intensity, per-class logistic regression
  results/phase3/mnv3s_224_ft3.pt              Classifier L2: MobileNetV3-Small, last 3 blocks fine-tuned
  results/transfer/transfer_model.pt           Frozen MobileNetV3-Small + linear head (reference; also the
                                               frozen encoder used by the Level 2 localizer)
  results/phase4/level1/patch_model.joblib     Localizer L1: patch classifier (peak decoder settings in JSON)
  results/phase4/level2/featuremap_head.pt     Localizer L2: 1x1-conv head on the frozen feature map
  results/locked/*.json                        Platt parameters, thresholds, decoder settings, manifest

Trained on the VinBigData / VinDr-CXR data, which is subject to the Kaggle competition rules and the dataset's
license. Shared for research and educational use only; check those terms before any other use. Not a medical
device; not for diagnosis.
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(ROOT / 'dist/locked_models_v1.zip'))
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'results/locked/manifest.json').read_text(encoding='utf-8'))
    expected = {**manifest['model_files'], **{f'results/locked/{k}': v for k, v in manifest['lock_files'].items()}}
    files = list(manifest['model_files']) + sorted(f'results/locked/{p.name}' for p in (ROOT / 'results/locked').glob('*.json'))
    sums = {}
    for rel in files:
        digest = sha256(ROOT / rel)
        if rel in expected and digest != expected[rel]:
            raise SystemExit(f'hash mismatch for {rel}: the locked files have changed; not packaging')
        sums[rel] = digest
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in files:
            z.write(ROOT / rel, rel)
        z.writestr('SHA256SUMS.txt', ''.join(f'{d}  {r}\n' for r, d in sums.items()))
        z.writestr('RELEASE_NOTES.txt', NOTES)
    size_mb = out.stat().st_size / 2**20
    if size_mb >= LIMIT_MB:
        raise SystemExit(f'{out} is {size_mb:.1f} MB, over the {LIMIT_MB} MB limit')
    checked = sum(r in expected for r in files)
    print(json.dumps(dict(zip=str(out.relative_to(ROOT)), files=len(files), hash_checked_against_manifest=checked,
                          size_mb=round(size_mb, 2), zip_sha256=sha256(out)), indent=2))


if __name__ == '__main__':
    main()
