"""Reject incompatible pickle environments before entering the prediction UI."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json


def validate_artifact_runtime(metadata_path):
    metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    mismatches = []
    for package in ('scikit-learn', 'catboost', 'lightgbm', 'xgboost'):
        expected = metadata.get('versions', {}).get(package)
        if expected is None:
            continue
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            mismatches.append(f'{package}: cần {expected}, hiện có {actual}')
    if mismatches:
        raise RuntimeError(
            'Môi trường không khớp model đã lưu: ' + '; '.join(mismatches)
            + '. Dùng môi trường riêng và chạy python -m pip install -r requirements.txt.'
        )
