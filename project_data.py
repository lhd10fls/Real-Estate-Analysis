"""One reviewed data snapshot for descriptive EDA and serving inputs."""
from pathlib import Path
import pandas as pd

ANALYSIS_DATA = Path('data/processed/monthly_fold/canonical_all_cleaned.csv')


def load_analysis_data(root):
    path = Path(root) / ANALYSIS_DATA
    if not path.is_file():
        raise FileNotFoundError(
            'Thiếu dữ liệu đã rà soát. Chạy python data_preprocessed/rebuild_monthly_fold.py trước.'
        )
    frame = pd.read_csv(path, low_memory=False)
    if frame['record_id'].isna().any() or not frame['record_id'].is_unique:
        raise RuntimeError('Dữ liệu phân tích có record_id thiếu hoặc trùng; cần dựng lại dữ liệu.')
    return frame
