"""Resolve metadata image paths without changing the original CSV."""
from pathlib import Path

from cvphr.models.posaglreg.models import RSBlockDatasetPA_v3q


class GPPRDataset(RSBlockDatasetPA_v3q):
    def __init__(self, metadata_csv, is_train, data_root):
        super().__init__(metadata_csv=str(metadata_csv), is_train=is_train)
        self.data_root = Path(data_root).resolve()

    def prepare_patch(self, path, is_uav):
        image_path = Path(path)
        if not image_path.is_absolute():
            image_path = self.data_root / image_path
        return super().prepare_patch(str(image_path), is_uav)
