import sys
from pathlib import Path
from typing import Tuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from app.utils.augment import get_train_transform, get_val_transform


class CaptchaClassificationDataset:
    """
    验证码分类数据集封装。

    期望目录结构：
        root/
        ├── class_a/
        └── class_b/

    ImageFolder 按字母序分配标签：0=click_captcha, 1=text_captcha
    """

    def __init__(self, root: str, transform=None):
        self.dataset = ImageFolder(root=root, transform=transform)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        return self.dataset[idx]

    @property
    def classes(self) -> list:
        return self.dataset.classes

    @property
    def class_to_idx(self) -> dict:
        return self.dataset.class_to_idx


def get_dataloaders(
    data_dir: str,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """构建 train / val / test 三个 DataLoader"""
    if batch_size is None:
        batch_size = 32
    if num_workers is None:
        num_workers = 4

    train_set = CaptchaClassificationDataset(
        f"{data_dir}/train", get_train_transform()
    )
    val_set = CaptchaClassificationDataset(
        f"{data_dir}/val", get_val_transform()
    )
    test_set = CaptchaClassificationDataset(
        f"{data_dir}/test", get_val_transform()
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader
