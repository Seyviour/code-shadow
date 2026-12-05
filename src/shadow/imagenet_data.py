"""Read ImageNet-1K and its published SimCLR 1% training split in place."""

from collections import Counter
import hashlib
import os
from pathlib import Path

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, ImageNetInfo
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader


class ListedImages(Dataset):
    """Images whose filenames and class labels are supplied by a manifest."""

    def __init__(self, samples, class_to_idx, transform):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.classes = list(class_to_idx)
        self.targets = [label for _, label in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(default_loader(path)), label


def training_subset(directory, subset_list, class_to_idx, transform):
    data = subset_list.read_bytes()
    if hashlib.sha256(data).hexdigest() != (
        "71e82a48ba78252683ae334c4d019ebd5c6e855b9599c1389fbe83eb9549cf17"
    ):
        raise ValueError(f"{subset_list} differs from the published SimCLR 1% list.")
    samples = []
    for name in data.decode().splitlines():
        wnid = name.split("_", 1)[0]
        samples.append((directory / wnid / name, class_to_idx[wnid]))
    return ListedImages(samples, class_to_idx, transform)


def flat_validation(directory, class_to_idx, transform):
    """Map devkit class IDs to the same WordNet labels used by the training set."""
    from scipy.io import loadmat

    devkit = directory.parent / "ILSVRC2012_devkit_t12" / "data"
    synsets = loadmat(devkit / "meta.mat", squeeze_me=True, struct_as_record=False)[
        "synsets"
    ]
    labels = {
        int(row.ILSVRC2012_ID): class_to_idx[row.WNID]
        for row in synsets
        if row.num_children == 0
    }
    ground_truth = (devkit / "ILSVRC2012_validation_ground_truth.txt").read_text()
    samples = [
        (directory / f"ILSVRC2012_val_{i:08d}.JPEG", labels[int(class_id)])
        for i, class_id in enumerate(ground_truth.splitlines(), start=1)
    ]
    files = set(os.listdir(directory))
    for path, _ in samples:
        if path.name not in files:
            raise FileNotFoundError(path)
    return ListedImages(samples, class_to_idx, transform)


def class_folders(directory, class_to_idx, transform):
    dataset = ImageFolder(directory, transform=transform)
    if dataset.class_to_idx != class_to_idx:
        raise ValueError(f"{directory} must contain all 1,000 ImageNet synset folders.")
    return dataset


def build_datasets(root: Path, subset: str, subset_list: Path | None = None):
    """Return training images and all 50,000 validation images in a shared label space."""
    normalize = T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    train_transform = T.Compose(
        [T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), normalize]
    )
    valid_transform = T.Compose(
        [T.Resize(256), T.CenterCrop(224), T.ToTensor(), normalize]
    )
    classes = ImageNetInfo().label_names()
    class_to_idx = {wnid: i for i, wnid in enumerate(classes)}

    train_dir = root / "train"
    if subset == "1pct":
        if subset_list is None:
            raise ValueError("The 1% training split requires the SimCLR subset list.")
        train = training_subset(train_dir, subset_list, class_to_idx, train_transform)
    elif subset == "full":
        train = class_folders(train_dir, class_to_idx, train_transform)
        if len(train) != 1_281_167:
            raise ValueError(
                f"Expected 1,281,167 training photos, found {len(train):,}."
            )
    else:
        raise ValueError(f"Unknown ImageNet training split: {subset}")

    valid_dir = root / "validation"
    if not valid_dir.is_dir():
        valid_dir = root / "val"
    if (valid_dir / "ILSVRC2012_val_00000001.JPEG").is_file():
        valid = flat_validation(valid_dir, class_to_idx, valid_transform)
    else:
        valid = class_folders(valid_dir, class_to_idx, valid_transform)
    if Counter(valid.targets) != {label: 50 for label in class_to_idx.values()}:
        raise ValueError(
            f"Expected 50 validation photos per ImageNet class in {valid_dir}."
        )
    return train, valid
