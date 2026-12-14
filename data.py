"""CIFAR-10 datasets, transforms and data loaders.

Images are kept in [0, 1]; normalisation happens inside the model so that
the attack's epsilon is measured in pixel space.
"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def build_loaders(args):
    """Build the train, validation and test loaders.

    The 50k training images are split 45k/5k with a fixed seed. The training
    set is created twice (with and without augmentation) and the same index
    split is applied to both, so validation images are never augmented.

    Args:
        args (Namespace): Needs data_root, batch_size, workers and split_seed.

    Returns:
        tuple[DataLoader, DataLoader, DataLoader]: train, val and test loaders.
    """
    aug = transforms.Compose([transforms.RandomCrop(32, padding=4),
                              transforms.RandomHorizontalFlip(),
                              transforms.ToTensor()])
    plain = transforms.ToTensor()
    train_aug = datasets.CIFAR10(args.data_root, train=True, transform=aug, download=False)
    train_plain = datasets.CIFAR10(args.data_root, train=True, transform=plain, download=False)
    test = datasets.CIFAR10(args.data_root, train=False, transform=plain, download=False)

    train_idx, val_idx = split_indices(args.split_seed)

    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(Subset(train_plain, val_idx), batch_size=500)
    test_loader = DataLoader(test, batch_size=500)
    return train_loader, val_loader, test_loader


def split_indices(split_seed=0):
    """Fixed split of the 50k training images into 45k train and 5k validation.

    Args:
        split_seed (int): Seed of the permutation.

    Returns:
        tuple[list[int], list[int]]: Train and validation indices.
    """
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(50000, generator=g).tolist()
    return perm[:45000], perm[45000:]


def load_val_tensors(data_root, split_seed=0):
    """Load the 5k validation images (held out from training) as tensors.

    Args:
        data_root (str): Folder that contains cifar-10-batches-py.
        split_seed (int): Seed of the train/val split, as in build_loaders.

    Returns:
        tuple[Tensor, Tensor]: Images (5000, 3, 32, 32) in [0, 1] and labels (5000,).
    """
    train = datasets.CIFAR10(data_root, train=True, download=False)
    _, val_idx = split_indices(split_seed)
    x = torch.tensor(train.data[val_idx]).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(train.targets)[val_idx]
    return x, y


def load_test_tensors(data_root):
    """Load the whole CIFAR-10 test set as tensors.

    Args:
        data_root (str): Folder that contains cifar-10-batches-py.

    Returns:
        tuple[Tensor, Tensor]: Images (10000, 3, 32, 32) in [0, 1] and labels (10000,).
    """
    test = datasets.CIFAR10(data_root, train=False, download=False)
    x = torch.tensor(test.data).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(test.targets)
    return x, y
