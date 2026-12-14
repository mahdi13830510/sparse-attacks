"""Model definitions and a small factory."""
from models.resnet import ResNet18


def build_model(name="resnet18", num_classes=10):
    """Build a model by name.

    Args:
        name (str): Architecture name. Only "resnet18" is used here.
        num_classes (int): Number of output classes.

    Returns:
        nn.Module: The untrained model.
    """
    if name == "resnet18":
        return ResNet18(num_classes=num_classes)
    raise ValueError(f"unknown model {name}")
