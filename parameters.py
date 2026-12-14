"""All command-line arguments of the project and their defaults."""
import argparse


def get_parameters(argv=None):
    """Parse and return the command-line arguments of one run.

    Args:
        argv (list[str] | None): Arguments to parse; None reads sys.argv.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    p = argparse.ArgumentParser(description="Sparse adversarial attacks on CIFAR-10")
    p.add_argument("--mode", required=True,
                   choices=["train", "test", "attack", "show-masks", "side-by-side",
                            "tables", "curves"])
    p.add_argument("--data-root", default="../data")
    p.add_argument("--checkpoint", default="checkpoints/resnet18_cifar10.pt")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2, help="CPU threads for torch")
    p.add_argument("--workers", type=int, default=4, help="DataLoader worker processes")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seed of the fixed 45k/5k train/val split")

    # training of the clean model
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=1)

    # attack settings (shared by Part A and Part B)
    p.add_argument("--attack", default="gradcam", choices=["gradcam", "random", "learned"],
                   help="how the mask is chosen")
    p.add_argument("--goal", default="untargeted", choices=["untargeted", "targeted"])
    p.add_argument("--rho", type=float, default=0.25, help="fraction of pixels that may change")
    p.add_argument("--eps", type=float, default=2 / 255, help="L-inf bound in [0,1] pixel space")
    p.add_argument("--steps", type=int, default=20, help="PGD steps on delta for a fixed mask")
    p.add_argument("--step-size", type=float, default=0.5 / 255)
    p.add_argument("--cam-layer", default="layer4", choices=["layer2", "layer3", "layer4"])
    p.add_argument("--targeted-cam", default="true", choices=["true", "target", "margin"],
                   help="which score the targeted Grad-CAM mask is computed for")
    p.add_argument("--n-images", type=int, default=-1,
                   help="number of correctly classified test images; -1 = all")
    p.add_argument("--attack-batch", type=int, default=500)
    p.add_argument("--attack-split", default="test", choices=["test", "val"],
                   help="images to attack: the test set (reported numbers) or the "
                        "5k validation images (used for design choices)")

    # Part B: learnable mask
    p.add_argument("--init", default="gradcam", choices=["gradcam", "random"],
                   help="initialisation of the learnable mask")
    p.add_argument("--mask-steps", type=int, default=50, help="joint (mask, delta) steps")
    p.add_argument("--mask-lr", type=float, default=0.1)
    p.add_argument("--tau-start", type=float, default=1.0, help="initial sigmoid temperature")
    p.add_argument("--tau-end", type=float, default=0.05, help="final sigmoid temperature")
    p.add_argument("--n-show", type=int, default=5, help="images in the mask figures")
    return p.parse_args(argv)
