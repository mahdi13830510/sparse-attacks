"""Entry point: reads the parameters, then trains, tests, attacks or plots."""
import torch

from parameters import get_parameters
from utils import set_seed


def main():
    """Dispatch on --mode. Heavy imports happen only in the branch that needs them."""
    args = get_parameters()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.mode in ("train", "test"):
        from data import build_loaders
        from models import build_model
        from test import evaluate
        from train import fit
        from utils import load_checkpoint
        train_loader, val_loader, test_loader = build_loaders(args)
        model = build_model("resnet18").to(device)
        if args.mode == "train":
            fit(model, train_loader, val_loader, test_loader, args, device)
        load_checkpoint(args.checkpoint, model, device=device)
        loss, acc = evaluate(model, test_loader, device)
        print(f"test loss {loss:.4f}  test accuracy {acc:.2%}")
    elif args.mode == "attack":
        from experiments import run_attack
        run_attack(args, device)
    elif args.mode == "show-masks":
        from figures import show_masks
        show_masks(args, device)
    elif args.mode == "side-by-side":
        from figures import side_by_side
        side_by_side(args, device)
    elif args.mode == "tables":
        from figures import make_tables
        make_tables(args)
    elif args.mode == "curves":
        from figures import plot_training
        plot_training(args)


if __name__ == "__main__":
    main()
