#!/usr/bin/env bash
# Reproduces every number and figure in the report, in order.
# About 1.5-2.5 h on one T4 GPU. The Kaggle notebook (kaggle_notebook.ipynb) runs the same steps.
set -e

# clean model (results/train_log.jsonl, checkpoints/resnet18_cifar10.pt)
python main.py --mode train --epochs 40
python main.py --mode curves

# design choices, made on 500 validation images (held out from training), Table 1 of the report
T="--attack-split val --n-images 500 --attack-batch 500 --results-dir results/tuning --steps 50"
for layer in layer2 layer3 layer4; do
  python main.py --mode attack $T --attack gradcam --goal untargeted --cam-layer $layer
done
python main.py --mode attack $T --attack random --goal untargeted
for cam in true target margin; do
  for rho in 0.25 0.5; do
    python main.py --mode attack $T --attack gradcam --goal targeted --rho $rho --targeted-cam $cam
  done
done

# Everything below uses all correctly classified test images (--n-images -1).
# The notebook picks --cam-layer and --targeted-cam from the tuning runs; these are the defaults.
for goal in untargeted targeted; do
  for rho in 0.25 0.5; do
    python main.py --mode attack --attack gradcam --goal $goal --rho $rho --steps 50
    python main.py --mode attack --attack random  --goal $goal --rho $rho --steps 50
  done
done

# Part A ablation on the evaluation images: other scores for the targeted mask
for cam in target margin; do
  for rho in 0.25 0.5; do
    python main.py --mode attack --attack gradcam --goal targeted --rho $rho --steps 50 --targeted-cam $cam
  done
done

# dense reference (all 1024 pixels may change)
for goal in untargeted targeted; do
  python main.py --mode attack --attack random --goal $goal --rho 1.0 --steps 50
done

# Part B: learned mask, 30 joint steps + 20 PGD steps on the final binary mask (= 50 gradients)
for goal in untargeted targeted; do
  for rho in 0.25 0.5; do
    for init in gradcam random; do
      python main.py --mode attack --attack learned --init $init --goal $goal --rho $rho \
        --mask-steps 30 --steps 20
    done
  done
done
# learned mask started from the margin map (ablation)
for rho in 0.25 0.5; do
  python main.py --mode attack --attack learned --init gradcam --goal targeted --rho $rho \
    --mask-steps 30 --steps 20 --targeted-cam margin
done

python main.py --mode tables
python main.py --mode tables --results-dir results/tuning
python main.py --mode show-masks
python main.py --mode side-by-side --rho 0.25
