Implements SAC v1 (Q1/Q2, V, V_target, tanh Gaussian policy) on MuJoCo Gym tasks.

## Run
python train.py --env Hopper-v1

## Notes
- Actor outputs tanh-squashed actions in (-1, 1). Verify env action bounds in train.py.
- Logging: Weights & Biases.
EOF

git add README.md
git commit -m "add README"
git push