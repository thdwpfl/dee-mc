# Training


The full original training implementation is included. From this package root,
the recorded N=2 configuration can be run into a new result directory:

```bash
python original/AI_DEP_minimal/GLocal_K_torch.py \
  --dataset ML-1M --data-path original/AI_DEP_minimal/data \
  --output-dir reports/retraining --run-name dee_mc_n2 \
  --seed 1234 --frac 0.1 --torch-seed 0 \
  --lambda-2 80 --n-hid 700 --gk-size 5 \
  --swa-start 5 --swa-basis weights \
  --num-models 2 --ensemble-basis last --lambda-dee 0.5 \
  --dee-threshold 3 --dee-bandwidth 0.01 --dee-huber-delta 0.01 \
  --mf-blend 0.15 --mf-k 32 --mf-reg 0.08 --mf-epochs 50 \
  --device auto
```

This is optional source-level retraining and is not called by the submission's
default evaluation command. It creates new outputs; do not point it at the
preserved original checkpoint directory. Rerunning training can produce different
weights and metrics across environments. The supplied checkpoints provide the
fixed model for evaluation.


The training script reports test metrics during the original experiment. This release reproduces the frozen benchmark model; these records are not a new independent generalization study. For new hyperparameter searches, use a separate validation split and reserve the test set for final evaluation.
