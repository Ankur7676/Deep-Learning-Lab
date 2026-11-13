# Deep Learning Lab

| Script | Topic |
|---|---|
| `exp1_cnn_basics.py` | Hub metadata, convolution and pooling from scratch, CNN on CIFAR-10 |
| `exp2_text_cnn.py` | AG News: baseline vs 1D CNN, typo robustness |
| `exp3_residual_transfer.py` | Plain vs residual CNN, ResNet-18 transfer learning, Grad-CAM |
| `exp4_rnn_bptt.py` | NumPy RNN with BPTT and gradient check, spoken digits |

```
pip install -r requirements.txt
python exp1_cnn_basics.py
python exp2_text_cnn.py
python exp3_residual_transfer.py
git clone https://github.com/Jakobovski/free-spoken-digit-dataset data/fsdd
python exp4_rnn_bptt.py --data-dir data/fsdd/recordings
```

Add `--smoke` to any script to check it runs on synthetic data without downloads.
Results are written to `outputs/`.
