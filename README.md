<img src="https://raw.githubusercontent.com/JD3M0N/JD3M0N/main/assets/icon-digit.png" width="72" align="right" alt="">

# MNIST from scratch

**Neural networks that read handwritten digits, built with NumPy and no deep learning framework.**

## What is inside

Forward pass, backpropagation and mini-batch gradient descent are written by hand, in three sizes:

| Script | Hidden layers |
| --- | ---: |
| `NN1Layer.py` | 1 |
| `NN2Layer.py` | 2 |
| `NN3Layer.py` | 3 |

`trained_model.pkl` is the two-layer network, already trained.

## Getting started

```bash
pip install numpy pillow
```

- **Predict:** `python NuronalNetwork.py` classifies the images in `tests/` with the trained model.
- **Train:** extract `archive.zip` in the root folder and run, for example, `python NN2Layer.py`.

There is a [report](Report.pdf) with the details.

## License

MIT. See [LICENSE](LICENSE).
