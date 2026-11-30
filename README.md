# deepLearning

Image classification project. Code is written in VS Code, training runs in Google Colab.

## Structure

```
deepLearning/
├── src/dlproject/        # all reusable code (edit this in VS Code)
│   ├── config.py         # constants: paths, image size, normalisation, batch size
│   ├── data.py           # download dataset, build datasets and dataloaders
│   ├── models.py         # build_model: pretrained ResNet-18/50, frozen backbone, optional layer4 unfreeze
│   ├── train.py          # training loop + evaluate, saves the best epoch (by val loss)
│   ├── utils.py          # small helpers (set_seed, denormalise, list_images, ...)
│   └── checks.py         # data sanity checks (samples, balance, duplicates, ...)
├── notebooks/            # thin notebooks that import from src/ and run things
│   └── final_project.ipynb
├── results/              # training histories (JSON, one file per configuration, 3 seeds each)
├── data/                 # downloaded at runtime, not in git
└── pyproject.toml
```

## Local setup (optional)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
