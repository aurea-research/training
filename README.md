# Aurea Training

This scope holds the Qwen training, evaluation, and GGUF export workflow for Aurea Versus 1. Open the Colab notebook from a checkout that includes its Python scripts and pinned dependencies. Use the training guide for dataset verification, checkpoint recovery, exact match evaluation, and local GGUF registration.

[Open the Colab notebook](https://github.com/aurea-research/training/blob/main/training/colab.ipynb) · [Read the training guide](https://github.com/aurea-research/training/blob/main/docs/TRAINING_GUIDE.md)

For CPU checks from the repository root, run `python3 -m unittest discover -s training -p 'test_*.py'`. For metrics from an existing run, run `python3 training/dashboard.py /path/to/run` and open the local address printed by the process.

[Aurea Research](https://github.com/aurea-research/research) · [Aurea Models](https://github.com/aurea-research/models)
