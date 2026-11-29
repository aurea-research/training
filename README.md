<!-- Aurea header -->
<div align="center">
  <img src="https://raw.githubusercontent.com/aurea-research/branding/main/assets/readme/training.svg" width="960" alt="Aurea">
  <h1>Aurea Training</h1>
  <p>Training and evaluation for Aurea Versus 1.</p>
</div>

This scope holds the Qwen training, evaluation, and GGUF export workflow for Aurea Versus 1. Open the Colab notebook from a checkout that includes its Python scripts and pinned dependencies. Use the training guide for dataset verification, checkpoint recovery, exact match evaluation, and local GGUF registration.

[Open the Colab notebook](https://github.com/aurea-research/training/blob/main/training/colab.ipynb) · [Read the training guide](https://github.com/aurea-research/training/blob/main/docs/TRAINING_GUIDE.md)

For CPU checks from the repository root, run `python3 -m unittest discover -s training -p 'test_*.py'`. For metrics from an existing run, run `python3 training/dashboard.py /path/to/run` and open the local address printed by the process.

<!-- Aurea footer -->
<div align="center">
  <img src="https://raw.githubusercontent.com/aurea-research/branding/main/assets/readme/footer.svg" width="960" alt="">
  <p><a href="https://github.com/aurea-research">Aurea on GitHub</a></p>
  <p><a href="https://github.com/aurea-research/research">Research</a> · <strong>Training</strong> · <a href="https://github.com/aurea-research/branding">Branding</a> · <a href="https://github.com/aurea-research/models">Models</a></p>
</div>
