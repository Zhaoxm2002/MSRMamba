# MSRMamba

Official implementation of **MSRMamba: Multi-scale Routing-guided Adaptive-path
Mamba Network for Seismic Phase Picking**.

MSRMamba is designed for automated P- and S-wave arrival picking. The model
combines an FFT-based joint time-frequency multi-scale router with adaptive
PatchMamba paths, allowing each waveform sample to select discriminative
temporal-scale modelling paths.

## Installation

```bash
git clone https://github.com/Zhaoxm2002/MSRMamba.git
cd MSRMamba
pip install -r requirements.txt
```

The model depends on `mamba-ssm` and `causal-conv1d`. Please install PyTorch
according to your CUDA version before installing the remaining dependencies.

## Quick Start

```bash
python examples/demo_inference.py
```

Expected input tensors have shape:

```text
(batch, 3, samples)
```

The model outputs class probabilities with shape:

```text
(batch, 3, samples)
```

where the three channels correspond to P wave, S wave, and noise.

## Repository Structure

```text
msrmamba/          Model implementation
configs/           Default model configuration
examples/          Minimal inference example
scripts/           Training, evaluation, and prediction entry points
data/              Dataset preparation notes
checkpoints/       Checkpoint release notes
```

## Datasets

This repository does not redistribute STEAD, PiSDL, or other seismic waveform
datasets. Please download datasets from their official sources and convert them
to three-component waveform tensors before training or evaluation.

## Citation

If you find this repository useful, please cite the associated paper:

```bibtex
@article{msrmamba2026,
  title = {MSRMamba: Multi-scale Routing-guided Adaptive-path Mamba Network for Seismic Phase Picking},
  author = {Zhao, Xiaoming},
  year = {2026}
}
```

The final citation will be updated after publication.

## License

This project is released under the MIT License.
