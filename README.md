# AttackSHAP A-MESS

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Webpage](https://img.shields.io/badge/Project-Webpage-blue.svg)](https://attackshap.github.io/)

This is the official code repository for [*How Jailbreak Attacks Inform Safety Alignment: A Defender-Centric, Shapley-Based Evaluation of Jailbreak Contributions*](https://arxiv.org/abs/2607.17152).

This repository contains the synthetic experiments for **AttackSHAP** and **A-MESS**, a defender-centric framework for attributing the downstream safety utility of jailbreak attacks and selecting compact, high-utility attack subsets.  
Visit our [project website](https://attackshap.github.io/) for more
information.

<p align="center">
  <img src="assets/amess-workflow.png" width="85%" alt="AttackSHAP and A-MESS overview">
</p>

## Updates

- 2026-12-18: This work has been accepted to ICLR 2027. Huge thanks to all reviewers and ACs!
- 2026-08-24: Released the synthetic experiments from arXiv v1. The complete real-LLM experiments and revised synthetic experiments will be released alongside arXiv v2 in the near future.

## Installation

```bash
pip install -r requirements.txt
```

## Running the experiments

Run the complete synthetic experiment from the repository root:

```bash
bash scripts/run_synthetic_experiments.sh
```

The generated data are saved under `data/`, and experiment results are saved
under `outputs/`.

## Citation

If you find this repository or our paper useful, please consider citing our work:

```bibtex
@misc{zhou2026jailbreakattacksinformsafety,
  title         = {How Jailbreak Attacks Inform Safety Alignment: A Defender-Centric, Shapley-Based Evaluation of Jailbreak Contributions},
  author        = {Yukai Zhou and Feiyang Lu and Xiaokai Mao and Jinfei Liu and Wenjie Wang},
  year          = {2026},
  eprint        = {2607.17152},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2607.17152}
}
```
