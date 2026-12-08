# Trustworthy Medical AI

## Overview

A collaborative Deep Learning research project at
Sichuan University investigating medical image
classification, adversarial robustness and explainability.

## Research Objectives

- Compare ResNet50 and Swin-Tiny architectures.
- Evaluate adversarial robustness.
- Investigate adversarial training.
- Explore model interpretability using Grad-CAM.

## Implementation

| File | Purpose |
|---|---|
| train.py | Model training |
| attack.py | Adversarial robustness evaluation |
| adv_train.py | Adversarial training |
| trust.py | Trustworthiness and interpretability |
| test_models.py | Model evaluation |

## Dataset

DermaMNIST from MedMNIST, based on HAM10000.

Official dataset: https://medmnist.com/

Obtain the dataset from its official source and
respect its licensing conditions.

## Environment Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Review each script's configuration before running.

## Repository Scope

This repository contains the research implementation.
Medical images, trained checkpoints, raw experimental
outputs and local environments are excluded.

## Academic Context

Sichuan University - Deep Learning coursework.
Developed collaboratively by Group 3.

For research and educational purposes only.
Not intended for clinical use.
