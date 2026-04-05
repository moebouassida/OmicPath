"""
tests/conftest.py
──────────────────
Shared fixtures for all OmicPath tests.
"""
import numpy as np
import pytest
import torch


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="session")
def model_cfg():
    return {
        "wsi":    {"input_dim": 1536, "hidden_dim": 512, "attention_dim": 256, "dropout": 0.0},
        "rna":    {"n_pathways": 50, "pathway_embed_dim": 128, "hidden_dim": 512, "dropout": 0.0},
        "fusion": {"embed_dim": 512, "n_heads": 8, "n_layers": 2, "ff_dim": 1024, "dropout": 0.0},
        "heads":  {"survival_dim": 256, "pam50_classes": 5, "tp53_classes": 2, "dropout": 0.0},
    }


@pytest.fixture(scope="session")
def model(model_cfg, device):
    from src.models import OmicPath
    m = OmicPath.from_config(model_cfg).to(device)
    m.eval()
    return m


@pytest.fixture
def batch_size():
    return 4


@pytest.fixture
def n_patches():
    return 256


@pytest.fixture
def wsi_batch(batch_size, n_patches, device):
    patches = torch.randn(batch_size, n_patches, 1536)
    mask    = torch.ones(batch_size, n_patches, dtype=torch.bool)
    return patches.to(device), mask.to(device)


@pytest.fixture
def rna_batch(batch_size, device):
    return torch.randn(batch_size, 50).to(device)


@pytest.fixture
def survival_batch(batch_size, device):
    times  = torch.randint(100, 3000, (batch_size,)).float().to(device)
    events = torch.randint(0, 2,    (batch_size,)).float().to(device)
    events[0] = 1.0  # guarantee at least one event
    return times, events


@pytest.fixture
def pam50_batch(batch_size, device):
    return torch.randint(0, 5, (batch_size,)).to(device)


@pytest.fixture
def tp53_batch(batch_size, device):
    return torch.randint(0, 2, (batch_size,)).to(device)