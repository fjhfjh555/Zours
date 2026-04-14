"""
Common utilities shared across all modules.
"""
import os
import sys
import yaml
import logging
import random
import numpy as np
import torch
from typing import Dict, Any


def addr_num2str(num: int) -> str:
    """Convert IP address integer to string."""
    return f"{(num >> 24) & 0xFF}.{(num >> 16) & 0xFF}.{(num >> 8) & 0xFF}.{num & 0xFF}"


def addr_str2num(s: str) -> int:
    """Convert IP address string to integer."""
    parts = s.split('.')
    return sum(int(p) << (8 * (3 - i)) for i, p in enumerate(parts))


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(name: str, log_dir: str = 'save/logs', level=logging.INFO) -> logging.Logger:
    """Setup logger with file and console output."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, f'{name}.log'), encoding='utf-8')
    fh.setLevel(level)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)

    fmt = logging.Formatter('[%(asctime)s][%(name)s][%(levelname)s] %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Get available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
