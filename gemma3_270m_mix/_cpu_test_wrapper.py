#!/usr/bin/env python3
"""Tests only (resume_ddp_test.slurm): run train.py on CPU ranks with torch.load mapped to plain "cpu". On CPU the
Trainer saves optimizer storages tagged "cpu:0", which torch.load cannot restore under gloo DDP; the GPU path
(cuda:N) is unaffected and does not use this wrapper."""
import runpy
import sys
from pathlib import Path

import torch

_load = torch.load


def load_on_cpu(*args, **kwargs):
    kwargs["map_location"] = "cpu"
    return _load(*args, **kwargs)


torch.load = load_on_cpu
sys.argv[0] = str(Path(__file__).with_name("train.py"))
runpy.run_path(sys.argv[0], run_name="__main__")
