"""Run every experiment and write results/results.json.

    python3 experiments/run_all.py            # about ten minutes on two cores
    python3 experiments/run_all.py --quick    # under a minute, for CI
"""
import argparse
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dd import data, features, linear, nets, theory  # noqa: E402

N, TOTAL, SIGNAL = 40, 200, 1.0            # the linear problem: 40 samples, truth spread over 200 features
N_TRAIN = 300                              # the digits problems
