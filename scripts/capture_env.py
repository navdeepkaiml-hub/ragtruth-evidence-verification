#!/usr/bin/env python
"""Freeze the exact environment next to the results (run once after the real experiments)."""
import subprocess
import sys

import _common  # noqa: F401
from src.utils.env import environment_info
from src.utils.io import write_json

write_json("results/env.json", environment_info())
with open("results/env_freeze.txt", "w") as f:
    f.write(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
print("wrote results/env.json and results/env_freeze.txt")
