"""Execute the approved CPU stages sequentially; verified completed stages are skipped."""
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = ["00_verify_original_frozen.py", "01_lexical_baselines.py", "02_metadata_baselines.py",
           "03_response_length_baselines.py", "05_label_type_analysis.py"]

if __name__ == "__main__":
    path = Path(__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(path/script), *sys.argv[1:]], env=env, check=True)

