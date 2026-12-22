"""Regenerate every figure of the paper.  Run from the repo root:  python figures/run_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [
    ["fig_system_block.py"], ["fig_class_distribution.py"], ["fig_logmel_example.py"],
    ["fig_cnn_arch.py"], ["fig_learning_curves.py"], ["fig_learning_curves.py", "--paper"],
    ["fig_confusion_matrix.py"], ["fig_confusion_matrix.py", "--paper"],
]

if __name__ == "__main__":
    failed = []
    for job in JOBS:
        print(f"\n=== {' '.join(job)} ===")
        if subprocess.run([sys.executable, str(HERE / job[0]), *job[1:]]).returncode:
            failed.append(" ".join(job))
    print("\nAll figures generated -> outputs/figures/" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)
