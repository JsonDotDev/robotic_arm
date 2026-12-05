#!/usr/bin/env python3
"""Start the ArmSim simulator:   python run.py  [path/to/robot_config.json]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from armsim.gui.main_window import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
