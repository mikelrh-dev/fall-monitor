"""Permite `python -m fallmonitor ...` (los comandos del plan)."""

import sys

from fallmonitor.cli import main

if __name__ == "__main__":
    sys.exit(main())
