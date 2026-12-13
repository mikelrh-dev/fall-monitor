"""Compatibilidad: `python -m entrega_v2` delega en el CLI de fallmonitor."""

import sys

from fallmonitor.cli import main

if __name__ == "__main__":
    sys.exit(main())
