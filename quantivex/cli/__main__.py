"""Allow `python -m quantivex.cli` execution."""

import sys
from quantivex.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
