"""Entry point: `python -m scs_mcp` from the repository, or
`python /path/to/scs_mcp/__main__.py` from anywhere."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scs_mcp.server import main  # noqa: E402

main()
