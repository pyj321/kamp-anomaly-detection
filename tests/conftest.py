import sys
from pathlib import Path

# pip install -e . 없이도 src를 찾게 한다
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
