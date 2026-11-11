from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "vendor" / "v081" / "code"
sys.path.insert(0, str(LEGACY))
