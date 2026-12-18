from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for rel in ['.', 'packages/common/src','packages/fastwam/src','packages/pi_vla/src','third_party/openpi/src','third_party/openpi_client/src']:
    sys.path.insert(0,str(ROOT/rel))
