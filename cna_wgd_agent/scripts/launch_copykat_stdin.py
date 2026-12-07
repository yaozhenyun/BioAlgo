"""Launch the sealed campaign with an authorized credential supplied on stdin."""
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

if __name__ == '__main__':
    key = sys.stdin.readline().strip()
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
        raise SystemExit('Expected authorized credential on stdin')
    os.environ['LLM_API_KEY'] = key
    os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
    os.environ['LLM_MODEL'] = 'glm-5.3'
    del key
    from bioalgo.cli import main
    raise SystemExit(main(sys.argv[1:]))
