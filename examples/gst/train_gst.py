"""Environmental GRPO on GSTR-3B filing: registers ``gst_filing``, then runs Halo's environmental GRPO script.

    accelerate launch ... examples/gst/train_gst.py --config examples/gst/recipes/<recipe>.yaml

Takes every argument ``scripts/training/grpo/environmental.py`` takes.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # halo_gst + gst_env, and the repo root for ``scripts``

from halo_gst.registry import register  # noqa: E402

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

register()

if __name__ == "__main__":
    with_distributed_teardown(main)()
