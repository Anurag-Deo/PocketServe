"""Capture one engine decode step as a Chrome trace and kernel-time table."""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from torch.profiler import ProfilerActivity, profile

from nano_infer.config import EngineConfig
from nano_infer.runtime import gpu_lock
from nano_infer.serving.engine import LLMEngine
from nano_infer.serving.sampling import SamplingParams

if __package__:
    from benchmarks.workloads import track_a_prompt
else:
    from workloads import track_a_prompt


def main() -> None:
    """Profile a single warmed decode step for the selected configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from dataclasses import replace

    config = replace(EngineConfig.for_stage(args.stage), max_batch_size=1, max_seq_len=256)
    with gpu_lock():
        engine = LLMEngine(config, frozenset())
        prompt = track_a_prompt(128)
        engine.generate([prompt], SamplingParams(max_new_tokens=12))
        original = engine._timed_step
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])

        def capture(scheduler: Any, step: int, timer: Any) -> Any:
            if step == 1:
                with prof:
                    return original(scheduler, step, timer)
            return original(scheduler, step, timer)

        engine._timed_step = capture
        engine.generate([prompt], SamplingParams(max_new_tokens=2))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(args.out))
        events = prof.events()
        assert events is not None
        kernels: dict[str, float] = defaultdict(float)
        for event in events:
            if str(event.device_type) == "DeviceType.CUDA" and not event.name.startswith(
                ("Memcpy", "Memset")
            ):
                kernels[event.name] += event.device_time_total
        print("Kernel\tMicroseconds")
        for name, microseconds in sorted(kernels.items(), key=lambda item: item[1], reverse=True):
            print(f"{name}\t{microseconds:.3f}")


if __name__ == "__main__":
    main()
