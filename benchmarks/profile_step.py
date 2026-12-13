"""Capture one engine decode step as a Chrome trace and kernel-time table."""

import argparse
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from torch.profiler import ProfilerActivity, profile

from pocketserve.config import EngineConfig
from pocketserve.runtime import gpu_lock
from pocketserve.serving.engine import LLMEngine
from pocketserve.serving.sampling import SamplingParams
from pocketserve.serving.speculative import SpeculativeDecoder

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.workloads import track_a_prompt


def _profile_speculative(decoder: SpeculativeDecoder, prompt: list[int], prof: Any) -> None:
    """Capture the first verification after prompt prefill on a warmed decoder."""
    decoder.generate([prompt], SamplingParams(max_new_tokens=12))
    original = decoder._forward
    forwards = 0
    active = False
    verified = False
    finished = False

    def capture(*args: Any, **kwargs: Any) -> Any:
        nonlocal forwards, active, verified, finished
        forwards += 1
        if active and verified:
            prof.__exit__(None, None, None)
            active = False
            finished = True
        if forwards == 3:
            prof.__enter__()
            active = True
        result = original(*args, **kwargs)
        if active and args[0] is decoder.model:
            verified = True
        return result

    decoder._forward = capture
    try:
        decoder.generate([prompt], SamplingParams(max_new_tokens=12))
    finally:
        if active:
            prof.__exit__(None, None, None)
            finished = verified
    if not finished:
        raise RuntimeError("speculative generation produced no verification round")


def main() -> None:
    """Profile a single warmed decode step for the selected configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = replace(EngineConfig.for_stage(args.stage), max_batch_size=1, max_seq_len=256)
    with gpu_lock():
        prompt = track_a_prompt(128)
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        if config.spec_decode:
            decoder = SpeculativeDecoder(config, frozenset())
            _profile_speculative(decoder, prompt, prof)
        else:
            engine = LLMEngine(config, frozenset())
            engine.generate([prompt], SamplingParams(max_new_tokens=12))
            original = engine._timed_step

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
