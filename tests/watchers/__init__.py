# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

from pipecat.audio.vad.vad_analyzer import VADAnalyzer


class Loud(VADAnalyzer):
    """Hears speech in any chunk that isn't silence, ten milliseconds at a time."""

    def num_frames_required(self) -> int:
        return 160

    def voice_confidence(self, buffer: bytes) -> float:
        return 1.0 if any(buffer) else 0.0
