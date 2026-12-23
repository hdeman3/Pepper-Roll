#!/usr/bin/env python3
"""Compatibility entry point (same CLI flags as the old infer.py, Haas transcription only)."""

import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from haas_transcribe.cli import main

    raise SystemExit(main())
