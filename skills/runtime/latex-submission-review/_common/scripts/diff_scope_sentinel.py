#!/usr/bin/env python3
"""Summarize changed files and hunk counts from a unified diff on stdin."""
from __future__ import annotations

import json
import re
import sys

files = {}
current = None
for line in sys.stdin:
    if line.startswith("+++ b/"):
        current = line[6:].strip()
        files.setdefault(current, {"hunks": 0, "added": 0, "deleted": 0})
    elif line.startswith("@@") and current:
        files[current]["hunks"] += 1
    elif current and line.startswith("+") and not line.startswith("+++"):
        files[current]["added"] += 1
    elif current and line.startswith("-") and not line.startswith("---"):
        files[current]["deleted"] += 1

print(json.dumps({"files": files, "file_count": len(files)}, indent=2, sort_keys=True))
