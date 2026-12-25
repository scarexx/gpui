import re
import sys
from pathlib import Path

frames = 10
scenes = ["typing", "editor-scroll", "chat-scroll", "window-resize"]

data = {}
traces = {}
for label in ["baseline", "combined"]:
    for scene in scenes:
        text = Path(f"/tmp/callgrind-out/{label}_{scene}.out").read_text()
        m = re.search(r"^summary:\s*(\d+)", text, re.M)
        assert m, f"missing summary for {label}/{scene}"
        data[(label, scene)] = int(m.group(1)) / frames
        log = Path(f"/tmp/callgrind-out/{label}_{scene}.log").read_text()
        traces[(label, scene)] = [
            line for line in log.splitlines() if line.startswith("DRAW_TRACE ")
        ]

print("\n### Whole-frame realistic_ui (x86-64 Linux, CpuHeadlessRenderer, callgrind Ir/frame)\n")
print("| scenario | baseline | combined | delta | draw_trace_match |")
print("|---|---:|---:|---:|---|")
all_match = True
for scene in scenes:
    b = data[("baseline", scene)]
    c = data[("combined", scene)]
    match = traces[("combined", scene)] == traces[("baseline", scene)]
    all_match = all_match and match
    print(f"| `{scene}` | {b/1e6:.2f} M | {c/1e6:.2f} M | {(c/b-1)*100:+.2f}% | {match} |")

if not all_match:
    sys.exit(1)
