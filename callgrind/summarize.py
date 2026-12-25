import re
import sys
from pathlib import Path

frames = 10
scenes = ["typing", "editor-scroll", "chat-scroll", "window-resize"]
has_candidate = Path("callgrind/candidate.patch").is_file()

data = {}
traces = {}
labels = ["baseline", "candidate"] if has_candidate else ["baseline"]
for label in labels:
    for scene in scenes:
        text = Path(f"/tmp/callgrind-out/{label}_{scene}.out").read_text()
        m = re.search(r"^summary:\s*(\d+)", text, re.M)
        assert m, f"missing summary for {label}/{scene}"
        data[(label, scene)] = int(m.group(1)) / frames
        log = Path(f"/tmp/callgrind-out/{label}_{scene}.log").read_text()
        traces[(label, scene)] = [
            line for line in log.splitlines() if line.startswith("DRAW_TRACE ")
        ]

if has_candidate:
    print("\n### Whole-frame realistic_ui (x86-64 Linux, CpuHeadlessRenderer, callgrind Ir/frame)\n")
    print("| scenario | baseline | candidate | delta | draw_trace_match |")
    print("|---|---:|---:|---:|---|")
    all_match = True
    for scene in scenes:
        b = data[("baseline", scene)]
        c = data[("candidate", scene)]
        match = traces[("baseline", scene)] == traces[("candidate", scene)]
        all_match = all_match and match
        print(f"| `{scene}` | {b/1e6:.2f} M | {c/1e6:.2f} M | {(c/b-1)*100:+.2f}% | {match} |")
        if not match:
            print("DIFF baseline:", traces[("baseline", scene)][:5])
            print("DIFF candidate:", traces[("candidate", scene)][:5])
    if not all_match:
        sys.exit(1)
else:
    print("\n### Baseline realistic_ui (x86-64 Linux, CpuHeadlessRenderer, callgrind Ir/frame)\n")
    print("| scenario | Ir/frame |")
    print("|---|---:|")
    for scene in scenes:
        b = data[("baseline", scene)]
        print(f"| `{scene}` | {b/1e6:.2f} M |")
