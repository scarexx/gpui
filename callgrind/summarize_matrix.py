import re
import sys
from pathlib import Path

frames = 10
labels = ["baseline", "gap_pf_only", "scene_tw_only", "all_three"]
scenes = ["typing", "editor-scroll", "chat-scroll", "window-resize"]

data = {}
traces = {}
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

print("\n### Whole-frame realistic_ui matrix (x86-64 Linux, CpuHeadlessRenderer, callgrind Ir/frame)\n")
print("| scenario | baseline | gap_pf_only | scene_tw_only | all_three | draw_trace_match |")
print("|---|---:|---:|---:|---:|---|")
all_match = True
for scene in scenes:
    b = data[("baseline", scene)]
    g = data[("gap_pf_only", scene)]
    s = data[("scene_tw_only", scene)]
    a = data[("all_three", scene)]
    match = all(traces[(l, scene)] == traces[("baseline", scene)] for l in labels[1:])
    all_match = all_match and match
    print(
        f"| `{scene}` | {b/1e6:.2f} M | {g/1e6:.2f} M ({(g/b-1)*100:+.2f}%) | "
        f"{s/1e6:.2f} M ({(s/b-1)*100:+.2f}%) | {a/1e6:.2f} M ({(a/b-1)*100:+.2f}%) | {match} |"
    )

print("\n### PF_TRACE sample (gap_pf_only)\n")
for scene in scenes:
    log = Path(f"/tmp/callgrind-out/gap_pf_only_{scene}.log").read_text()
    pf = [l for l in log.splitlines() if l.startswith("PF_TRACE ")]
    print(f"  {scene}: {pf[:4]}")

if not all_match:
    sys.exit(1)
