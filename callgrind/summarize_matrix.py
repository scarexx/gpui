import re
import sys
from pathlib import Path

arch = sys.argv[1] if len(sys.argv) > 1 else "x86_64"
frames = 10
scenes = ["typing", "editor-scroll", "chat-scroll", "window-resize"]
labels = [
    "baseline",
    "blend_no_sat",
    "blend_no_sat_hoist",
    "blend_1mul_i32",
    "mono_packed_layers",
    "mono_packed_layers_hoist",
]

data = {}
times = {}
traces = {}
for label in labels:
    for scene in scenes:
        text = Path(f"/tmp/callgrind-out/{arch}_{label}_{scene}.out").read_text()
        m = re.search(r"^summary:\s*(\d+)", text, re.M)
        assert m, f"missing summary for {arch}/{label}/{scene}"
        data[(label, scene)] = int(m.group(1)) / frames
        tpath = Path(f"/tmp/callgrind-out/{arch}_{label}_{scene}.time")
        if tpath.exists():
            tm = re.search(r"ELAPSED_US=(\d+)", tpath.read_text())
            if tm:
                times[(label, scene)] = int(tm.group(1)) / 200
        log = Path(f"/tmp/callgrind-out/{arch}_{label}_{scene}.log").read_text()
        traces[(label, scene)] = [
            line for line in log.splitlines() if line.startswith("DRAW_TRACE ")
        ]

print(f"\n### Whole-frame realistic_ui ({arch} Linux, CpuHeadlessRenderer, callgrind Ir/frame)\n")
print("| scenario | baseline | " + " | ".join(labels[1:]) + " | draw_trace_match |")
print("|---|---:|" + "---:|" * (len(labels) - 1) + "---|")
all_match = True
for scene in scenes:
    b = data[("baseline", scene)]
    cols = [f"{b/1e6:.2f} M"]
    scene_match = True
    for label in labels[1:]:
        c = data[(label, scene)]
        cols.append(f"{c/1e6:.2f} M ({(c/b-1)*100:+.2f}%)")
        scene_match = scene_match and (traces[(label, scene)] == traces[("baseline", scene)])
    all_match = all_match and scene_match
    print(f"| `{scene}` | " + " | ".join(cols) + f" | {scene_match} |")

if times:
    print(f"\n### Timed realistic_ui ({arch} Linux, CpuHeadlessRenderer, us/frame, 200 frames)\n")
    print("| scenario | baseline | " + " | ".join(labels[1:]) + " |")
    print("|---|---:|" + "---:|" * (len(labels) - 1))
    for scene in scenes:
        b = times[("baseline", scene)]
        cols = [f"{b:.0f} us"]
        for label in labels[1:]:
            c = times[(label, scene)]
            cols.append(f"{c:.0f} us ({(c/b-1)*100:+.2f}%)")
        print(f"| `{scene}` | " + " | ".join(cols) + " |")

if not all_match:
    sys.exit(1)
