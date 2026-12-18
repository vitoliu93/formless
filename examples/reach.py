"""Change the neck and head angles while keeping a hand at the temple."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from formless.figure import figure
from formless.mypaint import render
from formless.stances import STANCES
from formless.standing import checked_pose, solve_contact
from formless.triptych import export


def main():
    out = Path("output/phase2/reach")
    out.mkdir(parents=True, exist_ok=True)
    wind = STANCES["wind"]
    panels = []
    poses = {"down": -32, "level": -10, "up": 12}
    for key, angle in poses.items():
        head = replace(wind, spine=(*wind.spine[:3], angle), pitch=angle)
        s = solve_contact(head, "left", "temple")
        _, rec = figure(checked_pose(s), s)
        (out / f"{key}-stance.json").write_text(json.dumps(asdict(s), indent=2))
        rec.save(out / f"{key}-strokes.json")
        panels.append(render(rec))
    export(out, "contact", panels, {"down": "低头", "level": "微抬", "up": "抬头"})


if __name__ == "__main__":
    main()
