"""What the headset's guide card shows for steps 3 to 5 of the setup: plain data in, plain data out."""
OF = 5
# what a camera needs (CameraPlacement.need() or a result): the words in its row, and the instruction
NEEDS = {
    "wait": ("opening", "Wait for the {cam} camera's picture"),
    "unseen": ("not seen yet", "Stand near the {cam} camera and look where it looks"),
    "locate": ("step sideways", "Near the {cam} camera, step sideways and look again"),
    "part": ("look {part}", "Look at the {part} part of what the {cam} camera sees"),
    "spots": ("look around", "Look across everything the {cam} camera sees"),
    "disagree": ("keep looking", "Keep looking around near the {cam} camera"),
    "moving": ("look again", "Look again from another spot near the {cam} camera"),
    "touch": ("touch its lens", "Hold the yellow ball on the {cam} camera's lens and press B"),
    "again": ("look, then touch", "Look around what the {cam} camera sees, then touch its lens"),
    "ready": ("ready", ""),
    "placed": ("placed", ""),
    "failed": ("no picture", "The {cam} camera gave no usable picture: see the PC page"),
    "late": ("picture too late", "Scan the room a bit longer: the {cam} camera opened too late"),
    "floor": ("needs the floor", "Pick Live on the PC page, put the yellow ball on the floor and press A"),
}
GOOD, BAD = ("ready", "placed"), ("failed", "late")
NO_RESCAN = ("floor", "failed", "late")  # the instruction says it all


def card(step, title, say, rows=(), foot="", done=False) -> dict:
    return {"step": step, "of": OF, "title": title, "say": say, "rows": list(rows), "foot": foot, "done": done}


def pick_camera() -> dict:
    return card(1, "CONNECT", "Pick a camera on the PC page")


def _name(cam) -> str:
    return cam["name"].replace("_", " ")


def _say(cam) -> str:
    return NEEDS[cam["need"]][1].format(cam=_name(cam), part=cam.get("part", ""))


def _row(cam, result=False) -> dict:
    need = cam["need"]
    state = "ok" if need in GOOD else "bad" if result or need in BAD else "todo"
    return {"name": _name(cam), "p": round(float(cam["progress"]), 2), "state": state,
            "text": NEEDS[need][0].format(part=cam.get("part", ""))}


def scan_guide(phase: str, cams: list[dict], touched: int, floor: bool, frames: int, work="", note="") -> dict:
    """phase: "ready", "walk", "work" (after the last Y) or "done". cams: name, need (a key of NEEDS, or "ask" for a new
    camera that is seen well), part, progress 0-1, new (has no lens yet). touched: how many lenses were touched."""
    new = sum(c["new"] for c in cams)
    if phase != "done":
        cams = [c | {"need": "ready" if touched >= new else "touch"} if c["need"] == "ask" else c for c in cams]
    if phase == "ready":
        return card(3, "WALK THE ROOM", "Press Y, then walk slowly and look around the room")
    if phase == "done":
        bad = [c for c in cams if c["need"] != "placed"]
        rows = [_row(c, True) for c in cams]
        if note:
            return card(5, "SCAN FAILED", note, rows, "Y: scan again")
        if not bad:
            return card(5, "DONE", "All placed: pick Live or Accuracy on the PC page", rows, "Y: scan again", True)
        say = _say(bad[0])
        if bad[0]["need"] not in NO_RESCAN:
            say = "Scan again: " + say[0].lower() + say[1:]
        return card(5, f"{len(cams) - len(bad)} OF {len(cams)} PLACED", say, rows, "Y: scan again")
    rows = [_row(c) for c in cams]
    rows.append({"name": "floor", "p": float(floor), "state": "ok" if floor else "todo", "text": "found" if floor else "press A on it"})
    if phase == "work":
        return card(5, "WORKING", work or "Finishing the scan", rows, "Please wait, up to a minute")
    foot = " · ".join(t for t in (note, f"{frames} photos", "Y: finish") if t)
    look = [c for c in cams if c["need"] not in GOOD + BAD + ("touch", "wait")]
    if look:  # the one the wearer is busy with: the furthest along
        return card(3, "WALK THE ROOM", _say(max(look, key=lambda c: c["progress"])), rows, foot)
    if wait := [c for c in cams if c["need"] == "wait"]:
        return card(3, "WALK THE ROOM", _say(wait[0]), rows, foot)
    if all(c["need"] in BAD for c in cams):
        return card(3, "WALK THE ROOM", "No camera gives a picture: see the PC page", rows, foot)
    if touch := [c for c in cams if c["need"] == "touch"]:
        say = _say(touch[0]) if new == 1 else "Hold the yellow ball on each new camera's lens and press B"
        return card(4, "TOUCH THE LENS", say, rows, f"{touched} of {new} lenses touched · {foot}")
    if not floor:
        return card(5, "FINISH", "Put the yellow ball on the floor and press A", rows, foot)
    return card(5, "FINISH", "Everything is seen: press Y to finish", rows, foot)
