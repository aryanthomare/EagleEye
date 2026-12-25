from eagleeye.guide import scan_guide


def cam(name, need, progress=0.5, part="", new=False):
    return {"name": name, "need": need, "progress": progress, "part": part, "new": new}


def guide(phase="walk", cams=(), touched=0, floor=True, frames=12, **kw):
    return scan_guide(phase, list(cams), touched, floor, frames, **kw)


def rows(g):
    return {r["name"]: (r["state"], r["text"]) for r in g["rows"]}


def test_before_the_scan_says_how_to_start():
    g = guide("ready")
    assert g["step"] == 3 and "Press Y" in g["say"] and g["rows"] == []


def test_instruction_is_for_the_camera_the_wearer_is_busy_with():
    g = guide(cams=[cam("doorbell", "unseen", 0.0), cam("living_room", "part", 0.6, "left"), cam("hall", "ready", 1.0)])
    assert g["step"] == 3 and g["title"] == "WALK THE ROOM"
    assert g["say"] == "Look at the left part of what the living room camera sees"
    assert rows(g) == {"doorbell": ("todo", "not seen yet"), "living room": ("todo", "look left"), "hall": ("ok", "ready"),
                       "floor": ("ok", "found")}
    assert g["rows"][1]["p"] == 0.6 and "12 photos" in g["foot"] and "Y" in g["foot"]


def test_new_cameras_get_their_own_step_once_all_is_seen():
    cams = [cam("a", "ask", 1.0, new=True), cam("b", "ask", 1.0, new=True), cam("c", "failed", 0.0)]
    g = guide(cams=cams, touched=1)
    assert g["step"] == 4 and "press B" in g["say"] and "1 of 2" in g["foot"]
    assert rows(g)["a"] == ("todo", "touch its lens") and rows(g)["c"] == ("bad", "no picture")
    g = guide(cams=cams, touched=2)
    assert g["step"] == 5 and "press Y" in g["say"] and rows(g)["a"] == ("ok", "ready")


def test_a_camera_still_opening_is_waited_for():
    g = guide(cams=[cam("a", "ready", 1.0), cam("b", "wait", 0.0)])
    assert g["step"] == 3 and "b camera" in g["say"] and rows(g)["b"] == ("todo", "opening")


def test_floor_is_asked_for_before_the_end():
    g = guide(cams=[cam("a", "ready", 1.0)], floor=False)
    assert g["step"] == 5 and "press A" in g["say"] and rows(g)["floor"] == ("todo", "press A on it")


def test_no_camera_gave_a_picture():
    g = guide(cams=[cam("a", "failed", 0.0)])
    assert "PC page" in g["say"] and g["step"] == 3


def test_working_says_what_the_pc_is_doing():
    g = guide("work", [cam("a", "ready", 1.0)], work="Building the map")
    assert g["step"] == 5 and g["say"] == "Building the map" and "wait" in g["foot"].lower()


def test_results_name_the_one_thing_to_fix():
    g = guide("done", [cam("a", "placed", 1.0), cam("b", "touch", 0.9)])
    assert g["title"] == "1 OF 2 PLACED" and rows(g) == {"a": ("ok", "placed"), "b": ("bad", "touch its lens")}
    assert g["say"] == "Scan again: hold the yellow ball on the b camera's lens and press B"
    g = guide("done", [cam("a", "placed", 1.0)])
    assert g["title"] == "DONE" and g["done"] is True and rows(g) == {"a": ("ok", "placed")}
    g = guide("done", [cam("a", "floor", 1.0)])
    assert "Live" in g["say"] and "press A" in g["say"] and not g["say"].startswith("Scan again")


def test_a_failed_scan_and_notes_are_shown():
    assert "disk full" in guide("done", [cam("a", "failed", 0.0)], note="scan failed: disk full")["say"]
    assert "floor press ignored" in guide(cams=[cam("a", "ready", 1.0)], note="floor press ignored (0.90 m above floor)")["foot"]
