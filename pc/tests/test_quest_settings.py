"""Hand tracking must stay out of the Quest build: with it on, putting the controllers down can leave their buttons
dead until the app restarts (Unity issue OXRB-275, won't fix). Unity's and Meta's "Fix all" buttons can turn it on."""
import re
from pathlib import Path

QUEST = Path(__file__).parents[2] / "quest"


def test_no_openxr_hand_feature_is_enabled_on_android():
    text = (QUEST / "Assets/XR/Settings/OpenXR Package Settings.asset").read_text(encoding="utf-8")
    on = [m[1] for doc in text.split("\n--- ") if "m_enabled: 1" in doc
          and (m := re.search(r"m_Name: (\S*(?:Hand|Microgesture)\S*) Android", doc))]
    assert on == []


def test_the_build_does_not_ask_for_hand_tracking():
    config = (QUEST / "Assets/Oculus/OculusProjectConfig.asset").read_text(encoding="utf-8")
    assert "handTrackingSupport: 0" in config  # ControllersOnly
    manifest = (QUEST / "Assets/Plugins/Android/AndroidManifest.xml").read_text(encoding="utf-8")
    assert not re.search(r"hand_?tracking", manifest, re.I)
