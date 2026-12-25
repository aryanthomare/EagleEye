# EagleEye Quest app — setup

Unity isn't checked in as a full project; Unity generates the rest the first time it opens this folder.

0. **One-time installs:**
   - **Unity Hub** (unity.com/download, or `winget install -e --id Unity.UnityHub`), sign in.
   - Hub → Installs → **latest Unity 6 LTS** with the **Android Build Support** module
     (tick *OpenJDK* and *Android SDK & NDK Tools* under it).
   - **Quest developer mode:** create a developer organization at developer.oculus.com (free), then in the
     Meta Horizon phone app → Devices → your headset → Developer Mode **on**. Plug the Quest into the PC by
     USB-C and accept *Allow USB debugging* inside the headset.
1. **Unity Hub → Projects → Add → Add project from disk →** select this `quest/` folder, open it with the
   Unity 6 editor (Unity creates `ProjectSettings/`, `Packages/` next to the existing `Assets/EagleEye/`;
   it uses the built-in render pipeline, which is fine for passthrough). Compile errors in the Console
   are expected until step 2 is done.
2. **Package Manager:**
   - *Add package by name* `com.unity.nuget.newtonsoft-json`.
   - Install **Meta XR Core SDK** (`com.meta.xr.sdk.core`) from the Asset Store / Meta registry.
3. **Meta → Tools → Project Setup Tool:** fix all for Android. Build Settings → switch platform to **Android**.
4. **Scene:**
   - Delete *Main Camera*. Add **OVRCameraRig** (Meta → Building Blocks → *Camera Rig*), and the **Passthrough** building block.
   - On *OVRManager* (on the rig): Tracking Origin = **Floor Level**; Quest Features → *Anchor Support* = **Enabled**, *Passthrough Support* = **Required**.
   - Create an empty GameObject **EagleEye** with `AnchorManager`, `HeadsetLink`, `BoxRenderer`, `Hud`. Drag the rig into every `rig` field, `AnchorManager` into every `anchors` field, `HeadsetLink` into every `link` field.
   - Set `HeadsetLink.pcIp` to the PC's LAN IP (`ipconfig` → IPv4).
5. **Windows firewall:** allow inbound UDP 9001 for Python (first run usually prompts).
6. **Build & Run** to the Quest (USB, developer mode on).

## Controls
- **Hold left grip + X for 2 s:** place + save the house anchor at the left controller (do this just inside the front door). Replacing it later moves the house frame: recalibrate the camera afterwards.
- The saved anchor is searched for until it is found; A and B do nothing before that.
- **Hand tracking stays off** (OpenXR hand features, Meta's *Hand Tracking Support* = Controllers Only, the manifest). With it on, putting the controllers down can leave their buttons dead until the app restarts ([OXRB-275](https://issuetracker.unity.com/issues/4505/controllers-are-not-being-tracked-after-using-hand-tracking-when-meta-xr-all-in-one-sdk-is-installed), won't fix). Don't let Unity's or Meta's "Fix all" turn it on; `pc/tests/test_quest_settings.py` checks it.
- When the buttons can't be read, the text in the headset says why: a controller is not seen, or the headset menu is open.
- **A:** touch/floor — yellow tip sphere on the floor (calibration).
- **B:** touch/truth — tip sphere at the object's base center (accuracy check).

## Setup guide
During setup a card low in the view says what to do now, in five steps: connect to the PC, place the room anchor, walk the
room, touch each new camera's lens, finish. Every camera has a bar that fills as enough of what it sees is seen. The right
controller buzzes when a step or a camera is done. While you scan, blue dots appear on the surfaces the PC already knows, a
green ball marks each touched lens, and a green pyramid each camera whose place is known.

**Y** opens the Room scan from Live or Accuracy; press it again to start, and once more to finish.

## Spike tools
On the PC: `cd pc; python -m eagleeye.link` prints pose rate, worst gap, and touch positions.

## Full v1 run (after calibration)
The Accuracy step also draws a small blue pyramid, 30 cm deep, at the camera. Its tip should be at the
real camera; if they don't, the camera's placement is off.

During Live and Accuracy the PC now and then asks for one photo, and the app takes it when your head is still for a
moment. The PC finds the photo in the walkthrough and corrects everything drawn
if the anchor has shifted. The photos are not stored.

News from the PC ("camera moved...", "headset was off by...") shows for 10 s as a large banner with a buzz of the right
controller: amber while something is going on or needs you, green when it is done.

1. PC: `cd pc; python -m eagleeye.panel`, open the printed address, pick the camera, the **Accuracy** step and the object.
2. Quest: open the app; the anchor reloads and the setup card goes away.
3. The green box should sit on the object. Press **B** with the tip at its base center: HUD shows `err`.
4. Go into the next room: the box stays visible through the wall.
