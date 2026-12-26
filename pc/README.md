# EagleEye PC side

## Camera streams (shared with the wyze-cv project)

EagleEye does **not** run its own Wyze connection. It reads the RTSP streams that the
wyze-cv project (a folder next to this one) already republishes on this PC:

| Camera | Path | URL |
|---|---|---|
| Doorbell (WYZEDB3) | TUTK P2P on the LAN → wyze-cv's patched go2rtc | `rtsp://127.0.0.1:8554/<doorbell-MAC>` |
| Pan v4 | t0nyz0 docker-wyze-bridge fork (Agora cloud) | `rtsp://127.0.0.1:18554/<snake_case_nickname>` (1080p H264) |
| Pan Cam v1, Floodlight | Wyze cloud WebRTC via wyze-cv's `wyze_stream.py` (needs `pip install -e pc[wyze]`) | `wyze-webrtc:<Wyze nickname>`, e.g. `wyze-webrtc:Living Room` |

Only one WebRTC session per camera: don't view a `wyze-webrtc:` camera in wyze-cv and EagleEye at the same time.

1. Start wyze-cv's go2rtc (its `tutk_view.py` `start_go2rtc()` writes `go2rtc/go2rtc.yaml` and launches
   the patched `go2rtc/go2rtc.exe`). Use **that one instance**: a second go2rtc clashes on ports 8554/1984,
   and two sessions to the doorbell starve its uplink and freeze both.
2. `copy cameras.example.json cameras.json` and put in the doorbell's MAC (the go2rtc stream name).
   `"rotate": "cw"` makes the sideways doorbell frames upright; intrinsics, calibration and runtime all
   use the rotated frames, so keep it the same throughout (changing it means recalibrating).
3. Check it: `python -m eagleeye.stream doorbell` → prints resolution and fps.

Notes from wyze-cv:
- First frame can take ~6 s while go2rtc starts the TUTK session (open timeout here is 15 s).
- go2rtc binds to localhost with no auth. Only the PC reads streams (the Quest gets positions over UDP),
  so nothing needs exposing on the LAN.
- Weak Wi-Fi at the doorbell shows up as black/garbled frames and TUTK "[DROP] INCOMPLETE" logs.
- FFMPEG options (`rtsp_transport;tcp|fflags;nobuffer|flags;low_delay`) are set in `eagleeye/__init__.py`.

## Control panel (calibration and test sessions)
`python -m eagleeye.panel` (from `pc/`) prints `open http://<PC LAN IP>:8080`. Open it on the desktop, a phone,
through remote desktop, or in the Quest browser (only while the EagleEye app is closed). Windows asks once to
allow Python through the firewall. Everything is buttons; no typing.

- **Camera**: only the selected camera is opened (Wyze allows one live view); Track people opens every placed one. The dot
  shows live / connecting / offline. Switching camera restarts the current step, except in Track people.
- **Steps**: Live (pick an object preset to see detections), Lens calibration, Pose calibration, Accuracy, Track people.
- The large status line is also shown in the headset while a step runs. During a Room scan it shows a guide card with the next
  thing to do and a bar per camera instead, and marks in the room (`quest/README.md`, "Setup guide"). Needs the Quest app
  built from this commit; an older app shows the text as before.
- Object presets are `PRESETS` in `eagleeye/steps.py`; edit the list there.
- Requests from outside the home network (non-private addresses) get 403.

### Calibration session runbook (per camera)
A new camera needs only a **Room scan** with one press of B on its lens (next section). The first two steps below are the
older way: the printed board and floor points. They still work, for example for a camera out of reach.
1. **Lens calibration.** Show the ChArUco board on a tablet (brightness ~50 %, 0.5-1 m from the camera) or a
   print (`python -m eagleeye.intrinsics --print-board board.png`). Hold it still ~1 s in a new spot: the PC
   beeps and the count goes up. Cover all 9 regions of the image, tilt it, go near the edges and corners. It
   calibrates by itself at 30 views covering all regions (or 45). `Calibrate now` works from 20 views.
   Status `saved, rms 0.65 px`; above 0.5 px it suggests more edge views.
2. **Pose calibration** (wearing the headset, EagleEye app running, anchor loaded). Press **A** with the
   controller tip on the floor. A press more than 0.25 m above the current floor is ignored. Then stand still
   at spots spread over the camera's view until the controller buzzes; move ~0.5 m+ between spots. It solves
   by itself from 10 points and saves if the reprojection error is 15 px or less (`Solve now` from 8). Each
   solve also writes the points to `pc/calib/<camera>_pairs.json` for checking offline.
   `Undo last spot`, `Clear floor` and `Restart` are on the page.
3. **Accuracy.** Pick the object preset; the headset draws its box. Press **B** with the tip at the object's
   base centre: status shows `err` and `jitter`. `Clear truth` resets it. Boxes are smoothed and held for 1 s when a
   detection drops out. A box labelled `(approx)` belongs to someone whose feet, or something whose whole outline,
   the camera hasn't seen yet: let it see them whole once and it remembers their size. On an object it can also mean
   that its distance is a guess for now. If a box stays wrong, pick the object again.

Calibration files are written to `pc/calib/<camera>.json`.

### Track people (several cameras)
Uses every camera that has a place in the map in use, all at once. Each person gets one box, `person 1`, `person 2`, however
many cameras see them. The camera buttons only choose whose picture is shown. A new camera needs one Room scan, nothing else.

| Status | Meaning |
|---|---|
| `living room 10 fps, 0.6 s late` | pictures handled per second, and how old a picture is when it arrives |
| `delay unknown: walk around in view for 10 s with the headset on` | that isn't known yet for a camera, so boxes trail behind walking people |
| `family room no picture` | placed, but no picture in the last 2 s; the others carry on |
| `doorbell not placed` | no place in this map yet: do a Room scan |
| `living room and family room disagree by 40 cm: scan the room again` | both see the same person in different places |

- **Delay between cameras:** each video arrives with its own delay. The PC finds the difference by itself, from about 10 s
  of one person walking where two cameras see them. Until then that person can show up twice.
- **Delay against real life:** someone wearing the headset walks around for about 10 s, alone in a camera's view. The PC
  compares their path with the headset's and saves the camera's delay in its calibration file, for good; it is measured again
  whenever the wearer walks in view. Boxes are then moved ahead to where people are now, by 0.6 s of walking at most, and
  glide in the headset (needs the Quest app built from this commit). The drawing on the video stays on the picture's moment,
  so it is behind the headset on purpose. After a sudden turn or stop a box is off for a moment.
- **Out of view:** a box stays for 1 s. Someone who comes back within 5 s, near where they were, keeps their number, unless
  two people could be meant. After that they get a free number.
- **Very close:** two people within about half a metre, each seen by a different camera, share one box until about 1 s after
  they part.
- **Someone new within 2 m of another person** is shown up to a second or so late, unless one camera sees both.
- **Limits:** people passing within about half a metre can swap numbers. Someone only a slow camera sees can be
  1-2 m off when they walk fast and keep turning, and is right again when they stand.
- Only the shown camera is checked for having been moved.
- The step holds the live view of every camera it uses: close other programs that show them.

`python -m eagleeye.several_sim [--check]` runs it in a simulated room; no camera, headset or graphics card needed.

### 3D view
Under the video the page shows the saved room in 3D: drag to turn, wheel or pinch to zoom, `From above`, `Reset view`.

- **Room**: the points of every saved walk of the map in use, with a 1 m floor grid.
- **Anchor**: three arrows as in the headset (red right, green up, blue forward).
- **Cameras**: a pyramid each, the selected one bright yellow. Cameras without a place in this map are listed under the view.
- **Headset**: a blue ball with its looking direction, a line down to the floor and its last 5 m; grey when it goes silent.
- **People and objects**: green boxes, in the Accuracy and Track people steps.

Once a Room scan has started, that step shows the scan instead. To try the view without the headset, run
`python test_scripts/replay_headset.py` next to the panel: it plays the newest saved walk.

### Room scan and self-correction
**Room scan** (press Y in the app to open it from Live or Accuracy, Y again to start, walk through the room, press Y again) places every camera in `cameras.json` and keeps the walkthrough in `%LOCALAPPDATA%\EagleEye\areas`: keypoints and positions, about 0.5 MB a photo, no
pictures. A later scan of the same place is added to it. A scan of a place it doesn't know starts a new map, and the
last scanned map is the one in use: scan the other place again to go back to it. If the scan ends with `open Live and
press A on the floor`, the headset's own floor height made no sense: do that, no new scan is needed. `python -m eagleeye.area import` adds older
scans that still have their photos.

**A new camera** also needs its lens measured. During the scan, hold the yellow ball at the controller's tip against the front
of the camera's lens and press **B**; the controller buzzes. Don't push the camera. The last press on a camera counts. Then
look at what the camera sees from a few places. A touch on a camera that already has a lens measures it again.

| Scan result | Meaning |
|---|---|
| `lens touched: 1` | the press was received |
| `placed (2.9 px), lens from this walk` | lens and position are saved; an old calibration is backed up first |
| `touch its lens and press B (1 of 2 done)` | how many cameras without a lens are touched. As a result: the walk alone can't tell zoom from distance: touch it in the next scan |
| `kept its lens: the walk does not show it clearly...` | the touch was not used, the camera is placed with the lens it had |
| `look from more places at what it sees and touch its lens again` | a B press was not used and this camera has no lens yet |
| `a B press was near no camera, or the walk shows too little...` | that press fits no camera and was not used |
| `its picture came too late: scan again` | the camera took longer to open than the scan |
| `no lens yet: do a Room scan or Lens calibration` | Live and Accuracy can't use this camera yet |

Without a touch a camera can still get its lens, but its position may be up to about 16 cm off.

After that, **Live** and **Accuracy** look after themselves:
- The selected camera is checked when it connects and once a minute. If it moved more than 3 cm or 0.5 degrees, it is
  placed again from the walkthrough, which takes up to a minute; the old calibration is backed up first.
- The app sends a photo now and then, and the PC corrects everything it draws if the headset's anchor has shifted.

| Message | Meaning |
|---|---|
| `camera moved 10 cm, turned 10°, fixed` | done, nothing to do |
| `camera position corrected by 4 cm, 1°` | first check of a camera placed some other way |
| `camera moved, can't find it: walk past it once` | the walkthrough doesn't show what it sees now: scan that spot |
| `camera isn't in the walkthrough: walk past it once` | same, for a camera that was never scanned |
| `camera can't recognise the room (dark or covered?)` | no change made; it keeps trying every 5 minutes |
| `headset photo not recognised: stand up and look across the room` | it saw a desk, a screen or something the walkthrough lacks; it tries again in 10 s |
| `headset was off by 31 cm, corrected` | done, nothing to do |

## Body model (sitting or partly hidden people)
People are placed with NLF, a 3D body model (Windows PC with CUDA). Download the weights (550 MB) to the repo root:

    curl -L -o ../nlf_l_multi_0.3.2.patch6.torchscript https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.patch6.torchscript
    sha256sum ../nlf_l_multi_0.3.2.patch6.torchscript   # 2f9e377817acdd47e35224aeb70299b3f53ab574e0829372a094920515352a65

The weights are for non-commercial research use only; never commit them. Without them the panel says so at start and
places people by their ankles or head, which is metres off for someone sitting with hidden feet.

With the body model a person's box fits their body (sitting, lying, arms out), along the house axes; other labels and
people without a body get a fixed size (`eagleeye/run.py`).

The Accuracy picture shows each person's joints (green: sure, orange: hidden, a guess) and their box. While the only
person in view wears the headset and stands still, the status line shows how far their placed head is from the headset;
0.10-0.15 m is good, much more means the camera or the anchor has shifted.

`python -m eagleeye.placement_sim [--camera living_room] [--check]` prints the placement errors for people and chairs in
a simulated room. It needs no camera, headset or weights; run it after changing anything about placement.

## Test scripts
Interactive/manual checks live in `pc/test_scripts/` (unit tests stay in `pc/tests/`).
- `python test_scripts/show_streams.py`: every camera in cameras.json in one window, tiles labeled by name.
- `python test_scripts/live_prompt.py [--camera doorbell] [--prompt "chair, person"]`: live video with YOLOE;
  type new comma-separated prompts in the terminal + Enter to switch on the fly. `q` in the window quits.
- `python test_scripts/body_check.py [--camera living_room]`: the body model on saved scan photos: how far a person
  moves when their legs are hidden, and the speed. Prints numbers only.
