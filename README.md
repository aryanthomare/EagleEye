# EagleEye

**See where people are in your home, through the walls.** Your security cameras spot them, a PC works out where they stand,
and a Meta Quest headset draws a box around each one, in the right place in the real room.

![What the headset shows: green boxes around two people on the other side of a hallway wall](docs/images/headset-view.png)

*Every picture here shows an invented room. The view above is a drawing of what the headset shows; the web page pictures
below come from the real program.*

> **Status:** a personal project, in progress. Tracking with one camera has been tried in a real room. Combining several
> cameras has only been tested in simulation so far.

## What it does

- **Follows people** who are standing, sitting or partly hidden. Each person gets one numbered box, even when several cameras
  see them.
- **Sets itself up from one walk.** Put on the headset, walk through the room and touch each new camera's lens. The PC works
  out where every camera is and which way it points.
- **Notices when a camera is moved.** The camera you have selected is checked once a minute and placed again if it was
  bumped. If the headset loses its bearings, that is corrected too.
- **Works without wearing the headset.** A web page shows the camera picture and the room in 3D.

![The 3D view: one person walks around the room while another sits on the sofa](docs/images/tracking.gif)

## How it works

```mermaid
flowchart LR
    A["Wyze cameras"] -->|video| B["PC<br>finds people and<br>their place on the floor"]
    B -->|positions| C["Quest headset<br>draws the boxes"]
    C -->|"where you are,<br>photos during setup"| B
    B --> D["Web page<br>control panel and 3D view"]
```

1. **Find:** an AI model spots people in each camera's picture, and a second one estimates their 3D pose.
2. **Place:** since the PC knows where each camera is, it can turn that into a spot on the floor.
3. **Combine:** what all cameras see is merged into one position per person, allowing for some videos arriving later than others.
4. **Show:** the headset draws the boxes in the real room, lined up with an anchor point saved in your home.

## What you need

| | |
|---|---|
| **Headset** | Meta Quest 3S with developer mode on |
| **PC** | Windows with an NVIDIA graphics card. Developed on an RTX 5080: three cameras run at about 10 pictures a second each with one person in view |
| **Cameras** | Wyze cameras. Their video comes in through a separate companion project, `wyze-cv`, which is not part of this repository |
| **Software** | Python 3.11 or newer, and Unity 6 to build the headset app |
| **Network** | PC and headset on the same home network |

## Setup

### 1. The PC

From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install -e "pc[wyze,scan]"
```

- Install the CUDA version of [PyTorch](https://pytorch.org/get-started/locally/) in the same environment, or the models will be
  far too slow.
- Download the body model (550 MB) as described under [Body model](pc/README.md#body-model-sitting-or-partly-hidden-people).
  Without it, people who sit or are partly hidden end up in the wrong place.
- Copy `pc/cameras.example.json` to `pc/cameras.json` and enter your cameras. The [PC guide](pc/README.md) lists the address format
  for each kind.

### 2. The headset app

Build it with Unity and install it over USB. The [headset guide](quest/README.md) goes through it step by step. Remember to enter
your PC's network address.

### 3. Start the control panel

```powershell
cd pc
..\.venv\Scripts\python -m eagleeye.panel
```

It prints an address. Open it in a browser on the PC or on a phone at home. If Windows asks, allow Python through the firewall.

### 4. Walk the room once

Pick a camera on the web page, put on the headset and open the app. A card tells you what to do next:

![Three guide cards in the headset: walk the room, touch the lens, done](docs/images/setup-guide.png)

1. The first time, **hold the left grip and X** for two seconds to place the anchor. Do this somewhere you can find again, such as
   just inside the front door.
2. Press **Y** to open the room scan, and **Y** again to start.
3. Walk around and look at what each camera sees, from a few places. The bars fill up as you go.
4. Hold the yellow ball at the controller's tip against each new camera's lens and press **B**.
5. Press **Y** to finish. Placing the cameras can take up to a minute.

To add a camera later, scan again and touch its lens.

## Everyday use

Start the control panel, pick a camera and press **Track people**. The boxes appear in the headset and in the 3D view.

<img src="docs/images/control-panel.jpg" width="620" alt="The control panel: camera and step buttons, the camera picture with two people marked, and the 3D view of the room">

- **Camera** buttons choose whose picture you see. All placed cameras keep tracking.
- **Step** buttons choose what the program does. *Track people* is for everyday use, *Room scan* for setup. The rest are for testing
  and fine-tuning.
- **3D view:** drag to turn, scroll or pinch to zoom.

## If something looks wrong

| You see | What to do |
|---|---|
| `not placed` next to a camera | It isn't in the room map yet: do a room scan |
| `no picture` or `offline` | Check the camera's power and Wi-Fi, and close other programs that show it |
| `delay unknown: walk around in view` | Do that for about 10 seconds with the headset on, alone in the picture. Boxes trail behind until then |
| One person shown twice | Let one person walk around alone for about 10 seconds where two cameras see them. The PC then learns how far apart the videos run |
| `disagree by 40 cm: scan the room again` | Two cameras put the same person in different places: do a new scan |
| `camera moved, can't find it` | Walk past the spot it now looks at with a new scan |
| The headset says a controller is not seen | Pick it up and press a button |

The [PC guide](pc/README.md) explains every message.

## Good to know

- **Accuracy:** in simulation, a walking person is placed to about 10 cm with two cameras. Real rooms add errors of their own.
- **Delay:** a camera's video arrives late. Walk around in its view for about 10 seconds with the headset on, and the PC learns by how
  much and moves the boxes ahead to make up for it. Someone who suddenly turns or stops is still shown in the wrong place for a moment.
- **Numbers, not names:** it doesn't recognise anyone. Someone who is gone for more than 5 seconds may come back with another number,
  and two people passing very close can swap numbers.
- **One room map at a time:** only cameras that belong to the map you scanned last are used.

## Privacy

- Pictures are analysed on your own PC. EagleEye doesn't upload them anywhere. The video itself still comes through Wyze's service for
  some camera models.
- Photos from a room scan are deleted when the scan is done, unless you ask to keep them. What stays is a map of points and positions.
- The control panel has no password. It only answers devices on your home network, but anyone on that network can open it.
- Please only use it in your own home, and tell the people who live there or visit.

## For developers

| Folder | What's inside |
|---|---|
| [`pc/`](pc/README.md) | Python: cameras, detection, tracking, control panel |
| [`quest/`](quest/README.md) | Unity app for the headset |
| [`docs/`](docs/) | [Measured results](docs/spikes.md) |

These checks need no camera, headset or graphics card:

```powershell
.venv\Scripts\pip install -e "pc[dev]"
cd pc
..\.venv\Scripts\python -m pytest -m "not slow"
..\.venv\Scripts\python -m eagleeye.placement_sim --check
..\.venv\Scripts\python -m eagleeye.several_sim --check
```

The body model's weights (NLF) are for non-commercial research only and are not included here.
