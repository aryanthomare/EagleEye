# Measured results

Numbers from an RTX 5080 (16 GB), a Quest 3S and one real room, plus simulations that need no hardware. Truth for a position
is a press with the headset's controller unless it says otherwise.

## Basics
- **Detector speed** (synthetic 1440x1920 frame, 2 prompts): yoloe-26s 58 fps, yoloe-26m 51 fps. On live video it keeps up with the camera.
- **Headset link:** the PC receives 24 head positions a second over Wi-Fi, worst gap 0.06 s.

## Depth model for hidden floor contact (rejected)
Question: can a monocular depth model place an object whose floor contact is hidden or cut off?
Depth Anything V2 Metric Indoor on the straightened frame, rescaled every frame against the room map's points,
compared live in the Accuracy step with the floor-contact position. Truth = B press on the chair's base.
- Floor contact, chair fully visible: err 0.15 m (target < 0.30)
- Depth, one scale for the whole frame: err 1.0-1.2 m
- Depth, scale from map points around the object: err 0.5-0.75 m
- Speed on the RTX 5080: Base 73 ms/frame, Large 237 ms/frame
- Result: both miss the 0.30 m target, so the panel no longer has it.

## Partly hidden people and objects

**Simulation** (`python -m eagleeye.placement_sim --check`), error in metres at 2 / 3 / 4 m; 90% of the frames are better
than the last column:

| Case | Before, median | After, median | After, 90% |
|---|---|---|---|
| Standing, all visible | 0.19 / 0.28 / 0.37 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Standing, feet hidden | 0.20 / 0.30 / 0.41 | 0.02 / 0.03 / 0.04 | 0.06 / 0.09 / 0.12 |
| Sitting, feet hidden, seen standing first | 1.53 / 1.60 / 2.18 | 0.02 / 0.03 / 0.04 | 0.06 / 0.09 / 0.12 |
| Sitting, feet never seen | 4.10 / 4.45 / 5.05 | 0.07 / 0.10 / 0.13 | 0.09 / 0.14 / 0.19 |
| Sitting behind a table, hips hidden | 1.53 / 2.26 / 2.73 | 0.10 / 0.15 / 0.20 | 0.36 / 0.54 / 0.72 |
| Sitting with feet up | 0.35 / 1.26 / 1.27 | 0.01 / 0.01 / 0.02 | 0.02 / 0.03 / 0.03 |
| Chair, all visible | 0.26 / 0.16 / 0.15 | 0.26 / 0.20 / 0.14 | 0.26 / 0.22 / 0.14 |
| Chair cut off by the image, seen whole first | 0.35 / 0.35 / 0.35 | 0.03 / 0.08 / 0.21 | 0.07 / 0.10 / 0.24 |
| Chair behind something, seen whole first | 0.89 / 1.28 / 1.68 | 0.03 / 0.03 / 0.02 | 0.03 / 0.04 / 0.02 |
| Chair turning | 0.12 / 0.12 / 0.11 | 0.12 / 0.13 / 0.12 | 0.15 / 0.17 / 0.15 |
| Chair cut off, never seen whole | 0.35 / 0.35 / 0.35 | 0.35 / 0.35 / 0.35 | 0.35 / 0.35 / 0.35 |
| Chair hidden bit by bit over 5 s | not measured | 0.01 / 0.11 / 0.10 | 0.02 / 0.12 / 0.11 |
| Chair pushed 0.5 m while hidden | not measured | 0.09 / 0.15 / 0.18 | 0.12 / 0.20 / 0.23 |
| Chair half covered from the side, then uncovered | not measured | 0.29 / 0.21 / 0.15 | 0.29 / 0.23 / 0.17 |
| Deep chair turning | not measured | 0.16 / 0.19 / 0.18 | 0.27 / 0.23 / 0.21 |

These are optimistic for people: the simulated body model only has the distance errors measured on the photos below, and
its body shape is otherwise perfect. Sitting behind a table is the weak spot: 1 frame in 10 is more
than 0.7 m off at 4 m. Before, one person could also get up to 4 boxes at once; now it is always 1.

**Real models on four saved photos of a room** (`python test_scripts/body_check.py`, one person standing 1.9-2.6 m away):
- Legs hidden by a grey block: below the knees moves the person 0.01-0.06 m, below the hips 0.02-0.05 m, below the
  chest 0.18-0.33 m.
- The feet were used in two photos, both with a size correction of about 1.06. In the other two the ankles are below the
  image.
- Accuracy step with the detector and body model: 11.3 fps on the RTX 5080 (detector 24 ms, body model 47 ms).

**Against the headset's own position** (the same four photos; first headset frame 0.2-0.9 s after each photo, the head's
centre taken as 10 cm behind the headset camera; one person, standing 2.1-2.6 m away): the model's head is 0.16, 0.08,
0.12 and 0.07 m off along the floor. The two best are those with the feet in view.

**Not tested:** sitting, partly hidden or moving people against a measured position.

## Self-correcting camera and headset
Four walkthroughs of one room (614 photos) as the map.

- **Camera that really moved** (about 10 degrees): noticed on the second look and placed within
  3.5 cm / 0.44 degrees of each of three earlier results, which differ from each other by up to 4.1 cm / 0.47 degrees.
  With only the 150 nearest photos it was 5.5 cm / 0.58 degrees from one of them, so all photos are used.
- **Untouched camera:** 16 pictures, 12 of them with a third covered: at most 1.2 cm / 0.15 degrees. Never "moved".
- **Headset with a 30 cm / 5 degree anchor shift:** corrected to 0.4 cm / 0.15 degrees in both pairs of scans. Of 261
  photos 83 were not found and 1 was more than 5 cm off; it was not used.
- **Live, camera only:** the camera had been turned back by 9 degrees since its last calibration. The panel noticed and
  fixed it by itself. Video stayed at 15 fps, and two corrections in a row agreed within 3 mm.
- **Quality check changed:** good placements read 3.3-4.2 px whatever their quality, so the 4 px limit refused some by
  chance. Up to 5 px now passes when at least 150 points agree and the position varies by 3 cm or less.

- **Live, by day, against a walkthrough made in the evening:** the camera was moved by hand four times and found again
  each time, the largest move 57 cm / 32 degrees (3.2-4.2 px, stable within 1 cm; one was over the old 4 px limit).
- **Live headset:** recognised photos put the anchor 2-5 cm from the map, so no correction was made. Only 5 of the first
  14 photos were recognised: dark pictures, and things moved since the walkthrough. Head 0.05-0.27 m from the headset.

**Not tested yet:** a live correction of a really shifted anchor, 5 minutes of walking around without a false message.

## Lens from the walkthrough, without the printed board
One lens (focal length, centre, one bend term) solved together with the camera's position from walkthrough points. The
start was a generic lens 20 % too short (or 27 % too long: same result). Truth for the camera's position: its lens as seen
in 10 walkthrough photos, triangulated to under 1 cm. Floor errors are over the picture, under 4 m, against the lens
solved with that true position held fixed, so they compare the lenses and are not a full accuracy test.

| Lens | Focal length | Camera position off | Floor, median / 90 % |
|---|---|---|---|
| Printed board (in use) | 1264 | 9-12 cm | 2-4 / 4-6 cm |
| 4 walks, 3 camera aims together | 1218 | 5 cm | - |
| 1 walk, 1 aim | 1193-1239 | 5-13 cm (25 cm from another start) | 1-3 / 3-14 cm |
| 1 walk, camera touched to within 1 cm (simulated) | 1225-1241 | 1 cm | 1-2 / 1-4 cm |

- **The board lens is about 3 % too long.** It puts the camera 11 cm behind where the photos show it.
- With the true position known, all four pairs of picture and map agree on 1229-1230.
- More bend terms make a single walk worse (up to 2 m off): use one.
- One camera and one room only; the 1 cm touch is simulated.

**The finished code on the same walks** (each walk alone, both generic lenses, floor
errors as above, under 4 m):

| | Accepted | Focal length | Camera position off | Floor, median / 90 % |
|---|---|---|---|---|
| Touch 1 cm off, 20 tries each | 160 of 160 | within 0.8 % of 1230 | 1 cm | 0.5-1.7 / 1.0-3.6 cm |
| No touch, three good walks | 29 of 30 | 1-4 % short | 6-16 cm | 1.6-4.4 / 2.9-9.5 cm |
| No touch, the bad walk | 0 of 10 | 4-9 % short | 30-37 cm | not used |

- The bad walk's answer changes in only a quarter of the re-solves. Five of them missed it up to 1 time in 4, twenty at most
  3 times in 1000.
- Without a touch the camera can be 16 cm off and hold perfectly still. More re-solves don't show that; a touch fixes it.
- **Which touch to believe:** on 45 walks, most of them shortened, a right touch kept at least 89 % of the points that fit
  without it; one 1-2 m off kept at most 74 % and was never used. One 30 cm off was used in 32 of 360 tries, 50 cm in 4.
  On the camera with its board lens: 30 cm 6 of 288, 40 cm none.
- **Short walks:** the first third of one walk put the camera 0.67 m off, the last third of another 2.2 m. With a touch
  their focal length is within 0.5 % and 1.7 %; the second is at the limit of what is accepted (11 of 20 tries).

**Not tested yet:** a real touch, and any other camera.

## People across several cameras (simulated, and speed)
**Simulated** (`python -m eagleeye.several_sim`): one person walking at 1.5 m/s, 5 pictures/s per camera, delays 0.5-1.0 s, 10 runs.

| Case | Error, median / 95 % | Shown twice | Number changed |
|---|---|---|---|
| one camera | 0.10 / 0.23 m | - | - |
| two cameras | 0.10 / 0.22 m | 0 % | 0 % |
| three cameras | 0.08 / 0.19 m | 0 % | 0 % |
| quicker camera loses them for 3 s, twice | 0.16 / 1.14 m | 0 % | 0 % |
| seen only by a camera 1 s later than the other | 1.06 / 1.95 m | 0 % | 0 % |
| seen only by a camera 1.5 s later | 1.72 / 2.66 m | 0 % | 0 % |
| delays not known at the start, after 20 s | 0.09 / 0.22 m | 0 % | 0 % |

- Two people 1 m apart are never merged, also when each is seen by a different camera. If those two were too close to tell
  apart before (0.4 m), they share a box until about 1 s after they part.
- A walker only a slow camera sees is far off, because the walker in these runs turns all the time and the picture is old.
  Someone standing or walking straight is not. A box is carried ahead 0.6 s at most; a full second made this worse.
- With 0.5 s more delay even a perfect observer would be 0.26 m off, because a turn can't be foreseen. The target for the
  case where the quicker camera loses them is 0.17 m over the whole run, not 0.12.
- The delay between two cameras is found after about 10 s of walking, to 0.05 s in these runs. In 300 other walks it was never
  more than 0.16 s off; 5 % of the 12 s walks gave no answer yet. Two different people or one straight walk gave none.
- In 1 of 10 runs of two people walking side by side, or crossing, one of them got a new number.

**Speed** (2026-12-26): the whole panel with the real models on a saved 1080p picture, pictures/s per camera. Before, the
cameras took turns; now the models take the newest picture of every camera together, which takes hardly longer than one:

| People in every picture | 1 camera, before / now | 2 cameras | 3 cameras |
|---|---|---|---|
| 0 | 46 / 44 | 25 / 47 | 16 / 40 |
| 1 | 13.9 / 12.8 | 7.0 / 11.9 | 4.8 / 10.4 |
| 2 | 10.5 / 11.7 | 5.3 / 10.6 | 3.7 / 9.1 |

- The numbers vary by 10-20 % from run to run; one camera is as fast as before. GPU memory up to 3.5 GB.
- Same answers: on four saved photos the person is within 0.6 mm of where they were. Cameras with different picture sizes: up
  to 8 mm for someone 3.3 m away.
- The first picture with a new number of people used to freeze everything for 1-5 s, twice (the body model was optimized
  anew). Without that optimizer it is as fast and takes 0.1-0.2 s.
- What more pictures bring, simulated, 80 runs: two people crossing got a new number in 22 runs at 4 pictures/s, 4 at 5 and
  1 at 10. Positions get hardly better (median 0.09 m at both 4 and 10).
- Simulated at 4 pictures/s the results are the same as at 5. At 3 the median holds, but the worst 5 % grow (two cameras: 0.22 to 0.69 m).

**PENDING:**
- A live minute with a real camera.
- Two placed cameras with overlapping views: one box, same number, delay found within 20 s of walking.

## Showing people where they are now (2026-12-26, simulated)
**Finding a camera's delay:** the wearer's path from the headset is compared with the path the camera sees. In 240 simulated
walks with 0.3-1.4 s it was always found, usually after 9-10 s (longest 28 s), at most 0.1 s off. In 300 runs where the camera
saw someone else, never. Answers go up to 3 s.

**Moving boxes ahead:** one person walks between spots in a 3 x 3 m room and sometimes stands; one camera, 10 pictures/s, 0.12 s
for models and sending. Median distance from the box to where the person is by then (`several_sim`, 10 runs at 0.5 s; 20 at 1 s):

| Video late by | | Walking | Just stopped | Standing |
|---|---|---|---|---|
| 0.5 s | before | 0.69 m | 0.13 m | 0.08 m |
| 0.5 s | now | 0.37 m | 0.21 m | 0.08 m |
| 1.0 s | before | 1.07 m | 0.25 m | 0.09 m |
| 1.0 s | now | 0.84 m | 0.25 m | 0.08 m |

- The worst 5 % of a walker's errors hardly change (0.96 to 0.92 m at 0.5 s): they are turns.
- With the speed known exactly, a walker would be 0.19 m off at 0.5 s.
- Carrying boxes ahead at the plain speed made people who stand shake (0.15 m); a doubtful speed therefore counts for less.
- Weighing the doubt along and across the camera's view separately was no better (walking 0.38 m, just stopped 0.24 m).
- The app's gliding compiles; it has not been seen in the headset.

**PENDING:**
- The delay of each real camera, measured twice, and how much it changes when the video reconnects. At about 1 s or more, getting
  the video sooner helps more than any of this.
- Someone else walking, seen through the headset: is the box nearer to them than before, does it glide, does it stop with them?
