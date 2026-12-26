# Side-View Posture Checker

Flags forward-head posture in side-on photos. It uses MediaPipe's pretrained
Pose model to find body landmarks, then applies two angle rules that I wrote
and tuned myself. Built as a small end-to-end project: measurement, thresholds,
unit tests, and an honest evaluation.

The pose model is MediaPipe Pose (BlazePose). The posture rules, thresholds,
tests and evaluation are my own work. The first version of this repo was
MediaPipe's static-image example (kept in `notebooks/`).

## How it works
1. MediaPipe Pose finds body landmarks in the photo.
2. On the side of the body the camera sees best, two angles are measured
   from the vertical:
   - **Neck angle**: shoulder to ear (forward head)
   - **Trunk angle**: hip to shoulder (leaning or slouching)
3. A photo is labelled **poor** if neck > 22 deg or trunk > 20 deg, otherwise **good**.

`posture_geometry.py` holds the maths and `posture.py` runs the model.
They are separate so the angle logic can be unit tested without MediaPipe.

## Run it
Python 3.12 is recommended.

    python -m venv .venv && source .venv/bin/activate
    pip install --only-binary=:all: -r requirements.txt
    python test_geometry.py && python test_analyse.py     # no photos needed
    python posture.py                                      # reads ./images
    python evaluate.py                                     # compares with labels.csv
    python tune.py                                         # finds a threshold from your labels

Put your own side-on photos in `images/` (whole body or head to hips in frame,
phone level at chest height) and label them `good` or `poor` in `labels.csv`.
The photos used in development are not included, because they show my face.

## Results (development set)
- 15 photos of me (9 good, 6 poor), one room, two sessions, labelled by me.
- Neck angle: good photos 11.8-20.1 deg, poor photos 23.3-30.2 deg.
- Initial threshold (30 deg): 10/15 correct (67%), only 1 of 6 poor photos flagged.
- Tuned threshold (22 deg): 15/15 correct. This is optimistic, because the
  threshold was tuned on the same photos.
- Leave-one-out accuracy (each photo judged by a threshold chosen without it): 100%.
- The two closest photos are 20.1 deg (good) and 23.3 deg (poor), so the margin is small.

**Held-out test: not yet done.** The real test is photos taken on a different
day, in a different setting, ideally of other people who agreed to it.

![good example](examples/good_example.jpg) ![poor example](examples/poor_example.jpg)

## Limitations
- One person, one room, 15 photos. The result shows the method works on my
  photos, not that it generalises.
- The poor-posture photos are poses I set up on purpose, so they are likely
  more obvious than everyday slouching.
- The trunk rule (20 deg) has not been tested: all development photos are of
  standing posture with a near-vertical trunk.
- The "shoulder" point is MediaPipe's shoulder joint, not the base of the neck,
  so angles are comparable between photos but are not clinical values.
- Needs a side-on photo; the script warns when the view looks frontal.
- Head-down, chin-tucked postures are only partly captured by an ear-to-shoulder angle.
- Not a medical or ergonomic assessment tool.

## Possible next steps
Held-out evaluation, seated desk photos for the trunk rule, a nose-to-ear measure
for head-down postures, and a webcam mode with smoothing over frames.

## Credit
Pose landmarks from [MediaPipe](https://developers.google.com/mediapipe) (Apache 2.0).