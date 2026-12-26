"""Tests analyse() with fake landmarks, so no MediaPipe or photos are needed."""
from types import SimpleNamespace as NS
from posture import analyse

W, H = 1000, 1000

def make(points):
    """points: {index: (x_px, y_px)} -> object shaped like MediaPipe landmarks."""
    lms = [NS(x=0.5, y=0.5, visibility=0.1) for _ in range(33)]
    for i, (x, y) in points.items():
        lms[i] = NS(x=x / W, y=y / H, visibility=0.99)
    return NS(landmark=lms)

# Person facing RIGHT, ear above shoulder above hip (upright). Left side visible.
upright = make({0: (520, 190), 7: (500, 200), 11: (500, 400), 23: (500, 700),
                12: (505, 400)})
r = analyse(upright, W, H)
assert r["label"] == "good", r
assert abs(r["neck_deg"]) < 1 and abs(r["trunk_deg"]) < 1

# Head pushed forward: ear 150 px ahead of shoulder
head_fwd = make({0: (700, 190), 7: (650, 200), 11: (500, 400), 23: (500, 700),
                 12: (505, 400)})
r = analyse(head_fwd, W, H)
assert r["label"] == "poor" and r["neck_deg"] > 30, r

# Slouched: shoulders 150 px ahead of hips
slouch = make({0: (720, 250), 7: (700, 260), 11: (650, 400), 23: (500, 700),
               12: (655, 400)})
r = analyse(slouch, W, H)
assert r["label"] == "poor" and r["trunk_deg"] > 20, r

# Same upright pose mirrored (facing LEFT) must also be "good"
mirror = make({0: (480, 190), 7: (500, 200), 11: (500, 400), 23: (500, 700),
               12: (495, 400)})
assert analyse(mirror, W, H)["label"] == "good"

print("analyse() tests passed")
