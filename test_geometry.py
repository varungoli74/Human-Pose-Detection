import math
from posture_geometry import forward_angle, facing_direction, classify

def close(a, b, tol=0.01):
    return abs(a - b) < tol

# Ear directly above shoulder -> 0 degrees, facing either way
assert close(forward_angle((100, 200), (100, 100), +1), 0)
assert close(forward_angle((100, 200), (100, 100), -1), 0)

# Ear 100 px ahead and 100 px up -> 45 degrees forward (facing right)
assert close(forward_angle((100, 200), (200, 100), +1), 45)
# Same pose mirrored (facing left) must give the same angle
assert close(forward_angle((200, 200), (100, 100), -1), 45)

# Ear behind the shoulder -> negative
assert forward_angle((100, 200), (50, 100), +1) < 0

# Facing detection: nose to the right of the ear -> facing right
assert facing_direction(nose=(130, 90), ear=(100, 100)) == 1
assert facing_direction(nose=(70, 90), ear=(100, 100)) == -1

# Classification
assert classify(10, 5, 30, 20)[0] == "good"
assert classify(40, 5, 30, 20)[0] == "poor"
assert classify(10, 25, 30, 20)[0] == "poor"
label, why = classify(40, 25, 30, 20)
assert label == "poor" and len(why) == 2

print("All geometry tests passed")
