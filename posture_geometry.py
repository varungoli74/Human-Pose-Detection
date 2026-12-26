"""Pure geometry for posture checks. No MediaPipe here, so it is easy to test.

All points are (x, y) in PIXELS with the image convention: x grows to the
right, y grows DOWNWARDS.
"""
import math


def forward_angle(lower, upper, facing):
    """Angle (degrees) between the vertical and the line lower -> upper.

    lower, upper : (x, y) pixel points, e.g. shoulder (lower) and ear (upper)
    facing       : +1 if the person faces right in the image, -1 if left

    Positive = `upper` is AHEAD of `lower` (leaning/forward head).
    Negative = `upper` is BEHIND `lower`. 0 = directly above.
    """
    dx = (upper[0] - lower[0]) * facing   # forward distance
    dy = lower[1] - upper[1]              # upward distance (y is flipped)
    return math.degrees(math.atan2(dx, dy))


def facing_direction(nose, ear):
    """+1 if the person faces right in the image, -1 if left (nose is ahead of ear)."""
    return 1 if nose[0] >= ear[0] else -1


def classify(neck_deg, trunk_deg, neck_max, trunk_max):
    """Return ('good' | 'poor', [reasons])."""
    reasons = []
    if neck_deg > neck_max:
        reasons.append(f"head forward ({neck_deg:.0f} deg > {neck_max} deg)")
    if trunk_deg > trunk_max:
        reasons.append(f"trunk leaning ({trunk_deg:.0f} deg > {trunk_max} deg)")
    return ("poor" if reasons else "good"), reasons
