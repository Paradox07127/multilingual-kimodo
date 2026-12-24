"""usage: joints.py MOTIONS_DIR...     (from motions.py with sentences.json)
Did the body do what the sentence says? Measured on the joints, with no model in between: per language and check, how many motions pass.
Positions are in metres, Y up, 30 frames a second."""
import json
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

OTHER = {'Left': 'Right', 'Right': 'Left'}


class Body:
    """One motion [frames, 30, 3], the person's left and front taken from its hip joints."""

    def __init__(self, joints, at):
        self.at = lambda name: joints[:, at[name]]
        flat = np.array([1, 0, 1])
        left = (self.at('LeftLeg') - self.at('RightLeg')) * flat
        self.left = left / np.linalg.norm(left, axis=1, keepdims=True)
        self.front = np.cross(self.left, [0, 1, 0])
        self.soles = {s: np.stack([self.at(f'{s}{p}')[:, 1] for p in ('Foot', 'ToeBase')], 1) for s in OTHER}
        self.ground = np.percentile(np.minimum(self.soles['Left'].min(1), self.soles['Right'].min(1)), 5)
        self.path = (self.at('Hips')[-1] - self.at('Hips')[0]) * flat

    def jumps(self):
        """How many times both feet are 8 cm off the ground for 3 frames or more."""
        off = np.minimum(self.soles['Left'].min(1), self.soles['Right'].min(1)) - self.ground >= .08
        return sum(on and len(list(frames)) >= 3 for on, frames in groupby(off))

    def raised(self, side):
        """The frames with the hand 10 cm above its shoulder."""
        return self.at(f'{side}Hand')[:, 1] > self.at(f'{side}Arm')[:, 1] + .10

    def waves(self, side):
        """The hand is up for half a second and goes back and forth, the other one down."""
        up = self.raised(side)
        if up.sum() < 15 or (self.at(f'{OTHER[side]}Hand')[up, 1] < self.at(f'{OTHER[side]}Arm')[up, 1]).mean() < .8:
            return False
        steps = np.diff(self.at(f'{side}Hand')[up] @ self.left[0])
        return np.count_nonzero(np.diff(np.sign(steps[np.abs(steps) > 1e-3]))) >= 2

    def reaches(self, hand):
        """How near HAND comes to the other shoulder."""
        return np.linalg.norm(self.at(f'{hand}Hand') - self.at(f'{OTHER[hand]}Arm'), axis=1).min()

    def goes_up(self, side):
        """The first frame of the first 3 with the hand raised; None: never."""
        start = 0
        for on, frames in groupby(self.raised(side)):
            n = len(list(frames))
            if on and n >= 3:
                return start
            start += n
        return None


def turned_left(b):
    end = b.front[-10:].mean(0)
    return np.degrees(np.arctan2(end @ b.left[0], end @ b.front[0])) >= 45


def crouches(b):
    return b.at('Hips')[:, 1].min() <= .72 and np.linalg.norm(b.path) < .6 and not b.jumps()  # hips stand at 0.96 to 0.99


def arms_up(b):
    return np.count_nonzero(np.minimum(b.at('LeftHand')[:, 1], b.at('RightHand')[:, 1]) > b.at('Head')[:, 1]) >= 15


def touches(hand):
    return lambda b: b.reaches(hand) <= .22 and b.reaches(hand) + .05 < b.reaches(OTHER[hand])


def first(side):
    def check(b):
        a, z = b.goes_up(side), b.goes_up(OTHER[side])
        return a is not None and z is not None and a + 3 <= z
    return check


CHECKS = {
    'walk_forward': lambda b: b.path @ b.front[0] >= .8, 'walk_backward': lambda b: b.path @ b.front[0] <= -.5, 'turn_left': turned_left,
    'jump': lambda b: b.jumps() > 0, 'crouch': crouches, 'arms_up': arms_up, 'wave_right_hand': lambda b: b.waves('Right'),
    'kick_right': lambda b: bool(np.any((b.soles['Right'].max(1) - b.ground >= .35) & (b.soles['Left'].max(1) - b.ground <= .12))),
    'only_left_waves': lambda b: b.waves('Left') and not b.waves('Right'), 'only_right_waves': lambda b: b.waves('Right') and not b.waves('Left'),
    'right_hand_on_left_shoulder': touches('Right'), 'left_hand_on_right_shoulder': touches('Left'),
    'jumps_once': lambda b: b.jumps() == 1, 'jumps_twice': lambda b: b.jumps() == 2,
    'left_arm_first': first('Left'), 'right_arm_first': first('Right')}


def score(folder):
    """{language: {group: {check: [passed, of]}}}"""
    meta = json.loads(Path(folder, 'meta.json').read_text(encoding='utf-8'))
    at = {name: i for i, name in enumerate(meta['names'])}
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    with np.load(Path(folder, 'joints.npz')) as z:
        for key in z.files:
            lang = key.split('-')[0]
            for row, motion in zip(meta['rows'][lang], z[key], strict=True):
                cell = out[lang][row['group']][row['check']]
                cell[0] += bool(CHECKS[row['check']](Body(motion, at)))
                cell[1] += 1
    return meta, out


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        meta, result = score(folder)
        print(f"{folder}: {meta['model']}, {meta['steps']} steps, text encoder {meta['text_encoder']}")
        for lang, groups in result.items():
            for group, checks in groups.items():
                passed, of = map(sum, zip(*checks.values()))
                print(f'  {lang} {group}: {passed}/{of}  ', ', '.join(f'{c} {a}/{b}' for c, (a, b) in checks.items()))
