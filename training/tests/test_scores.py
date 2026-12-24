import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joints import CHECKS, Body  # noqa: E402
from recognise import hits, interval  # noqa: E402

STANDING = {'Hips': (0, .97, 0), 'Head': (0, 1.6, 0), 'LeftLeg': (.1, .9, 0), 'RightLeg': (-.1, .9, 0), 'LeftArm': (.2, 1.4, 0), 'RightArm': (-.2, 1.4, 0),
            'LeftHand': (.25, .85, 0), 'RightHand': (-.25, .85, 0), 'LeftFoot': (.1, .08, 0), 'RightFoot': (-.1, .08, 0), 'LeftToeBase': (.1, .02, .12), 'RightToeBase': (-.1, .02, .12)}
AT = {name: i for i, name in enumerate(STANDING)}
T = np.arange(120) / 30


def passes(**moves):
    """The checks that a standing body passes when MOVES, functions of the frames' times -> offsets [120, 3], are added to it."""
    joints = np.tile(np.array(list(STANDING.values()), 'f4'), (120, 1, 1))
    for name, offset in moves.items():
        for joint in AT if name == 'everything' else [name]:
            joints[:, AT[joint]] += offset
    return {name for name, check in CHECKS.items() if check(Body(joints, AT))}


def along(x=0, y=0, z=0):
    return np.stack(np.broadcast_arrays(np.asarray(x, 'f4'), y, z, T)[:3], 1)


class JointsTest(unittest.TestCase):
    def test_each_check_passes_its_own_act_and_not_the_mirror_or_the_other_order(self):
        lift = lambda start: np.clip((T - start) * 2, 0, .8)
        wave = lift(0), .1 * np.sin(T * 12)
        hops = lambda n: along(y=sum(.2 * ((T > .5 + i) & (T < .8 + i)) for i in range(n)))
        self.assertEqual(passes(), set())
        self.assertEqual(passes(everything=along(z=T * .5)), {'walk_forward'})
        self.assertEqual(passes(everything=along(z=-T * .5)), {'walk_backward'})
        self.assertEqual(passes(RightHand=along(wave[1], wave[0])), {'wave_right_hand', 'only_right_waves'})
        self.assertEqual(passes(LeftHand=along(wave[1], wave[0])), {'only_left_waves'})
        self.assertEqual(passes(everything=hops(1)), {'jump', 'jumps_once'})
        self.assertEqual(passes(everything=hops(2)), {'jump', 'jumps_twice'})
        self.assertEqual(passes(LeftHand=along(y=lift(0)), RightHand=along(y=lift(2))), {'left_arm_first', 'arms_up'})
        self.assertEqual(passes(LeftHand=along(y=lift(2)), RightHand=along(y=lift(0))), {'right_arm_first', 'arms_up'})
        self.assertEqual(passes(RightHand=along(.45 * (T > 1), .5 * (T > 1))), {'right_hand_on_left_shoulder'})
        self.assertEqual(passes(Hips=along(y=-.3 * (T > 1))), {'crouch'})


class RecognitionTest(unittest.TestCase):
    def test_a_motion_counts_only_when_its_own_sentence_is_nearest(self):
        texts = np.eye(4)
        self.assertEqual(hits(texts[[0, 1, 3, 2]], texts).tolist(), [True, True, False, False])

    def test_sentences_of_one_group_are_drawn_together(self):
        values = np.repeat([0., 1.], 50)
        mean, low, high = interval(values, np.repeat([0, 1], 50))
        self.assertEqual((mean, low, high), (50., 0., 100.))  # two groups: a draw is all of one, all of the other or both
        mean, low, high = interval(values, np.arange(100))
        self.assertTrue(38 < low < 45 and 55 < high < 62, (low, high))


if __name__ == '__main__':
    unittest.main()
