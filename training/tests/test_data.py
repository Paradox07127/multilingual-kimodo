import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402

OFFICIAL = {'train': ['000001'], 'val': ['000002'], 'test': ['000003']}


def seed(name, text, source=None):
    return {'filename': name, 'propagated_from_filename': source, 'overview_description': text, 'events': []}


class SplitTest(unittest.TestCase):
    def split(self, humanml=(), timelines=(), held=()):
        return {r['text']: r['split'] for r in data.split(dict(humanml), list(timelines), OFFICIAL, set(held))}

    def test_a_test_sentence_keeps_its_mirror_and_its_reworded_subject_out_of_training(self):
        got = self.split({'000001': ['A man lifts his left hand.', 'someone sits down slowly', 'a person hops on the spot', 'the dancer turns anti-clockwise'],
                          '000003': ['a man lifts the right hand', 'The person sits down slowly.', 'a person turns clockwise']})
        self.assertEqual(got, {'a person hops on the spot': 'train', 'a man lifts the right hand': 'test', 'The person sits down slowly.': 'test', 'a person turns clockwise': 'test'})

    def test_mirrored_clips_follow_their_original(self):
        self.assertEqual(self.split({'M000003': ['a person claps twice']}), {'a person claps twice': 'test'})

    def test_held_out_prompts_and_their_mirrors_are_not_trained_on(self):
        got = self.split({'000001': ['A person waves with the right hand.', 'a person bows'], '000002': ['a person waves with the left hand']},
                         held=['Waves with the left hand'])
        self.assertEqual(got, {'a person bows': 'train'})

    def test_propagated_annotations_stay_in_one_split(self):
        rows = [seed(f'clip{i}__A001', f'a person performs move number {i}') for i in range(100)]
        rows += [seed(f'copy{i}__A002', f'a person copies move number {i}', f'clip{i}__A001') for i in range(100)]
        got = self.split(timelines=rows)
        self.assertEqual(set(got.values()), {'train', 'dev', 'test'})
        for i in range(100):
            self.assertEqual(got[f'a person performs move number {i}'], got[f'a person copies move number {i}'])


if __name__ == '__main__':
    unittest.main()
