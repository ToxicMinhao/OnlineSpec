"""Input-only reserve selection must preserve the original stream and panel."""

import unittest

from experiments.ciod_full_curve.prepare import choose_reserve
from experiments.ciod_recipe_search.prepare import MATCH_FIELDS


def row(index, text=None, pool='train', **extra):
    return {
        'source_identity': {'raw_index': index}, 'pool': pool,
        'raw_input': text or f'prompt {index}',
        **{key: f'{key}-{index}' for key in MATCH_FIELDS}, **extra,
    }


class ReserveTests(unittest.TestCase):
    def test_order_exclusions_and_deduplication(self):
        retained = [row(1)]
        prepared = [row(6), row(4, text=' PANEL '), row(2), row(1),
                    row(3, exclusion='prompt_exceeds_native_input_limit'),
                    row(5, text='PROMPT 2'), row(7, pool='evaluation')]
        selected = choose_reserve(prepared, retained, [{'prompt': 'prompt 1'}],
                                  [{'prompt': 'panel'}], count=2)
        self.assertEqual([item['source_identity']['raw_index'] for item in selected], [2, 6])
        self.assertEqual(len(prepared), 7)

    def test_token_or_normalized_duplicate_is_excluded(self):
        original = row(1)
        duplicate = row(2, prompt_ids_sha256=original['prompt_ids_sha256'])
        normalized = row(3, normalized_raw_sha256=original['normalized_raw_sha256'])
        selected = choose_reserve([duplicate, normalized, row(4)], [original], [], [], count=1)
        self.assertEqual(selected[0]['source_identity']['raw_index'], 4)

    def test_exhaustion_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'cannot supply'):
            choose_reserve([], [], [], [], count=1)


if __name__ == '__main__':
    unittest.main()
