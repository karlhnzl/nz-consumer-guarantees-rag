"""Citation validation and the model's single retry."""
import unittest
from unittest.mock import patch

from rag import Chunk, check_citations, generate_cited_answer, source_only_overview


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.sources = [Chunk(11, 'Statutory text', '7', 'Quality', '1')]

    def test_checks_that_citations_and_sections_were_retrieved(self):
        self.assertEqual(check_citations('Section 7 applies [PDF page 11].', self.sources), [])
        invalid_answers = [
            'No citation',
            'Wrong page [PDF page 99]',
            'Malformed [PDF page 11, 12]',
            'Wrong section 29 [PDF page 11]',
        ]
        for answer in invalid_answers:
            with self.subTest(answer=answer):
                self.assertTrue(check_citations(answer, self.sources))

    @patch('rag.ask_ollama', side_effect=['No citation.', 'Section 7 applies [PDF page 11].'])
    def test_retries_an_uncited_answer_once(self, ask):
        answer, warnings, retried = generate_cited_answer(
            'Question?', [], self.sources, 'http://localhost', 'model'
        )
        self.assertEqual(answer, 'Section 7 applies [PDF page 11].')
        self.assertEqual(warnings, [])
        self.assertTrue(retried)
        self.assertEqual(ask.call_count, 2)
        self.assertIn('[PDF page N]', ask.call_args.args[2][-1]['content'])

    @patch('rag.ask_ollama', side_effect=['No citation.', 'Wrong [PDF page 99].'])
    def test_failed_retry_returns_source_labels_without_an_uncited_answer(self, _):
        answer, warnings, retried = generate_cited_answer(
            'Question?', [], self.sources, 'http://localhost', 'model'
        )
        self.assertIsNone(answer)
        self.assertTrue(warnings)
        self.assertTrue(retried)

        fallback = source_only_overview(self.sources)
        self.assertIn('may not answer your question', fallback)
        self.assertIn('section 7 [PDF page 11]', fallback)
        self.assertEqual(check_citations(fallback, self.sources), [])

    @patch('rag.ask_ollama', return_value='Section 7 applies [PDF page 11].')
    def test_valid_first_answer_does_not_retry(self, ask):
        _, warnings, retried = generate_cited_answer(
            'Question?', [], self.sources, 'http://localhost', 'model'
        )
        self.assertEqual(warnings, [])
        self.assertFalse(retried)
        self.assertEqual(ask.call_count, 1)


if __name__ == '__main__':
    unittest.main()
