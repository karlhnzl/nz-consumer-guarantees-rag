"""Prompt construction and Ollama connection errors."""
import unittest
from unittest.mock import patch
from urllib.error import URLError

from rag import Chunk, ask_ollama, build_messages


class ModelClientTests(unittest.TestCase):
    def test_prompt_contains_the_question_and_source_page(self):
        messages = build_messages('What remedy?', [], [Chunk(9, 'Some statutory text')])
        self.assertIn('[PDF page 9]', messages[-1]['content'])
        self.assertIn('What remedy?', messages[-1]['content'])

    @patch('rag.urlopen', side_effect=URLError('offline'))
    def test_connection_failure_explains_how_to_recover(self, _):
        with self.assertRaisesRegex(RuntimeError, 'Start Ollama'):
            ask_ollama('http://localhost:11434', 'model', [])


if __name__ == '__main__':
    unittest.main()
