"""PDF cleanup and source-page preservation."""
import sys
import types
import unittest
from unittest.mock import patch

from rag import Chunk, add_continuations, clean_page, extract_chunks


class PdfExtractionTests(unittest.TestCase):
    def test_cleanup_joins_broken_words_without_removing_normal_hyphens(self):
        page = 'Version as at\n24 January 2026\ninconsist‐\nent and well-\nknown\n12'
        self.assertEqual(clean_page(page), 'inconsistent and well-\nknown')

    def test_section_and_page_are_preserved_across_page_breaks(self):
        pages = [
            'contents', 'contents', 'contents',
            '1 Short Title and commencement\nFirst section.\n1A Purpose\nPurpose text.',
            'Purpose continued.\n2 Interpretation\nDefinition here.',
        ]
        fake_pages = [types.SimpleNamespace(extract_text=lambda text=text: text) for text in pages]
        fake_reader = types.SimpleNamespace(PdfReader=lambda _: types.SimpleNamespace(pages=fake_pages))

        with patch.dict(sys.modules, {'pypdf': fake_reader}):
            chunks = extract_chunks('unused.pdf')

        self.assertEqual(
            [(chunk.section, chunk.page) for chunk in chunks],
            [('1', 4), ('1A', 4), ('1A', 5), ('2', 5)],
        )
        self.assertIn('Purpose continued', chunks[2].text)

    def test_continuations_do_not_mix_subsections(self):
        first = Chunk(17, 'first part', '19', 'Remedy', '1')
        continuation = Chunk(18, 'continued', '19', 'Remedy', '1')
        different = Chunk(18, 'next rule', '19', 'Remedy', '2')

        self.assertEqual(
            add_continuations([first], [first, continuation, different]),
            [first, continuation],
        )


if __name__ == '__main__':
    unittest.main()
