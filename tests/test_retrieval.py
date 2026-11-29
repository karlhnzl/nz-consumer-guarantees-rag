"""Keyword and hybrid search behaviour."""
import unittest

from rag import Chunk, hybrid_retrieve, retrieve


class SearchTests(unittest.TestCase):
    def test_keyword_search_finds_relevant_page(self):
        chunks = [
            Chunk(3, 'Services must be performed with reasonable care and skill.'),
            Chunk(8, 'Goods must be of acceptable quality and fit for purpose.'),
        ]
        self.assertEqual(retrieve('Are goods acceptable quality?', chunks)[0].page, 8)
        self.assertEqual(retrieve('completely unrelated', chunks), [])

    def test_hybrid_search_combines_keyword_and_vector_results(self):
        goods = Chunk(11, 'goods acceptable quality', '6', 'Quality')
        services = Chunk(23, 'care and skill', '28', 'Services')

        self.assertEqual(hybrid_retrieve('goods', [goods, services], [services], 2), [goods, services])
        self.assertEqual(hybrid_retrieve('section 28', [goods, services], [goods], 1), [services])

    def test_search_adds_a_referenced_provision(self):
        source = Chunk(17, 'Remedy goods according to section 19', '18', 'Remedies', '2')
        linked = Chunk(18, 'The supplier may repair goods', '19', 'Requirement to remedy', '1')
        unrelated = [Chunk(page, 'remedy goods', str(page), 'Other') for page in (3, 4, 5)]

        results = hybrid_retrieve('remedy goods', [source, linked] + unrelated, [source] + unrelated, limit=3)
        self.assertIn(linked, results)

    def test_direct_section_request_keeps_its_subsections(self):
        first = Chunk(30, 'first rule', '43', 'Contracting out', '1')
        second = Chunk(30, 'second rule', '43', 'Contracting out', '2')
        unrelated = Chunk(12, 'section 43 question', '7', 'Other', '1')

        results = hybrid_retrieve('explain section 43', [first, second, unrelated], [unrelated], 5)
        self.assertEqual(results, [first, second])


if __name__ == '__main__':
    unittest.main()
