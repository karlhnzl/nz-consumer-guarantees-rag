"""Source selection and conditional responses for common questions."""
import unittest

from rag import (
    Chunk,
    as_is_context,
    as_is_overview,
    coverage_context,
    coverage_overview,
    goods_fault_context,
    goods_fault_fallback,
    service_fault_context,
    service_fault_overview,
)


class GoodsFaultTests(unittest.TestCase):
    def setUp(self):
        self.sections = [
            ('6', '1'), ('7', '1'), ('18', '2'), ('18', '3'),
            ('19', '1'), ('20', '1'), ('21', ''), ('23', '1'),
        ]

    def test_faulty_goods_select_the_core_provisions(self):
        chunks = [
            Chunk(page, 'statutory text', section, 'Title', subsection)
            for page, (section, subsection) in enumerate(self.sections, start=10)
        ]
        unrelated = Chunk(31, 'hire purchase', '44', 'Damages')

        sources = goods_fault_context('A fictional appliance has a recurring defect', [unrelated], chunks)
        self.assertEqual([(c.section, c.subsection) for c in sources], self.sections)
        self.assertNotIn(unrelated, sources)

    def test_service_and_explicit_section_questions_keep_their_search_results(self):
        ranked = [Chunk(1, 'service remedy', '32', 'Services')]
        questions = [
            'A plumber damaged my floor',
            'My laptop repair service was faulty',
            'What does section 27 say about a faulty laptop?',
        ]
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(goods_fault_context(question, ranked, ranked), ranked)

    def test_fallback_needs_the_refund_passage_on_the_next_page(self):
        pages = [11, 11, 17, 17, 17, 18, 19, 20]
        chunks = [
            Chunk(page, 'legal text', section, 'Title', subsection)
            for page, (section, subsection) in zip(pages, self.sections)
        ]
        self.assertIsNone(goods_fault_fallback(chunks))

        chunks.append(Chunk(18, 'by providing a refund', '19', 'Remedy', '1'))
        answer = goods_fault_fallback(chunks)
        self.assertIn('[PDF page 17] [PDF page 18]', answer)
        self.assertIn('Repeated occurrences alone do not establish', answer)


class CommonQuestionTests(unittest.TestCase):
    def test_coverage_mentions_goods_and_services_without_assuming_the_seller(self):
        chunks = [
            Chunk(5, 'consumer means a person', '2', 'Interpretation', '1'),
            Chunk(29, 'otherwise than in trade', '41', 'Exceptions', '1'),
            Chunk(11, 'acceptable quality', '6', 'Quality', '1'),
            Chunk(23, 'reasonable care and skill', '28', 'Services', ''),
        ]
        question = 'I bought a phone. Is it covered by the CGA?'
        answer = coverage_overview(question, coverage_context(question, chunks))

        self.assertTrue(answer.startswith('Usually yes'))
        self.assertIn('services as well as goods', answer)
        self.assertIn('business or a private seller', answer)
        self.assertEqual(coverage_context('What does section 6 cover?', chunks), [])

    def test_faulty_service_uses_service_provisions(self):
        chunks = [
            Chunk(23, '28 Guarantee services', '28'),
            Chunk(23, '30 Guarantee time', '30'),
            Chunk(24, '32 Options services', '32'),
            Chunk(25, '36 Failure', '36'),
        ]
        sources = service_fault_context('The fence contractor did faulty work', chunks)
        answer = service_fault_overview(sources)

        self.assertIn('reasonable care and skill', answer)
        self.assertIn('provider had a chance', answer)
        self.assertNotIn('phone', answer)
        self.assertEqual(service_fault_context('My phone is broken', chunks), [])

    def test_as_is_response_mentions_disclosure_and_contracting_out(self):
        chunks = [
            Chunk(30, 'law', '43', 'Terms', '1'),
            Chunk(30, 'business exception', '43', 'Terms', '2'),
            Chunk(11, 'known defect', '7', 'Quality', '2'),
            Chunk(12, 'continued', '7', 'Quality', '2'),
        ]
        answer = as_is_overview(as_is_context('Is an as-is scooter covered?', chunks))

        self.assertIn('does not remove CGA protections', answer)
        self.assertIn('[PDF page 12]', answer)
        self.assertIn('disclosed before purchase', answer)
        self.assertEqual(as_is_context('Is a scooter covered?', chunks), [])


if __name__ == '__main__':
    unittest.main()
