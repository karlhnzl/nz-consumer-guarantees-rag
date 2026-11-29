import unittest
from pathlib import Path
from rag import check_citations, extract_chunks, performance_claim_context, performance_claim_overview

PDF = Path(__file__).resolve().parents[1] / 'data' / 'consumer-guarantees-act-2026-01-24.pdf'

class PerformanceClaimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = extract_chunks(PDF)

    def test_advertised_battery_claim_retrieves_and_cites_governing_sections(self):
        question = ('A fictional electric scooter battery lasts 45 minutes despite being '
                    'advertised to last 4 hours on a charge. Which sections might apply?')
        sources = performance_claim_context(question, self.chunks)
        self.assertTrue({'6','7','8','9','13','14','18','20','21','23'} <= {c.section for c in sources})
        self.assertNotIn('27', {c.section for c in sources})
        answer = performance_claim_overview(sources)
        self.assertEqual(check_citations(answer, sources), [])
        self.assertIn('not automatically', answer)
        self.assertIn('not automatic', answer)
        self.assertNotIn('market price', answer)
        self.assertIn('stated test conditions', answer)

    def test_other_advertised_battery_products_and_negative_cases(self):
        question = 'My laptop battery was advertised to last 10 hours but lasts only one hour.'
        self.assertTrue(performance_claim_context(question, self.chunks))
        self.assertFalse(performance_claim_context('Is my phone covered by the CGA?', self.chunks))
        self.assertFalse(performance_claim_context('My bike battery repair service was advertised as fast', self.chunks))
        self.assertFalse(performance_claim_context('What does section 13 say about advertised battery life?', self.chunks))

    def test_missing_evidence_does_not_generate_overview(self):
        sources = performance_claim_context('A scooter battery was advertised to last 4 hours.', self.chunks)
        self.assertIsNotNone(performance_claim_overview(sources))
        self.assertIsNone(performance_claim_overview([c for c in sources if c.section != '14']))

if __name__ == '__main__':
    unittest.main()
