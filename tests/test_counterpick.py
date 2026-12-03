import unittest
from counterpick import (
    champion_summary,
    load_matchups,
    message_pour_score,
    recommander_champions,
)


class TestCounterpick(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.champions = load_matchups()

    def test_nasus_typo_cleaned(self) -> None:
        self.assertIn("Nasus", self.champions["Garen"]["matchups"])
        self.assertNotIn("  Nasus", self.champions["Garen"]["matchups"])

    def test_case_and_punctuation_insensitive_lookup(self) -> None:
        resolved, recs = recommander_champions("cho'gath", self.champions, top_n=3)
        self.assertEqual(resolved, "ChoGath")
        self.assertEqual(len(recs), 3)

        resolved_ks, _ = recommander_champions("K'Sante", self.champions)
        self.assertEqual(resolved_ks, "KSante")

    def test_recommendations_sorted_descending(self) -> None:
        resolved, recs = recommander_champions("Tryndamere", self.champions, top_n=5)
        self.assertEqual(resolved, "Tryndamere")
        scores = [s for _, s in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_all_scores_have_valid_messages(self) -> None:
        for score in (1, 2, 3, 4, 5):
            msg = message_pour_score(score)
            self.assertNotIn("non défini", msg)

    def test_unknown_opponent(self) -> None:
        resolved, recs = recommander_champions("ChampionInexistant", self.champions)
        self.assertIsNone(resolved)
        self.assertEqual(recs, [])

    def test_champion_summary(self) -> None:
        resolved, best, worst = champion_summary("garen", self.champions)
        self.assertEqual(resolved, "Garen")
        self.assertTrue(len(best) > 0)
        self.assertTrue(len(worst) > 0)


if __name__ == "__main__":
    unittest.main()
