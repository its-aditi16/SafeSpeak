"""Unit tests for SafeSpeak core logic (no trained model or dataset needed).

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import compute_metrics  # noqa: E402
from explainability.lime_explainer import highlight_html, lime_tokenize  # noqa: E402
from models.predict import SafeSpeakPredictor  # noqa: E402
from preprocessing.clean_text import (clean_for_beto, clean_for_tfidf, normalize_for_dedup,  # noqa: E402
                                      tfidf_tokenizer)
from preprocessing.prepare_dataset import finalize_task_frame  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import looks_spanish  # noqa: E402


class TestPreprocessing(unittest.TestCase):
    def test_accents_and_enye_preserved(self):
        self.assertIn("niño", clean_for_tfidf("El niño está aquí"))
        self.assertIn("está", clean_for_beto("El niño está aquí"))

    def test_negations_and_stopwords_kept(self):
        toks = tfidf_tokenizer(clean_for_tfidf("No es verdad, nunca lo fue ni lo será"))
        for w in ("no", "nunca", "ni", "es", "lo"):
            self.assertIn(w, toks)

    def test_question_and_exclamation_marks_kept(self):
        toks = tfidf_tokenizer(clean_for_tfidf("¿En serio? ¡Qué vergüenza!"))
        for p in ("¿", "?", "¡", "!"):
            self.assertIn(p, toks)

    def test_urls_mentions_html(self):
        out = clean_for_beto("RT @pepe: mira <b>esto</b> &amp; https://t.co/xyz @ana")
        self.assertNotIn("http", out)
        self.assertNotIn("<b>", out)
        self.assertIn("&", out)
        self.assertIn("@usuario", out)
        self.assertNotIn("pepe", out)  # retweet prefix removed

    def test_hashtag_split(self):
        self.assertIn("No Más Violencia", clean_for_beto("#NoMásViolencia"))

    def test_repetition_normalisation_keeps_numbers_and_doubles(self):
        out = clean_for_tfidf("holaaaaa jajajajaja 1000 perro llorar!!!!")
        self.assertIn("holaa", out)
        self.assertIn("jaja", out)
        self.assertNotIn("jajaja", out)
        self.assertIn("1000", out)
        self.assertIn("perro", out)
        self.assertIn("llorar", out)
        self.assertIn("!!", out)
        self.assertNotIn("!!!", out)

    def test_emojis_become_words_not_deleted(self):
        self.assertIn("emoji_", clean_for_tfidf("qué risa 😂"))
        self.assertIn("risa", clean_for_beto("😂"))

    def test_dedup_key_ignores_urls_mentions_punctuation(self):
        self.assertEqual(normalize_for_dedup("Hola @a https://x.co !"), normalize_for_dedup("hola @b"))

    def test_none_input(self):
        self.assertEqual(clean_for_tfidf(None), "")


class TestLeakageControl(unittest.TestCase):
    def test_overlaps_removed_from_train_not_test(self):
        df = pd.DataFrame({
            "text": ["los gatos son bonitos hoy", "los gatos son bonitos hoy!", "otra frase distinta aquí",
                     "frase repetida", "frase repetida", "texto ambiguo", "texto ambiguo"],
            "label": ["A", "A", "B", "A", "A", "A", "B"],
            "split": ["test", "train", "train", "train", "train", "dev", "dev"],
        })
        out, log = finalize_task_frame(df, "hate")
        self.assertEqual((out["split"] == "test").sum(), 1)       # test untouched
        self.assertNotIn("los gatos son bonitos hoy!", set(out["text"]))  # train copy removed
        self.assertEqual(log["conflicting_label_rows_removed"], 2)
        self.assertEqual(log["within_split_duplicates_removed"], 1)


class TestMetricsAndDecision(unittest.TestCase):
    def test_metrics(self):
        m = compute_metrics(["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B"])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertEqual(m["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertIn("f1_macro", m)

    def _pred(self, probs):
        p = SafeSpeakPredictor.__new__(SafeSpeakPredictor)  # bypass model loading
        p.model_key = "lr"
        return p._decide("hola que tal estás", probs)

    def test_binary_mode_never_outputs_neutral(self):
        r = self._pred({"hate": {"NON_HATE": 0.9, "HATE_SPEECH": 0.1}})
        self.assertEqual(r.category, "NON_HATE")
        self.assertFalse(r.uncertain)

    def test_uncertain_flag(self):
        r = self._pred({"hate": {"NON_HATE": 0.45, "HATE_SPEECH": 0.55}})
        self.assertEqual(r.category, "HATE_SPEECH")
        self.assertTrue(r.uncertain)

    def test_three_way_when_offensive_model_present(self):
        r = self._pred({"hate": {"NON_HATE": 0.9, "HATE_SPEECH": 0.1},
                        "offensive": {"NON_OFFENSIVE": 0.2, "OFFENSIVE": 0.8}})
        self.assertEqual(r.category, "OFFENSIVE")
        r = self._pred({"hate": {"NON_HATE": 0.9, "HATE_SPEECH": 0.1},
                        "offensive": {"NON_OFFENSIVE": 0.9, "OFFENSIVE": 0.1}})
        self.assertEqual(r.category, "NEUTRAL")
        self.assertAlmostEqual(r.confidence, 0.9)


class TestExplainHelpers(unittest.TestCase):
    def test_tokenizer_and_highlight(self):
        self.assertEqual(lime_tokenize("¡Hola, niño! 😂"), ["Hola", "niño", "😂"])
        h = highlight_html("hola <b>mundo</b>", [("mundo", 0.5)])
        self.assertIn("&lt;b&gt;", h)        # user text is escaped
        self.assertIn('title="+0.500"', h)


class TestLanguageHeuristic(unittest.TestCase):
    def test_spanish_vs_english(self):
        self.assertTrue(looks_spanish("Las personas merecen respeto independientemente de su origen."))
        self.assertFalse(looks_spanish("The weather is nice today and we are happy"))


if __name__ == "__main__":
    unittest.main()
