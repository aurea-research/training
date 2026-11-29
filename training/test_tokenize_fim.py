import os
import unittest

from tokenize_fim import MIDDLE, MODEL, REVISION, features, prepare, prompt, verify

class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("LACUNA_TEST_REFERENCE"):
            raise unittest.SkipTest("Set LACUNA_TEST_REFERENCE to exercise the official Qwen tokenizer")
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        verify(cls.tokenizer)

    def test_masks_completion_and_preserves_whitespace(self):
        prefix, suffix, middle = "def café():\r\n", "\r\n\tprint(ç)\r\n", '\tç = "ç"'
        context = self.tokenizer.encode(prompt(prefix, suffix), add_special_tokens=False)
        features_with_eos = features(self.tokenizer, prefix, suffix, middle, True)
        self.assertEqual(features_with_eos["labels"][:len(context)], [-100] * len(context))
        self.assertEqual(self.tokenizer.decode(features_with_eos["labels"][len(context):-1]), middle)
        self.assertEqual(features_with_eos["labels"][-1], self.tokenizer.eos_token_id)
        self.assertNotEqual(features(self.tokenizer, prefix, suffix, middle, False)["labels"][-1],
                            self.tokenizer.eos_token_id)
        self.assertEqual(context[-1], self.tokenizer.get_added_vocab()[MIDDLE])

    def test_budget_trims_only_context_and_checks_tokens(self):
        before, after, completion = "const α = 123;\n" * 700, "console.log(α);\n" * 700, "  return α"
        result = prepare(self.tokenizer, before, after, completion, 128)
        left, right = result["prefix"], result["suffix"]
        self.assertTrue(before.endswith(left))
        self.assertTrue(after.startswith(right))
        self.assertLessEqual(result["tokens"], 2048)
        self.assertEqual(len(features(self.tokenizer, left, right, completion, True)["input_ids"]), result["tokens"])
        self.assertIsNone(prepare(self.tokenizer, before, after, completion * 700, 128))

if __name__ == "__main__":
    unittest.main()
