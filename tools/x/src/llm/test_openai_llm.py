import unittest
from unittest.mock import MagicMock

from llm.openai_llm import _is_responses_model, _usage_dict


class UsageDictTests(unittest.TestCase):
    def test_normalises_responses_fields(self):
        usage = MagicMock()
        usage.model_dump.return_value = {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }
        result = _usage_dict(usage)
        self.assertEqual(result["prompt_tokens"], 100)
        self.assertEqual(result["completion_tokens"], 50)
        self.assertEqual(result["total_tokens"], 150)

    def test_keeps_chat_completions_fields(self):
        usage = MagicMock()
        usage.model_dump.return_value = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        result = _usage_dict(usage)
        self.assertEqual(result["prompt_tokens"], 10)
        self.assertEqual(result["completion_tokens"], 5)
        self.assertEqual(result["total_tokens"], 15)

    def test_none_usage_returns_none(self):
        self.assertIsNone(_usage_dict(None))


class ResponsesModelTests(unittest.TestCase):
    def test_sol_model_on_openai_host(self):
        self.assertTrue(_is_responses_model("gpt-6.2-sol", "https://api.openai.com/v1"))

    def test_sol_model_without_base_url(self):
        self.assertTrue(_is_responses_model("gpt-6.2-sol", ""))

    def test_sol_model_on_other_host(self):
        self.assertFalse(_is_responses_model("gpt-6.2-sol", "https://api.deepseek.com"))

    def test_non_sol_model_on_openai_host(self):
        self.assertFalse(_is_responses_model("deepseek-v4-pro", "https://api.openai.com/v1"))


if __name__ == "__main__":
    unittest.main()
