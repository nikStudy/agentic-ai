import os
import unittest
from unittest.mock import patch

from examples.provider_adapters import groq_chat, groq_vision, tavily_search, traceable


class ProviderAdapterTests(unittest.TestCase):
    def test_groq_requires_a_key_before_network_access(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                groq_chat([{"role": "user", "content": "synthetic question"}])

    def test_vision_requires_a_key_before_network_access(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                groq_vision("describe synthetic diagram", "https://assets.invalid/diagram.png")

    def test_tavily_requires_a_key_before_network_access(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_API_KEY"):
                tavily_search("synthetic query")

    def test_langsmith_decoration_is_inert_when_tracing_is_not_configured(self):
        with patch.dict(os.environ, {}, clear=True):
            @traceable("offline-test")
            def local_function(value):
                return value

            self.assertEqual(local_function("synthetic"), "synthetic")


if __name__ == "__main__":
    unittest.main()
