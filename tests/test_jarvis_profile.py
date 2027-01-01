import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import config_manager


class JarvisProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "api_keys.json"
        self.patch_config = patch.object(config_manager, "CONFIG_FILE", self.config_path)
        self.patch_config.start()

    def tearDown(self):
        self.patch_config.stop()
        self.temp.cleanup()

    def test_default_profile_is_british_jarvis(self):
        self.assertEqual(config_manager.get_assistant_name(), "JARVIS")
        self.assertEqual(config_manager.get_voice(), "JARVIS")
        self.assertEqual(config_manager.get_edge_voice(), "en-GB-RyanNeural")
        self.assertEqual(config_manager.get_voice_pitch(), "+0Hz")
        self.assertFalse(config_manager.get_ultron_voice_warp())

    def test_nvidia_nemotron_is_default_model_for_nvidia_provider(self):
        self.config_path.write_text(
            json.dumps({"ai_provider": "nvidia_nim"}),
            encoding="utf-8",
        )
        self.assertEqual(
            config_manager.get_ai_model(),
            "nvidia/nemotron-3-ultra-550b-a55b",
        )

    def test_explicit_voice_selection_is_preserved(self):
        self.config_path.write_text(
            json.dumps({"voice_name": "Vision"}),
            encoding="utf-8",
        )
        self.assertEqual(config_manager.get_voice(), "Vision")
        self.assertEqual(config_manager.get_edge_voice(), "en-GB-RyanNeural")


if __name__ == "__main__":
    unittest.main()
