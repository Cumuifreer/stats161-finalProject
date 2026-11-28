from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pokemon_agent.research_ai85 import providers, study


class ResearchCredentialsTest(unittest.TestCase):
    def test_worktree_uses_only_requested_keys_with_environment_precedence(self):
        names = (providers.KEY_NAMES[providers.JEV], providers.KEY_NAMES[providers.FLASH])
        with TemporaryDirectory() as folder:
            base = Path(folder)
            main = base / "main" / "pokemon"
            main.mkdir(parents=True)
            (main / "pyproject.toml").touch()
            (main / ".env").write_text(f"{names[0]}=main-type\n{names[1]}=main-deep\n"
                                       "ALTRUAGENT_OFFICIAL_AGENT_KEY=official\n", encoding="utf-8")
            project = base / "worktree" / "pokemon"
            project.mkdir(parents=True)
            (project / ".env").write_text(f"{names[0]}=worktree-type\n", encoding="utf-8")
            common = SimpleNamespace(stdout=str(main.parent / ".git"))
            with patch.dict(providers.os.environ, {names[0]: "process-type"}, clear=True), \
                    patch.object(providers.subprocess, "run", return_value=common):
                keys, sources = providers.credentials(names, project=project)
                self.assertEqual(keys, {names[0]: "process-type", names[1]: "main-deep"})
                self.assertEqual(sources, {names[0]: "process environment", names[1]: "main checkout .env"})
                self.assertNotIn(names[1], providers.os.environ)
            with patch.dict(providers.os.environ, {}, clear=True), \
                    patch.object(providers.subprocess, "run", return_value=common):
                keys, sources = providers.credentials(names, project=project)
                self.assertEqual(keys[names[0]], "worktree-type")
                self.assertEqual(sources[names[0]], "checkout .env")

    def test_failed_preflight_does_not_export_a_partial_configuration(self):
        names = (providers.KEY_NAMES[providers.JEV], providers.KEY_NAMES[providers.FLASH])
        with TemporaryDirectory() as folder, patch.dict(providers.os.environ, {}, clear=True):
            local = Path(folder) / ".env"
            local.write_text(f"{names[0]}=test-value\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, names[1]):
                study.configure_credentials(names, local)
            self.assertNotIn(names[0], providers.os.environ)
            self.assertNotIn(names[1], providers.os.environ)


if __name__ == "__main__":
    unittest.main()
