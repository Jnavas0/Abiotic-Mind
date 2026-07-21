from __future__ import annotations

import os
import io
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from abiotic_mind.agent import AbioticAgent, AgentError, AgentSettings, _training_environment


class AgentSafetyTest(unittest.TestCase):
    def test_control_plane_url_does_not_accept_loopback_prefix_spoofing(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ABIOTIC_CONTROL_PLANE_URL": "http://localhost.attacker.example",
                "ABIOTIC_AGENT_TOKEN": "am_agent_placeholder",
            },
            clear=True,
        ):
            with self.assertRaises(AgentError):
                AgentSettings.from_environment()

    def test_training_process_does_not_inherit_control_plane_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                os.environ,
                {
                    "PATH": "/usr/bin",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "ABIOTIC_AGENT_TOKEN": "am_agent_secret",
                    "ABIOTIC_CONTROL_PLANE_URL": "https://api.example",
                    "AWS_SECRET_ACCESS_KEY": "storage-secret",
                },
                clear=True,
            ):
                environment = _training_environment(Path(directory), "hf_user_token")
        self.assertEqual(environment["PATH"], "/usr/bin")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["HF_TOKEN"], "hf_user_token")
        self.assertNotIn("ABIOTIC_AGENT_TOKEN", environment)
        self.assertNotIn("ABIOTIC_CONTROL_PLANE_URL", environment)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", environment)

    def test_artifact_packager_rejects_symbolic_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            target = root / "outside.txt"
            target.write_text("private", encoding="utf-8")
            (output / "unsafe").symlink_to(target)
            with self.assertRaises(AgentError):
                AbioticAgent._package_artifact(output, root / "adapter.tar.gz", max_bytes=1024)

    def test_runner_log_queue_is_bounded_and_keeps_recent_output(self) -> None:
        stream = io.StringIO("".join(f"line-{number}\n" for number in range(100)))
        lines: queue.Queue[str] = queue.Queue(maxsize=8)
        AbioticAgent._reader(stream, lines)
        retained = []
        while not lines.empty():
            retained.append(lines.get_nowait())
        self.assertEqual(len(retained), 8)
        self.assertEqual(retained[-1], "line-99")

    def test_metric_reader_uses_latest_valid_bounded_log_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "trainer_log.jsonl"
            log.write_text('{"loss":0.8}\nnot-json\n{"loss":0.4,"epoch":2}\n', encoding="utf-8")
            self.assertEqual(AbioticAgent._latest_metrics(Path(directory))["loss"], 0.4)


if __name__ == "__main__":
    unittest.main()
