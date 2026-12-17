"""Check that notebook installs preserve the existing CUDA build."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from research import colab


class ColabInstallTest(TestCase):
    def test_pip_receives_constraints_for_installed_cuda_wheels(self):
        versions = {"torch": "2.9.0+cu128", "torchvision": "0.24.0+cu128"}
        gpu = {"version": "2.9.0+cu128", "cuda_build": "12.8", "cuda_available": True}

        def inspect(command, *, check):
            constraints = Path(command[command.index("--constraint") + 1])
            self.assertEqual(constraints.read_text().splitlines(),
                             ["torch==2.9.0+cu128", "torchvision==0.24.0+cu128"])
            self.assertEqual(command[command.index("-r") + 1],
                             "checkout/research/requirements-clip.txt")
            if "--dry-run" in command:
                Path(command[command.index("--report") + 1]).write_text('{"install": []}')
            self.assertTrue(check)

        with (patch.object(colab, "_framework_versions", return_value=versions),
              patch.object(colab, "_torch_runtime", return_value=gpu) as probe,
              patch.object(colab.subprocess, "run", side_effect=inspect) as pip):
            colab.install_requirements("checkout", vision=True, require_cuda=True)
            self.assertEqual(pip.call_count, 2)
            self.assertEqual(probe.call_count, 2)

    def test_cpu_wheel_is_detected_before_installing(self):
        cpu = {"version": "2.9.0+cpu", "cuda_build": None, "cuda_available": False}
        with (patch.object(colab, "_framework_versions", return_value={"torch": "2.9.0+cpu"}),
              patch.object(colab, "_torch_runtime", return_value=cpu),
              patch.object(colab.subprocess, "run") as pip):
            with self.assertRaisesRegex(RuntimeError, r"Before installation: PyTorch 2.9.0\+cpu"):
                colab.install_requirements("checkout", vision=True, require_cuda=True)
            pip.assert_not_called()


    def test_install_is_blocked_if_pip_plans_a_torch_change(self):
        def fake_pip(command, **kwargs):
            self.assertIn("--dry-run", command)
            Path(command[command.index("--report") + 1]).write_text(
                '{"install": [{"metadata": {"name": "torch"}}]}')

        with (patch.object(colab, "_framework_versions", return_value={"torch": "2.9.0"}),
              patch.object(colab.subprocess, "run", side_effect=fake_pip) as pip):
            with self.assertRaisesRegex(RuntimeError, "Pip requested a change.*torch"):
                colab.install_requirements("checkout")
            pip.assert_called_once()
