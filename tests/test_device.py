import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from src.infer import load, resolve_device, resolve_dtype


class DeviceTests(unittest.TestCase):
    def test_cpu_never_calls_cuda(self):
        torch = Mock()
        self.assertEqual(resolve_device(torch, {"device": "cpu"}), "cpu")
        self.assertEqual(torch.cuda.mock_calls, [])
        self.assertEqual(resolve_dtype({"device": "cpu"}), "float32")

    def test_cuda_single_visible_gpu(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 1
        with patch.dict(os.environ, {"LOCAL_RANK": "5"}):
            self.assertEqual(resolve_device(torch, {"device": "cuda"}), 0)
        torch.cuda.set_device.assert_called_once_with(0)

    def test_cuda_rank(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 4
        with patch.dict(os.environ, {"LOCAL_RANK": "3", "SLURM_LOCALID": "2"}):
            self.assertEqual(resolve_device(torch, {}), 3)
        torch.cuda.set_device.assert_called_once_with(3)
        self.assertEqual(resolve_dtype({}), "bfloat16")

    def test_cuda_missing_and_invalid_options(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "No CUDA GPU"):
            resolve_device(torch, {"device": "cuda"})
        with self.assertRaisesRegex(ValueError, "Unsupported inference.device"):
            resolve_device(torch, {"device": "unknown"})
        with self.assertRaisesRegex(ValueError, "Unsupported inference.dtype"):
            resolve_dtype({"dtype": "int4"})

    def test_cuda_out_of_range(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 2
        with patch.dict(os.environ, {"LOCAL_RANK": "3"}):
            with self.assertRaisesRegex(ValueError, "out of range"):
                resolve_device(torch, {"device": "cuda"})

    def test_yaml(self):
        gpu = yaml.safe_load(Path("config/eval.yaml").read_text())
        cpu = yaml.safe_load(Path("config/eval_cpu.yaml").read_text())
        self.assertEqual(gpu["inference"]["device"], "cuda")
        self.assertEqual(cpu["inference"]["device"], "cpu")
        self.assertEqual(cpu["inference"]["dtype"], "float32")
        self.assertNotEqual(cpu["output"], gpu["output"])
        self.assertEqual(cpu["models"], gpu["models"])
        self.assertEqual(cpu["evaluation"], gpu["evaluation"])

    def test_cpu_loader_arguments(self):
        torch = Mock()
        torch.inference_mode.return_value = lambda f: f
        qwen = Mock()
        gemma = Mock()
        processor = Mock()
        transformers = SimpleNamespace(
            AutoProcessor=processor,
            Qwen3_5ForConditionalGeneration=qwen,
            Gemma4ForConditionalGeneration=gemma,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("sys.modules", {"torch": torch, "transformers": transformers}):
                load({"path": directory, "family": "qwen35"},
                     {"device": "cpu", "dtype": "float32"})
                qwen.from_pretrained.assert_called_once_with(
                    Path(directory), local_files_only=True, dtype="float32",
                    device_map={"": "cpu"})
                load({"path": directory, "family": "gemma4"},
                     {"device": "cpu", "dtype": "bfloat16"})
                gemma.from_pretrained.assert_called_once_with(
                    Path(directory), local_files_only=True, dtype="bfloat16",
                    device_map={"": "cpu"})
        self.assertEqual(torch.cuda.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
