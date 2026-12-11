"""CPU checks of conversion math; these do not certify GPU performance or parity."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from reuse_accel.audio import AudioTransform, stft_parameters
from reuse_accel.quality import si_sdr, waveform_delta
from reuse_accel.subgraphs import Encoder, Decoder, ExportableInstanceNorm
from reuse_accel.offline import group_batches


SNAPSHOT = Path(os.getenv("REUSE_TEST_SNAPSHOT", "artifacts/upstream"))


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MathTests(unittest.TestCase):
    def test_offline_preserves_exact_lengths_and_actual_tail_batches(self):
        rows = [{"id": str(i), "sample_rate": 16000, "samples": n}
                for i, n in enumerate((16000, 16017, 16000, 16000))]
        groups = dict(group_batches(rows, 2))
        self.assertEqual([len(b) for b in groups[(16000, 16000)]], [2, 1])
        self.assertEqual([len(b) for b in groups[(16000, 16017)]], [1])
        self.assertEqual(sorted(r["id"] for bs in groups.values() for b in bs for r in b),
                         ["0", "1", "2", "3"])
        repeated = dict(group_batches(rows, 8, load_repeats=4))
        self.assertEqual([len(b) for b in repeated[(16000, 16000)]], [8, 4])
        self.assertEqual([len(b) for b in repeated[(16000, 16017)]], [4])

    def test_delta_has_signed_signal_behavior(self):
        signal = np.random.default_rng(0).standard_normal(1600)
        exact = waveform_delta(signal, signal)
        degraded = waveform_delta(signal, signal + 0.1)
        self.assertEqual(exact["rmse"], 0)
        self.assertAlmostEqual(degraded["rmse"], 0.1)
        self.assertGreater(exact["output_snr_db"], degraded["output_snr_db"])
        self.assertGreater(si_sdr(signal, signal), si_sdr(signal, signal + np.roll(signal, 1)))

    def test_bad_output_rejected(self):
        with self.assertRaises(ValueError):
            waveform_delta([1, 2], [1])
        with self.assertRaises(ValueError):
            waveform_delta([1], [np.nan])

    def test_instance_norm_batch_and_spatial_semantics(self):
        torch.manual_seed(10)
        norm = torch.nn.InstanceNorm2d(4, affine=True).eval()
        with torch.no_grad():
            norm.weight.uniform_(0.4, 1.5)
            norm.bias.uniform_(-0.2, 0.2)
        equivalent = ExportableInstanceNorm(norm).eval()
        for shape in ((1, 4, 26, 81), (4, 4, 5, 17)):
            x = torch.randn(shape)
            torch.testing.assert_close(norm(x), equivalent(x), atol=1e-6, rtol=1e-5)


@unittest.skipUnless((SNAPSHOT / "config.json").exists(), "Pinned upstream snapshot not downloaded")
class UpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = json.loads((SNAPSHOT / "config.json").read_text())
        cls.stfts = import_file("upstream_stfts", SNAPSHOT / "models/stfts.py")
        cls.codec = import_file("upstream_codec", SNAPSHOT / "models/codec_module_time_d4.py")

    def test_frontend_matches_upstream_for_every_supported_rate(self):
        transform = AudioTransform(self.cfg)
        for rate in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            x = torch.randn(2, rate + 17) * 0.05
            fft, hop, win = stft_parameters(rate, self.cfg)
            ref_mag, ref_phase, _ = self.stfts.mag_phase_stft(
                x, fft, hop, win, compress_factor="relu_log1p")
            mag, phase = transform.encode(x, rate)
            torch.testing.assert_close(mag, ref_mag, atol=0, rtol=0)
            torch.testing.assert_close(phase, ref_phase, atol=0, rtol=0)
            upstream_audio = self.stfts.mag_phase_istft(
                ref_mag, ref_phase, fft, hop, win, "relu_log1p")
            ours = transform.decode(mag, phase, rate, upstream_audio.shape[-1])
            torch.testing.assert_close(ours, upstream_audio, atol=1e-7, rtol=1e-5)

    def test_export_subgraphs_and_profile_shapes(self):
        fake = SimpleNamespace(dense_encoder=self.codec.DenseEncoder(self.cfg).eval(),
                               mask_decoder=self.codec.MagDecoder(self.cfg).eval(),
                               phase_decoder=self.codec.PhaseDecoder(self.cfg).eval())
        encoder, decoder = Encoder(fake), Decoder(fake)
        with torch.inference_mode():
            for batch, f, t in ((1, 161, 101), (2, 321, 201)):
                magnitude, phase = torch.randn(batch, f, t), torch.randn(batch, f, t)
                x = torch.stack((magnitude.transpose(1, 2), phase.transpose(1, 2)), dim=1)
                expected = fake.dense_encoder(torch.nn.functional.pad(x, (0, 2, 0, 2)))
                encoded = encoder(magnitude, phase)
                self.assertEqual(tuple(encoded.shape), (batch, 64, (t + 1) // 4 + 1, (f - 1) // 2 + 1))
                torch.testing.assert_close(encoded, expected, atol=3e-5, rtol=1e-4)
                mag, real, imag = decoder(encoded)
                torch.testing.assert_close(mag, fake.mask_decoder(encoded), atol=3e-5, rtol=1e-4)
                # Wrapped phase differences avoid an artificial 2*pi discontinuity at atan2's branch cut.
                error = torch.atan2(imag, real) - fake.phase_decoder(encoded)
                wrapped = torch.atan2(torch.sin(error), torch.cos(error))
                self.assertLess(wrapped.abs().max().item(), 3e-4)

    def test_capturable_synthesis_matches_istft(self):
        transform = AudioTransform(self.cfg)
        torch.manual_seed(21)
        for rate in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            for batch, samples in ((1, rate), (3, rate + 17)):
                audio = torch.randn(batch, samples) * 0.1
                mag, phase = transform.encode(audio, rate)
                # Exercise suppression, not just an STFT round trip.
                mag[:, :, ::7] = -0.2
                expected = transform.decode(mag, phase, rate, samples)
                actual = transform.decode_capturable(mag, phase, rate, samples)
                torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
