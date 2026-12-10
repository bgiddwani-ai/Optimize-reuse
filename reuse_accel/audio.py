"""GPU STFT/iSTFT matching upstream, including its sweep-artifact suppression."""
import torch
import torch.nn.functional as functional

SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)


def make_even(value):
    value = int(round(value))
    return value if value % 2 == 0 else value + 1


def stft_parameters(sample_rate, cfg):
    if sample_rate not in SAMPLE_RATES:
        raise ValueError(f"Unsupported sample rate: {sample_rate}")
    c = cfg["stft_cfg"]
    # Preserve upstream integer floor before make_even, including 22.05/44.1 kHz.
    return tuple(make_even(c[k] * sample_rate // c["sampling_rate"])
                 for k in ("n_fft", "hop_size", "win_size"))


class AudioTransform:
    def __init__(self, cfg):
        self.cfg = cfg
        self.windows = {}

    def parameters(self, sample_rate, device):
        n_fft, hop, win = stft_parameters(sample_rate, self.cfg)
        key = (sample_rate, str(device))
        if key not in self.windows:
            self.windows[key] = torch.hann_window(win, device=device, dtype=torch.float32)
        return n_fft, hop, win, self.windows[key]

    def encode(self, audio, sample_rate):
        n_fft, hop, win, window = self.parameters(sample_rate, audio.device)
        if audio.ndim != 2 or audio.shape[-1] <= n_fft // 2:
            raise ValueError("Expected mono [batch, samples], longer than half an FFT window")
        spectrum = torch.stft(audio.float(), n_fft, hop_length=hop,
                              win_length=win, window=window, center=True,
                              pad_mode="reflect", normalized=False, return_complex=True)
        if self.cfg["model_cfg"]["compress_factor"] != "relu_log1p":
            raise ValueError("This implementation is qualified only for relu_log1p")
        return torch.log1p(spectrum.abs()), torch.angle(spectrum)

    def decode(self, magnitude, phase, sample_rate, samples):
        n_fft, hop, win, window = self.parameters(sample_rate, magnitude.device)
        magnitude, phase = magnitude.float(), phase.float()
        nonnegative = torch.expm1(torch.relu(magnitude))
        suppress = (nonnegative == 0).float().mean(dim=1) > 0.5
        magnitude = magnitude.masked_fill(suppress[:, None, :], 0)
        magnitude = torch.expm1(torch.relu(magnitude))
        complex_spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
        audio = torch.istft(complex_spec, n_fft, hop_length=hop, win_length=win,
                            window=window, center=True)
        # Upstream reconstructs without length then trims or epsilon-pads.
        audio = audio[:, :samples]
        return functional.pad(audio, (0, max(0, samples - audio.shape[-1])), value=1e-8)
