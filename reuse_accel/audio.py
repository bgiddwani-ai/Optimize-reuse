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
        self.envelopes = {}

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

    def decode_capturable(self, magnitude, phase, sample_rate, samples):
        """iSTFT without the device-to-host NOLA check in torch.istft.

        The window envelope is validated once before capture. Fold sums the
        windowed inverse FFT frames in the same centered overlap-add geometry.
        This implementation is restricted to the pinned model's full FFT window.
        """
        n_fft, hop, win, window = self.parameters(sample_rate, magnitude.device)
        if win != n_fft or not 0 < hop < win:
            raise ValueError("Capturable synthesis requires a full, overlapping FFT window")
        frames = magnitude.shape[-1]
        width = n_fft + hop * (frames - 1)
        key = (sample_rate, frames, str(magnitude.device))
        if key not in self.envelopes:
            envelope = functional.fold(
                window.square()[None, :, None].expand(1, n_fft, frames),
                (1, width), (1, n_fft), stride=(1, hop)).view(1, width)
            envelope = envelope[:, n_fft // 2:width - n_fft // 2]
            if not torch.all(envelope > 1e-11).item():
                raise ValueError("Invalid synthesis window envelope")
            self.envelopes[key] = envelope
        magnitude, phase = magnitude.float(), phase.float()
        nonnegative = torch.expm1(torch.relu(magnitude))
        suppress = (nonnegative == 0).float().mean(dim=1) > 0.5
        magnitude = torch.expm1(torch.relu(magnitude.masked_fill(suppress[:, None, :], 0)))
        spectrum = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
        frames_audio = torch.fft.irfft(spectrum, n=n_fft, dim=1) * window[None, :, None]
        audio = functional.fold(frames_audio, (1, width), (1, n_fft), stride=(1, hop))
        audio = audio.view(magnitude.shape[0], width)[:, n_fft // 2:width - n_fft // 2]
        audio = audio / self.envelopes[key]
        audio = audio[:, :samples]
        return functional.pad(audio, (0, max(0, samples - audio.shape[-1])), value=1e-8)
