import numpy as np
import pytest
from audio import mix_to_mono, SAMPLE_RATE

def test_mix_to_mono_averages_two_channels():
    a = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    b = np.array([0.0, 0.2, 0.4], dtype=np.float32)
    result = mix_to_mono(a, b)
    expected = np.array([0.1, 0.3, 0.5], dtype=np.float32)
    np.testing.assert_allclose(result, expected, atol=1e-6)

def test_mix_to_mono_single_source():
    a = np.array([0.5, 0.5], dtype=np.float32)
    result = mix_to_mono(a, None)
    np.testing.assert_allclose(result, a, atol=1e-6)

def test_sample_rate_is_16k():
    assert SAMPLE_RATE == 16000
