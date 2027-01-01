from __future__ import annotations

import pytest
import torch

from surface_reconstruction import Device


@pytest.mark.parametrize(
    ("has_cuda", "has_mps", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_the_best_available_device_is_chosen(
    monkeypatch: pytest.MonkeyPatch, has_cuda: bool, has_mps: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: has_mps)
    assert Device.AUTO.resolve() == torch.device(expected)
    assert Device.CPU.resolve() == torch.device("cpu")
    for device, is_available in ((Device.CUDA, has_cuda), (Device.MPS, has_mps)):
        if is_available:
            assert device.resolve() == torch.device(device.value)
        else:
            with pytest.raises(RuntimeError, match=f"{device.name} was requested"):
                _ = device.resolve()
