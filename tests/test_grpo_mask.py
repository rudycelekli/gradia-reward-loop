"""CPU-only checks for the optional torch training path."""
from types import SimpleNamespace

import pytest

from gradia_reward_loop.grpo import _pad_generations, _seq_logprob

torch = pytest.importorskip("torch")


def test_shared_pad_eos_gradient():
    ids = torch.tensor([[1, 3, 2, 2], [1, 3, 4, 2]])
    gen, mask = _pad_generations([ids], torch.tensor([[1, 1]]), 2, 2)
    assert mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    logits = torch.zeros(2, 4, 5, requires_grad=True)

    def model(input_ids, attention_mask):
        return SimpleNamespace(logits=logits)

    scores = _seq_logprob(model, gen, mask, 2)
    torch.testing.assert_close(scores, -torch.log(torch.tensor(5.0)) * torch.tensor([1, 2]))
    scores.sum().backward()
    # Each logit position predicts the next token.
    assert (logits.grad.abs().sum(-1) > 0).tolist() == [
        [False, True, False, False],
        [False, True, True, False],
    ]


def test_multiple_stops_prompt_mask_and_uneven_chunks():
    chunks = [torch.tensor([[0, 2, 4, 3, 0], [0, 2, 0, 1, 2]]), torch.tensor([[0, 2, 3]])]
    gen, mask = _pad_generations(chunks, torch.tensor([[0, 1]]), [2, 3], 0)
    assert gen[-1].tolist() == [0, 2, 3, 0, 0]
    assert mask.tolist() == [[0, 1, 1, 1, 0], [0, 1, 1, 1, 1], [0, 1, 1, 0, 0]]


def test_length_limit_without_eos():
    chunks = [torch.tensor([[1, 0]]), torch.tensor([[1, 4, 5]])]
    _, mask = _pad_generations(chunks, torch.tensor([[1]]), None, 0)
    assert mask.tolist() == [[1, 1, 0], [1, 1, 1]]
