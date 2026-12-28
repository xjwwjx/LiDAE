"""Check gradients, detector padding and optional CUDA inference."""
import argparse

import torch

from . import LiIA1204


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda" if args.fast else "cpu"
    init = dict(checkpoint=args.checkpoint) if args.checkpoint else None
    front = LiIA1204(init_cfg=init, mean=[0.] * 3, std=[255.] * 3).to(device)
    images = torch.rand(2, 3, 128, 192, device=device)
    sizes = [(120, 180), (125, 191)]
    out = front(images, img_shapes=sizes)
    for i, (h, w) in enumerate(sizes):
        assert torch.equal(out[i, :, h:], images[i, :, h:])
        assert torch.equal(out[i, :, :, w:], images[i, :, :, w:])
    out.mean().backward()
    grad = front.IA_Module.CNN_PP.fc2.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    print("Gradient and padding checks passed")
    front.eval().disable_contrast()
    with torch.no_grad():
        expected = [front(x[None]) for x in images]
        assert all(torch.isfinite(y).all() for y in expected)
        if args.fast:
            from .fast import install
            install(front)
            for x, ref in zip(images, expected):
                actual = front(x[None])
                print("Maximum absolute error:", (actual - ref).abs().max().item())
                torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    main()
