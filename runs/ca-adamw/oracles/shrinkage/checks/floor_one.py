"""Fingerprint floor-one GPU updates on identical input gradients across pinned source trees."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import torch

from decentralized_llm.config import Config
from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama


def fingerprints():
    results = {}
    for mode, topo, strength in itertools.product(("worker", "projection"), ("complete", "one_peer_ring"), (0.5, 1.0)):
        cfg = Config.model_validate({
            "model": {"vocab_size": 17, "layers": 1, "width": 8, "heads": 2, "ffn_width": 16, "context_length": 4},
            "runtime": {"training_backend": "packed", "seed": 42},
            "distributed": {"mode": "decentralized", "scheme": "awc", "topology": topo, "gpus_per_node": 8},
            "training": {"batch_tokens": 64, "num_accumulation": 1},
            "optimizer": {"name": "ca_adamw", "ca_oracle": mode, "ca_gamma": strength, "ca_warmup_steps": 1},
        })
        model = PackedLlama(cfg.model, 8, canonical=initialize_model(cfg)).cuda()
        opt = ArenaAdamW(model, cfg)
        rng = torch.Generator().manual_seed(30741)
        digest = hashlib.sha256()
        for lr in (0.01, 0.02, 0.0, 0.01, 0.005):
            for p in model.parameters():
                p.grad = torch.randn(p.shape, generator=rng).cuda()
            teacher = torch.randn(opt.stride, generator=rng).cuda() if mode == "projection" else None
            opt.lr.fill_(lr)
            opt.step(torch.ones(8, device="cuda"), teacher)
            opt.inspect()
            assert opt.ca is not None
            for tensor in (model.parameter_storage, opt.first_moment_storage, opt.second_moment_storage,
                           *(v for k, v in opt.ca.tensors().items() if k != "oracle_diagnostics")):
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        results[f"{mode}-{topo}-{strength}"] = digest.hexdigest()
    return results


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(fingerprints(), indent=2)+"\n")
