"""Small controlled name-recall experiment with a merged, loadable checkpoint."""

from pathlib import Path
import tomllib, json
import torch
from src.basic_tokenizer import BasicTokenizer
from src.model import AGI2Model
from src.config import AGI2Config
from src.lora import attach, merge


def run():
    cfg = tomllib.loads(Path("resources/lora.toml").read_text())
    torch.manual_seed(cfg["seed"])
    tok = BasicTokenizer()
    names = "ada ben cal dan eve fay gus hal ivy jay kit leo max ned oli pam ray sam tom uma val wes yan zoe".split()
    templates = ["i am {}. name? ", "call me {}. name? ", "it is {}. name? "]
    tok.fit(["abcdefghijklmnopqrstuvwxyz .?"])
    data = [(t.format(n), n) for t in templates for n in names]
    train = [
        pair for i, pair in enumerate(data) if i // len(names) != i % len(names) % 3
    ]
    test = [pair for pair in data if pair not in train]
    model = AGI2Model(
        AGI2Config(
            vocab_size=tok.vocab_size,
            n_positions=32,
            n_ctx=32,
            n_embd=48,
            n_head=4,
            n_layer=2,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
    )
    folder = Path("trained")
    folder.mkdir(exist_ok=True)

    def fit(rows, steps):
        x = torch.zeros(len(rows), 32, dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, (p, n) in enumerate(rows):
            ids = tok.encode(p + n)
            x[i, : len(ids)] = torch.tensor(ids)
            y[i, len(p) - 1 : len(ids)] = torch.tensor(
                tok.encode(n) + [tok.vocab["<EOS>"]]
            )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"]
        )
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x).transpose(1, 2), y)
            loss.backward()
            opt.step()
        model.eval()

    @torch.no_grad()
    def evaluate():
        outputs = {}
        for p, n in data:
            ids = tok.encode(p)
            for _ in range(4):
                ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
                if ids[-1] == tok.vocab["<EOS>"]:
                    break
            outputs[p] = tok.decode(ids[len(p) :])
        return dict(
            outputs=outputs,
            train=sum(outputs[p] == n for p, n in train),
            test=sum(outputs[p] == n for p, n in test),
        )

    # A generic base can produce all names, without a consistent response policy.
    fit([(p, n) for p, _ in train[:6] for n in names], cfg["base_steps"])
    base = evaluate()
    state = dict(config=model.config, tokenizer=tok, model_type="AGI2Model")
    torch.save(
        dict(**state, model_state_dict=model.state_dict()), folder / "names_base.pt"
    )
    attach(model, cfg["rank"], cfg["alpha"])
    assert evaluate() == base
    fit(train, cfg["steps"])
    tuned = evaluate()
    weights = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(weights, folder / "names_adapter.pt")
    probe = torch.tensor([tok.encode(test[0][0])])
    before = model(probe).detach()
    merge(model)
    err = (model(probe) - before).abs().max().item()
    assert err < 1e-4 and evaluate() == tuned
    torch.save(
        dict(**state, model_state_dict=model.state_dict()), folder / "names_merged.pt"
    )
    result = dict(
        base=base,
        tuned=tuned,
        held_out=test,
        parameters=sum(p.numel() for p in weights.values()),
        merge_error=err,
    )
    print(result)
    Path("adapter_results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
