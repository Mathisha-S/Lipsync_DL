"""Auto-AVSR visual model: loading, training forward (with encoder features) and beam-search decoding.
Model code in espnet/ is from https://github.com/mpc001/auto_avsr (Apache-2.0)."""
import torch

from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask, th_accuracy
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask
from espnet.nets.scorers.length_bonus import LengthBonus

from .data import TextTransform


def build_model(ckpt_path=None, device="cpu", ctc_weight=0.1):
    text = TextTransform()
    model = E2E(len(text.token_list), "video", ctc_weight=ctc_weight)
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location="cpu")
        for key in ("model_state_dict", "state_dict", "model"):  # tolerate wrapped checkpoints
            if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
        print(f"Loaded weights from {ckpt_path}")
    return model.to(device), text


def forward_with_features(model, x, lengths, targets):
    """Same maths as E2E.forward, but also returns the encoder output for the consistency loss.
    x: (B,T,1,88,88) normalised. Returns loss, loss_ctc, loss_att, acc, enc (B,T,768)."""
    padding_mask = make_non_pad_mask(lengths).to(x.device).unsqueeze(-2)
    h = model.frontend(x)
    h = model.proj_encoder(h)
    enc, _ = model.encoder(h, padding_mask)
    loss_ctc, _ = model.ctc(enc, lengths, targets)
    ys_in, ys_out = add_sos_eos(targets, model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, padding_mask)
    loss_att = model.criterion(pred, ys_out)
    loss = model.ctc_weight * loss_ctc + (1 - model.ctc_weight) * loss_att
    acc = th_accuracy(pred.view(-1, model.odim), ys_out, ignore_label=model.ignore_id)
    return loss, loss_ctc, loss_att, acc, enc


def get_beam_search(model, token_list, beam_size=10, ctc_weight=0.1):
    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(token_list))
    weights = {"decoder": 1.0 - ctc_weight, "ctc": ctc_weight, "lm": 0.0, "length_bonus": 0.0}
    return BatchBeamSearch(
        beam_size=beam_size, vocab_size=len(token_list), weights=weights, scorers=scorers,
        sos=model.odim - 1, eos=model.odim - 1, token_list=token_list,
        pre_beam_score_key=None if ctc_weight == 1.0 else "decoder",
    )


@torch.no_grad()
def transcribe(model, text, beam_search, x):
    """x: (T,1,88,88) normalised single clip -> predicted string."""
    model.eval()
    dev = next(model.parameters()).device
    h = model.proj_encoder(model.frontend(x.unsqueeze(0).to(dev)))
    enc, _ = model.encoder(h, None)
    hyps = beam_search(enc.squeeze(0))
    ids = torch.tensor([int(i) for i in hyps[0].asdict()["yseq"][1:]])
    return text.post_process(ids)
