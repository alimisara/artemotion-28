"""A shared multisource prediction head for frozen artwork representations."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from research.st2.model import SCENARIO


class TransferHead(nn.Module):
    def __init__(self, language_count, visual_size, n_styles, n_artists):
        super().__init__()
        self.source = nn.Parameter(torch.randn(language_count, 10) * .18)
        self.destination = nn.Parameter(torch.randn(language_count, 12) * .18)
        self.context = nn.Sequential(nn.Linear(4 * language_count + 7, 58), nn.LayerNorm(58),
                                     nn.GELU(), nn.Dropout(.16), nn.Linear(58, 36), nn.GELU())
        self.anchor = nn.Parameter(torch.zeros(language_count))
        self.vis = (nn.Sequential(nn.Dropout(.20), nn.Linear(visual_size, 20), nn.GELU(),
                                  nn.Dropout(.20)) if visual_size else None)
        self.style = nn.Embedding(n_styles, 8, padding_idx=0) if n_styles else None
        self.artist = nn.Embedding(n_artists, 10, padding_idx=0) if n_artists else None
        self.project = nn.Sequential(
            nn.Linear(36 + 12 + 10 + 20 * bool(visual_size) + 18 * bool(n_styles), 40),
            nn.GELU(), nn.Dropout(.17), nn.Linear(40, 1))

    def forward(self, votes, revealed, known, previous, visual, style, artist):
        count = revealed.sum(1, keepdim=True).clamp(min=1)
        p = (votes * revealed).sum(1, keepdim=True) / count
        residual = (votes - previous) * revealed
        shift = residual.sum(1, keepdim=True) / count
        variance = ((votes - p).square() * revealed).sum(1, keepdim=True) / count
        source = torch.cat([
            residual * 3, revealed.float(), known.float(), (2 * votes - 1).square() * revealed,
            p, shift, variance.sqrt(), count.float().log(), known.sum(1, keepdim=True).float().log1p(),
            ((votes >= .99) * revealed).sum(1, keepdim=True) / count,
            ((votes <= .01) * revealed).sum(1, keepdim=True) / count,
        ], dim=1)
        shared = self.context(source)
        pooled = (residual @ self.source) / count
        group = [shared, pooled]
        if self.vis is not None:
            group.append(self.vis(visual))
        if self.style is not None:
            group.extend([self.style(style), self.artist(artist)])
        joined = torch.cat(group, dim=1)
        output = torch.cat([joined[:, None].expand(-1, votes.shape[1], -1),
                            self.destination[None].expand(len(votes), -1, -1)], dim=2)
        base = (previous + .72 * shift).clamp(.035, .965).logit()
        return self.project(output).squeeze(2) + base + self.anchor


def embedding(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["x"] if "x" in data else data["features"]
        names = data["paintings"]
    if names.ndim != 1 or x.ndim != 2 or len(names) != len(x):
        raise ValueError(f"{path}: expected painting IDs and a matching feature matrix")
    ids = pd.Index(names.astype(str))
    if ids.has_duplicates or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected unique painting IDs and finite features")
    return pd.DataFrame(x.astype("float32"), index=ids)


def descriptor(fit, query, frames, dimensions):
    transformed = []
    for frame in frames:
        if not fit.isin(frame.index).all() or not query.isin(frame.index).all():
            raise ValueError("Some paintings lack the selected embedding")
        z = frame.loc[fit].to_numpy()
        zp = frame.loc[query].to_numpy()
        scaler = StandardScaler().fit(z)
        transformed.append((scaler.transform(z), scaler.transform(zp)))
    full, test = [np.column_stack([pair[i] / np.sqrt(pair[i].shape[1]) for pair in transformed])
                  for i in (0, 1)]
    encoder = PCA(n_components=dimensions, whiten=True, random_state=62).fit(full)
    return [encoder.transform(x).clip(-5,5).astype("float32") for x in (full,test)]


def categorical(fit, query, min_count):
    data = pd.Series(fit)
    categories = pd.Index(sorted(data.value_counts().loc[lambda count: count >= min_count].index))
    return (categories.get_indexer(fit) + 1, categories.get_indexer(query) + 1, len(categories) + 1)


def panel(frame, idx, lang, col, languages):
    return frame.pivot(index=idx, columns=lang, values=col).reindex(columns=languages)


def fit_predict(train, all_train, reveal, languages, encoders, styles, device, trial):
    groups = panel(train, "painting", "language", "p_positive", languages)
    groups = groups.loc[groups.notna().sum(1).ge(2)]
    fitting = all_train.loc[all_train.painting.isin(groups.index)]
    labels = panel(fitting, "painting", "language", "p_positive", languages).reindex(groups.index)
    counts = panel(fitting, "painting", "language", "n", languages).reindex(groups.index)
    split = groups.notna().to_numpy()
    prior = groups.mean().fillna(groups.stack().mean()).to_numpy()
    votes = torch.tensor(labels.fillna(.5).to_numpy(), device=device, dtype=torch.float32)
    counts = torch.tensor(counts.fillna(0).to_numpy(), device=device, dtype=torch.float32)
    known = torch.tensor(split, device=device)
    prior = torch.tensor(prior, device=device, dtype=torch.float32)[None]
    sample_size = known.sum(1, keepdim=True) // 2
    frequency = known.sum(0).clamp(min=10).float()
    weights = (frequency / frequency.median()).pow(-.14).clamp(max=3)
    source = panel(reveal.sources, SCENARIO, "source_language", "source_p_positive", languages)
    query = source.index.get_level_values("painting")
    target = panel(reveal.targets.assign(present=True), SCENARIO, "target_language",
                   "present", languages).reindex(source.index)
    exposed = torch.tensor(source.fillna(.5).to_numpy(), device=device, dtype=torch.float32)
    visible = torch.tensor(source.notna().to_numpy(), device=device)
    eligible = visible | torch.tensor(target.notna().to_numpy(), device=device)
    triples = reveal.triples if not reveal.triples.empty else reveal.sources.merge(reveal.targets, on=SCENARIO)
    row = source.index.get_indexer(pd.MultiIndex.from_frame(triples[SCENARIO]))
    lang = languages.get_indexer(triples.target_language)
    fit_styles, query_styles, style_n = categorical(styles.loc[groups.index].to_numpy(),
                                                      styles.loc[query].to_numpy(), 3)
    fit_artists, query_artists, artist_n = categorical(groups.index.str.split("_",n=1).str[0],
                                                        query.str.split("_",n=1).str[0], 3)
    fit_styles, query_styles, fit_artists, query_artists = [
        torch.as_tensor(x, device=device, dtype=torch.long)
        for x in (fit_styles, query_styles, fit_artists, query_artists)]
    frames = [encoders[name] for name in trial["encoders"]]
    meta = trial["metadata"]
    dimensions = trial["dimensions"]
    arrays = (descriptor(groups.index, query, frames, dimensions)
              if frames else [np.empty((len(index), 0), dtype="float32")
                              for index in (groups.index, query)])
    x, xp = [torch.tensor(z, device=device, dtype=torch.float32) for z in arrays]
    predictions = {}
    seed = trial["seed"]
    schedule = trial["epochs"]
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 99)
    head = TransferHead(len(languages), x.shape[1], style_n if meta else 0,
                        artist_n if meta else 0).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=trial["lr"], weight_decay=trial["weight_decay"])
    for epoch in range(1, max(schedule) + 1):
        head.train()
        random = torch.rand(votes.shape, device=device, generator=rng)
        mask = random.masked_fill(~known, 2).argsort(1).argsort(1) < sample_size
        w = torch.where(known, 1, .18 * counts / 5) * ~mask * weights
        for ix in torch.randperm(len(votes), device=device, generator=rng).split(160):
            q = head(votes[ix], mask[ix], known[ix], prior, x[ix], fit_styles[ix], fit_artists[ix])
            loss = (F.binary_cross_entropy_with_logits(q, votes[ix], reduction="none") * w[ix]).sum() / w[ix].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in schedule:
            head.eval()
            with torch.inference_mode():
                output = head(exposed, visible, eligible, prior, xp, query_styles, query_artists)
                predictions[f"epoch_{epoch}"] = output.sigmoid().cpu().numpy()[row, lang]
    return triples.assign(**predictions), list(predictions)
