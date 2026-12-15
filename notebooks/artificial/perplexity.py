import math
from pathlib import Path

import pandas as pd


def pilot_perplexity(batches, full_scores, output, cache_dir=None):
    """Reuse the full-run scores and evaluate only missing pilot reviews."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = pd.read_csv(full_scores, keep_default_na=False)
    assert base.ppl_revision.nunique() == base.ppl_model.nunique() == base.ppl_max_tokens.nunique() == 1
    model_id = base.ppl_model.iloc[0]
    revision = base.ppl_revision.iloc[0]
    max_tokens = int(base.ppl_max_tokens.iloc[0])
    scored = pd.concat([frame[['id', 'text', 'source', 'label']].assign(batch=name)
                        for name, frame in batches.items()], ignore_index=True)
    by_group = scored.groupby(['batch', 'source', 'label']).size()
    if len(scored) != 900 or len(by_group) != 18 or not by_group.eq(50).all():
        raise ValueError('Ожидаются три партии по 300 отзывов: по 50 на источник и метку')
    known = pd.to_numeric(base.perplexity, errors='coerce')
    values = {text: score for text,score in zip(base.text, known) if math.isfinite(score)}
    missing = scored.loc[~scored.text.isin(values), 'text'].drop_duplicates().tolist()
    if missing:
        kwargs = {'revision': revision, 'cache_dir': cache_dir}
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'right'
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float16 if device == 'cuda' else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kwargs).to(device).eval()
        with torch.inference_mode():
            for start in range(0, len(missing), 32):
                part = missing[start:start + 32]
                pack = tokenizer(part, padding=True, truncation=True, max_length=max_tokens, return_tensors='pt').to(device)
                logits = model(**pack).logits[:, :-1, :].float()
                targets = pack.input_ids[:, 1:]
                mask = pack.attention_mask[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                       reduction='none').reshape(targets.shape)
                counts = mask.sum(1)
                ppl = torch.exp((loss * mask).sum(1) / counts.clamp(min=1)).cpu().tolist()
                values.update({text: v if n and math.isfinite(v) else float('nan')
                               for text,v,n in zip(part, ppl, counts.cpu().tolist())})
    scored['perplexity'] = scored.text.map(values)
    scored['ppl_model'], scored['ppl_revision'], scored['ppl_max_tokens'] = model_id, revision, max_tokens
    summary = scored.groupby('batch', sort=False).perplexity.agg(
        reviews='size', scored='count', median='median', p90=lambda x: x.quantile(.9)).reset_index()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scored.drop(columns='text').to_csv(output/'pilot_perplexity.csv', index=False)
    summary.to_csv(output/'pilot_perplexity_summary.csv', index=False)
    return summary
