"""Read-only checkpoint diagnosis; no optimizer or training."""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

M = importlib.import_module('35_lead_sz_leave_one_dataset_out')


def summary(x):
    x = x.detach().float().cpu()
    flat = x.flatten(1)
    return {'shape': list(x.shape), 'rms': float(x.square().mean().sqrt()),
            'sample_std_rms': float(flat.var(0, unbiased=False).mean().sqrt())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--fold', type=int, default=0)
    a = p.parse_args()
    root = M.ROOT / 'output_Test/sz_leave_one_dataset_out_v2/cwt_cnn_lead_aligned/baseline/target_RepOD-SZ'
    paths = list(root.glob(f'seed{a.seed}_fold{a.fold}_*/metrics.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected one run, found {len(paths)}')
    run = paths[0].parent
    metrics = json.loads(paths[0].read_text())
    sys.path.insert(0, str(M.core.LEAD))
    model = M.AlignedMatrixLEAD()
    model.load_state_dict(torch.load(run / 'checkpoint.pth', map_location='cpu', weights_only=True))
    model.eval()
    data = M.Data(M.ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s',
                  M.ROOT / 'LEAD-Model/dataset/HarmonizedSZ', 80)
    result = {'run': str(run), 'seed': a.seed, 'fold': a.fold, 'groups': {}}
    with torch.inference_mode():
        for name in M.SOURCES:
            ids = set(metrics['val_subject_ids'].get(name, metrics['target_subject_ids']))
            selected = [next(r for r in data.rows[name] if r['label'] == label and r['subject_id'] in ids)
                        for label in (0, 1)]
            x = torch.from_numpy(np.concatenate([data.subject(r)[:4] for r in selected]))
            image = M.CWTCNN.matrix(x)
            b, c, f, t = image.shape
            cnn = model.patch_cnn(image.reshape(b*c, 1, f, t)).squeeze(2).transpose(1, 2).reshape(b,c,8,128)
            position = model.lead.embedding.pos_embedding[:, :8].reshape(1,1,8,128)
            coords = torch.tensor(model.lead.embedding.coords, dtype=x.dtype)
            channel = model.lead.embedding.channel_embedding(coords).reshape(1,c,1,128)
            z = model.token_norm(cnn + position + channel).reshape(b,c*8,128)
            teacher = model.lead.embedding(x, torch.full((b,), 200.))
            layers = []
            for layer in model.lead.encoder.attn_layers:
                z, _, _ = layer(z)
                layers.append(summary(z))
            z = model.lead.encoder.norm(z)
            cls = z.reshape(b,c,8,128)[:,:,-1]
            logits = model.lead.disease_head(F.gelu(cls).flatten(1))
            probs = logits.softmax(1)[:,1]
            norm_cnn = F.layer_norm(cnn.flatten(1,2), (128,))
            norm_teacher = F.layer_norm(teacher, (128,))
            result['groups'][name] = {'subject_ids': [r['subject_id'] for r in selected],
                'input': summary(x), 'matrix': summary(image), 'cnn': summary(cnn),
                'teacher_tokens': summary(teacher), 'encoder_layers': layers,
                'probabilities_hc_then_sz': probs.tolist(),
                'teacher_token_variation': summary(norm_teacher),
                'cnn_token_variation': summary(norm_cnn),
                'embedding_alignment_mse': float(F.mse_loss(norm_cnn, norm_teacher)),
                'classification_ce': float(F.cross_entropy(logits, torch.tensor([0]*4+[1]*4)))}
    output = M.ROOT / 'output_Test/matrix_collapse_diagnosis'
    output.mkdir(exist_ok=True)
    path = output / f'seed{a.seed}_fold{a.fold}.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
