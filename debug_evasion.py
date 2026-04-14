import sys
sys.path.insert(0, '.')
import torch
import json
from model.advfusion import AdvFusion
from data.dataset import load_cicids_data
from data.evasion_generator import apply_attack_full, ATTACK_TYPES
from utils.common import get_device

device = get_device()

# Load test data
train_ds, val_ds, test_ds = load_cicids_data('save/processed/cicids2017_tuesday.json')
print(f"Test set: {len(test_ds)} samples")
print(f"Benign: {sum(1 for s in test_ds.samples if s['label']==0)}")
print(f"Attack: {sum(1 for s in test_ds.samples if s['label']==1)}")

# Load model
model = AdvFusion().to(device)
model.load_pretrained('save/stage3/stage3_best.pt')
model.eval()

# Test on clean samples first
loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in loader:
        outputs = model(batch['seq'].to(device), batch['nonseq'].to(device), batch['interact'].to(device))
        preds = outputs['logits'].argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(batch['label'].tolist())

print(f"\nClean performance:")
print(f"  Predictions: {sum(all_preds)} malicious, {len(all_preds)-sum(all_preds)} benign")
print(f"  Labels: {sum(all_labels)} malicious, {len(all_labels)-sum(all_labels)} benign")

# Now test one evasion attack
attack_type = 'random_delaying'
intensity = 0.3
segment_len = 100

all_preds_evasion, all_labels_evasion = [], []
with torch.no_grad():
    for i, s in enumerate(test_ds):
        label = s['label'].item()
        seq_orig = s['seq']
        nonseq_orig = s['nonseq']
        interact_orig = s['interact']

        if label != 0:
            # Apply evasion to the dict representation
            s_dict = {'seq_feature': seq_orig.numpy().tolist(), 'nonseq_feature': nonseq_orig.numpy().tolist(),
                      'interact_feature': interact_orig.numpy().tolist(), 'len': segment_len, 'label': label}
            attacked = apply_attack_full(s_dict, attack_type, intensity, segment_len)
            seq_feat = attacked['seq_feature']
            if len(seq_feat) < segment_len:
                seq_feat = seq_feat + [[0, 0]] * (segment_len - len(seq_feat))
            seq = torch.tensor([seq_feat], dtype=torch.long).to(device)
            nonseq = torch.tensor([attacked['nonseq_feature']], dtype=torch.float32).to(device)
            interact = torch.tensor([attacked['interact_feature']], dtype=torch.float32).to(device)
        else:
            seq = seq_orig.unsqueeze(0).to(device)
            nonseq = nonseq_orig.unsqueeze(0).to(device)
            interact = interact_orig.unsqueeze(0).to(device)

        outputs = model(seq, nonseq, interact)
        logits = outputs['logits'][0]
        pred = logits.argmax().item()
        all_preds_evasion.append(pred)
        all_labels_evasion.append(label)

        if i < 5:
            print(f"Sample {i}: label={label}, pred={pred}, logits=[{logits[0]:.4f}, {logits[1]:.4f}]")

print(f"\nEvasion performance ({attack_type}):")
print(f"  Predictions: {sum(all_preds_evasion)} malicious, {len(all_preds_evasion)-sum(all_preds_evasion)} benign")
print(f"  Labels: {sum(all_labels_evasion)} malicious, {len(all_labels_evasion)-sum(all_labels_evasion)} benign")
