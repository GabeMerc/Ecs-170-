import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN

SPLIT_SEEDS = list(range(10))   # each seed = a new random train/test/val split AND a new weight init
PAPER = {'cora': 80.1, 'citeseer': 67.9, 'pubmed': 78.9}

# filled in from the ablation summaries (best validation accuracy)
FINAL_CONFIG = {
    'cora': dict(normalize_features=True, hidden_dims=(128,), dropout=0.8, max_epoch=400, patience=30),
    'citeseer': dict(normalize_features=True, hidden_dims=(128,), dropout=0.8, max_epoch=400, patience=30),
    'pubmed': dict(normalize_features=True, hidden_dims=(128,), dropout=0.8, max_epoch=400, patience=30),
}

datasets = sys.argv[1:] or ['cora', 'citeseer', 'pubmed']

for DATASET in datasets:
    result_path = "../../result/stage_5_result/" + DATASET + "/"
    os.makedirs(result_path, exist_ok=True)
    configuration = dict(FINAL_CONFIG[DATASET])
    normalize = configuration.pop('normalize_features', False)
    runs = []

    for seed in SPLIT_SEEDS:
        loader = Dataset_Loader(seed=seed, dName=DATASET, dDescription="Stage 5 " + DATASET)
        loader.dataset_name = DATASET
        loader.dataset_source_folder_path = "../../data/stage_5_data/" + DATASET
        loader.normalize_features = normalize
        data = loader.load()
        graph = data['graph']

        GCN = Method_GCN("final_seed" + str(seed), "", graph['X'].shape[1], int(graph['y'].max()) + 1,
                         seed=seed, **configuration)
        GCN.data = data
        results = GCN.run()
        true_y, pred_y = results['true_y'], results['pred_y']
        runs.append({
            'seed': seed,
            'epochs': len(results['history']['epoch']),
            'best_epoch': GCN.best_epoch,
            'accuracy': accuracy_score(true_y, pred_y),
            'precision': precision_score(true_y, pred_y, average='weighted', zero_division=0),
            'recall': recall_score(true_y, pred_y, average='weighted', zero_division=0),
            'f1': f1_score(true_y, pred_y, average='weighted', zero_division=0),
            'history': results['history'],
        })

    # learning curves of the first split (seed 0)
    h = runs[0]['history']
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor='white')
    ax_loss.plot(h['epoch'], h['loss'], label='Train')
    ax_loss.plot(h['epoch'], h['val_loss'], label='Validation')
    ax_loss.plot(h['epoch'], h['test_loss'], label='Test')
    ax_loss.set_xlabel('Epoch'); ax_loss.set_ylabel('Cross-Entropy Loss')
    ax_loss.set_title(DATASET.capitalize() + ': Loss'); ax_loss.grid(True, alpha=0.3); ax_loss.legend()
    ax_acc.plot(h['epoch'], h['accuracy'], label='Train')
    ax_acc.plot(h['epoch'], h['val_accuracy'], label='Validation')
    ax_acc.plot(h['epoch'], h['test_accuracy'], label='Test')
    ax_acc.set_xlabel('Epoch'); ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title(DATASET.capitalize() + ': Accuracy'); ax_acc.grid(True, alpha=0.3); ax_acc.legend()
    fig.tight_layout()
    fig.savefig(result_path + "final_learning_curves.png", dpi=200, facecolor='white')
    plt.close(fig)

    lines = [f"Final GCN on {DATASET}: {configuration}, normalize_features={normalize}",
             f"{'Seed':>4}{'Epochs':>8}{'BestEp':>8}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}"]
    for r in runs:
        lines.append(f"{r['seed']:>4}{r['epochs']:>8}{str(r['best_epoch']):>8}{r['accuracy']:>10.4f}"
                     f"{r['precision']:>11.4f}{r['recall']:>9.4f}{r['f1']:>8.4f}")
    lines.append("")
    for m in ['accuracy', 'precision', 'recall', 'f1']:
        v = np.array([r[m] for r in runs]) * 100
        lines.append(f"{m:>10}: {v.mean():.1f} +- {v.std():.1f}")
    lines.append(f"Paper (GCN, rand. splits) accuracy: {PAPER[DATASET]}")
    open(result_path + "final_summary.txt", "w").write("\n".join(lines) + "\n")
    json.dump([{k: v for k, v in r.items()} for r in runs], open(result_path + "final_runs.json", "w"))
    print("\n".join(lines))