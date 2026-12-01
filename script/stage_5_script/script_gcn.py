'''
Stage 5-3 / 5-4: train GCN configurations on one dataset, evaluate on the test set, save curves + results.
Run from inside script/stage_5_script/ (same as the stage 3 scripts).
5-3: DATASET = 'cora'.  5-4: re-run with 'citeseer' and 'pubmed'.
Each entry in trial_runs is one model configuration -> also gives the ablation table for report section 3.7.
Pick the best configuration by VALIDATION accuracy (idx_val), never by test accuracy.
'''

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_3_code.Evaluate_Accuracy import Evaluate_Accuracy

DATASET = 'cora'   # 'cora' | 'citeseer' | 'pubmed'
result_path = "../../result/stage_5_result/" + DATASET + "/"
SEEDS = [42]       # use e.g. [42, 1, 2, 3] for mean ± std in the final report numbers


trial_runs = {
    # Kipf & Welling defaults: 2 layers, 16 hidden, dropout 0.5, lr 0.01, wd 5e-4, 200 epochs, raw features
    "baseline": dict(normalize_features=False),

    # row-normalized features
    "rownorm": dict(normalize_features=True),

    # + early stopping on validation loss
    "rownorm_es": dict(normalize_features=True, max_epoch=400, patience=30),

    # wider hidden layer
    "h64_es": dict(normalize_features=True, hidden_dims=(64,), max_epoch=400, patience=30),

    # wider + more dropout
    "h64_do07_es": dict(normalize_features=True, hidden_dims=(64,), dropout=0.7, max_epoch=400, patience=30),

    # 3 layers (two hidden layers)
    "h64x2_es": dict(normalize_features=True, hidden_dims=(64, 64), max_epoch=400, patience=30),

    # ELU activation instead of ReLU
    "h64_elu_es": dict(normalize_features=True, hidden_dims=(64,), activation='elu', max_epoch=400, patience=30),

    # BEST PERFORMING FOR NOW: 128 hidden, dropout 0.8, early stopping
    "h128_do08_es": dict(normalize_features=True, hidden_dims=(128,), dropout=0.8, max_epoch=400, patience=30),
}

# load once per feature setting (the split is the same either way: seed 42)
datasets = {}
for normalize in sorted({cfg.get('normalize_features', False) for cfg in trial_runs.values()}):
    dataset_loader = Dataset_Loader(seed=42, dName=DATASET, dDescription="Stage 5 " + DATASET)
    dataset_loader.dataset_name = DATASET
    dataset_loader.dataset_source_folder_path = "../../data/stage_5_data/" + DATASET
    dataset_loader.normalize_features = normalize
    datasets[normalize] = dataset_loader.load()

summary_metrics = []

for name, configuration in trial_runs.items():
    configuration = dict(configuration)
    data = datasets[configuration.pop('normalize_features', False)]
    graph = data['graph']
    in_features = graph['X'].shape[1]
    num_classes = int(graph['y'].max()) + 1

    for seed in SEEDS:
        run_name = name if len(SEEDS) == 1 else name + "_seed" + str(seed)
        GCN = Method_GCN(run_name, "", in_features, num_classes, seed=seed, **configuration)
        GCN.data = data
        results = GCN.run()
        history = results['history']   # keys: epoch, loss, accuracy, val_loss, val_accuracy, test_loss, test_accuracy

        evaluator = Evaluate_Accuracy(run_name + " evaluator", "")
        evaluator.data = results
        scores = evaluator.evaluate_weighted_suite(plot_save_path=result_path + run_name + "_train_convergence.png")

        # validation accuracy at the restored (best-val) weights = last entry if no early stop, else best_epoch
        val_index = (GCN.best_epoch - 1) if GCN.best_epoch else -1
        summary_metrics.append((run_name, len(history['epoch']), history['val_accuracy'][val_index], scores))




with open(result_path + "summary.txt", "w") as f:
    f.write(f"{'Run':<22}{'Epochs':>8}{'Val Acc':>9}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}\n")
    for run_name, epochs, val_acc, scores in summary_metrics:
        f.write(f"{run_name:<22}{epochs:>8}{val_acc:>9.4f}{scores['accuracy']:>10.4f}{scores['precision_weighted']:>11.4f}"
                f"{scores['recall_weighted']:>9.4f}{scores['f1_weighted']:>8.4f}\n")
print(open(result_path + "summary.txt").read())


