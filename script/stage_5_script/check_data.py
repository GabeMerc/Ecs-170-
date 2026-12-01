import torch
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

for name in ['cora', 'citeseer', 'pubmed']:
    loader = Dataset_Loader(seed=42, dName=name)
    loader.dataset_name = name
    loader.dataset_source_folder_path = f'../../data/stage_5_data/{name}'
    d = loader.load()
    g, s = d['graph'], d['train_test_val']
    print(name, 'X', tuple(g['X'].shape), 'A', tuple(g['utility']['A'].shape), 'edges', len(g['edge']))
    print('  train per class', torch.bincount(g['y'][s['idx_train']]).tolist())
    print('  test  per class', torch.bincount(g['y'][s['idx_test']]).tolist())

    X = g['X']
    print('  classes', sorted(set(open(f'{loader.dataset_source_folder_path}/node').read().split('\n')[i].split('\t')[-1]
                                  for i in range(len(g['y'])))))
    print('  feature values: min', X.min().item(), 'max', X.max().item(),
          '| binary' if set(X.unique().tolist()) <= {0.0, 1.0} else '| real-valued (TF-IDF)')
    print('  avg nonzero features per node', round((X != 0).sum(1).float().mean().item(), 1))
    print('  avg degree', round(2 * len(g['edge']) / X.shape[0], 2))