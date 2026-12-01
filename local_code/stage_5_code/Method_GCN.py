

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
import torch
from torch import nn
import numpy as np


class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, H, A_hat):
        support = H @ self.weight  # (N, in) @ (in, out) -> (N, out)
        out = torch.spmm(A_hat, support)  # each node sums its neighbours' rows
        if self.bias is not None:
            out = out + self.bias
        return out

class Method_GCN(method, nn.Module):
    data = None

    def __init__(self, mName, mDescription, in_features, num_classes,
                 hidden_dims=(16,),          # one entry per hidden layer: (16,) = 2-layer GCN, (64, 64) = 3-layer
                 dropout=0.5,
                 learning_rate=0.01,
                 weight_decay=5e-4,
                 max_epoch=200,
                 activation='relu',          # 'relu' | 'leaky_relu' | 'elu'
                 patience=0,                 # early stopping on validation loss; 0 = off (train all max_epoch)
                 seed=42):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epoch = max_epoch
        self.activation = activation
        self.patience = patience
        self.seed = seed

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)


        dims = [in_features] + self.hidden_dims + [num_classes]
        self.layers = nn.ModuleList([GraphConvolution(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.drop = nn.Dropout(self.dropout)
        activations = {'relu': nn.ReLU(), 'leaky_relu': nn.LeakyReLU(0.2), 'elu': nn.ELU()}
        if activation not in activations:
            raise ValueError('unknown activation ' + str(activation))
        self.act = activations[activation]


        self.device = torch.device('cpu')

    def forward(self, X, A_hat):
        x = self.drop(X)
        for layer in self.layers[:-1]:
            x = self.act(layer(x, A_hat))
            x = self.drop(x)
        return self.layers[-1](x, A_hat)

    def _evaluate(self, output, y, idx, loss_function):
        loss = loss_function(output[idx], y[idx]).item()
        acc = (output[idx].argmax(1) == y[idx]).float().mean().item()
        return loss, acc

    def train_model(self, X, y, A_hat, idx_train, idx_test, idx_val=None):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_function = nn.CrossEntropyLoss()
        self.to(self.device)
        X, y, A_hat = X.to(self.device), y.to(self.device), A_hat.to(self.device)
        idx_train, idx_test = idx_train.to(self.device), idx_test.to(self.device)
        use_val = idx_val is not None and len(idx_val) > 0
        if use_val:
            idx_val = idx_val.to(self.device)
        self.history = {'epoch': [], 'loss': [], 'accuracy': [], 'test_loss': [], 'test_accuracy': [],
                        'val_loss': [], 'val_accuracy': []}

        best_val_loss, best_state, epochs_without_improvement = float('inf'), None, 0
        self.best_epoch = None

        for epoch in range(self.max_epoch):
            # full-batch training step: the whole graph goes through, loss only on training nodes
            self.train()
            output = self.forward(X, A_hat)
            loss = loss_function(output[idx_train], y[idx_train])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # evaluation for the learning curves (dropout off)
            self.eval()
            with torch.no_grad():
                output = self.forward(X, A_hat)
                train_loss, train_acc = self._evaluate(output, y, idx_train, loss_function)
                test_loss, test_acc = self._evaluate(output, y, idx_test, loss_function)
                val_loss, val_acc = self._evaluate(output, y, idx_val, loss_function) if use_val else (float('nan'), float('nan'))

            self.history['epoch'].append(epoch + 1)
            self.history['loss'].append(train_loss)
            self.history['accuracy'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_accuracy'].append(test_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_acc)

            if (epoch + 1) % 10 == 0:
                print('Epoch:', epoch + 1, 'Loss:', round(train_loss, 4), 'Accuracy:', round(train_acc, 4),
                      'Val Acc:', round(val_acc, 4), 'Test Loss:', round(test_loss, 4), 'Test Accuracy:', round(test_acc, 4))

            # early stopping: keep the weights from the epoch with the lowest VALIDATION loss (never test)
            if self.patience > 0 and use_val:
                if val_loss < best_val_loss:
                    best_val_loss, epochs_without_improvement = val_loss, 0
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    self.best_epoch = epoch + 1
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.patience:
                        print('Early stopping at epoch', epoch + 1, '- restoring weights from epoch', self.best_epoch)
                        break

        if best_state is not None:
            self.load_state_dict(best_state)

    def test(self, X, A_hat, idx_test):
        self.eval()
        with torch.no_grad():
            output = self.forward(X.to(self.device), A_hat.to(self.device))
        return output[idx_test.to(self.device)].argmax(1).cpu()

    def get_embedding(self, X, A_hat):
        # node embeddings = output of the last hidden layer (after activation), e.g. for a t-SNE plot
        self.eval()
        with torch.no_grad():
            x, A_hat = X.to(self.device), A_hat.to(self.device)
            for layer in self.layers[:-1]:
                x = self.act(layer(x, A_hat))
            return x.cpu()

    def run(self):
        print('method running...')
        graph = self.data['graph']
        split = self.data['train_test_val']
        X, y, A_hat = graph['X'], graph['y'], graph['utility']['A']
        idx_train, idx_test, idx_val = split['idx_train'], split['idx_test'], split.get('idx_val')

        print('start training...')
        self.train_model(X, y, A_hat, idx_train, idx_test, idx_val)
        print('start testing...')
        pred_y = self.test(X, A_hat, idx_test)
        # same return shape as stage 3, so Evaluate_Accuracy can be reused
        return {'pred_y': pred_y, 'true_y': y[idx_test], 'history': self.history}
