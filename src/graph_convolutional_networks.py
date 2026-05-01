# Auto-exported from notebooks/graph_convolutional_networks.ipynb

# Run the notebook version for the most readable workflow.



# Graph Convolutional Networks for Node and Graph Classification


# Setup

import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import matplotlib.pyplot as plt
from scipy import sparse
from torch_geometric.datasets import Planetoid, TUDataset


# Cora citation network

from torch_geometric.datasets import Planetoid
data = Planetoid(root='data/Planetoid', name='Cora')[0]

# Basic graph statistics
print(data.num_nodes)

# Number of edges
print(data.num_edges)

# Node feature dimension
print(data.num_node_features)

# Number of classes
print(data.y.max().item() + 1)

# Verify whether the edge index represents an undirected graph
print(data.is_undirected())

import numpy as np
from scipy import sparse

num_nodes = data.num_nodes
source = data.edge_index[0]
target = data.edge_index[1]
values = np.ones(source.shape[0], dtype=np.float32)

adjacency_sparse = sparse.coo_matrix((values, (source, target)), shape=(num_nodes, num_nodes), dtype=np.float32)
degrees = np.array(adjacency_sparse.sum(axis=0)).flatten()
degree_sparse = sparse.diags(degrees, dtype=np.float32)


# Normalized adjacency preprocessing

# Add self-loops
A_tilde = adjacency_sparse + sparse.eye(num_nodes)

# Compute degree values
D_tilde = np.array(A_tilde.sum(axis=0)).flatten()

# Compute degree values^-0.5
D_tilde_inv_sqrt = np.power(D_tilde, -0.5)

# Convert degree values into a diagonal sparse matrix
D_tilde_inv_sqrt = sparse.diags(D_tilde_inv_sqrt, dtype=np.float32)

# Compute normalized adjacency
A_hat = D_tilde_inv_sqrt @ A_tilde @ D_tilde_inv_sqrt

# Convert back to COO format
A_hat = A_hat.tocoo()

A_hat_tensor = torch.sparse_coo_tensor(torch.from_numpy(np.vstack((A_hat.row, A_hat.col))), torch.from_numpy(A_hat.data), size=A_hat.shape, dtype=torch.float)


# GCN layers and model architecture

import torch.nn as nn
import torch.nn.init as init

class GCNLayer(nn.Module):
  def __init__(self, in_features, out_features):
    super(GCNLayer, self).__init__()
    self.weight = nn.Parameter(torch.empty((in_features, out_features)))
    init.kaiming_uniform_(self.weight)

  def forward(self, X, A_hat):
    XW = torch.mm(X, self.weight)
    Z = torch.spmm(A_hat, XW)
    return Z

num_hidden = 100

gcn_layer = GCNLayer(data.num_features, num_hidden)
output = gcn_layer.forward(data.x, A_hat_tensor)
print(output.shape)

class GCN(nn.Module):
  def __init__(self, in_features, hidden_dim, out_features):
    super(GCN, self).__init__()
    self.layer1 = GCNLayer(in_features, hidden_dim)
    self.layer2 = GCNLayer(hidden_dim, out_features)

  def forward(self, X, A_hat):
    X = self.layer1(X, A_hat)
    X = torch.relu(X)
    X = self.layer2(X, A_hat)
    return X


# Semi-supervised node classification

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = data.to(device)
A_hat_tensor = A_hat_tensor.to(device)

num_classes = data.y.max().item() + 1
net = GCN(data.num_features, 32, num_classes).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

epochs = 100
train_losses = []
val_accuracies = []

for epoch in range(epochs):
  # Training
  net.train()
  optimizer.zero_grad()
  output = net(data.x, A_hat_tensor)
  loss = criterion(output[data.train_mask], data.y[data.train_mask])
  loss.backward()
  optimizer.step()
  train_losses.append(loss.item())

  # Validation
  net.eval()
  with torch.no_grad():
    output = net(data.x, A_hat_tensor)
    pred = output.argmax(dim=1)
    correct = (pred[data.val_mask] == data.y[data.val_mask]).sum().item()
    accuracy = correct / data.val_mask.sum().item()
    val_accuracies.append(accuracy)

print(f"Train loss: {loss.item()}, Val accuracy: {accuracy}")

# Test model
net.eval()
with torch.no_grad():
  output = net(data.x, A_hat_tensor)
  pred = output.argmax(dim=1)
  correct = (pred[data.test_mask] == data.y[data.test_mask]).sum().item()
  accuracy = correct / data.test_mask.sum().item()

print(f"Test Accuracy: {accuracy}")

import matplotlib.pyplot as plt
plt.plot(train_losses, label='Train loss')
plt.plot(val_accuracies, label='Validation accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.show()


# The trained two-layer GCN reached roughly 76% test accuracy in the original run. This is close to the classic Cora benchmark range for a compact implementation, and the learning curves suggested that the model converged before the full 100 epochs.

print(data.train_mask.sum().item(), data.val_mask.sum().item(), data.test_mask.sum().item())


# The setup is semi-supervised because only a small subset of nodes contributes labeled training loss, while the graph structure and node features from the full network are still used during message passing. This lets predictions benefit from neighboring nodes even when many labels are withheld.


# PROTEINS graph classification

from torch_geometric.datasets import TUDataset
dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)


print(f"Number of graphs (proteins): {len(dataset)}")

# Inspect one example graph
data = dataset[0]

print(f"Number of nodes in example graph: {data.num_nodes}")
print(f"Number of edges in example graph: {data.num_edges}")
print(f"Number of node features: {data.num_node_features}")
print(f"Graph label: {data.y.item()}")

import torch
torch.random.manual_seed(0)
indices = torch.randperm(len(dataset))

n = len(indices)
n_train = int(0.8 * n)
n_valid = int(0.1 * n)

train_dataset = dataset[indices[:n_train]]
valid_dataset = dataset[indices[n_train:n_train + n_valid]]
test_dataset = dataset[indices[n_train + n_valid:]]

print(len(train_dataset), len(valid_dataset), len(test_dataset))


def get_normalized_adjacency(data):
    num_nodes = data.num_nodes
    source = data.edge_index[0]
    target = data.edge_index[1]

    values = np.ones(source.shape[0], dtype=np.float32)

    adjacency_sparse = sparse.coo_matrix(
        (values, (source, target)),
        shape=(num_nodes, num_nodes),
        dtype=np.float32
    )

    A_tilde = adjacency_sparse + sparse.eye(num_nodes, dtype=np.float32)

    D_tilde = np.array(A_tilde.sum(axis=0)).flatten()
    D_tilde_inv_sqrt = np.power(D_tilde, -0.5)
    D_tilde_inv_sqrt = sparse.diags(D_tilde_inv_sqrt, dtype=np.float32)

    A_hat = D_tilde_inv_sqrt @ A_tilde @ D_tilde_inv_sqrt

    return A_hat

get_normalized_adjacency(train_dataset[0]).shape

def prepare_graphs_batch(dataset):
  adj_matrices = []
  feature_matrices = []
  batch_indices = []
  labels = []

  for i, data in enumerate(dataset):
    adj_matrices.append(get_normalized_adjacency(data))
    feature_matrices.append(data.x)
    batch_indices.append(torch.full((data.num_nodes,), i, dtype=torch.long))

    y = data.y
    if not torch.is_tensor(y):
      y = torch.tensor([y])
    labels.append(y.view(-1).float())

  A_hat_batch = sparse.block_diag(adj_matrices)

  A_hat_batch = A_hat_batch.tocoo()
  A_hat_batch_tensor = torch.sparse_coo_tensor(
    torch.from_numpy(np.vstack((A_hat_batch.row, A_hat_batch.col))).long(),
    torch.from_numpy(A_hat_batch.data).float(),
    size=A_hat_batch.shape,
    dtype=torch.float
  )

  X_batch = torch.cat(feature_matrices, dim=0)
  batch_idx = torch.cat(batch_indices, dim=0)
  y_batch = torch.cat(labels, dim=0)

  return A_hat_batch_tensor, X_batch, batch_idx, y_batch

prepare_graphs_batch(train_dataset[:3])[0].shape

train_a_norm, train_features, train_batch_idx, train_labels = prepare_graphs_batch(train_dataset)
valid_a_norm, valid_features, valid_batch_idx, valid_labels = prepare_graphs_batch(valid_dataset)
test_a_norm, test_features, test_batch_idx, test_labels = prepare_graphs_batch(test_dataset)


class GraphClassifier(nn.Module):
  def __init__(self, in_features, hidden_dim, num_classes):
    super(GraphClassifier, self).__init__()
    self.gcn = GCN(in_features, hidden_dim, hidden_dim)
    self.linear = nn.Linear(hidden_dim, num_classes)

  def forward(self, X, A_hat, batch_idx):
    X = self.gcn(X, A_hat)
    X = torch.relu(X)

    num_graphs = int(batch_idx.max().item()) + 1
    pooled = []
    for i in range(num_graphs):
      pooled.append(X[batch_idx == i].max(dim=0).values)
    X_graph = torch.stack(pooled, dim=0)

    logits = self.linear(X_graph)
    return logits.view(-1)

GraphClassifier(train_features.shape[1], 16, 1)(train_features, train_a_norm, train_batch_idx).shape

device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'

model = GraphClassifier(train_features.shape[1], 32, 1).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()

train_a = train_a_norm.to(device)
train_x = train_features.to(device)
train_b = train_batch_idx.to(device)
train_y = train_labels.to(device)

valid_a = valid_a_norm.to(device)
valid_x = valid_features.to(device)
valid_b = valid_batch_idx.to(device)
valid_y = valid_labels.to(device)

test_a = test_a_norm.to(device)
test_x = test_features.to(device)
test_b = test_batch_idx.to(device)
test_y = test_labels.to(device)

losses = []

model.train()
for epoch in range(5000):
  optimizer.zero_grad()
  logits = model(train_x, train_a, train_b)
  loss = criterion(logits, train_y)
  loss.backward()
  optimizer.step()

  losses.append(loss.item())

  if epoch % 100 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item()}")

plt.figure()
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training loss")
plt.show()

def accuracy(logits, labels):
  probs = torch.sigmoid(logits)
  preds = (probs > 0.5).float()
  return (preds == labels).float().mean().item()

model.eval()
with torch.no_grad():
  valid_logits = model(valid_x, valid_a, valid_b)
  test_logits = model(test_x, test_a, test_b)

valid_acc = accuracy(valid_logits, valid_y)
test_acc = accuracy(test_logits, test_y)

print("Validation accuracy:", valid_acc)
print("Test accuracy:", test_acc)


# Results summary
