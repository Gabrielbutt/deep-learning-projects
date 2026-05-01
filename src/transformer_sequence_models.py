# Auto-exported from notebooks/transformer_sequence_models.ipynb

# Run the notebook version for the most readable workflow.



# Transformer Sequence Models and Character-Level Text Generation


# Setup

from pathlib import Path
import sys
import math

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.append(str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import *


# Dataset loading and exploratory checks

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb()

print([i2w[w] for w in x_train[141]])

# Sequence length distribution
hist_data = [len(i) for i in x_train]

import matplotlib.pyplot as plt

plt.hist(hist_data)
plt.xlabel('Sequence length')
plt.ylabel('Occurrences')
# plt.yscale('log') # <- to show the data follows a power-law distribution
plt.show()

# The synthetic dataset uses fixed-length examples, so its histogram is less informative.


# Padding utility and embedding baseline

"""Pad variable-length token sequences into a dense tensor."""

def pad_to_tensor(batch: list) -> torch.Tensor:
    """
    Pad shorter sequences to length of the largest sequence in the batch

    Later we could introduce dynamic batch sizes, as described in the lectures,
    but the exercise allows use to use fixed batch sizes
    """

    max_len = max([len(i) for i in batch])
    output = []
    for input in batch:
        pad_length = max_len - len(input)
        pad_sequence = [w2i['.pad']] * pad_length
        padded_input = input + pad_sequence
        output.append(padded_input)

    return torch.tensor(output, dtype=torch.long)

# Test the function
test_batch = x_train[0:10]

# Before:
for value in test_batch:
    print([i2w[w] for w in value])

# After
padded_batch = pad_to_tensor(test_batch)

print('\n', '='*150, '\n')
for value in padded_batch:
    print([i2w[w] for w in value])

print(type(padded_batch))

# Again the output will not be very interesting with the synth data

"""Embedding baseline for sequence classification."""
import torch.nn as nn

class simple_seq_2_seq(nn.Module):
    def __init__(self, output_dim: int, num_embeddings: int, pooling: str):
        super().__init__()

        self.pooling = pooling

        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=300)
        self.linear = nn.Linear(300, output_dim)

    def forward(self, x: torch.Tensor):
        x = self.embedding(x)

        if self.pooling == 'max':
            x = torch.max(x, dim=1).values
        elif self.pooling == 'mean':
            x = torch.mean(x, dim=1)
        elif self.pooling == 'select':
            x = x[:,0]
        else:
            raise ValueError('No pooling method defined')

        output = self.linear(x)
        return output

"""Train and evaluate the embedding baseline across multiple sequence datasets."""
import torch.optim as optim
from tqdm import tqdm

def train_and_val(dataset_func, epochs, pooling='max'):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_func()

    model_max = simple_seq_2_seq(output_dim=numcls, num_embeddings=len(i2w), pooling=pooling)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_max.to(device)

    optimizer = optim.SGD(model_max.parameters(), lr = 0.1)
    criterion = nn.CrossEntropyLoss()
    batch_size = 25

    # Training
    training_loss = []

    for epoch in tqdm(range(epochs), 'Training Model'):
        for i in range(0, len(x_train), batch_size):
            inputs = pad_to_tensor(x_train[i : i+batch_size]).to(device)
            labels = torch.tensor(y_train[i : i+batch_size]).to(device)

            optimizer.zero_grad()

            outputs = model_max(inputs)

            loss = criterion(outputs, labels)
            training_loss.append(loss.item())
            loss.backward()

            optimizer.step()

    # Check validation accuracy
    with torch.no_grad():
        val_accuracies = []
        for i in range(0, len(x_val), batch_size):
            inputs = pad_to_tensor(x_val[i : i+batch_size]).to(device)
            labels = torch.tensor(y_val[i : i+batch_size]).to(device)

            outputs = nn.functional.softmax(model_max(inputs), dim=1)
            correct = torch.argmax(outputs, dim=1) == labels

            accuracy = sum(correct)/len(inputs)
            val_accuracies.append(accuracy)

    print(f"Validation accuracy: {torch.mean(torch.tensor(val_accuracies)).item():.5f}")

datasets = {
    "IMDb_synth" : load_imdb_synth,
    "XOR": load_xor,
    "IMDb" : load_imdb
}

for dataloader in datasets.keys():
    print(dataloader)
    train_and_val(datasets[dataloader], 1, 'mean')

"""Train the embedding baseline on IMDb for a small number of epochs.

The validation score can vary between runs because the model uses a lightweight
training configuration and random initialization. Max pooling is generally a
stronger baseline than mean pooling for this setup.
"""
train_and_val(load_imdb, 5, 'max')


# Self-attention classifiers

"""Single-head self-attention classifier."""
class simple_self_attention(nn.Module):
    def __init__(self, output_dim: int, num_embeddings: int):
        super().__init__()

        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=300)
        self.linear = nn.Linear(300, output_dim)

    def forward(self, x: torch.Tensor):
        x = self.embedding(x)   # Embedding

        w_prime = torch.bmm(x, x.transpose(1,2))    # Dot product matrix
        w_softmaxed = torch.nn.functional.softmax(w_prime, dim=2)   # Softmax
        x = torch.bmm(w_softmaxed, x)   # Apply the self-attention
        
        x = torch.max(x, dim=1).values  # Pooling
        output = self.linear(x)     # Linear layer
        return output

"""Training loop for the single-head self-attention classifier."""
def train_and_val(dataset_func, epochs, pooling='max'):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_func()

    model = simple_self_attention(output_dim=numcls, num_embeddings=len(i2w))

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr = 0.1)
    criterion = nn.CrossEntropyLoss()
    batch_size = 25

    # Training
    training_loss = []

    for epoch in range(epochs):
        for i in tqdm(range(0, len(x_train), batch_size), 'Batch'):
            inputs = pad_to_tensor(x_train[i : i+batch_size]).to(device)
            labels = torch.tensor(y_train[i : i+batch_size]).to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)
            training_loss.append(loss.item())
            loss.backward()

            optimizer.step()

    # Check validation accuracy
    with torch.no_grad():
        val_accuracies = []
        for i in range(0, len(x_val), batch_size):
            inputs = pad_to_tensor(x_val[i : i+batch_size]).to(device)
            labels = torch.tensor(y_val[i : i+batch_size]).to(device)

            outputs = nn.functional.softmax(model(inputs), dim=1)
            correct = torch.argmax(outputs, dim=1) == labels

            accuracy = sum(correct)/len(inputs)
            val_accuracies.append(accuracy)

    print(f"Validation accuracy: {torch.mean(torch.tensor(val_accuracies)).item():.5f}")

datasets = {
    "IMDb_synth" : load_imdb_synth,
    "XOR": load_xor,
    "IMDb" : load_imdb
}

for dataloader in datasets.keys():
    print(dataloader)
    train_and_val(datasets[dataloader], 1, 'mean')

"""Multi-head self-attention module."""
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int = 6):
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        self.to_keys = nn.Linear(emb_dim, emb_dim)
        self.to_queries = nn.Linear(emb_dim, emb_dim)
        self.to_values = nn.Linear(emb_dim, emb_dim)

        self.out_proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, x):
        B, T, E = x.shape

        k = self.to_keys(x)
        q = self.to_queries(x)
        v = self.to_values(x)

        # reshape k, q and v to (batch, time, hemb, k)
        k = k.view(B, T, self.num_heads, self.head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        # reorder x's dims to (batch, k, time, semb)
        k = k.permute(0, 2, 1, 3)
        q = q.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        # y <- apply self-attention to dimensions -2 and -1 of x
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)

        # assert z.size() == (batch, k, time, hemb)
        z = torch.matmul(attn, v)

        # reorder z to (batch, time, k, hemb) and reshape to (batch, time, emb)
        z = z.permute(0, 2, 1, 3).contiguous().view(B, T, E)

        # apply a final linear operation
        return self.out_proj(z)

"""Training function for attention-based sequence classifiers."""

def train_and_val_q7(dataset_func, model_class, epochs, pooling='select'):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_func()

    model = model_class(output_dim=numcls, num_embeddings=len(i2w)) # we pass which model

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr = 0.1)
    criterion = nn.CrossEntropyLoss()
    batch_size = 25

    # Training
    training_loss = []

    for epoch in range(epochs):
        for i in tqdm(range(0, len(x_train), batch_size), 'Batch'):
            inputs = pad_to_tensor(x_train[i : i+batch_size]).to(device)
            labels = torch.tensor(y_train[i : i+batch_size]).to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)
            training_loss.append(loss.item())
            loss.backward()

            optimizer.step()

    # Check validation accuracy
    with torch.no_grad():
        val_accuracies = []
        for i in range(0, len(x_val), batch_size):
            inputs = pad_to_tensor(x_val[i : i+batch_size]).to(device)
            labels = torch.tensor(y_val[i : i+batch_size]).to(device)

            outputs = nn.functional.softmax(model(inputs), dim=1)
            correct = torch.argmax(outputs, dim=1) == labels

            accuracy = sum(correct)/len(inputs)
            val_accuracies.append(accuracy)

    val_acc = torch.mean(torch.tensor(val_accuracies)).item()
    print(f"Validation accuracy: {val_acc:.5f}")
    return val_acc

"""Compare single-head and multi-head self-attention with select pooling."""
class simple_self_attention_select(nn.Module):
    def __init__(self, output_dim: int, num_embeddings: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=300)
        self.linear = nn.Linear(300, output_dim)

    def forward(self, x: torch.Tensor):
        x = self.embedding(x)    # Embedding

        w_prime = torch.bmm(x, x.transpose(1,2))    # Dot product matrix
        w_softmaxed = torch.nn.functional.softmax(w_prime, dim=2)   # Softmax
        x = torch.bmm(w_softmaxed, x)   # Apply the self-attention                          

        x = x[:, 0] # Select pooling

        output = self.linear(x) # Linear layer                                
        return output


class full_self_attention_select(nn.Module):
    def __init__(self, output_dim: int, num_embeddings: int, num_heads: int = 6):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=300)
        self.attn = MultiHeadSelfAttention(emb_dim=300, num_heads=num_heads)
        self.linear = nn.Linear(300, output_dim)

    def forward(self, x: torch.Tensor):
        x = self.embedding(x)    # Embedding
        x = self.attn(x)           # full multi-head self-attention

        x = x[:, 0]         # Select pooling

        output = self.linear(x)   # Linear layer
        return output

print("XOR – simple self-attention (select pooling)")
acc_simple = train_and_val_q7(load_xor, simple_self_attention_select, epochs=1)

print("\nXOR – full multi-head self-attention (select pooling)")
acc_full = train_and_val_q7(load_xor, full_self_attention_select, epochs=1)

"""Self-attention classifier with learnable positional embeddings."""

class simple_self_attention_pos_select(nn.Module):
    def __init__(self, output_dim: int, num_embeddings: int, max_len: int = 256):
        super().__init__()
        self.embedding_dim = 300

        self.token_embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=self.embedding_dim)   
        self.pos_embedding = nn.Embedding(max_len, self.embedding_dim) 
        self.linear = nn.Linear(self.embedding_dim, output_dim)

    def forward(self, x: torch.Tensor):
        B, T = x.shape  # Batch size and sequence length

        tok_emb = self.token_embedding(x)   # Token embeddings   

        positions = torch.arange(T, device=x.device)    # Position indices

        pos_emb = self.pos_embedding(positions).unsqueeze(0)   # Position embeddings with batch dimension

        x_emb = tok_emb + pos_emb  # broadcasting over batch dim

        w_prime = torch.bmm(x_emb, x_emb.transpose(1, 2))   # Dot product matrix          
        w_softmaxed = torch.nn.functional.softmax(w_prime, dim=2)   # Softmax   
        x_attn = torch.bmm(w_softmaxed, x_emb)  # Apply the self-attention                        

        x_pooled = x_attn[:, 0] # Select pooling                                       

        output = self.linear(x_pooled)  # Linear layer                               
        return output

print("XOR – simple self-attention (select, NO position embeddings)")
acc_no_pos = train_and_val_q7(load_xor, simple_self_attention_select, epochs=5)

print("\nXOR – simple self-attention (select, WITH position embeddings)")
acc_pos = train_and_val_q7(load_xor, simple_self_attention_pos_select, epochs=5)


# Transformer classifier

import torch.nn.functional as F

# Transformer classifier components
class TransformerBlock(nn.Module):
    def __init__(self, emb_dim=300, num_heads=6, ff_mult=4, dropout=0.1):
        super().__init__()

        # normalization before self-attention 
        self.ln1 = nn.LayerNorm(emb_dim)
        
        # multi-head self-attention with function from question 6 
        self.attn = MultiHeadSelfAttention(emb_dim, num_heads)
        
        # dropout after attention
        self.dropout1 = nn.Dropout(dropout)

        # feed-forward block
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ff = nn.Sequential(
            nn.Linear(emb_dim, ff_mult * emb_dim),
            nn.ReLU(),
            nn.Linear(ff_mult * emb_dim, emb_dim))
        
        # another dropout
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x_norm = self.ln1(x)
        attn_out = self.attn(x_norm)
        # adding the residuals back in 
        x = x + self.dropout1(attn_out)

        x_norm = self.ln2(x)
        ff_out = self.ff(x_norm)
        # adding the residuals back
        x = x + self.dropout2(ff_out)  

        return x


# transformer Model for classification with 3 blocks
class TransformerClassifier(nn.Module):
    def __init__(self, output_dim, num_embeddings, emb_dim=300,
                 num_heads=6, num_blocks=3, max_len=2514):
        super().__init__()

        self.emb_dim = emb_dim
        self.max_len = max_len

        # token and positional embeddings
        self.token_embedding = nn.Embedding(num_embeddings, emb_dim)
        self.pos_embedding = nn.Embedding(max_len, emb_dim)

        # stack blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(emb_dim, num_heads)
            for _ in range(num_blocks)
        ])

        # pooling 
        self.linear = nn.Linear(emb_dim, output_dim)

    def forward(self, x):
        B, T = x.shape
        tok_emb = self.token_embedding(x)
        pos = torch.arange(T, device=x.device)
        pos_emb = self.pos_embedding(pos).unsqueeze(0)

        x = tok_emb + pos_emb  

        # through transformer blocks
        for block in self.blocks:
            x = block(x)

        # pooling
        x = x[:, 0]

        # classification
        return self.linear(x)

def train_and_val_q9(dataset_func, model_class, epochs, pooling='select'):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_func()

    # model_class must accept (output_dim, num_embeddings)
    model = model_class(output_dim=numcls, num_embeddings=len(i2w))

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()
    batch_size = 25

    training_loss = []

    for epoch in range(epochs):
        for i in tqdm(range(0, len(x_train), batch_size), 'Batch'):
            inputs = pad_to_tensor(x_train[i : i+batch_size]).to(device)
            labels = torch.tensor(y_train[i : i+batch_size]).to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            training_loss.append(loss.item())
            loss.backward()
            optimizer.step()

    # Validation
    with torch.no_grad():
        val_accuracies = []
        for i in range(0, len(x_val), batch_size):
            inputs = pad_to_tensor(x_val[i : i+batch_size]).to(device)
            labels = torch.tensor(y_val[i : i+batch_size]).to(device)

            outputs = nn.functional.softmax(model(inputs), dim=1)
            correct = torch.argmax(outputs, dim=1) == labels
            accuracy = sum(correct)/len(inputs)
            val_accuracies.append(accuracy)

    val_acc = torch.mean(torch.tensor(val_accuracies)).item()
    print(f"Validation accuracy: {val_acc:.5f}")
    return val_acc

train_and_val_q9(load_imdb, TransformerClassifier, epochs=1)


# Autoregressive character-level language model

"""Create autoregressive next-token prediction batches from a 1D token tensor."""

def get_batch(data, batch_size, seq_len):
    N = data.size(0)
    starts = torch.randint(0, N - seq_len - 1, (batch_size,))   # Random start indices
    batch = torch.stack([data[i:i + seq_len + 1] for i in starts])  # Extract sequences
    
    x = batch[:, :-1]   # Input: all tokens except the last
    y = batch[:, 1:]    # Target: all tokens except the first

    return x, y

(train, test), (i2c, c2i) = load_toy(final=False)

x, y = get_batch(train, batch_size=32, seq_len=128)
print(x.shape, y.shape)

"""Causal self-attention layer for autoregressive modeling."""

class CausalSelfAttention(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim

        self.to_keys = nn.Linear(emb_dim, emb_dim)  # Key projection
        self.to_queries = nn.Linear(emb_dim, emb_dim)  # Query projection
        self.to_values = nn.Linear(emb_dim, emb_dim)  # Value projection

    def forward(self, x: torch.Tensor):
        B, T, E = x.shape

        k = self.to_keys(x)      
        q = self.to_queries(x)   
        v = self.to_values(x)    

        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(E) # Scaled dot-product attention

        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool() # Upper triangular mask
        scores = scores.masked_fill(mask, float('-inf'))    # Masking future positions

        attn = torch.softmax(scores, dim=-1)      
        out = torch.bmm(attn, v)                
        return out

"""Compact autoregressive character-level language model."""

class ToyAutoregressiveModel(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.attn = CausalSelfAttention(emb_dim)
        self.to_vocab = nn.Linear(emb_dim, vocab_size)

    def forward(self, x: torch.Tensor):
        x = x.long()
        emb = self.embedding(x)     
        h = self.attn(emb)               
        logits = self.to_vocab(h)       
        return logits

import torch.nn.functional as F
import math

(train, val), (i2c, c2i) = load_toy(final=False)
vocab_size = len(i2c)

model = ToyAutoregressiveModel(vocab_size=vocab_size, emb_dim=128)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()  

batch_size = 64
seq_len = 128
steps = 1000

for step in range(steps):
    x_batch, y_batch = get_batch(train, batch_size, seq_len)
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device).long()

    logits = model(x_batch)            
    logits = logits.permute(0, 2, 1)      

    loss_nats = criterion(logits, y_batch)

    # conversion to bits
    loss_bits = loss_nats / math.log(2)

    optimizer.zero_grad()
    loss_bits.backward()
    optimizer.step()

    if step % 20 == 0:
        print(f"Step {step}, Loss (bits): {loss_bits.item():.4f}")

# Sampling utility
import torch.distributions as dist

def sample_token(logits, temperature=1.0):
    """
    Sample an element from a categorical distribution
    :param logits: 1D tensor of vocab-sized logits
    :param temperature: sampling temperature
    """
    if temperature == 0.0:
        return torch.argmax(logits).item()

    p = F.softmax(logits / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample().item()

import torch.nn.functional as F

def compute_val_loss(model, val_data, val_batches=1000, seq_len=128):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(val_batches):
            x, y = get_batch(val_data, batch_size=64, seq_len=seq_len)
            x = x.to(device)
            y = y.to(device).long()
            logits = model(x).permute(0, 2, 1)
            loss = criterion(logits, y)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# sampling function
def generate_from_model(model, seed, length=200, temperature=1.0):
    model.eval()
    generated = seed.clone().tolist()
    x = seed.unsqueeze(0).to(device)

    for _ in range(length):
        with torch.no_grad():
            logits = model(x)            # (1, T, vocab)
            last_logits = logits[0, -1]  # final position
            next_token = sample_token(last_logits, temperature)

        generated.append(next_token)
        x = torch.tensor(generated[-seq_len:], device=device).unsqueeze(0)

    model.train()
    return "".join(i2c[i] for i in generated)

steps = 50000
batch_size = 64
seq_len = 128

print("\n=== Initial Model Sample Before Training ===")
seed_start = torch.randint(0, len(train) - 16, (1,))
seed = train[seed_start : seed_start + 16]

print("Seed text:")
print("".join(i2c[i] for i in seed.tolist()))

print("\nSample (temperature = 1.0):")
print(generate_from_model(model, seed, length=200, temperature=1.0))

print("\nSample (temperature = 0.3):")
print(generate_from_model(model, seed, length=200, temperature=0.3))
print("------------------------------------------------------\n")


# Longer training run
for step in range(1, steps + 1):

    x_batch, y_batch = get_batch(train, batch_size, seq_len)
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device).long()

    logits = model(x_batch).permute(0, 2, 1)
    loss = criterion(logits, y_batch)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 1000 == 0:
        print(f"Step {step}, Train Loss = {loss.item():.4f}")

    if step % 10000 == 0:
        val_loss = compute_val_loss(model, val)
        print(f"\n=== Step {step}, Validation Loss = {val_loss:.4f} ===")

        seed_idx = torch.randint(0, len(train) - 16, (1,))
        seed = train[seed_idx : seed_idx + 16]

        print("Sample (temperature = 1.0):")
        print(generate_from_model(model, seed, length=200, temperature=1.0))

        print("\nSample (temperature = 0.3):")
        print(generate_from_model(model, seed, length=200, temperature=0.3))
        print("\n-----------------------------------------\n")

import matplotlib.pyplot as plt

# Normalize loss per token for sequence modeling
criterion_sum = nn.CrossEntropyLoss(reduction="sum")

def compute_val_loss_per_token(model, val_data, seq_len=64, batches=50):
    model.eval()
    total_loss = 0
    total_tokens = 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = get_batch(val_data, batch_size=64, seq_len=seq_len)
            x, y = x.to(device), y.to(device).long()

            logits = model(x).permute(0, 2, 1)
            loss = criterion_sum(logits, y)

            total_loss += loss.item()
            total_tokens += y.numel()

    model.train()
    return total_loss / total_tokens


steps = 10000
batch_size = 64
seq_len = 64

train_losses = []
val_losses = []
sample_texts = []


print("\nStarting full training run...\n")

for step in range(1, steps + 1):

    x, y = get_batch(train, batch_size, seq_len)
    x, y = x.to(device), y.to(device).long()

    logits = model(x).permute(0, 2, 1)

    loss = criterion_sum(logits, y)
    loss = loss / y.numel()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())

    if step % 100 == 0:
        print(f"Step {step}, Train loss per token = {loss.item():.4f}")

        if step % 1000 == 0:
        val_loss = compute_val_loss_per_token(model, val)
        val_losses.append(val_loss)
        print(f"   ✓ Validation loss per token = {val_loss:.4f}")

        seed_start = torch.randint(0, len(train) - 16, (1,))
        seed = train[seed_start : seed_start + 16]

        generated_text = generate_from_model(model, seed, length=200, temperature=0.7)

        print("\nSample at step", step)
        print(generated_text)
        print("--------------------------------------------\n")

        sample_texts.append((step, generated_text))

print("Training complete.")


# Plot loss curves

plt.figure(figsize=(10,5))
plt.plot(train_losses, label="Training Loss (per token)", alpha=0.7)

# Validation loss plotted every 10k steps instead of 5k
val_x = [i for i in range(1000, steps+1, 1000)]
plt.plot(val_x, val_losses, label="Validation Loss (per token)", linewidth=2)

plt.xlabel("Training Steps")
plt.ylabel("Loss per Token")
plt.title("Training & Validation Loss Curves – Full Run")
plt.legend()
plt.grid(True)
plt.show()


# Print generated samples collected during training
print("\n===== STORED SAMPLES FOR REPORT =====\n")
for step, txt in sample_texts:
    print(f"--- Sample at Step {step} ---")
    print(txt)
    print()


# Results summary
