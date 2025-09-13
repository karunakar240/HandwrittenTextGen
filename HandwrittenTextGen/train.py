import torch
import torch.nn as nn
from char_rnn import CharRNN
import os


seq_length = 100
hidden_size = 128
num_layers = 2
batch_size = 1
num_epochs = 30
lr = 0.003


with open("input.txt", "r") as f:
    text = f.read()


chars = sorted(list(set(text)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}


model = CharRNN(len(chars), hidden_size, num_layers)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()


if os.path.isfile('model'):
    os.remove('model')
os.makedirs('model', exist_ok=True)


def get_batch():
    start = torch.randint(0, len(text) - seq_length - 1, (1,)).item()
    seq = text[start:start + seq_length]
    target = text[start + 1:start + seq_length + 1]
    x = torch.tensor([char_to_idx[c] for c in seq]).unsqueeze(0)
    y = torch.tensor([char_to_idx[c] for c in target]).unsqueeze(0)
    return x, y


for epoch in range(num_epochs):
    hidden = model.init_hidden(batch_size)
    x, y = get_batch()
    output, hidden = model(x, hidden)
    loss = criterion(output.view(-1, len(chars)), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
        torch.save(model.state_dict(), 'model/char_rnn.pth')
