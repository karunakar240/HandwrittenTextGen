import torch
from char_rnn import CharRNN

with open("input.txt", "r") as f:
    text = f.read()

chars = sorted(list(set(text)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

model = CharRNN(len(chars), 128)
model.load_state_dict(torch.load("model/char_rnn.pth"))
model.eval()

def generate(start="To be", length=200):
    input_seq = torch.tensor([char_to_idx[c] for c in start]).unsqueeze(0)
    hidden = model.init_hidden(1)
    result = start

    for _ in range(length):
        output, hidden = model(input_seq, hidden)
        pred = torch.argmax(output[0, -1]).item()
        result += idx_to_char[pred]
        input_seq = torch.tensor([[pred]])

    return result

print(generate("To be", 300))
