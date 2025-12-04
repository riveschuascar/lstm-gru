import torch
import torch.nn as nn
import re
from collections import Counter
import numpy as np

# Debes copiar aquí la misma clase LSTMClassifier que usaste en el entrenamiento
# (sin modificar nada)
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, 
                 n_layers, dropout, bidirectional=False):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.attention = nn.Linear(lstm_output_dim, 1)
        self.fc1 = nn.Linear(lstm_output_dim, lstm_output_dim // 2)
        self.fc2 = nn.Linear(lstm_output_dim // 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, text, lengths=None):
        embedded = self.embedding(text)
        lstm_output, (hidden, cell) = self.lstm(embedded)
        attention_logits = self.attention(lstm_output)
        
        if lengths is not None:
            mask = self._create_mask(text, lengths)
            attention_logits = attention_logits.masked_fill(mask.unsqueeze(-1), -1e9)
        
        attention_weights = torch.softmax(attention_logits, dim=1)
        context = torch.sum(lstm_output * attention_weights, dim=1)
        
        out = self.dropout(context)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out, attention_weights.squeeze(-1)

    def _create_mask(self, text, lengths):
        batch_size, seq_len = text.shape
        device = text.device
        mask = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1).to(device)
        mask = mask >= lengths.unsqueeze(1)
        return mask


# =============================================
# Cargar el modelo entrenado
# =============================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Debes cargar también el vocabulario que guardaste durante el entrenamiento.
# Si no lo guardaste, tienes que reconstruirlo igual.
vocab = torch.load("vocab.pth")  # ejemplo si lo guardaste

max_length = 30
embedding_dim = 100
hidden_dim = 128
n_layers = 2
dropout = 0.3
vocab_size = len(vocab)

model = LSTMClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    hidden_dim=hidden_dim,
    output_dim=3,
    n_layers=n_layers,
    dropout=dropout
).to(device)

model.load_state_dict(torch.load("lstm_model_best.pth", map_location=device))
model.eval()

# =============================================
# Función para preprocesar igual que antes
# =============================================

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-záéíóúñ0-9\s]", "", text)
    text = " ".join(text.split())
    return text

# =============================================
# Función para predecir
# =============================================
def predict(text):
    processed = preprocess(text)
    words = processed.split()

    indices = [vocab.get(w, vocab["<UNK>"]) for w in words]

    if len(indices) < max_length:
        indices += [vocab["<PAD>"]] * (max_length - len(indices))
    else:
        indices = indices[:max_length]
        words = words[:max_length]

    x = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(device)
    lengths = torch.tensor([len(words)], dtype=torch.long).to(device)

    with torch.no_grad():
        logits, attention = model(x, lengths)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
    
    clases = ["Negativo", "Positivo", "Neutral"]

    return clases[pred], probs.cpu().numpy()


# =============================================
# Ejemplo
# =============================================

while True:
    texto = input("Ingresa un tweet para clasificar (o escribe 'salir'): ")
    
    if texto.lower().strip() == "salir":
        print("Terminando...")
        break
    
    sentimiento, probabilidades = predict(texto)
    
    print("Sentimiento:", sentimiento)
    print("Probabilidades:", probabilidades)
    print("-" * 40)
