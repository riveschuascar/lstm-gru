import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, rnn_output):
        scores = self.attention(rnn_output) 
        weights = F.softmax(scores, dim=1)  
        
        context = torch.sum(rnn_output * weights, dim=1) 
        return context, weights

class FinancialGRU(nn.Module):
    def __init__(self, weights_matrix, hidden_dim, output_dim, n_layers, dropout, freeze_embeddings=False):
        super(FinancialGRU, self).__init__()
        
        num_embeddings, embedding_dim = weights_matrix.shape
        
        self.embedding = nn.Embedding.from_pretrained(weights_matrix, freeze=freeze_embeddings, padding_idx=0)
        
        self.gru = nn.GRU(embedding_dim, hidden_dim, n_layers, 
                          bidirectional=True, batch_first=True, dropout=dropout)
        
        self.attention = Attention(hidden_dim * 2) 
        
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        
        gru_output, _ = self.gru(embedded)
        
        context_vector, attn_weights = self.attention(gru_output)
        
        prediction = self.fc(context_vector)
        
        return prediction, attn_weights