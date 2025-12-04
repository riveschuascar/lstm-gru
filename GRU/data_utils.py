import re
import torch
import numpy as np
import pandas as pd
from collections import Counter
from torch.utils.data import Dataset
from gensim.models import Word2Vec

class FinancialPreprocessor:
    def __init__(self):
        # Para mantener $TICKERS, eliminar URLs para avitar que perjudiquen
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.user_pattern = re.compile(r'@\w+')
        
    def clean(self, text):
        if not isinstance(text, str): return ""
        text = self.url_pattern.sub('', text)
        text = self.user_pattern.sub('<USER>', text)
        text = text.lower()
        text = re.sub(r'([.,!?()])', r' \1 ', text) 
        text = re.sub(r'\s{2,}', ' ', text)
        return text.strip()

class FinancialDataset(Dataset):
    def __init__(self, texts, labels, vocab=None, max_len=60):
        self.texts = texts
        self.labels = labels
        self.max_len = max_len
        
        if vocab is None:
            self.vocab = self.build_vocab(texts)
        else:
            self.vocab = vocab
            
    def build_vocab(self, texts, min_freq=2):
        words = [word for text in texts for word in text.split()]
        counter = Counter(words)
        vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for word, count in counter.items():
            if count >= min_freq:
                vocab[word] = idx
                idx += 1
        return vocab
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = text.split()
        
        token_ids = [self.vocab.get(token, self.vocab['<UNK>']) for token in tokens]
        
        if len(token_ids) > self.max_len:
            token_ids = token_ids[:self.max_len]
        else:
            token_ids += [self.vocab['<PAD>']] * (self.max_len - len(token_ids))
            
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

def train_and_get_embeddings(texts_list, vocab, vector_size=100):
    tokenized_data = [t.split() for t in texts_list]
    
    w2v_model = Word2Vec(sentences=tokenized_data, vector_size=vector_size, 
                         window=5, min_count=2, workers=4, epochs=10)
    
    vocab_size = len(vocab)
    weights_matrix = np.zeros((vocab_size, vector_size))
    hits = 0
    
    for word, i in vocab.items():
        if word in w2v_model.wv:
            weights_matrix[i] = w2v_model.wv[word]
            hits += 1
        else:
            weights_matrix[i] = np.random.normal(scale=0.6, size=(vector_size, ))
    
    print(f"Word2Vec completado. Cobertura de vocabulario: {hits}/{vocab_size}")
    return torch.tensor(weights_matrix, dtype=torch.float)