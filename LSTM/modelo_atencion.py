import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from sklearn.metrics import (confusion_matrix, classification_report, 
                             f1_score, accuracy_score)
import time
import warnings
from gensim.models import Word2Vec
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

# =============================================================================
# 1. PREPROCESAMIENTO DE TEXTO
# =============================================================================

class TextPreprocessor:
    """Preprocesador para tweets financieros"""
    
    def __init__(self):
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.user_pattern = re.compile(r'@\w+')
    
    def preprocess(self, text):
        """Preprocesamiento: eliminar URLs y normalizar"""
        if not isinstance(text, str):
            return ""
        
        # Eliminar URLs
        text = self.url_pattern.sub('', text)
        
        # Reemplazar menciones de usuarios
        text = self.user_pattern.sub('<USER>', text)
        
        # Convertir a minúsculas
        text = text.lower()
        
        # Añadir espacios alrededor de puntuación
        text = re.sub(r'([.,!?()])', r' \1 ', text)
        
        # Eliminar espacios múltiples
        text = re.sub(r'\s{2,}', ' ', text)
        
        return text.strip()


# =============================================================================
# 2. CONSTRUCCIÓN DE VOCABULARIO Y EMBEDDINGS
# =============================================================================

def build_vocab(texts, preprocessor, min_freq=2):
    """Construir vocabulario desde textos preprocesados"""
    counter = Counter()
    for text in texts:
        processed = preprocessor.preprocess(text)
        counter.update(processed.split())
    
    vocab = {'<PAD>': 0, '<UNK>': 1}
    idx = 2
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    
    torch.save(vocab, "vocab.pth")
    return vocab


def train_word2vec_embeddings(texts, vocab, preprocessor, vector_size=100, 
                              window=5, min_count=2):
    """Entrenar Word2Vec y generar matriz de embeddings"""
    
    # Tokenizar textos preprocesados
    tokenized_data = []
    for text in texts:
        processed = preprocessor.preprocess(text)
        tokens = processed.split()
        tokenized_data.append(tokens)
    
    # Entrenar Word2Vec
    print("Entrenando Word2Vec...")
    w2v_model = Word2Vec(
        sentences=tokenized_data,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=4,
        epochs=10,
        seed=42
    )
    
    # Crear matriz de embeddings
    vocab_size = len(vocab)
    weights_matrix = np.zeros((vocab_size, vector_size))
    hits = 0
    
    for word, idx in vocab.items():
        if word in w2v_model.wv:
            weights_matrix[idx] = w2v_model.wv[word]
            hits += 1
        else:
            # Inicialización aleatoria para palabras no en Word2Vec
            weights_matrix[idx] = np.random.normal(scale=0.6, 
                                                   size=(vector_size,))
    
    print(f"✓ Word2Vec completado. Cobertura: {hits}/{vocab_size} ({100*hits/vocab_size:.1f}%)")
    
    # Guardar modelo
    w2v_model.save("w2v_model.bin")
    torch.save(torch.tensor(weights_matrix, dtype=torch.float32), 
               "embeddings.pth")
    
    return torch.tensor(weights_matrix, dtype=torch.float32), w2v_model


# =============================================================================
# 3. DATASET CON WORD2VEC
# =============================================================================

class FinancialTweetDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length, preprocessor=None):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        self.preprocessor = preprocessor or TextPreprocessor()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.preprocessor.preprocess(self.texts[idx])
        label = self.labels[idx]

        # Tokenizar
        words = text.split()
        
        # Convertir a índices del vocabulario
        token_ids = [self.vocab.get(word, self.vocab['<UNK>']) 
                     for word in words[:self.max_length]]

        # Padding
        length = len(token_ids)
        while len(token_ids) < self.max_length:
            token_ids.append(self.vocab['<PAD>'])

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(length, dtype=torch.long)
        )


# =============================================================================
# 4. MODELO LSTM CON ATENCIÓN Y WORD2VEC
# =============================================================================

class LSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim, output_dim, 
                 n_layers, dropout, bidirectional=False):
        super().__init__()
        
        vocab_size, embedding_dim = embedding_matrix.shape
        
        # Embedding layer con pesos pre-entrenados
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding.weight = nn.Parameter(embedding_matrix)
        self.embedding.weight.requires_grad = False  # Congelar embeddings
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        
        # Mecanismo de atención
        self.attention = nn.Linear(lstm_output_dim, 1)
        
        # Capas fully connected
        self.fc1 = nn.Linear(lstm_output_dim, lstm_output_dim // 2)
        self.fc2 = nn.Linear(lstm_output_dim // 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, token_ids, lengths=None):
        """
        token_ids: (batch, seq_len) - índices del vocabulario
        lengths: (batch,) - longitudes reales sin padding
        """
        # Embedding
        embedded = self.embedding(token_ids)  # (batch, seq_len, embedding_dim)
        
        # LSTM
        lstm_output, _ = self.lstm(embedded)
        
        # Mecanismo de atención
        attention_logits = self.attention(lstm_output)  # (batch, seq, 1)
        
        # Máscara para padding
        if lengths is not None:
            mask = self._create_mask(lengths, lstm_output.size(1))
            attention_logits = attention_logits.masked_fill(mask.unsqueeze(-1), -1e9)
        
        attention_weights = torch.softmax(attention_logits, dim=1)  # (batch, seq, 1)
        context = torch.sum(lstm_output * attention_weights, dim=1)  # (batch, hidden)
        
        # Clasificación
        out = self.dropout(context)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out, attention_weights.squeeze(-1)
    
    def _create_mask(self, lengths, max_len):
        """Crear máscara para padding"""
        range_tensor = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        mask = range_tensor >= lengths.unsqueeze(1)
        return mask


# =============================================================================
# 5. FUNCIONES DE ENTRENAMIENTO
# =============================================================================

def get_class_weights(labels, num_classes=3):
    """Calcular pesos para balancear clases"""
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = num_classes / (class_counts * np.sum(class_counts > 0))
    return torch.tensor(class_weights, dtype=torch.float).to(device)


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for token_ids, targets, lengths in dataloader:
        token_ids = token_ids.to(device)
        targets = targets.to(device)
        lengths = lengths.to(device)
        
        outputs, _ = model(token_ids, lengths)
        loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)
    
    return total_loss / len(dataloader), 100 * correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for token_ids, targets, lengths in dataloader:
            token_ids = token_ids.to(device)
            targets = targets.to(device)
            lengths = lengths.to(device)
            
            outputs, _ = model(token_ids, lengths)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    return (total_loss / len(dataloader), 100 * correct / total,
            np.array(all_preds), np.array(all_targets))


def train_model(model, train_loader, val_loader, criterion, optimizer, 
                scheduler, epochs, device, model_name="lstm_model"):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0
    
    print(f"\nEntrenando {model_name}...")
    print("-" * 80)
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                            optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'{model_name}_best.pth')
        
        if (epoch + 1) % 10 == 0:
            print(f'Época [{epoch+1:3d}/{epochs}] - Train: {train_loss:.4f}/{train_acc:5.2f}% | '
                  f'Val: {val_loss:.4f}/{val_acc:5.2f}%')
    
    print("-" * 80)
    return train_losses, val_losses, train_accs, val_accs


# =============================================================================
# 6. FUNCIONES DE ANÁLISIS Y VISUALIZACIÓN
# =============================================================================

def predict_single_tweet(model, text, vocab, preprocessor, max_length, device):
    """Predicción detallada para un tweet"""
    
    model.eval()
    
    processed = preprocessor.preprocess(text)
    words = processed.split()
    
    token_ids = [vocab.get(word, vocab['<UNK>']) for word in words]
    
    if len(token_ids) < max_length:
        token_ids = token_ids + [vocab['<PAD>']] * (max_length - len(token_ids))
    else:
        token_ids = token_ids[:max_length]
        words = words[:max_length]
    
    input_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)
    lengths = torch.tensor([len(words)], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits, attention = model(input_tensor, lengths)
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(logits, dim=1).item()
    
    class_names = ['Negativo', 'Positivo', 'Neutral']
    confidence = probs[0][predicted_class].item()
    
    attention_scores = attention[0, :len(words)].cpu().numpy()
    top_indices = np.argsort(-attention_scores)[:min(3, len(words))]
    top_words = [(words[i], attention_scores[i]) for i in top_indices]
    
    return {
        'tweet': text,
        'sentiment': class_names[predicted_class],
        'confidence': confidence,
        'top_words': top_words,
        'probabilities': {
            'Negativo': probs[0][0].item(),
            'Positivo': probs[0][1].item(),
            'Neutral': probs[0][2].item()
        }
    }


def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    """Graficar historia de entrenamiento"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(val_losses, label='Validación', marker='o', alpha=0.7)
    axes[0].plot(train_losses, label='Entrenamiento', alpha=0.5, linestyle='--')
    axes[0].set_title('Pérdida durante el Entrenamiento', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Pérdida')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(val_accs, label='Validación', marker='o', alpha=0.7)
    axes[1].plot(train_accs, label='Entrenamiento', alpha=0.5, linestyle='--')
    axes[1].set_title('Exactitud durante el Entrenamiento', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Exactitud (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm, class_names):
    """Graficar matriz de confusión"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    ax.set_title('Matriz de Confusión', fontsize=12, fontweight='bold')
    ax.set_ylabel('Etiqueta Real')
    ax.set_xlabel('Predicción')
    
    plt.tight_layout()
    return fig


def analyze_attention(model, texts, labels, vocab, preprocessor, max_length, 
                     class_names, n_examples=3):
    """Analizar patrones de atención"""
    model.eval()
    
    fig, axes = plt.subplots(n_examples, 1, figsize=(12, 3 * n_examples))
    if n_examples == 1:
        axes = [axes]
    
    for idx, (text, label) in enumerate(zip(texts[:n_examples], labels[:n_examples])):
        processed = preprocessor.preprocess(text)
        words = processed.split()
        
        token_ids = [vocab.get(w, vocab['<UNK>']) for w in words]
        if len(token_ids) < max_length:
            token_ids = token_ids + [vocab['<PAD>']] * (max_length - len(token_ids))
        else:
            token_ids = token_ids[:max_length]
            words = words[:max_length]
        
        input_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)
        lengths = torch.tensor([len(words)], dtype=torch.long).to(device)
        
        with torch.no_grad():
            _, attention = model(input_tensor, lengths)
        
        attention = attention[0, :len(words)].cpu().numpy()
        
        axes[idx].barh(words, attention, color='steelblue')
        axes[idx].set_title(f'Tweet: "{text[:50]}..." | Clase Real: {class_names[label]}')
        axes[idx].set_xlabel('Peso de Atención')
    
    plt.tight_layout()
    return fig


# =============================================================================
# 7. MAIN - CARGA DE DATOS Y ENTRENAMIENTO
# =============================================================================

def main():
    print("\n" + "="*80)
    print("ANÁLISIS DE SENTIMIENTO EN TWEETS FINANCIEROS CON LSTM + WORD2VEC")
    print("="*80 + "\n")
    
    # Cargar datos desde CSV
    print("Cargando datos desde CSV...")
    try:
        df = pd.read_csv('sent_train.csv')
    except FileNotFoundError:
        print("❌ Error: No se encontró archivo de entrenamiento")
        print("   El archivo debe tener columnas: 'text' y 'label'")
        print("   label: 0=Negativo, 1=Positivo, 2=Neutral")
        return
    
    # Validar estructura
    if 'text' not in df.columns or 'label' not in df.columns:
        print("❌ Error: El CSV debe tener columnas 'text' y 'label'")
        return
    
    texts = df['text'].values
    labels = df['label'].values
    
    print(f"✓ Cargados {len(texts)} tweets")
    print(f"  Distribución de clases: {np.bincount(labels)}")
    
    # Configuración
    max_length = 30
    vector_size = 100  # Dimensión de Word2Vec embeddings
    hidden_dim = 128
    n_layers = 2
    dropout = 0.3
    batch_size = 32
    epochs = 100
    learning_rate = 0.001
    val_split = 0.2
    test_split = 0.1
    
    # Preprocesador
    preprocessor = TextPreprocessor()
    
    # Construir vocabulario
    vocab = build_vocab(texts, preprocessor, min_freq=2)
    vocab_size = len(vocab)
    
    print(f"\nVocabulario construido:")
    print(f"  Tamaño: {vocab_size} palabras")
    print(f"  Max length: {max_length}")
    print(f"  Embedding dim (Word2Vec): {vector_size}")
    
    # Entrenar Word2Vec
    print("\n" + "-" * 80)
    embeddings_matrix, w2v_model = train_word2vec_embeddings(
        texts, vocab, preprocessor, vector_size=vector_size,
        window=5, min_count=2
    )
    print("-" * 80)
    
    # Split train/val/test
    n_total = len(texts)
    n_test = int(test_split * n_total)
    n_val = int(val_split * n_total)
    n_train = n_total - n_test - n_val
    
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]
    
    train_texts, train_labels = texts[train_idx], labels[train_idx]
    val_texts, val_labels = texts[val_idx], labels[val_idx]
    test_texts, test_labels = texts[test_idx], labels[test_idx]
    
    print(f"\nSplit de datos:")
    print(f"  Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")
    
    # Crear datasets
    train_dataset = FinancialTweetDataset(train_texts, train_labels, vocab, 
                                         max_length, preprocessor)
    val_dataset = FinancialTweetDataset(val_texts, val_labels, vocab, 
                                       max_length, preprocessor)
    test_dataset = FinancialTweetDataset(test_texts, test_labels, vocab, 
                                        max_length, preprocessor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Pesos de clase
    class_weights = get_class_weights(train_labels, num_classes=3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Crear modelo con embeddings pre-entrenados
    print("\nCreando modelo LSTM con Word2Vec...")
    model = LSTMClassifier(
        embedding_matrix=embeddings_matrix.to(device),
        hidden_dim=hidden_dim,
        output_dim=3,
        n_layers=n_layers,
        dropout=dropout,
        bidirectional=False
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Parámetros totales: {total_params:,}")
    print(f"✓ Parámetros entrenables: {trainable_params:,}")
    
    # Entrenar
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        epochs, device, "lstm_model"
    )
    
    # Cargar mejor modelo
    model.load_state_dict(torch.load('lstm_model_best.pth'))
    
    # Evaluar en test
    test_loss, test_acc, test_preds, test_targets = evaluate(
        model, test_loader, criterion, device
    )
    
    print("\n" + "="*80)
    print("RESULTADOS EN TEST")
    print("="*80)
    print(f"Exactitud: {test_acc:.2f}%")
    print(f"Pérdida: {test_loss:.4f}")
    
    class_names = ['Negativo', 'Positivo', 'Neutral']
    print("\nReporte de clasificación:")
    print(classification_report(test_targets, test_preds, 
                               target_names=class_names, digits=3))
    
    # Visualizaciones
    print("\nGenerando gráficos...")
    
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("✓ training_history.png")
    
    cm = confusion_matrix(test_targets, test_preds)
    plot_confusion_matrix(cm, class_names)
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ confusion_matrix.png")
    
    analyze_attention(model, test_texts[:3], test_labels[:3], vocab, 
                     preprocessor, max_length, class_names, n_examples=3)
    plt.savefig('attention_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ attention_analysis.png")
    
    # Ejemplos de predicción
    print("\n" + "="*80)
    print("EJEMPLOS DE PREDICCIÓN")
    print("="*80)
    
    test_tweets = [
        "This product is excellent highly recommended",
        "Terrible quality don't buy it",
        "The price is moderate nothing special"
    ]
    
    for tweet in test_tweets:
        result = predict_single_tweet(model, tweet, vocab, preprocessor, 
                                     max_length, device)
        print(f"\nTweet: '{tweet}'")
        print(f"Sentimiento: {result['sentiment']} ({result['confidence']:.2%})")
        print(f"Palabras clave: {result['top_words']}")
    
    print("\n" + "="*80)
    print("¡Entrenamiento completado!")
    print("="*80)


if __name__ == "__main__":
    main()