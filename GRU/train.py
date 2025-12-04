import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import classification_report
from data_utils import FinancialDataset, FinancialPreprocessor, train_and_get_embeddings
from model import FinancialGRU

# CONFIG
CSV_PATH = 'sent_train.csv'
BATCH_SIZE = 32
HIDDEN_DIM = 64
N_LAYERS = 2
DROPOUT = 0.4
EPOCHS = 10
LR = 0.002 
DEVICE = torch.device('cpu')

# FUNCIÓN DE PÉRDIDA PERSONALIZADA (FOCAL LOSS) 
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma 

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

CORRECTION_LEXICON = {
    'crash': 0, 'sell': 0, 'bear': 0, 'loss': 0, 'down': 0, 'bad': 0, 'panic': 0,
    'moon': 1, 'bull': 1, 'buy': 1, 'profit': 1, 'up': 1, 'high': 1, 'rocket': 1
}

def correct_labels(df, preprocessor):
    count = 0
    new_labels = []
    for text, label in zip(df['text'], df['label']):
        clean = preprocessor.clean(text)
        tokens = clean.split()
        suggested = None
        for t in tokens:
            if t in CORRECTION_LEXICON:
                suggested = CORRECTION_LEXICON[t]
                break
        if suggested is not None and label == 2:
            new_labels.append(suggested)
            count += 1
        else:
            new_labels.append(label)
    df['label'] = new_labels
    return df

def balance_data(df):
    df_list = [df[df['label']==i] for i in range(3)]
    max_len = max([len(d) for d in df_list])
    df_balanced = pd.concat([resample(d, replace=True, n_samples=max_len, random_state=42) for d in df_list])
    return df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

def plot_attention(model, preprocessor, dataset, text, filename="attention_map.png"):
    model.eval()
    clean = preprocessor.clean(text)
    tokens = clean.split()
    ids = [dataset.vocab.get(t, dataset.vocab['<UNK>']) for t in tokens]
    tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output, attn_weights = model(tensor) 
        
    attn_weights = attn_weights.squeeze().cpu().numpy()
    attn_weights = attn_weights[:len(tokens)]
    
    plt.figure(figsize=(10, 3))
    sns.heatmap([attn_weights], xticklabels=tokens, yticklabels=['Importancia'], cmap='viridis', annot=True)
    plt.title(f"Atención del Modelo: '{text}'")
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Mapa de atención guardado en {filename}")
    plt.close()

# ENTRENAMIENTO PPAL 
def main():
    # 1. Preparar Datos
    print(" Cargando... ")
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip().str.lower()
    prep = FinancialPreprocessor()
    df = correct_labels(df, prep) # Limpieza
    df['clean_text'] = df['text'].apply(prep.clean)
    
    # Split y Balanceo
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(df['clean_text'], df['label'], test_size=0.15, stratify=df['label'])
    
    train_df = pd.DataFrame({'clean_text': X_train_raw, 'label': y_train})
    train_balanced = balance_data(train_df)
    
    train_ds = FinancialDataset(train_balanced['clean_text'].values, train_balanced['label'].values)
    test_ds = FinancialDataset(X_test_raw.values, y_test.values, vocab=train_ds.vocab)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
    
    # Guardar vocab
    with open('vocab.pkl', 'wb') as f: pickle.dump(train_ds.vocab, f)
    
    # Embeddings y Modelo
    w_matrix = train_and_get_embeddings(train_balanced['clean_text'].values, train_ds.vocab)
    
    model = FinancialGRU(w_matrix, HIDDEN_DIM, 3, N_LAYERS, DROPOUT).to(DEVICE)
    
    # Loss + Scheduler
    criterion = FocalLoss(alpha=1, gamma=2) # 5.1
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # SCHEDULER
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, steps_per_epoch=len(train_loader), epochs=EPOCHS)
    
    # Entrenamiento
    print(" Iniciando Entrenamiento ")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for text, labels in train_loader:
            text, labels = text.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            preds, _ = model(text)
            loss = criterion(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step() # Actualizar Learning Rate
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    # Para guardar el modelo entrenado
    torch.save(model.state_dict(), 'best_model.pt')
    
    # Reporte 
    print("\n Evaluación ")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for text, labels in test_loader:
            text, labels = text.to(DEVICE), labels.to(DEVICE)
            preds, _ = model(text)
            all_preds.extend(preds.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    print(classification_report(all_labels, all_preds, target_names=['Bajista', 'Alcista', 'Neutral']))
    
    # Generar Visualización, de apoyo para la doc
    print("\n Mapas de Atención ")
    example_text = "Market crashing hard due to inflation panic"
    plot_attention(model, prep, train_ds, example_text, "atencion_crash.png")
    
    example_text_2 = "Bitcoin going to the moon profit"
    plot_attention(model, prep, train_ds, example_text_2, "atencion_moon.png")

if __name__ == "__main__":
    main()