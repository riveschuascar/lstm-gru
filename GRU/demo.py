import torch
import torch.nn.functional as F
import pickle
from data_utils import FinancialDataset, FinancialPreprocessor
from model import FinancialGRU

# CONFIG
MODEL_PATH = 'best_model.pt'
VOCAB_PATH = 'vocab.pkl'    
DEVICE = torch.device('cpu')

def predict_pure_gru(text, model, vocab, preprocessor):
    model.eval()
    
    # Limpieza
    clean_text = preprocessor.clean(text)
    
    # Tokenización usando el vocabulario cargado
    tokens = clean_text.split()
    token_ids = [vocab.get(t, vocab['<UNK>']) for t in tokens]
    
    # Tensor
    tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(DEVICE)
    
    # Predicción
    with torch.no_grad():
        output, attention = model(tensor)
        probs = F.softmax(output, dim=1).squeeze()
        
        # Obtener clase ganadora
        conf, pred_idx = torch.max(probs, dim=0)
        
    # Mapeo
    labels = {0: 'BAJISTA 📉', 1: 'ALCISTA 🚀', 2: 'NEUTRAL 😐'}
    return labels[pred_idx.item()], conf.item(), probs.numpy()

def main():
    print("\n SISTEMA DE ANÁLISIS DE SENTIMIENTO FINANCIERO (GRU)")
    
    # 1. Cargar Recursos
    try:
        with open(VOCAB_PATH, 'rb') as f:
            vocab = pickle.load(f)
        
        dummy_weights = torch.zeros((len(vocab), 100))
        
        model = FinancialGRU(
            weights_matrix=dummy_weights, 
            hidden_dim=64, output_dim=3, n_layers=2, dropout=0.3
        ).to(DEVICE)
        
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Modelo GRU cargado.\n")
        
    except Exception as e:
        print(f"Error crítico: {e}")
        print("Ejecuta train.py primero.")
        return

    preprocessor = FinancialPreprocessor()
    print("Escribe un tweet financiero (o 'salir'):")
    print("-" * 50)
    
    examples = [
        "Market crashing hard! Sell everything $BTC",
        "$ETH going to the moon",
        "Just reading the news today regarding dates."
    ]
    
    print(" DEMO Ejemplo ")
    for text in examples:
        label, conf, all_probs = predict_pure_gru(text, model, vocab, preprocessor)
        print(f"Tweet: {text}")
        print(f"Predicción GRU: {label}")
        print("-" * 30)

    #  Interactivo (falta probar)
    while True:
        print("*****Función aún por probar*****")
        text = input("\nIngresa tweet > ")
        if text.lower() == 'salir': break
        
        label, conf, all_probs = predict_pure_gru(text, model, vocab, preprocessor)
        
        print(f"\n>>> RESULTADO: {label}")
        ##print(f"    Confianza: {conf*100:.1f}%")
        print(f"    Desglose: 📉 {all_probs[0]:.2f} | 🚀 {all_probs[1]:.2f} | 😐 {all_probs[2]:.2f}")

if __name__ == "__main__":
    main()