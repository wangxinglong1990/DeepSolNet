import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, confusion_matrix
from config import DEVICE


def extract_headers(fasta_file):
    """
    Extract sequence headers from FASTA file.
    
    Args:
        fasta_file (str): Path to FASTA file
        
    Returns:
        list: List of sequence headers
    """
    headers = []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith('>'):
                headers.append(line.strip()[1:])  # Remove '>' symbol
    return headers


def evaluate_model(model, data_loader):
    """
    Comprehensive model evaluation with detailed metrics.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        
    Returns:
        dict: Dictionary containing evaluation metrics and predictions
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for sequences, labels in tqdm(data_loader, desc="Evaluating"):
            sequences = sequences.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(sequences)
            probs = torch.softmax(outputs, dim=1)
            
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    # Calculate evaluation metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    mcc = matthews_corrcoef(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    # Extract metrics from confusion matrix
    tn, fp, fn, tp = conf_matrix.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall/Sensitivity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # Specificity
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0    # Precision
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'mcc': mcc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'confusion_matrix': conf_matrix,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    } 