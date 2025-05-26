"""
DeepSolNet: Deep learning on protein language model embeddings unlocks accurate prediction of protein solubility
Prediction script for protein solubility prediction
"""

import torch
import os
import numpy as np
import pandas as pd
import json
from torch.utils.data import DataLoader
from tqdm import tqdm
from esm.models.esmc import ESMC
from functools import partial

# Import custom modules
from models import DeepSolNet
from datasets import TestDatasetWithLabels
from utils.data_processing import collate_fn_test_with_labels
from utils.evaluation import evaluate_model
import config


def setup_environment():
    """Setup environment and random seeds for reproducibility."""
    # Set random seeds
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    
    # Set environment variables
    os.environ["INFRA_PROVIDER"] = "True"
    
    print(f"Using device: {config.DEVICE}")


def load_test_dataset():
    """Load test dataset with labels."""
    test_dataset = TestDatasetWithLabels(config.TEST_DATASET_PATH)
    print(f"Test set size: {len(test_dataset)}")
    
    # Calculate positive/negative sample statistics
    test_pos = sum(test_dataset.labels)
    test_neg = len(test_dataset) - test_pos
    print(f"Test set - Positive (soluble): {test_pos}, Ratio: {test_pos/len(test_dataset):.2%}")
    print(f"Test set - Negative (insoluble): {test_neg}, Ratio: {test_neg/len(test_dataset):.2%}")
    
    return test_dataset


def create_test_loader(test_dataset, client):
    """Create test data loader."""
    # Create partial function with client
    collate_fn_with_client = partial(collate_fn_test_with_labels, client=client)
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn_with_client,
        num_workers=0
    )
    
    return test_loader


def load_trained_model():
    """Load the trained DeepSolNet model."""
    model = DeepSolNet(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        output_dim=config.OUTPUT_DIM,
        n_layers=config.N_LAYERS,
        dropout=config.DROPOUT
    )
    
    # Load trained weights
    model.load_state_dict(torch.load(config.MODEL_SAVE_FILE))
    print(f"Loaded trained model from: {config.MODEL_SAVE_FILE}")
    
    model = model.to(config.DEVICE)
    model.eval()
    
    return model


def save_results(metrics, test_dataset):
    """Save prediction results and evaluation metrics."""
    # Get predictions and probabilities
    all_preds = metrics['predictions']
    all_probs = metrics['probabilities']
    headers = test_dataset.headers
    
    # Create results DataFrame
    results = pd.DataFrame({
        'Sequence_ID': headers,
        'True_Label': ['Soluble' if label == 1 else 'Insoluble' for label in metrics['labels']],
        'Prediction': ['Soluble' if pred == 1 else 'Insoluble' for pred in all_preds],
        'Solubility_Probability': all_probs
    })
    
    # Ensure output directory exists
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Save results in multiple formats
    results.to_csv(os.path.join(config.RESULTS_DIR, 'predictions_with_evaluation.csv'), index=False)
    
    # Save as tab-separated text file
    with open(os.path.join(config.RESULTS_DIR, 'predictions_with_evaluation.txt'), 'w') as f:
        f.write("Sequence_ID\tTrue_Label\tPrediction\tSolubility_Probability\n")
        for header, true_label, pred, prob in zip(headers, metrics['labels'], all_preds, all_probs):
            true_label_str = "Soluble" if true_label == 1 else "Insoluble"
            pred_str = "Soluble" if pred == 1 else "Insoluble"
            f.write(f"{header}\t{true_label_str}\t{pred_str}\t{prob:.4f}\n")
    
    # Save as JSON
    with open(os.path.join(config.RESULTS_DIR, 'predictions_with_evaluation.json'), 'w') as f:
        json_results = []
        for header, true_label, pred, prob in zip(headers, metrics['labels'], all_preds, all_probs):
            json_results.append({
                'Sequence_ID': header,
                'True_Label': 'Soluble' if true_label == 1 else 'Insoluble',
                'Prediction': 'Soluble' if pred == 1 else 'Insoluble',
                'Solubility_Probability': float(prob)
            })
        json.dump(json_results, f, indent=2)
    
    # Save evaluation metrics
    metrics_to_save = {
        'accuracy': float(metrics['accuracy']),
        'f1_score': float(metrics['f1']),
        'mcc': float(metrics['mcc']),
        'sensitivity': float(metrics['sensitivity']),
        'specificity': float(metrics['specificity']),
        'precision': float(metrics['precision']),
        'confusion_matrix': {
            'true_negative': int(metrics['confusion_matrix'][0, 0]),
            'false_positive': int(metrics['confusion_matrix'][0, 1]),
            'false_negative': int(metrics['confusion_matrix'][1, 0]),
            'true_positive': int(metrics['confusion_matrix'][1, 1])
        }
    }
    
    with open(os.path.join(config.RESULTS_DIR, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics_to_save, f, indent=2)


def print_evaluation_results(metrics):
    """Print detailed evaluation results."""
    print(f"\nTest Set Evaluation Results:")
    print("=" * 50)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"Matthews Correlation Coefficient (MCC): {metrics['mcc']:.4f}")
    print(f"Sensitivity/Recall: {metrics['sensitivity']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")
    print("=" * 50)


def main():
    """Main prediction function."""
    print("=" * 60)
    print("DeepSolNet: Protein Solubility Prediction Evaluation")
    print("=" * 60)
    
    # Setup environment
    setup_environment()
    
    # Initialize ESMC model
    print("Loading ESMC model...")
    client = ESMC.from_pretrained(config.ESM_MODEL_NAME, device=config.DEVICE)
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = load_test_dataset()
    
    # Create test data loader
    print("Creating test data loader...")
    test_loader = create_test_loader(test_dataset, client)
    
    # Load trained model
    print("Loading trained DeepSolNet model...")
    model = load_trained_model()
    
    # Evaluate model
    print("Starting model evaluation...")
    print("=" * 60)
    metrics = evaluate_model(model, test_loader)
    
    # Print results
    print_evaluation_results(metrics)
    
    # Save results
    print("Saving results...")
    save_results(metrics, test_dataset)
    
    print("=" * 60)
    print(f"Evaluation completed! Results saved to {config.RESULTS_DIR}/ directory")
    print("=" * 60)


if __name__ == "__main__":
    main() 