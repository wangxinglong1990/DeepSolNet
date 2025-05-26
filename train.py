"""
DeepSolNet: Deep learning on protein language model embeddings unlocks accurate prediction of protein solubility
Training script for protein solubility prediction model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import numpy as np
from esm.models.esmc import ESMC
from functools import partial

# Import custom modules
from models import DeepSolNet
from datasets import SolubilityDataset
from utils.data_processing import collate_fn
from utils.training import train_model
import config


def setup_environment():
    """Setup environment and random seeds for reproducibility."""
    # Set random seeds
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    
    # Set environment variables
    os.environ["INFRA_PROVIDER"] = "True"
    
    print(f"Using device: {config.DEVICE}")


def load_datasets():
    """Load training and validation datasets."""
    train_dataset = SolubilityDataset(config.TRAIN_DATASET_PATH)
    val_dataset = SolubilityDataset(config.VAL_DATASET_PATH)
    
    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    
    # Calculate positive/negative sample statistics
    train_pos = sum(train_dataset.labels)
    train_neg = len(train_dataset) - train_pos
    val_pos = sum(val_dataset.labels)
    val_neg = len(val_dataset) - val_pos
    
    print(f"Training set - Positive (soluble): {train_pos}, Ratio: {train_pos/len(train_dataset):.2%}")
    print(f"Training set - Negative (insoluble): {train_neg}, Ratio: {train_neg/len(train_dataset):.2%}")
    print(f"Validation set - Positive (soluble): {val_pos}, Ratio: {val_pos/len(val_dataset):.2%}")
    print(f"Validation set - Negative (insoluble): {val_neg}, Ratio: {val_neg/len(val_dataset):.2%}")
    
    return train_dataset, val_dataset, train_neg, train_pos


def create_data_loaders(train_dataset, val_dataset, client):
    """Create data loaders with custom collate function."""
    # Create partial function with client
    collate_fn_with_client = partial(collate_fn, client=client)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE,
        shuffle=True, 
        collate_fn=collate_fn_with_client,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn_with_client,
        num_workers=0
    )
    
    return train_loader, val_loader


def initialize_model():
    """Initialize and configure the DeepSolNet model."""
    model = DeepSolNet(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        output_dim=config.OUTPUT_DIM,
        n_layers=config.N_LAYERS,
        dropout=config.DROPOUT
    )
    model = model.to(config.DEVICE)
    
    # Calculate model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total model parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return model


def setup_training_components(model, train_neg, train_pos):
    """Setup loss function, optimizer, and scheduler."""
    # Handle class imbalance with weighted loss
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, train_neg/train_pos], device=config.DEVICE)
    )
    
    # Use AdamW optimizer with weight decay for L2 regularization
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config.LEARNING_RATE, 
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=2, 
        verbose=True,
        min_lr=1e-6
    )
    
    return criterion, optimizer, scheduler


def main():
    """Main training function."""
    print("=" * 60)
    print("DeepSolNet: Protein Solubility Prediction Training")
    print("=" * 60)
    
    # Setup environment
    setup_environment()
    
    # Initialize ESMC model
    print("Loading ESMC model...")
    client = ESMC.from_pretrained(config.ESM_MODEL_NAME, device=config.DEVICE)
    
    # Load datasets
    print("Loading datasets...")
    train_dataset, val_dataset, train_neg, train_pos = load_datasets()
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(train_dataset, val_dataset, client)
    
    # Initialize model
    print("Initializing DeepSolNet model...")
    model = initialize_model()
    
    # Setup training components
    print("Setting up training components...")
    criterion, optimizer, scheduler = setup_training_components(model, train_neg, train_pos)
    
    # Create model save directory
    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
    
    # Train model
    print("Starting training...")
    print("=" * 60)
    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        num_epochs=config.NUM_EPOCHS,
        patience=config.PATIENCE
    )
    
    print("=" * 60)
    print("Training completed!")
    print(f"Best model saved to: {config.MODEL_SAVE_FILE}")


if __name__ == "__main__":
    main() 