import torch
import torch.nn as nn
import os
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from config import MODEL_SAVE_PATH, MODEL_SAVE_FILE, DEVICE


def evaluate(model, data_loader, criterion):
    """
    Evaluate model performance on validation/test data.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        criterion: Loss function
        
    Returns:
        tuple: (loss, accuracy, f1_score, mcc)
    """
    model.eval()
    epoch_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for sequences, labels in data_loader:
            sequences, labels = sequences.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            epoch_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate evaluation metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)
    
    return epoch_loss / len(data_loader), accuracy, f1, mcc


def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler, num_epochs, patience=5):
    """
    Train the model with early stopping.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss function
        scheduler: Learning rate scheduler
        num_epochs: Maximum number of epochs
        patience: Early stopping patience
        
    Returns:
        model: Trained model
    """
    # Ensure model save directory exists
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    print(f"Created or confirmed model save directory: {MODEL_SAVE_PATH}")
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        # Use tqdm to show progress
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for sequences, labels in pbar:
            sequences, labels = sequences.to(DEVICE), labels.to(DEVICE)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(sequences)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent gradient explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update parameters
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'train_loss': f"{epoch_loss/len(pbar):.4f}"})
        
        # Evaluate on validation set
        val_loss, val_acc, val_f1, val_mcc = evaluate(model, val_loader, criterion)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {epoch_loss/len(train_loader):.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, MCC: {val_mcc:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Check if this is the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Deep copy model weights
            best_model_state = {k: v.clone().detach() for k, v in model.state_dict().items()}
            patience_counter = 0
            print("Found better model!")
            model.load_state_dict(best_model_state)
            torch.save(best_model_state, MODEL_SAVE_FILE)
            print(f"Best model saved to: {MODEL_SAVE_FILE}")
        else:
            patience_counter += 1
            print(f"No improvement in model performance, patience count: {patience_counter}/{patience}")
        
        # Early stopping check
        if patience_counter >= patience:
            print(f"Model performance did not improve for {patience} epochs, stopping training early")
            break
    
    # Load best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        torch.save(best_model_state, MODEL_SAVE_FILE)
        print(f"Final best model saved to: {MODEL_SAVE_FILE}")
    
    return model 