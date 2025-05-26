import torch
from esm.sdk.api import *
from config import DEVICE


def collate_fn(batch, client):
    """
    Data batch processing function for labeled training/validation data.
    
    Args:
        batch: List of (sequence, label) tuples
        client: ESMC client for protein encoding
        
    Returns:
        tuple: (sequences_tensor, labels_tensor)
    """
    sequences, labels = zip(*batch)
    
    # Encode protein sequences
    encoded_sequences = []
    for seq in sequences:
        protein = ESMProtein(sequence=seq)
        protein_tensor = client.encode(protein)
        logits_output = client.logits(
            protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
        )
        # Use embeddings as features
        embedding = logits_output.embeddings
        encoded_sequences.append(embedding)
    
    # Pad encoded sequences to same length
    seq_lengths = [seq.shape[1] for seq in encoded_sequences]
    max_len = max(seq_lengths)
    
    padded_sequences = []
    for seq, length in zip(encoded_sequences, seq_lengths):
        if length < max_len:
            # Ensure padding is on the same device as seq
            padding = torch.zeros(1, max_len - length, 960, dtype=torch.float32, device=seq.device)
            padded_seq = torch.cat([seq, padding], dim=1)
            padded_sequences.append(padded_seq.squeeze(0))  # [max_len, 960]
        else:
            padded_sequences.append(seq.squeeze(0))  # [max_len, 960]
    
    # Convert to tensors
    sequences_tensor = torch.stack(padded_sequences)  # [batch_size, max_len, 960]
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=sequences_tensor.device)
    
    return sequences_tensor, labels_tensor


def collate_fn_test(batch, client):
    """
    Data batch processing function for unlabeled test data.
    
    Args:
        batch: List of sequences
        client: ESMC client for protein encoding
        
    Returns:
        torch.Tensor: sequences_tensor
    """
    sequences = [item for item in batch]
    
    # Encode protein sequences
    encoded_sequences = []
    for seq in sequences:
        try:
            protein = ESMProtein(sequence=seq)
            protein_tensor = client.encode(protein)
            logits_output = client.logits(
                protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
            )
            # Use embeddings as features
            embedding = logits_output.embeddings
            encoded_sequences.append(embedding)
        except Exception as e:
            print(f"Error encoding sequence: {e}")
            # If encoding fails, use zero tensor as replacement
            encoded_sequences.append(torch.zeros(1, 1, 960, dtype=torch.float32, device=DEVICE))
    
    # Pad encoded sequences to same length
    seq_lengths = [seq.shape[1] for seq in encoded_sequences]
    max_len = max(seq_lengths)
    
    padded_sequences = []
    for seq, length in zip(encoded_sequences, seq_lengths):
        if length < max_len:
            # Ensure padding is on the same device as seq
            padding = torch.zeros(1, max_len - length, 960, dtype=torch.float32, device=seq.device)
            padded_seq = torch.cat([seq, padding], dim=1)
            padded_sequences.append(padded_seq.squeeze(0))  # [max_len, 960]
        else:
            padded_sequences.append(seq.squeeze(0))  # [max_len, 960]
    
    # Convert to tensor
    sequences_tensor = torch.stack(padded_sequences)  # [batch_size, max_len, 960]
    
    return sequences_tensor


def collate_fn_test_with_labels(batch, client):
    """
    Data batch processing function for labeled test data.
    
    Args:
        batch: List of (sequence, label) tuples
        client: ESMC client for protein encoding
        
    Returns:
        tuple: (sequences_tensor, labels_tensor)
    """
    sequences, labels = zip(*batch)
    
    # Get sequence tensor
    sequences_tensor = collate_fn_test(sequences, client)
    
    # Convert labels to tensor
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=sequences_tensor.device)
    
    return sequences_tensor, labels_tensor 