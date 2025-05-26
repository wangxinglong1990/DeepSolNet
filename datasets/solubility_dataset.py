import torch
from torch.utils.data import Dataset


class SolubilityDataset(Dataset):
    """
    FASTA dataset loader for protein solubility prediction with labels.
    
    Args:
        fasta_file (str): Path to FASTA file containing protein sequences
        has_labels (bool): Whether the dataset contains labels in headers
    """
    
    def __init__(self, fasta_file, has_labels=True):
        self.sequences = []
        self.labels = []
        self.has_labels = has_labels
        
        with open(fasta_file, 'r') as f:
            sequence = ""
            header = ""
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if sequence and header:
                        self.sequences.append(sequence)
                        if has_labels:
                            # Assume label format is "A-0" or "A-1", where 0 = insoluble, 1 = soluble
                            label = 1 if header.split()[-1].endswith('-1') else 0
                            self.labels.append(label)
                    header = line
                    sequence = ""
                else:
                    sequence += line
            
            # Add the last sequence
            if sequence and header:
                self.sequences.append(sequence)
                if has_labels:
                    label = 1 if header.split()[-1].endswith('-1') else 0
                    self.labels.append(label)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        if self.has_labels:
            return self.sequences[idx], self.labels[idx]
        else:
            return self.sequences[idx], -1  # Return -1 when no labels available


class TestDataset(Dataset):
    """
    Test dataset loader for unlabeled protein sequences.
    
    Args:
        fasta_file (str): Path to FASTA file containing protein sequences
    """
    
    def __init__(self, fasta_file):
        self.sequences = []
        self.headers = []
        
        with open(fasta_file, 'r') as f:
            sequence = ""
            header = ""
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if sequence and header:
                        self.sequences.append(sequence)
                        self.headers.append(header)
                    header = line[1:]  # Remove '>' symbol
                    sequence = ""
                else:
                    sequence += line
            
            # Add the last sequence
            if sequence and header:
                self.sequences.append(sequence)
                self.headers.append(header)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx]


class TestDatasetWithLabels(Dataset):
    """
    Test dataset loader for labeled protein sequences.
    
    Args:
        fasta_file (str): Path to FASTA file containing protein sequences with labels
    """
    
    def __init__(self, fasta_file):
        self.sequences = []
        self.headers = []
        self.labels = []
        
        with open(fasta_file, 'r') as f:
            sequence = ""
            header = ""
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if sequence and header:
                        self.sequences.append(sequence)
                        self.headers.append(header)
                        # Assume label format is "A-0" or "A-1", where 0 = insoluble, 1 = soluble
                        label = 1 if header.split()[-1].endswith('-1') else 0
                        self.labels.append(label)
                    header = line[1:]  # Remove '>' symbol
                    sequence = ""
                else:
                    sequence += line
            
            # Add the last sequence
            if sequence and header:
                self.sequences.append(sequence)
                self.headers.append(header)
                label = 1 if header.split()[-1].endswith('-1') else 0
                self.labels.append(label)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx] 