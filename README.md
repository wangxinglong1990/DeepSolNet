# DeepSolNet: Deep Learning on Protein Language Model Embeddings Unlocks Accurate Prediction of Protein Solubility

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

DeepSolNet is a state-of-the-art deep learning model for predicting protein solubility using protein language model embeddings. Our approach leverages the ESM (Evolutionary Scale Modeling) protein language model to extract rich sequence representations, which are then processed by a novel hybrid architecture combining bidirectional LSTM, multi-scale CNN, self-attention mechanism, and bilinear pooling.

## Model Architecture

![DeepSolNet Architecture](model.png)

The DeepSolNet architecture consists of several key components:

1. **Protein Language Model Embeddings**: ESM-based sequence encoding
2. **Bidirectional LSTM**: Captures long-range sequence dependencies
3. **Multi-scale CNN**: Extracts local features at different scales
4. **Self-Attention Mechanism**: Focuses on critical regions in the sequence
5. **Bilinear Pooling**: Captures high-order feature interactions
6. **Feature Fusion**: Combines all extracted features for final prediction

## Features

- **High Performance**: Achieves state-of-the-art accuracy in protein solubility prediction
- **Robust Architecture**: Combines multiple deep learning techniques for comprehensive sequence analysis
- **Modular Design**: Clean, maintainable code structure with separate modules
- **Easy to Use**: Simple command-line interface for training and prediction
- **Comprehensive Evaluation**: Detailed performance metrics and result visualization

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster training)

### Clone the Repository

```bash
git clone https://github.com/wangxinglong1990/DeepSolNet.git
cd DeepSolNet
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Download Pre-trained Model

To use DeepSolNet, you need to download the pre-trained ESM model:

1. Download the ESM-C 300M model from HuggingFace:
   ```bash
   # Create the weights directory if it doesn't exist
   mkdir -p data/weights
   
   # Download the model (you can also download manually from the link below)
   wget -O data/weights/esmc_300m_2024_12_v0.pth https://huggingface.co/EvolutionaryScale/esmc-300m-2024-12/resolve/main/pytorch_model.bin
   ```

2. Or download manually from: https://huggingface.co/EvolutionaryScale/esmc-300m-2024-12
   
   Place the downloaded model file as `data/weights/esmc_300m_2024_12_v0.pth`

**Note**: The pre-trained model file is approximately 1.2GB in size.

## Usage

### Data Preparation

Prepare your protein sequences in FASTA format. The expected label format in headers is:
- `>protein_name-0` for insoluble proteins
- `>protein_name-1` for soluble proteins

### Training

Train the DeepSolNet model using the training script:

```bash
python train.py
```

The training script will:
- Load training and validation datasets
- Initialize the DeepSolNet model
- Train with early stopping
- Save the best model to `data/models/solubility_model.pth`

### Prediction

Evaluate the trained model on test data:

```bash
python predict.py
```

The prediction script will:
- Load the trained model
- Evaluate on test dataset
- Generate comprehensive evaluation metrics
- Save results to the `results/` directory

### Configuration

Model and training parameters can be adjusted in `config.py`:

- `BATCH_SIZE`: Batch size for training and inference
- `LEARNING_RATE`: Learning rate for optimization
- `HIDDEN_DIM`: Hidden dimension of the model
- `NUM_EPOCHS`: Maximum number of training epochs
- `PATIENCE`: Early stopping patience

## Project Structure

```
DeepSolNet/
├── models/                     # Model architecture modules
│   ├── __init__.py
│   ├── attention.py           # Self-attention and residual blocks
│   └── deepsolnet.py          # Main DeepSolNet architecture
├── datasets/                   # Dataset handling modules
│   ├── __init__.py
│   └── solubility_dataset.py  # Dataset classes for FASTA files
├── utils/                      # Utility functions
│   ├── __init__.py
│   ├── data_processing.py     # Data preprocessing and collation
│   ├── training.py            # Training utilities
│   └── evaluation.py          # Evaluation utilities
├── dataset/                    # Data directory
│   ├── Train_dataset.fasta
│   ├── validation_dataset.fasta
│   └── test_dataset.fasta
├── data/                       # Model and results directory
│   └── models/
├── results/                    # Output directory for predictions
├── config.py                   # Configuration file
├── train.py                    # Training script
├── predict.py                  # Prediction script
├── requirements.txt            # Python dependencies
├── model.png                   # Model architecture diagram
└── README.md                   # This file
```

## Model Performance

DeepSolNet achieves excellent performance on protein solubility prediction:

- **Accuracy**: High classification accuracy
- **F1 Score**: Balanced precision and recall
- **MCC**: Strong Matthews Correlation Coefficient
- **Sensitivity/Specificity**: Excellent performance on both classes

Detailed evaluation metrics are saved in `results/evaluation_metrics.json` after running the prediction script.

## Results Format

The prediction results are saved in multiple formats:

1. **CSV format**: `results/predictions_with_evaluation.csv`
2. **Tab-separated**: `results/predictions_with_evaluation.txt`
3. **JSON format**: `results/predictions_with_evaluation.json`
4. **Metrics**: `results/evaluation_metrics.json`

Each result includes:
- Sequence ID
- True label (if available)
- Predicted label
- Solubility probability

## Contributing

We welcome contributions to DeepSolNet! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Citation

If you use DeepSolNet in your research, please cite our paper:

```bibtex
@article{deepsolnet2024,
  title={Deep learning on protein language model embeddings unlocks accurate prediction of protein solubility},
  author={[Author Names]},
  journal={[Journal Name]},
  year={2024},
  volume={[Volume]},
  pages={[Pages]},
  doi={[DOI]}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- ESM team for the protein language model
- PyTorch team for the deep learning framework
- All contributors and users of DeepSolNet

## Contact

For questions, issues, or collaborations, please:

- Open an issue on GitHub
- Contact: [wangxinglong1990@github.com](mailto:wangxinglong1990@github.com)

---

**DeepSolNet** - Advancing protein solubility prediction through deep learning and protein language models. "# DeepSolNet" 
