"""
Script to verify all module imports work correctly
"""

def check_imports():
    """Check if all modules can be imported successfully."""
    try:
        # Check config
        import config
        print("✓ Config module imported successfully")
        
        # Check model modules
        from models import DeepSolNet, SelfAttention, ResidualBlock
        print("✓ Model modules imported successfully")
        
        # Check dataset modules
        from datasets import SolubilityDataset, TestDataset, TestDatasetWithLabels
        print("✓ Dataset modules imported successfully")
        
        # Check utility modules
        from utils.data_processing import collate_fn, collate_fn_test, collate_fn_test_with_labels
        from utils.training import evaluate, train_model
        from utils.evaluation import evaluate_model, extract_headers
        print("✓ Utility modules imported successfully")
        
        print("\n🎉 All modules imported successfully! The refactored code structure is working correctly.")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    check_imports() 