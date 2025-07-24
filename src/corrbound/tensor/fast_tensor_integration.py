"""
Integration module for fast tensor operations.
Allows easy switching between original and optimized implementations.
"""

import os
import importlib

# Configuration flag - set to True to use fast implementations
USE_FAST_TENSOR_OPS = os.environ.get('USE_FAST_TENSOR', 'true').lower() == 'true'

def get_tensor_modules():
    """
    Returns the appropriate tensor modules based on configuration.
    
    Returns:
        tuple: (two_way_module, k_way_module)
    """
    if USE_FAST_TENSOR_OPS:
        try:
            # Try to import fast implementations
            fast_two_way = importlib.import_module('corrbound.tensor.fast_two_way_approx')
            fast_k_way = importlib.import_module('corrbound.tensor.fast_k_way_approx')
            print("Using FAST tensor implementations with Numba acceleration")
            return fast_two_way, fast_k_way
        except ImportError as e:
            print(f"Fast tensor implementations not available ({e}), falling back to original")
            # Fall back to original implementations
    
    # Use original implementations
    original_two_way = importlib.import_module('corrbound.tensor.two_way_approx')
    original_k_way = importlib.import_module('corrbound.tensor.k_way_approx')
    print("Using ORIGINAL tensor implementations")
    return original_two_way, original_k_way

def patch_tensor_imports():
    """
    Monkey-patch the tensor module imports to use fast implementations.
    This allows existing code to use fast implementations without modification.
    """
    if not USE_FAST_TENSOR_OPS:
        return
    
    try:
        import sys
        
        # Import fast modules
        fast_two_way = importlib.import_module('corrbound.tensor.fast_two_way_approx')
        fast_k_way = importlib.import_module('corrbound.tensor.fast_k_way_approx')
        
        # Replace in sys.modules so future imports get the fast versions
        sys.modules['corrbound.tensor.two_way_approx'] = fast_two_way
        sys.modules['corrbound.tensor.k_way_approx'] = fast_k_way
        
        print("Successfully patched tensor imports to use FAST implementations")
        print("Note: First run may be slower due to Numba JIT compilation")
        print("Subsequent runs will be significantly faster")
        
    except ImportError as e:
        print(f"Failed to patch tensor imports: {e}")

# Convenience functions for direct usage
def get_estimate_functions():
    """
    Get the estimation functions from the appropriate modules.
    
    Returns:
        dict: Dictionary with estimation function names as keys
    """
    two_way_mod, k_way_mod = get_tensor_modules()
    
    return {
        'estimate_2_way_inner_product': two_way_mod.estimate_2_way_inner_product,
        'estimate_3_way_inner_product': k_way_mod.estimate_3_way_inner_product,
        'estimate_4_way_inner_product': k_way_mod.estimate_4_way_inner_product,
        'estimate_5_way_inner_product': k_way_mod.estimate_5_way_inner_product,
        'load_two_way_vectors': two_way_mod.load_dict_vectors,
        'load_k_way_vectors': k_way_mod.load_dict_vectors,
    }

# Auto-patch imports when this module is imported
# Comment out this line if you want manual control
patch_tensor_imports() 