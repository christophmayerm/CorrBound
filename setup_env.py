#!/usr/bin/env python3
"""
Setup script to ensure the corrbound package can be imported from any directory.
This script should be imported at the top of any script that uses the corrbound package.
"""

import sys
import os
from pathlib import Path


def setup_corrbound_path():
    """Add the src directory to Python path to enable corrbound imports."""
    # Get the project root (where this script is located)
    project_root = Path(__file__).parent.absolute()
    src_path = project_root / "src"
    
    # Add src to Python path if not already there
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    
    # Verify the package can be imported
    try:
        import corrbound
        print(f"✓ Successfully set up corrbound package imports from {src_path}")
    except ImportError as e:
        print(f"✗ Failed to import corrbound package: {e}")
        print(f"  src_path: {src_path}")
        print(f"  sys.path: {sys.path[:3]}...")  # Show first 3 entries


if __name__ == "__main__":
    setup_corrbound_path() 