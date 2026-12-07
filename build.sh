#!/bin/bash

# PyOctoMap Build Script
# This script automates the build and installation process

set -e  # Exit on any error

echo "🚀 Building PyOctoMap..."

# Check if we're in the right directory
if [ ! -f "setup.py" ]; then
    echo "❌ Error: setup.py not found. Please run this script from the project root directory."
    exit 1
fi

# Check Python version
python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "📋 Python version: $python_version"

# Check if required packages are installed
echo "📦 Checking dependencies..."
python3 -c "import setuptools" 2>/dev/null || {
    echo "❌ setuptools not found. Installing..."
    pip install setuptools
}

python3 -c "import numpy" 2>/dev/null || {
    echo "❌ NumPy not found. Installing..."
    pip install numpy
}

required_cython="3.1.6"
python3 - <<PY 2>/dev/null || {
import Cython
import sys
sys.exit(0 if Cython.__version__ == "$required_cython" else 1)
PY
    echo "ℹ️  Ensuring Cython==$required_cython..."
    pip install --upgrade "Cython==$required_cython"
}

python3 -c "import wheel" 2>/dev/null || {
    echo "❌ wheel not found. Installing..."
    pip install wheel
}

echo "ℹ️  Note: Libraries are bundled in the wheel under pyoctomap/lib, and rpath points to \$ORIGIN/lib."

# Build OctoMap C++ libraries first
echo "🔨 Building OctoMap C++ libraries..."
if [ ! -d "src/octomap" ]; then
    echo "❌ Error: OctoMap source not found. Please ensure submodule is initialized:"
    echo "  git submodule update --init --recursive"
    exit 1
fi

# Check if libraries already exist
if [ -d "src/octomap/lib" ] && { ls src/octomap/lib/*.so >/dev/null 2>&1 || ls src/octomap/lib/*.dylib >/dev/null 2>&1; }; then
    echo "✅ OctoMap libraries already exist, skipping build"
else
    echo "🔨 Building OctoMap from source..."
    cd src/octomap
    
    # Create build directory
    rm -rf build install lib
    mkdir -p build lib
    cd build
    
    if [ "$(uname -s)" = "Darwin" ]; then
        INSTALL_RPATH='@loader_path'
        MACOSX_RPATH_FLAG='-DCMAKE_MACOSX_RPATH=ON'
    else
        INSTALL_RPATH='$ORIGIN'
        MACOSX_RPATH_FLAG='-DCMAKE_MACOSX_RPATH=OFF'
    fi

    # Configure with CMake
    echo "Configuring with CMake..."
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$(pwd)/../install" \
        -DCMAKE_CXX_STANDARD=14 \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_SHARED_LIBS=ON \
        "$MACOSX_RPATH_FLAG" \
        "-DCMAKE_INSTALL_RPATH=$INSTALL_RPATH" \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DBUILD_OCTOVIS_SUBPROJECT=OFF \
        -DBUILD_DYNAMICETD3D_SUBPROJECT=ON \
        -DDYNAMICEDT3D_BUILD_EXAMPLES=OFF \
        -DBUILD_TESTING=OFF
    
    # Build and install the libraries
    echo "Building OctoMap libraries..."
    cmake --build . --parallel "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    cmake --install .
    
    for sub in lib lib64; do
        if [ -d "../install/$sub" ]; then
            cp -av "../install/$sub"/liboctomap* "../install/$sub"/liboctomath* "../install/$sub"/libdynamicedt3d* ../lib/ 2>/dev/null || true
        fi
    done
    
    # Return to project root
    cd ../../..
    echo "✅ OctoMap libraries built successfully!"
fi

# Clean previous builds
echo "🧹 Cleaning previous builds..."
rm -rf build/ dist/ *.egg-info/ 2>/dev/null || true
# Also remove any locally-built extensions that could shadow installed package
rm -f pyoctomap/*.so pyoctomap/*.so.* pyoctomap/*.dylib octomap/*.so octomap/*.so.* octomap.cpython-*.so 2>/dev/null || true

# Build the wheel with bundled libraries
echo "🔨 Building wheel package with bundled libraries..."
python3 setup.py bdist_wheel

# Check if wheel was created
wheel_file=$(ls dist/*.whl 2>/dev/null | head -1)
if [ -z "$wheel_file" ]; then
    echo "❌ Error: Wheel file not created!"
    exit 1
fi

echo "✅ Wheel created: $wheel_file"

# Install the wheel
echo "📦 Installing wheel..."
pip install "$wheel_file" --force-reinstall

# Test the installation (no env vars)
echo "🧪 Testing installation (no env vars required)..."
# Change to a different directory to avoid source directory conflicts
cd /tmp
python3 - <<'PY'
import pyoctomap
print('✅ OctoMap import successful!')
# Basic functionality
t = pyoctomap.OcTree(0.1)
t.updateNode([1.0, 2.0, 3.0], True)
n = t.search([1.0, 2.0, 3.0])
if n and t.isNodeOccupied(n):
    print('✅ Basic functionality working!')
else:
    print('❌ Basic functionality test failed!')
    raise SystemExit(1)
PY

echo ""
echo "🎉 Build and installation completed successfully!"
echo "📁 Wheel file: $wheel_file"
echo "📦 Libraries bundled: liboctomap, libdynamicedt3d, liboctomath"
echo "📖 Demos available in the examples/ folder (e.g., examples/basic_test.py)"
echo "Usage:"
echo "  import pyoctomap"
echo "  tree = pyoctomap.OcTree(0.1)"
echo "  tree.updateNode([1.0, 2.0, 3.0], True)"
