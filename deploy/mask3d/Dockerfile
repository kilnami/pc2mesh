FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-devel

# Isolated inference runtime. The project venv and host drivers are untouched.
ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.6+PTX" \
    MAX_JOBS=2 \
    OMP_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas-dev libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
    'numpy==1.24.2' 'ninja==1.11.1.1' 'hydra-core==1.3.2' \
    'scipy==1.10.1' 'scikit-learn==1.2.2' 'plyfile==0.9' \
    'open3d==0.17.0'
RUN python -m pip install --no-cache-dir torch-scatter==2.1.1 \
    -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
ENV CUDA_HOME=/usr/local/cuda
COPY third_party/MinkowskiEngine /opt/MinkowskiEngine
WORKDIR /opt/MinkowskiEngine
RUN python setup.py install --force_cuda --blas=openblas
COPY third_party/Mask3D /opt/Mask3D
WORKDIR /opt/Mask3D/third_party/pointnet2
RUN python setup.py install
WORKDIR /opt/Mask3D
ENV PYTHONPATH=/opt/Mask3D
