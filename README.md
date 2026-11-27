# ⚡ Photon ⚡

**P**arallel **H**ardware **O**ptimized **T**ensor **O**perating **N**etwork

## Description

A Deep Learning framework, similar to PyTorch.

Implements a dynamic computational graph in Python that dispatches heavy arithmetic operations to
an optimized C++/CUDA backend.

## Status

Finishing frontend + adding a caching allocator for gpu backend.

## Build

- Note: need g++12 and nvcc 12.8 for compatibility with blackwell architecture on ubuntu 
