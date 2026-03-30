# Contributing to Stream-DiffVSR

We welcome contributions to Stream-DiffVSR. This document covers the basics.

## How to Contribute

1. Fork the repository.
2. Create a feature branch from `main`.
3. Make your changes.
4. Test on at least one platform (Mac MPS or NVIDIA CUDA).
5. Submit a pull request.

## What We Are Looking For

- MPS / Apple Silicon performance improvements
- Support for additional input formats (MP4, AVI, etc.)
- Memory optimization for 8GB Mac devices
- Better temporal coherence techniques
- Documentation improvements
- Bug fixes

## Code Style

- Follow existing code patterns.
- Use type hints where practical.
- Keep functions focused and short.
- Add docstrings to public functions.

## Testing

Run inference on the included test frames before submitting:

```bash
python inference.py \
    --model_id 'Jamichsu/Stream-DiffVSR' \
    --in_path './input/' \
    --out_path './output/' \
    --num_inference_steps 4
```

Verify the output frames look correct and no errors are thrown.

## Reporting Issues

- Include your OS version, Python version, and chip (M1, M2, etc.).
- Include the full error traceback.
- Describe what you expected vs. what happened.

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.
