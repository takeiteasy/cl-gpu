# cl-gpu

> [!WARNING]
> **Work in progress.** This project is under development; expect missing features and breaking changes.

> [!NOTE]
> This project was made largely or entirely with AI.

S-expression GPU kernel DSL for Common Lisp with Metal, OpenCL and CUDA\* backends.

\*CUDA is planned.

See the [plan](docs/PLAN.md) for status and phases. To run kernels, see [kernels and arrays](docs/kernels.md). For kernel internals: [forms](docs/kernel-forms.md), [types](docs/types.md), [arrays](docs/arrays.md), [intrinsics](docs/intrinsics.md), the [IR](docs/kernel-ir.md), the [printers](docs/printers.md), [embeddable output](docs/kernel-parts.md), the [Metal runtime](docs/metal.md) and the [OpenCL runtime](docs/opencl.md). For BLAS on the GPU, see [Level 1](docs/blas.md) and [matrices](docs/blas-matrices.md). For N-dimensional operations, see [strided views](docs/strided-views.md), [axis reductions](docs/reductions.md) and [normalization](docs/normalization.md). For broadcast arithmetic and dtype conversion, see [elementwise operations](docs/elementwise.md) and [conversion](docs/conversion.md), including [native f64 support](docs/native-f64.md) and [complex arrays](docs/complex.md).

Reusable arithmetic and reduction plans are described in [device expressions](docs/expressions.md), with [complete-call measurements](docs/expressions-performance.md). For indexed slice copies, see [checked device gather](docs/gather.md). Model runtimes: [ONNX Runtime](docs/onnx.md) for CPU graph execution, and [MLX arrays](docs/mlx.md) on Apple Silicon with [custom Metal kernels from MLX](docs/mlx-gpu.md).

## Tests

```sh
sbcl --noinform --non-interactive --eval '(asdf:test-system "cl-gpu")'
```

On macOS, the Metal runtime has its own tests:

```sh
sbcl --noinform --non-interactive --eval '(asdf:test-system "cl-gpu/metal")'
```

The BLAS routines are tested against [trivial-simd/blas](https://github.com/takeiteasy/trivial-simd) on a Metal device:

```sh
sbcl --noinform --non-interactive --eval '(asdf:test-system "cl-gpu/blas")'
```

The reduction suites and a runnable example are described in [axis reductions](docs/reductions.md#tests). All suites pass on SBCL, ECL and CCL.

The ONNX and MLX modules build their native libraries separately and have their own test systems:

```sh
./onnx/build-native.sh
sbcl --noinform --non-interactive --eval '(require :asdf)' --eval '(asdf:test-system "cl-gpu/onnx")'
./mlx/build-native.sh
sbcl --noinform --non-interactive --eval '(require :asdf)' --eval '(asdf:test-system "cl-gpu/mlx")'
sbcl --noinform --non-interactive --eval '(require :asdf)' --eval '(asdf:test-system "cl-gpu/mlx/gpu")'
```

## License

```
cl-gpu
Copyright (C) 2026 George Watson

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
```
