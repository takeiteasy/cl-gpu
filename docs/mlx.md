# MLX arrays

`cl-gpu/mlx` wraps MLX's C API for lazy array computation and inference on macOS Apple Silicon. Operations construct lazy graphs; `eval` evaluates a group of outputs together and `to-vector` copies F32 data to Lisp.

```lisp
(cl-gpu/mlx:with-array-scope ()
  (let* ((x (cl-gpu/mlx:from-data '(1 2 3 4) '(2 2)))
         (y (cl-gpu/mlx:matmul x (cl-gpu/mlx:transpose x))))
    (cl-gpu/mlx:eval y)
    (cl-gpu/mlx:to-vector y :evaluate nil)))
; => #(5.0 11.0 11.0 25.0)
```

## Installation

Build the native libraries explicitly, then load the system. ASDF does not download or compile native code.

macOS Apple Silicon, Xcode with Metal tools, CMake, Git and SBCL are required. Lisp dependencies are CFFI, trivial-garbage and Bordeaux Threads.

```sh
./mlx/build-native.sh
```

```lisp
(asdf:load-system "cl-gpu/mlx")
(cl-gpu/mlx:initialize)
(cl-gpu/mlx:available-p)
```

The build uses mlx-c v0.7.0 at commit `a341b4925024b88b2c593468f16e12f5e17315da`, with MLX v0.32.2. Native artifacts live in gitignored `mlx/.native/`. Set `CL_MLX_BUILD_JOBS` to control build parallelism; the default is four jobs.

### Library locations

The default shim is `mlx/.native/shim/libclmlx.dylib`; the Metal library is `mlx/.native/build/_deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib`.

Override these with `CL_MLX_LIBRARY` and `CL_MLX_METALLIB`, or `initialize`'s `:library` and `:metallib` arguments. Keep the shim, mlx-c and MLX from the same pinned build.

## Lifetime

`with-array-scope` releases every array created inside it, including on errors. `retain` transfers an array out of the current scope; its caller owns it and calls `release`. Release is idempotent. Access after release signals `mlx-error`. Finalizers provide a fallback; use explicit cleanup for predictable memory use.

Graphs retain their input dependencies, so releasing an input handle does not invalidate an output graph. `from-pointer` copies data into MLX-owned memory; the source buffer can be released after the call.

`live-array-count` reports live Lisp-owned handles, not GPU bytes.

## Operations

| Capability | Functions |
|---|---|
| Construction and inspection | `from-data`, `from-pointer`, `zeros`, `shape`, `dtype`, `size` |
| Shape and indexing | `reshape`, `transpose`, `slice`, `slice-update`, `take` |
| Arithmetic | `add`, `multiply`, `matmul`, `sigmoid`, `gelu`, `astype` |
| Fused blocks | `rmsnorm`, `rope`, `attention` |
| Affine 4-bit weights | `quantized-matmul`, `dequantize` |
| Symmetric Q8 groups | `symmetric-quantize`, `symmetric-dequantize` |
| Execution | `eval`, `to-vector`, `with-device`, `device`, `synchronize` |

Shapes and slice vectors use axis order, with exclusive slice stops. `from-data` accepts flat Lisp sequences for F32/F64/S32/U32/U8; `from-pointer` also accepts raw F16/BF16 encodings. Device-specific dtype restrictions are enforced by MLX.

`to-vector` requires row-contiguous F32 data. It evaluates by default; `:evaluate nil` only reads an already evaluated array. Use `astype` to convert another dtype and `eval` to evaluate it.

`gelu` preserves shape and uses the standard tanh approximation: `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x³)))`. It constructs a lazy native graph and follows ordinary array ownership.

## Symmetric Q8

`symmetric-quantize` returns two owned arrays: S8 codes with the input shape, and F32 scales with the last dimension replaced by `ceiling(dimension / 32)`. Groups stay within each row of the final axis; partial groups are supported.

```lisp
(cl-gpu/mlx:with-array-scope ()
  (multiple-value-bind (codes scales)
      (cl-gpu/mlx:symmetric-quantize (cl-gpu/mlx:from-data '(127 -127 0.5 1.5) '(1 4)))
    (cl-gpu/mlx:to-vector (cl-gpu/mlx:symmetric-dequantize codes scales))))
; => #(127.0 -127.0 0.0 2.0)
```

Input converts to F32. Each group uses scale `max(abs(group))/127`, signed codes in `[-127,127]` and nearest rounding with ties to even. Zero groups use scale one; other scales have a floor of the smallest normal F32 value. Dequantization returns row-contiguous F32 data, saturating reconstruction at finite F32 extrema. This encoding is separate from affine quantized weights and GGUF Q8_0.

Encoding checks finiteness through a device reduction and reads its scalar result, synchronizing that check. The payload stays on the selected device. Graph construction for decoding remains lazy. Both outputs follow the ordinary scope/retain/release rules; an invalid final dimension, non-finite input or mismatched decoder shapes signals `mlx-error`.

## Devices and threads

GPU execution is the default. `with-device (:cpu)` selects CPU graph construction within its body. The shim creates a distinct stream per native thread and device. `synchronize` waits for the current thread's stream. Arrays may cross threads; do not concurrently release or mutate the same array handle.

Native calls preserve the calling thread's floating-point environment. Errors are captured in native thread-local storage and signalled as `mlx-error` after the call returns.[^handler]

## Tests

```sh
sbcl --noinform --non-interactive --eval '(require :asdf)' --eval '(asdf:test-system "cl-gpu/mlx")'
```

Tests execute real CPU/GPU graphs, fused operations, 4-bit matmul, symmetric Q8 groups, cleanup and native error paths. Loading the Lisp system alone does not load the native library. Rebuild the shim after updating bindings that add native entry points.

[^handler]: mlx-c's error handler is process-global. The shim installs its handler once; another consumer sharing the same native mlx-c library must not replace it while `cl-gpu/mlx` is active.
