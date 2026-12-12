# ONNX Runtime

`cl-gpu/onnx` runs ONNX graphs through ONNX Runtime's C API on the CPU. A small native bridge owns C API table access; Lisp owns resource wrappers and error translation.

## Installation

Build the C bridge, register the project, then load the system. Python is unnecessary for loading or running a model.

Install a C compiler and CMake, then:

```sh
./onnx/build-native.sh
ln -s ~/git/cl-gpu ~/quicklisp/local-projects/cl-gpu
```

The build script downloads the pinned ONNX Runtime 1.31.0 CPU archive, verifies its SHA256, and builds against its official header. Native files stay in `onnx/.native/`. Keep that directory with the project; the bridge links to the runtime distribution there.[^upstream]

```lisp
(asdf:load-system "cl-gpu/onnx")
(cl-gpu/onnx:runtime-version) ; => "1.31.0"
```

Set `ONNXRUNTIME_ROOT` to a 1.31.0 distribution containing `include/` and `lib/`, then run the build script. Set `CL_ONNX_LIBRARY` to override the bridge library's absolute path at Lisp load time. The bridge checks C API compatibility when loaded; a missing library produces a loader error.

## Runtime and ownership

A session executes an ONNX graph. Tensors own native storage; release each resource explicitly after its last use.

```lisp
(cl-gpu/onnx:with-session (session "tests/fixtures/onnx/add.onnx")
  (let ((input (cl-gpu/onnx:make-tensor #(2 4) '(2))) (outputs nil))
    (unwind-protect
         (progn
           (setf outputs (cl-gpu/onnx:run session (list (cons "x" input))))
           (cl-gpu/onnx:tensor-data (cdar outputs))) ; => #(3.0 5.0)
      (mapc (lambda (pair) (cl-gpu/onnx:release (cdr pair))) outputs)
      (cl-gpu/onnx:release input))))
```

### Interfaces

| Operation | Result |
|---|---|
| `open-session path :threads 1` | Owned CPU session; runtime resolves graph external data |
| `session-inputs`, `session-outputs` | Lists of `value-info` records: name, dtype, shape; `-1` denotes dynamic dimensions |
| `make-tensor data shape :dtype :f32` | Owned tensor; supported types are `:f32`, `:i32`, `:i64`; NIL data zero-fills |
| `tensor-data tensor :start 0 :end nil` | Copied flat vector, optionally a storage slice |
| `tensor-shape`, `tensor-dtype` | Tensor metadata |
| `run session inputs :options nil` | Alist of output names and owned tensors; inputs are borrowed |
| `make-run-options`, `terminate-run` | Per-call termination handle and cross-thread stop signal |
| `release` | Idempotent cleanup; accepts NIL |

Scalars have shape NIL; zero-length dimensions are supported. Data length must match the shape. Input names must match session inputs exactly. Unsupported element types and native failures signal `onnx-error`.

### Lifetime and threading

Keep the session, all input tensors and run options alive until `run` returns. Outputs have independent ownership and remain valid until released. Closed resources reject further native access. Metadata is copied into Lisp values.

`terminate-run` may be called from another thread while `run` executes. Wait for `run` to return before releasing its resources, including the termination handle. Use new run options after termination. Callers synchronize release against access; finalizers do not replace explicit cleanup.

## Tests

`asdf:test-system "cl-gpu/onnx"` executes committed tiny ONNX graphs offline, including termination of an active native loop and subsequent reuse of the session. No model downloads are needed after the runtime is installed.

Regenerate fixtures with development-only Python:

```sh
uv run --with onnx==1.20.1 python onnx/tools/fixtures.py
```

[^upstream]: [ONNX Runtime C installation and API](https://onnxruntime.ai/docs/get-started/with-c.html). ONNX Runtime remains separately licensed; retain the notices shipped in its distribution.
