(defpackage #:cl-gpu/mlx/gpu
  (:use #:cl)
  (:shadow #:define-kernel)
  (:local-nicknames (#:mx #:cl-gpu/mlx) (#:gpu #:cl-gpu))
  (:export #:define-kernel #:clear-kernel-cache #:live-kernel-count))
