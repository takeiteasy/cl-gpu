(defpackage #:cl-gpu/mlx/tests
  (:use #:cl #:fiveam)
  (:local-nicknames (#:mx #:cl-gpu/mlx))
  (:export #:run-tests))
(in-package #:cl-gpu/mlx/tests)
(def-suite :cl-gpu/mlx)
(defun run-tests () (run! :cl-gpu/mlx))
