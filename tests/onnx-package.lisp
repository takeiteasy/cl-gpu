(defpackage #:cl-gpu/onnx/tests
  (:use #:cl #:fiveam)
  (:local-nicknames (#:ox #:cl-gpu/onnx) (#:bt #:bordeaux-threads-2))
  (:export #:run-tests))
(in-package #:cl-gpu/onnx/tests)
(def-suite :cl-gpu/onnx)
(defun run-tests () (run! :cl-gpu/onnx))
(defun fixture (name) (asdf:system-relative-pathname "cl-gpu" (concatenate 'string "tests/fixtures/onnx/" name)))
