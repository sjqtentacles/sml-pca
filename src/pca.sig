(* pca.sig

   Principal Component Analysis in pure Standard ML, built on top of the
   vendored dense linear-algebra library `sml-matrix`. PCA finds an orthonormal
   basis (the principal components) of the feature space ordered so that the
   first axis captures the largest variance of the (mean-centered) data, the
   second the largest of the remaining variance, and so on.

   Pipeline:
     1. center the data by subtracting the per-feature mean,
     2. form the sample covariance matrix C = (Xc^T Xc) / (n - 1)
        (population covariance, dividing by n, when there is a single sample),
     3. diagonalize the symmetric C with the cyclic Jacobi eigenvalue
        algorithm (a FIXED number of sweeps and a FIXED tolerance, so MLton and
        Poly/ML produce byte-identical results),
     4. sort the eigenpairs by eigenvalue descending and keep the requested
        number of components.

   Sign convention (DETERMINISTIC):
     The eigenvectors returned by an eigensolver are only defined up to an
     overall sign. We pin the sign of each component so that the entry of
     largest absolute value is positive (ties broken by the earliest such
     index). This makes `components` reproducible across runs and compilers.

   Purity: no FFI, no IO, no clock, no randomness, no threads. All outputs are
   `real`, so callers must compare them through a tolerance, never via string
   or structural equality. *)

signature PCA =
sig
  (* The fitted model. Opaque: build it with `fit` and read it through the
     accessors below. *)
  type result

  (* Raised on malformed input: an empty data set, ragged rows (rows of
     differing width), or a requested component count outside 1..features. *)
  exception Pca of string

  (* fit data {components = k}

     `data` is a list of rows; each row is one sample, each column one feature.
     All rows must be non-empty and of equal length. `k` principal components
     are retained, 1 <= k <= number of features.

     Centering uses the per-feature mean; the covariance uses the unbiased
     (n - 1) denominator when there is more than one sample, and n (= 1)
     otherwise. *)
  val fit : real list list -> {components : int} -> result

  (* The per-feature mean subtracted from the data during centering. Length =
     number of features. *)
  val mean : result -> real list

  (* The retained eigenvalues of the covariance matrix, in DESCENDING order.
     Each is the variance captured by the corresponding component; all are
     non-negative (clamped at 0 to absorb tiny negative rounding). Length = k. *)
  val eigenvalues : result -> real list

  (* The retained principal axes (loadings) as rows: `components result` has k
     rows, each of length = number of features, and the rows are orthonormal.
     Row i is the eigenvector for `eigenvalues`(i), with the deterministic sign
     convention applied (largest-magnitude entry positive). *)
  val components : result -> real list list

  (* The variance explained by each retained component. This equals
     `eigenvalues` for the covariance-based PCA used here. Length = k. *)
  val explainedVariance : result -> real list

  (* Each retained component's share of the TOTAL variance (the sum over ALL
     eigenvalues, not just the retained ones). The full set sums to ~1.0; a
     truncated model sums to <= 1.0. Length = k. *)
  val explainedVarianceRatio : result -> real list

  (* The total variance of the data (the sum of every eigenvalue / the trace of
     the covariance matrix), used as the denominator of the ratio. *)
  val totalVariance : result -> real

  (* transform result rows

     Project samples onto the retained components. Each input row is centered
     with the model's stored mean and then dotted against each component, so
     the result has one row per input sample and k columns (the principal
     coordinates / scores). Rows must match the model's feature count. *)
  val transform : result -> real list list -> real list list

  (* inverseTransform result scores

     Map principal coordinates back to the (approximate) original feature space:
     reconstruct = scores * components + mean. With all components retained this
     inverts `transform` up to rounding; with a truncated model it is the best
     rank-k reconstruction. *)
  val inverseTransform : result -> real list list -> real list list

  (* jacobiEig a

     Symmetric eigendecomposition of `a` (given as rows; must be square and
     symmetric to within 1e-6 of its largest entry, else `Pca` is raised; the
     upper triangle is the one used) via the cyclic Jacobi algorithm with a FIXED
     sweep count and tolerance. Returns (values, vectors) where `values` are the
     eigenvalues and column j of `vectors` (returned as rows) is the matching
     eigenvector, with eigenpairs sorted by eigenvalue DESCENDING and the
     deterministic sign convention applied. Exposed as a reusable helper. *)
  val jacobiEig : real list list -> real list * real list list
end
