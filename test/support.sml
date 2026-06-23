(* support.sml -- shared helpers for the sml-pca tests.

   Every PCA quantity (means, eigenvalues, loadings, projections) is floating
   point, so comparisons go through an explicit epsilon (`approx`) rather than
   string or structural equality: `Real.toString` differs between MLton and
   Poly/ML, and the closed-form expectations only match up to rounding. A loose
   default `eps` (1e-9) pins exact algebraic identities; a caller-supplied
   tolerance handles the iterative Jacobi results. *)

structure Support =
struct
  val eps = 1E~9

  fun approx (a, b) = Real.abs (a - b) <= eps

  (* approx with a caller-supplied tolerance. *)
  fun approxTol tol (a, b) = Real.abs (a - b) <= tol

  fun checkApprox name (expected, actual) =
    Harness.check name (approx (expected, actual))

  fun checkApproxTol tol name (expected, actual) =
    Harness.check name (approxTol tol (expected, actual))

  (* Elementwise list comparison within a tolerance. *)
  fun listApproxTol tol (xs, ys) =
    List.length xs = List.length ys
    andalso ListPair.all (fn (a, b) => approxTol tol (a, b)) (xs, ys)

  fun checkListApproxTol tol name (expected, actual) =
    Harness.check name (listApproxTol tol (expected, actual))
end
