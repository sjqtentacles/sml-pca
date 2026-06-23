(* test_jacobi.sml -- the cyclic Jacobi symmetric eigensolver.

   `Pca.jacobiEig` diagonalizes a symmetric matrix with a FIXED number of
   sweeps, returning (eigenvalues, eigenvectors-as-rows) sorted by eigenvalue
   DESCENDING with the deterministic sign convention (largest-magnitude entry
   of each eigenvector forced positive).

   We pin it on a 2x2 with a closed-form spectrum:

     A = [[2, 1], [1, 2]]  -> eigenvalues 3 and 1, eigenvectors
       (1/sqrt2, 1/sqrt2) for 3, and (1/sqrt2, -1/sqrt2) for 1.

   and on a diagonal matrix (already diagonal -> identity eigenvectors), and we
   verify the spectral identity A*v = lambda*v on a 3x3. *)

structure JacobiTests =
struct
  open Support

  val tol = 1E~9
  val r2 = 1.0 / Math.sqrt 2.0

  fun run () =
    let
      val () = Harness.section "jacobi: 2x2 with closed-form spectrum"
      val (vals, vecs) = Pca.jacobiEig [[2.0, 1.0], [1.0, 2.0]]
      val () = checkApproxTol tol "lambda0 = 3" (3.0, List.nth (vals, 0))
      val () = checkApproxTol tol "lambda1 = 1" (1.0, List.nth (vals, 1))
      val () = Harness.check "eigenvalues descending" (List.nth (vals, 0) > List.nth (vals, 1))
      (* sign convention: largest-magnitude entry positive -> both ~ r2 *)
      val v0 = List.nth (vecs, 0)
      val () = checkApproxTol tol "v0[0] = 1/sqrt2" (r2, List.nth (v0, 0))
      val () = checkApproxTol tol "v0[1] = 1/sqrt2" (r2, List.nth (v0, 1))
      val v1 = List.nth (vecs, 1)
      (* (a, -a): largest |.| is index 0 (tie broken earliest) -> index 0 positive *)
      val () = checkApproxTol tol "v1[0] = 1/sqrt2" (r2, List.nth (v1, 0))
      val () = checkApproxTol tol "v1[1] = -1/sqrt2" (~r2, List.nth (v1, 1))

      val () = Harness.section "jacobi: eigenvectors are unit length and orthogonal"
      val () = checkApproxTol tol "|v0| = 1"
                 (1.0, Math.sqrt (List.foldl (fn (x, a) => a + x * x) 0.0 v0))
      val () = checkApproxTol tol "|v1| = 1"
                 (1.0, Math.sqrt (List.foldl (fn (x, a) => a + x * x) 0.0 v1))
      val () = checkApproxTol tol "v0 . v1 = 0"
                 (0.0, ListPair.foldl (fn (x, y, a) => a + x * y) 0.0 (v0, v1))

      val () = Harness.section "jacobi: diagonal matrix is already solved"
      val (dvals, _) = Pca.jacobiEig [[5.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 9.0]]
      val () = checkApproxTol tol "diag lambda0 = 9" (9.0, List.nth (dvals, 0))
      val () = checkApproxTol tol "diag lambda1 = 5" (5.0, List.nth (dvals, 1))
      val () = checkApproxTol tol "diag lambda2 = 2" (2.0, List.nth (dvals, 2))

      val () = Harness.section "jacobi: spectral identity A v = lambda v (3x3)"
      val a = [[4.0, 1.0, 2.0], [1.0, 3.0, 0.0], [2.0, 0.0, 5.0]]
      val (svals, svecs) = Pca.jacobiEig a
      (* check A * v_i = lambda_i * v_i for each eigenpair *)
      fun matVec (m, v) = List.map (fn row => ListPair.foldl (fn (x, y, acc) => acc + x * y) 0.0 (row, v)) m
      fun checkPair (lam, v, i) =
        let
          val av = matVec (a, v)
          val lv = List.map (fn x => lam * x) v
        in
          checkListApproxTol tol ("A v" ^ Int.toString i ^ " = lambda v" ^ Int.toString i) (lv, av)
        end
      val () = checkPair (List.nth (svals, 0), List.nth (svecs, 0), 0)
      val () = checkPair (List.nth (svals, 1), List.nth (svecs, 1), 1)
      val () = checkPair (List.nth (svals, 2), List.nth (svecs, 2), 2)
      val () = Harness.check "3x3 eigenvalues descending"
                 (List.nth (svals, 0) >= List.nth (svals, 1)
                  andalso List.nth (svals, 1) >= List.nth (svals, 2))
    in
      ()
    end
end
