(* test_fit.sml -- fitting PCA on data with an obvious dominant axis.

   The samples lie (mean-centered) along the line y = x:

     (0,0), (1,1), (2,2), (3,3), (4,4)

   so the first principal component must point along (1/sqrt2, 1/sqrt2) up to
   the documented sign convention (largest-magnitude entry positive), and the
   second eigenvalue must be ~0 (no spread off the line).

   Properties pinned here:
     - mean is the per-feature average (2, 2);
     - the first component ~ (1/sqrt2, 1/sqrt2);
     - eigenvalues are non-negative and descending;
     - explainedVarianceRatio sums to ~1 when all components are kept;
     - the dominant component carries ~all the variance. *)

structure FitTests =
struct
  open Support

  val tol = 1E~7
  val r2 = 1.0 / Math.sqrt 2.0

  val diagonalData = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]

  fun run () =
    let
      val () = Harness.section "fit: per-feature mean (centering)"
      val res = Pca.fit diagonalData {components = 2}
      val () = checkListApproxTol tol "mean = [2, 2]" ([2.0, 2.0], Pca.mean res)

      val () = Harness.section "fit: dominant axis is (1/sqrt2, 1/sqrt2)"
      val comps = Pca.components res
      val pc1 = List.nth (comps, 0)
      val () = checkApproxTol tol "pc1[0] = 1/sqrt2" (r2, List.nth (pc1, 0))
      val () = checkApproxTol tol "pc1[1] = 1/sqrt2" (r2, List.nth (pc1, 1))

      val () = Harness.section "fit: eigenvalues non-negative and descending"
      val evs = Pca.eigenvalues res
      val l0 = List.nth (evs, 0)
      val l1 = List.nth (evs, 1)
      val () = Harness.check "lambda0 >= 0" (l0 >= 0.0)
      val () = Harness.check "lambda1 >= 0" (l1 >= 0.0)
      val () = Harness.check "lambda0 >= lambda1 (descending)" (l0 >= l1)
      (* sample covariance: var along the line is 2*Var(x); Var(x) with (n-1)=4
         over [0..4] centered = (4+1+0+1+4)/4 = 2.5, so lambda0 = 2*2.5 = 5.0 *)
      val () = checkApproxTol tol "lambda0 = 5.0" (5.0, l0)
      val () = checkApproxTol tol "lambda1 ~ 0 (no off-line spread)" (0.0, l1)

      val () = Harness.section "fit: explained variance and ratio"
      val expv = Pca.explainedVariance res
      val () = checkListApproxTol tol "explainedVariance = eigenvalues" (evs, expv)
      val ratio = Pca.explainedVarianceRatio res
      val ratioSum = List.foldl (op +) 0.0 ratio
      val () = checkApproxTol tol "explainedVarianceRatio sums to 1" (1.0, ratioSum)
      val () = checkApproxTol tol "first component explains ~all variance"
                 (1.0, List.nth (ratio, 0))
      val () = checkApproxTol tol "totalVariance = sum of eigenvalues"
                 (l0 + l1, Pca.totalVariance res)

      val () = Harness.section "fit: truncated model (k = 1)"
      val res1 = Pca.fit diagonalData {components = 1}
      val () = Harness.checkInt "one eigenvalue kept" (1, List.length (Pca.eigenvalues res1))
      val () = Harness.checkInt "one component kept" (1, List.length (Pca.components res1))
      val () = checkApproxTol tol "kept lambda0 = 5.0" (5.0, List.nth (Pca.eigenvalues res1, 0))
      (* total variance counts ALL eigenvalues, so the kept ratio is still ~1 here *)
      val () = checkApproxTol tol "truncated total variance still 5.0" (5.0, Pca.totalVariance res1)

      val () = Harness.section "fit: components are orthonormal"
      val c0 = List.nth (comps, 0)
      val c1 = List.nth (comps, 1)
      fun norm v = Math.sqrt (List.foldl (fn (x, a) => a + x * x) 0.0 v)
      val () = checkApproxTol tol "|pc1| = 1" (1.0, norm c0)
      val () = checkApproxTol tol "|pc2| = 1" (1.0, norm c1)
      val () = checkApproxTol tol "pc1 . pc2 = 0"
                 (0.0, ListPair.foldl (fn (x, y, a) => a + x * y) 0.0 (c0, c1))
    in
      ()
    end
end
