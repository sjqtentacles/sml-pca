(* test_transform.sml -- projection, reconstruction, and decorrelation.

   Uses a small 2-D data set that is NOT perfectly collinear so that both
   components carry variance:

     (2,0), (0,2), (-2,0), (0,-2), (1,1), (-1,-1)

   The properties pinned here are the structural guarantees of PCA:
     - transform yields one score-row per sample and k columns;
     - keeping ALL components, transform then inverseTransform recovers the
       original data within tolerance (round-trip);
     - the covariance of the projected scores is ~diagonal (the off-diagonal
       cross-covariance between principal coordinates is ~0);
     - the columns of the score matrix have variance equal to the eigenvalues. *)

structure TransformTests =
struct
  open Support

  val tol = 1E~7

  val data =
    [ [2.0, 0.0]
    , [0.0, 2.0]
    , [~2.0, 0.0]
    , [0.0, ~2.0]
    , [1.0, 1.0]
    , [~1.0, ~1.0] ]

  fun nth (xs, i) = List.nth (xs, i)

  fun run () =
    let
      val () = Harness.section "transform: shape (one score row per sample, k cols)"
      val res = Pca.fit data {components = 2}
      val scores = Pca.transform res data
      val () = Harness.checkInt "rows of scores = samples" (6, List.length scores)
      val () = Harness.checkInt "cols of scores = k" (2, List.length (List.hd scores))

      val () = Harness.section "transform: round-trip reconstructs centered data"
      val recon = Pca.inverseTransform res scores
      fun checkRow (orig, recRow, i) =
        checkListApproxTol tol ("row " ^ Int.toString i ^ " reconstructed") (orig, recRow)
      val () =
        ignore (List.foldl
          (fn (orig, i) => (checkRow (orig, List.nth (recon, i), i); i + 1)) 0 data)

      val () = Harness.section "transform: projected scores are decorrelated (~diagonal covariance)"
      (* covariance of the two score columns, using the (n-1) denominator *)
      val col0 = List.map (fn r => nth (r, 0)) scores
      val col1 = List.map (fn r => nth (r, 1)) scores
      val n = List.length scores
      val nm1 = Real.fromInt (n - 1)
      fun mean xs = List.foldl (op +) 0.0 xs / Real.fromInt (List.length xs)
      val m0 = mean col0
      val m1 = mean col1
      (* scores are already centered (PCA centers internally), so means ~ 0 *)
      val () = checkApproxTol tol "score col0 mean ~ 0" (0.0, m0)
      val () = checkApproxTol tol "score col1 mean ~ 0" (0.0, m1)
      val cov01 =
        ListPair.foldl (fn (x, y, a) => a + (x - m0) * (y - m1)) 0.0 (col0, col1) / nm1
      val () = checkApproxTol tol "cross-covariance(score0, score1) ~ 0" (0.0, cov01)

      val () = Harness.section "transform: score-column variances equal the eigenvalues"
      val evs = Pca.eigenvalues res
      val var0 = ListPair.foldl (fn (x, _, a) => a + (x - m0) * (x - m0)) 0.0 (col0, col0) / nm1
      val var1 = ListPair.foldl (fn (y, _, a) => a + (y - m1) * (y - m1)) 0.0 (col1, col1) / nm1
      val () = checkApproxTol tol "var(score0) = lambda0" (nth (evs, 0), var0)
      val () = checkApproxTol tol "var(score1) = lambda1" (nth (evs, 1), var1)

      val () = Harness.section "transform: project a brand-new sample"
      val newScores = Pca.transform res [[2.0, 0.0]]
      val () = Harness.checkInt "one new sample -> one score row" (1, List.length newScores)
      val () = Harness.checkInt "score row has k columns" (2, List.length (List.hd newScores))
    in
      ()
    end
end
