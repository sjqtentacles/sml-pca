(* test_validation.sml -- input validation and the deterministic sign
   convention.

   `fit` must reject empty data, ragged rows, and out-of-range component
   counts; `jacobiEig` must reject non-square and non-symmetric matrices. The
   sign convention is re-pinned here directly: regardless of which sign an
   eigensolver might naturally produce, the entry of largest absolute value of
   each returned component is positive. *)

structure ValidationTests =
struct
  open Support

  val tol = 1E~9

  fun run () =
    let
      val () = Harness.section "validation: fit rejects malformed input"
      val () = Harness.checkRaises "empty data raises" (fn () => Pca.fit [] {components = 1})
      val () = Harness.checkRaises "ragged rows raise"
                 (fn () => Pca.fit [[1.0, 2.0], [3.0]] {components = 1})
      val () = Harness.checkRaises "components = 0 raises"
                 (fn () => Pca.fit [[1.0, 2.0], [3.0, 4.0]] {components = 0})
      val () = Harness.checkRaises "components > features raises"
                 (fn () => Pca.fit [[1.0, 2.0], [3.0, 4.0]] {components = 3})

      val () = Harness.section "validation: jacobiEig rejects bad matrices"
      val () = Harness.checkRaises "non-square raises"
                 (fn () => Pca.jacobiEig [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
      val () = Harness.checkRaises "non-symmetric raises"
                 (fn () => Pca.jacobiEig [[1.0, 2.0], [9.0, 3.0]])

      val () = Harness.section "validation: deterministic sign convention"
      (* A = [[2,1],[1,2]] eigenvector for lambda=3 is (a, a); convention forces
         the largest-magnitude entry positive, so both entries are positive. *)
      val (_, vecs) = Pca.jacobiEig [[2.0, 1.0], [1.0, 2.0]]
      val pc1 = List.nth (vecs, 0)
      val maxEntry = List.foldl (fn (x, m) => if Real.abs x > Real.abs m then x else m) 0.0 pc1
      val () = Harness.check "largest-magnitude entry of pc1 is positive" (maxEntry > 0.0)
      (* idempotent: fitting twice gives identical (sign-pinned) components *)
      val d = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]
      val a1 = Pca.components (Pca.fit d {components = 1})
      val a2 = Pca.components (Pca.fit d {components = 1})
      val () = checkListApproxTol tol "components deterministic across fits"
                 (List.hd a1, List.hd a2)
    in
      ()
    end
end
