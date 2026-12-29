(* test_scaling.sml -- results must not depend on the units of the data.

   Multiplying every sample by s multiplies the covariance by s^2: the
   components stay the same and each eigenvalue scales by s^2. The symmetry
   check of `jacobiEig` is likewise relative to the size of the matrix. *)

structure ScalingTests =
struct
  open Support

  val tol = 1E~9

  val data =
    [ [2.5, 2.4], [0.5, 0.7], [2.2, 2.9], [1.9, 2.2], [3.1, 3.0]
    , [2.3, 2.7], [2.0, 1.6], [1.0, 1.1], [1.5, 1.6], [1.1, 0.9] ]

  fun scaled s = List.map (List.map (fn x => x * s)) data

  (* true when jacobiEig rejects m with Pca *)
  fun rejects m = (ignore (Pca.jacobiEig m); false) handle Pca.Pca _ => true

  fun run () =
    let
      val base = Pca.fit data {components = 2}
      fun checkScale (name, s) =
        let
          val r = Pca.fit (scaled s) {components = 2}
          fun row (m, i) = List.nth (Pca.components m, i)
        in
          checkListApproxTol tol ("pc1 unchanged at scale " ^ name) (row (base, 0), row (r, 0));
          checkListApproxTol tol ("pc2 unchanged at scale " ^ name) (row (base, 1), row (r, 1));
          checkListApproxTol tol ("eigenvalues scale by s^2 at scale " ^ name)
            (Pca.eigenvalues base, List.map (fn x => x / s / s) (Pca.eigenvalues r))
        end

      val () = Harness.section "scaling: fit does not depend on the units"
      val () = checkListApproxTol 1E~4 "reference pc1" ([0.6779, 0.7352], List.nth (Pca.components base, 0))
      val () = checkScale ("1e-7", 1E~7)
      val () = checkScale ("1e-20", 1E~20)
      val () = checkScale ("1e50", 1E50)

      val () = Harness.section "scaling: small block next to a large entry"
      val (vals, vecs) =
        Pca.jacobiEig [[1.0, 0.0, 0.0], [0.0, 2E~18, 1E~18], [0.0, 1E~18, 2E~18]]
      val () = checkListApproxTol tol "eigenvalues 1, 3e-18, 1e-18"
                 ([1.0, 3.0, 1.0],
                  ListPair.map (fn (x, s) => x * s) (vals, [1.0, 1E18, 1E18]))
      val r2 = 1.0 / Math.sqrt 2.0
      val () = checkListApproxTol tol "small block is diagonalized"
                 ([0.0, r2, r2], List.nth (vecs, 1))

      val () = Harness.section "scaling: symmetry tolerance is relative"
      (* the two entries differ by one unit in the last place *)
      val big = [[0.0, 1E12], [1E12 + 1.220703125E~4, 0.0]]
      val () = Harness.check "large, symmetric to rounding: accepted" (not (rejects big))
      val () = checkListApproxTol tol "eigenvalues +-1e12"
                 ([1.0, ~1.0],
                  List.map (fn x => x / 1E12) (#1 (Pca.jacobiEig big))
                  handle Pca.Pca _ => [])
      val () = Harness.check "small, plainly asymmetric: rejected"
                 (rejects [[0.0, 1E~7], [9E~7, 0.0]])
      val () = Harness.check "just inside the tolerance: accepted"
                 (not (rejects [[0.0, 100.0], [100.00009, 0.0]]))
      val () = Harness.check "just outside the tolerance: rejected"
                 (rejects [[0.0, 100.0], [100.00011, 0.0]])
    in
      ()
    end
end
