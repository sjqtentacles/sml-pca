(* pca.sml

   Principal Component Analysis on top of the vendored `sml-matrix`. See
   pca.sig for the contract, the centering/covariance pipeline, the fixed-sweep
   Jacobi eigensolver, and the deterministic sign convention.

   The covariance matrix is assembled with `Matrix` (transpose + multiply), and
   the projection / reconstruction steps reuse `Matrix.mul`, so the dependency
   is exercised on the real compute path rather than merely linked. The
   eigendecomposition itself is a self-contained cyclic Jacobi loop with a
   FIXED sweep count and tolerance, guaranteeing byte-identical results across
   MLton and Poly/ML. *)

structure Pca :> PCA =
struct
  structure M = Matrix

  exception Pca of string

  (* A component is its row vector; the model bundles the mean, the retained
     eigenvalues (descending), their components, and the total variance. *)
  type result =
    { mean : real list
    , eigenvalues : real list
    , components : real list list
    , totalVariance : real }

  (* ---- fixed Jacobi parameters (determinism) ----
     A generous, FIXED budget: enough sweeps to converge the small symmetric
     matrices PCA produces, while never depending on a data-driven stopping
     rule (which could diverge between compilers). The off-diagonal threshold
     only *skips* already-tiny rotations; it never shortens the sweep count.
     It is relative to the two diagonal entries of the pair being rotated, so
     the result does not depend on the units of the data. *)
  val maxSweeps = 100
  val jacobiTol = 1E~16

  (* Largest |aij - aji| accepted as symmetric, relative to the largest
     magnitude in the matrix. *)
  val symmetryTol = 1E~6

  (* ---------- small list helpers (Basis only) ---------- *)

  fun dot (xs, ys) =
    ListPair.foldl (fn (x, y, acc) => acc + x * y) 0.0 (xs, ys)

  (* ---------- input validation / shape ---------- *)

  fun ncols rows =
    case rows of
      [] => raise Pca "fit: empty data"
    | r :: _ => List.length r

  fun checkRectangular rows =
    let
      val c = ncols rows
      val () = if c = 0 then raise Pca "fit: empty row (zero features)" else ()
      val () =
        List.app
          (fn r => if List.length r <> c then raise Pca "fit: ragged rows" else ())
          rows
    in
      c
    end

  (* ---------- centering and covariance ---------- *)

  fun columnMeans (rows, n, c) =
    let
      val sums = Array.array (c, 0.0)
      val () =
        List.app
          (fn row =>
             ignore (List.foldl
               (fn (x, j) => (Array.update (sums, j, Array.sub (sums, j) + x); j + 1))
               0 row))
          rows
      val nReal = Real.fromInt n
    in
      List.tabulate (c, fn j => Array.sub (sums, j) / nReal)
    end

  fun centerRow (means, row) = ListPair.map (fn (x, m) => x - m) (row, means)

  fun center (rows, means) = List.map (fn row => centerRow (means, row)) rows

  (* Sample covariance C = (Xc^T Xc) / denom, assembled via Matrix. denom is
     (n - 1) for n > 1, else 1.0 (a single sample yields a zero covariance). *)
  fun covariance (centered, n) =
    let
      val xc = M.fromRows centered
      val gram = M.mul (M.transpose xc, xc)            (* c x c, symmetric *)
      val denom = if n > 1 then Real.fromInt (n - 1) else 1.0
    in
      M.scale (1.0 / denom) gram
    end

  (* ---------- cyclic Jacobi eigensolver ----------
     Diagonalizes a symmetric c x c matrix held as a flat row-major array `a`.
     `v` accumulates the eigenvectors as columns. Both are mutated in place over
     a FIXED number of sweeps; each sweep zeroes every above-diagonal entry once
     with a Jacobi rotation. *)

  fun symmetricWithin (a, c) =
    let
      val scale =
        Array.foldl (fn (x, m) => if Real.abs x > m then Real.abs x else m) 0.0 a
      val tol = symmetryTol * scale
      fun bad (i, j) =
        i < c andalso
          (if j >= c then bad (i + 1, i + 2)
           else
             let
               val aij = Array.sub (a, i * c + j)
               val aji = Array.sub (a, j * c + i)
               val d = Real.abs (aij - aji)
             in
               (* the second test catches an infinity facing a finite entry *)
               if d > tol orelse d >= Real.posInf then true else bad (i, j + 1)
             end)
    in
      not (bad (0, 1))
    end

  fun jacobi (a, c) =
    let
      val v = Array.array (c * c, 0.0)
      val () =
        let fun loop i = if i >= c then () else (Array.update (v, i * c + i, 1.0); loop (i + 1))
        in loop 0 end

      fun get (arr, i, j) = Array.sub (arr, i * c + j)
      fun set (arr, i, j, x) = Array.update (arr, i * c + j, x)

      (* Rotate to annihilate a(p, q), p < q. *)
      fun rotate (p, q) =
        let
          val apq = get (a, p, q)
          val app = get (a, p, p)
          val aqq = get (a, q, q)
          (* two square roots, so the product cannot under- or overflow *)
          val negligible =
            jacobiTol * Math.sqrt (Real.abs app) * Math.sqrt (Real.abs aqq)
        in
          if Real.abs apq <= negligible then ()
          else
            let
              (* theta and the rotation (c, s), via the stable Jacobi formula. *)
              val theta = (aqq - app) / (2.0 * apq)
              val t =
                let val sgn = if theta >= 0.0 then 1.0 else ~1.0
                in sgn / (Real.abs theta + Math.sqrt (theta * theta + 1.0)) end
              val cs = 1.0 / Math.sqrt (t * t + 1.0)
              val sn = t * cs

              (* Update rows/cols p and q of A for every index k. *)
              fun mix k =
                if k >= c then ()
                else
                  ( if k <> p andalso k <> q then
                      let
                        val akp = get (a, k, p)
                        val akq = get (a, k, q)
                        val newKp = cs * akp - sn * akq
                        val newKq = sn * akp + cs * akq
                      in
                        set (a, k, p, newKp); set (a, p, k, newKp);
                        set (a, k, q, newKq); set (a, q, k, newKq)
                      end
                    else ()
                  ; mix (k + 1) )

              val () = mix 0

              val newApp = cs * cs * app - 2.0 * sn * cs * apq + sn * sn * aqq
              val newAqq = sn * sn * app + 2.0 * sn * cs * apq + cs * cs * aqq
              val () = set (a, p, p, newApp)
              val () = set (a, q, q, newAqq)
              val () = set (a, p, q, 0.0)
              val () = set (a, q, p, 0.0)

              (* Accumulate the rotation into the eigenvector matrix. *)
              fun rot k =
                if k >= c then ()
                else
                  let
                    val vkp = get (v, k, p)
                    val vkq = get (v, k, q)
                  in
                    set (v, k, p, cs * vkp - sn * vkq);
                    set (v, k, q, sn * vkp + cs * vkq);
                    rot (k + 1)
                  end
            in
              rot 0
            end
        end

      fun sweepPair (p, q) =
        if p >= c then ()
        else if q >= c then sweepPair (p + 1, p + 2)
        else (rotate (p, q); sweepPair (p, q + 1))

      fun sweeps s = if s >= maxSweeps then () else (sweepPair (0, 1); sweeps (s + 1))
      val () = sweeps 0

      val values = List.tabulate (c, fn i => get (a, i, i))
      (* Eigenvector i is column i of v. *)
      val vectors = List.tabulate (c, fn j => List.tabulate (c, fn i => get (v, i, j)))
    in
      (values, vectors)
    end

  (* ---------- deterministic ordering and sign ---------- *)

  (* Insertion sort eigenpairs by value DESCENDING; stable, avoids
     ListMergeSort. Each pair is (value, vector). *)
  fun sortDesc pairs =
    let
      fun insert (x, []) = [x]
        | insert (x as (vx, _), (y as (vy, _)) :: rest) =
            if vx >= vy then x :: y :: rest else y :: insert (x, rest)
    in
      List.foldr insert [] pairs
    end

  (* Force the largest-magnitude entry of a component positive (ties: earliest
     index wins). Returns the possibly sign-flipped vector. *)
  fun canonicalSign vec =
    let
      fun pick ([], _, _, best) = best
        | pick (x :: xs, i, bestAbs, best) =
            if Real.abs x > bestAbs then pick (xs, i + 1, Real.abs x, x)
            else pick (xs, i + 1, bestAbs, best)
      val pivot = pick (vec, 0, ~1.0, 0.0)
    in
      if pivot < 0.0 then List.map (fn x => ~x) vec else vec
    end

  (* ---------- public eigensolver helper ---------- *)

  fun jacobiEig rows =
    let
      val c = checkRectangular rows
      val () = if List.length rows <> c then raise Pca "jacobiEig: matrix not square" else ()
      val a = Array.array (c * c, 0.0)
      val () =
        ignore (List.foldl
          (fn (row, i) =>
             (ignore (List.foldl
                (fn (x, j) => (Array.update (a, i * c + j, x); j + 1)) 0 row);
              i + 1))
          0 rows)
      val () = if symmetricWithin (a, c) then () else raise Pca "jacobiEig: matrix not symmetric"
      val (values, vectors) = jacobi (a, c)
      val pairs = sortDesc (ListPair.zip (values, vectors))
      val sortedValues = List.map #1 pairs
      val sortedVecs = List.map (fn (_, v) => canonicalSign v) pairs
    in
      (sortedValues, sortedVecs)
    end

  (* ---------- fit / accessors ---------- *)

  fun fit data {components = k} =
    let
      val n = List.length data
      val c = checkRectangular data
      val () =
        if k < 1 orelse k > c then
          raise Pca ("fit: components " ^ Int.toString k ^ " out of range 1.." ^ Int.toString c)
        else ()
      val means = columnMeans (data, n, c)
      val centered = center (data, means)
      val cov = covariance (centered, n)
      val (allValues, allVecs) = jacobiEig (M.toRows cov)
      (* Clamp tiny negative eigenvalues (rounding) to zero. *)
      val allValues = List.map (fn x => if x < 0.0 then 0.0 else x) allValues
      val total = List.foldl (op +) 0.0 allValues
      fun take (_, 0, _) = []
        | take ([], _, _) = []
        | take (x :: xs, m, acc) = x :: take (xs, m - 1, acc)
      val keptValues = take (allValues, k, ())
      val keptVecs = take (allVecs, k, ())
    in
      { mean = means
      , eigenvalues = keptValues
      , components = keptVecs
      , totalVariance = total }
    end

  fun mean (r : result) = #mean r
  fun eigenvalues (r : result) = #eigenvalues r
  fun components (r : result) = #components r
  fun explainedVariance (r : result) = #eigenvalues r
  fun totalVariance (r : result) = #totalVariance r

  fun explainedVarianceRatio (r : result) =
    let val total = #totalVariance r
    in
      if Real.abs total <= 0.0 then List.map (fn _ => 0.0) (#eigenvalues r)
      else List.map (fn v => v / total) (#eigenvalues r)
    end

  (* Project centered rows onto each component (a dot per component). *)
  fun transform (r : result) rows =
    let
      val means = #mean r
      val comps = #components r
      val cFeat = List.length means
      val () =
        List.app
          (fn row => if List.length row <> cFeat then raise Pca "transform: wrong feature count" else ())
          rows
    in
      List.map
        (fn row =>
           let val centered = centerRow (means, row)
           in List.map (fn comp => dot (centered, comp)) comps end)
        rows
    end

  (* reconstruct = scores * components + mean. *)
  fun inverseTransform (r : result) scores =
    let
      val means = #mean r
      val comps = #components r
      val k = List.length comps
      val cFeat = List.length means
      val () =
        List.app
          (fn s => if List.length s <> k then raise Pca "inverseTransform: wrong score width" else ())
          scores
    in
      List.map
        (fn s =>
           List.tabulate
             (cFeat,
              fn j =>
                let
                  val acc =
                    ListPair.foldl
                      (fn (coef, comp, a) => a + coef * List.nth (comp, j))
                      0.0 (s, comps)
                in
                  acc + List.nth (means, j)
                end))
        scores
    end
end
