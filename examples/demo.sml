(* demo.sml

   A tour of `sml-pca`: fit Principal Component Analysis on a small 2-D data set
   built on top of the vendored `sml-matrix`, then inspect the principal axes,
   the explained-variance ratio, the projected scores, and a rank-1
   reconstruction. The output is byte-identical across MLton and Poly/ML
   (fixed-decimal formatting, deterministic sign convention, ASCII '-').

   Build and run with `make example`. *)

structure P = Pca

(* Real formatting that is byte-identical across compilers (fixed decimals;
   always includes a decimal point). A leading ASCII '-' is used for negatives
   (never the SML '~'), to match across runtimes. *)
fun fmt k x =
  let
    val s = Real.fmt (StringCvt.FIX (SOME k)) x
  in
    String.translate (fn c => if c = #"~" then "-" else String.str c) s
  end

fun line s = print (s ^ "\n")
fun fmtList xs = "[" ^ String.concatWith ", " (List.map (fmt 4) xs) ^ "]"

(* indexed iteration without List.appi (not in the Basis we target) *)
fun appi f xs = ignore (List.foldl (fn (x, i) => (f (i, x); i + 1)) 0 xs)

(* Samples spread mostly along a tilted axis, with a little off-axis noise so
   both components carry variance. *)
val data =
  [ [2.5, 2.4]
  , [0.5, 0.7]
  , [2.2, 2.9]
  , [1.9, 2.2]
  , [3.1, 3.0]
  , [2.3, 2.7]
  , [2.0, 1.6]
  , [1.0, 1.1]
  , [1.5, 1.6]
  , [1.1, 0.9] ]

val () = line "=== sml-pca demo =============================================="
val () = line ""
val () = line ("Fitted PCA on " ^ Int.toString (List.length data)
               ^ " samples x 2 features (built on sml-matrix).")
val () = line ""

val res = P.fit data {components = 2}

val () = line ("Per-feature mean (centering): " ^ fmtList (P.mean res))
val () = line ""

val () = line "Principal components (rows; largest-magnitude entry forced positive):"
val () =
  appi
    (fn (i, comp) => line ("  pc" ^ Int.toString (i + 1) ^ " = " ^ fmtList comp))
    (P.components res)
val () = line ""

val () = line ("Eigenvalues (variance per axis, descending): " ^ fmtList (P.eigenvalues res))
val () = line ("Explained variance ratio: " ^ fmtList (P.explainedVarianceRatio res))
val () = line ("Total variance: " ^ fmt 4 (P.totalVariance res))
val () = line ""

val () = line "Projected scores (first 3 samples onto both components):"
val scores = P.transform res data
val () =
  appi
    (fn (i, s) =>
       if i < 3 then line ("  sample " ^ Int.toString i ^ " -> " ^ fmtList s) else ())
    scores
val () = line ""

val () = line "Rank-1 reconstruction (keep only pc1):"
val res1 = P.fit data {components = 1}
val scores1 = P.transform res1 data
val recon1 = P.inverseTransform res1 scores1
val () =
  appi
    (fn (i, r) =>
       if i < 3 then
         line ("  sample " ^ Int.toString i ^ ": " ^ fmtList (List.nth (data, i))
               ^ " -> " ^ fmtList r)
       else ())
    recon1
val () = line ""
val () = line ("pc1 alone explains "
               ^ fmt 4 (List.nth (P.explainedVarianceRatio res1, 0))
               ^ " of the total variance.")
val () = line ""
val () = line "==============================================================="
