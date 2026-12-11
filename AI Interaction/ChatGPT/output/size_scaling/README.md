# Finite-torus Berry scaling with complex pairing on the cuts

Python 3 and NumPy perform the calculation. ReportLab generates the figure. From this directory run `python sweep.py`, `python full_cycles.py`, and `python summarize.py` in order. The high-resolution endpoint check is reproducible with `python scale.py --size 50 --mass -5 --phi 24 --freq 36 --hom 8` and the same command with mass -2.

Each even torus size 6 through 50 uses the two-orbital Bloch model with t=t1=1, Delta_p=0.25, Delta_s=0.125, and the original fixed both_jagged site sets or straight cuts. Every positive directed bond carries its signed twist angle a and pairing factor cos(a)+0.1i sin(a). Reverse pairing is fixed by antisymmetry. No isolated additional bond excursion is applied.

Physical phases use i<psi|dpsi>. The reported signed residual is (gamma_C-gamma_R)/pi minus the straight, lambda=0 branch (0 at m=-5 and 1/2 at m=-2). These branches are the same input used in the supplied scaling calculation and were checked with direct finite-size overlaps in the earlier runs. Large-L calculations transport these branches; they do not independently determine them.

## Numerical reduction

On each leg the transverse twist is 0 or pi. We compute the bulk imaginary-frequency resolvent and its square by summing all finite-torus momenta. The straight seam is restored by an eight-dimensional Woodbury update per transverse momentum. Integrating Gaussian Berry curvature along lambda from zero to 0.1 gives the straight-cut correction. For bent cuts, moving the spatial bends to the straight representative by the onsite number rotation leaves a finite-support perturbation V, including the onsite pairing, and an extra particle-density connection. A second Woodbury update and integration of the curvature along H_s=H_straight+sV give the additional bent-cut correction. The construction of V and the curvature and gauge terms follow the supplied free_fermion_code/scaling_engine.py and scaling_berry_curvature.py, with the complex pairing factor and its derivative included in both the seam and the defect. The relative phase uses only the two pairs of legs that differ between C and R. The two common legs are also integrated for the individual C and R columns.

All sizes are actual periodic finite-torus sums. There is no boundary truncation or extrapolation in L. Phases at lambda=0.1, the effects of the bends, and their size dependence are calculated, not imposed as quantized anchors.

## Precision

The primary signed residuals use Gauss-Legendre orders (18,28,6) for twist angle on each pi interval, mapped positive frequency, and homotopy parameter. In the CSV, quadrature_change_over_pi is the absolute change compared with (12,18,4), not a certified error bound. An extra (24,36,8) calculation checks L=50. Individual R phases use (12,18,4); individual C phases combine R with the finer relative phase. To retain precision near pi/2, use the signed residual column directly. Residual magnitudes below 1e-13 in units of pi are conservatively labeled unresolved. Fitted lengths use only resolved points and assume zero offset.

The angular overlap discretization of the earlier independent small-L calculation also has finite error. Agreement improves upon extrapolating its two finest mesh sizes to the continuum (leading error proportional to the squared mesh spacing).
