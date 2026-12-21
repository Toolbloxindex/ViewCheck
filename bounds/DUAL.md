# Conditional dual bound and arithmetic

## Model

Index the six physical source rows by j. Unknown x is a 512×512 hole occupancy array with entries between zero and one. A hole has value one. No prior support restriction is imposed in the lower-bound calculation. For each native unit pixel at column and row offsets X,Y from 255.5, compute

$$
d=1-(X\sin a+Y\cos a)/L,\quad
t=(X\cos a-Y\sin a)/d,\quad
w=\sqrt{1+(t/L)^2}/d
$$

for physical angle a and L=553.74/0.2. Deposit weight w at detector position t+279.5, split linearly between neighbouring native samples. Merge contributions to each group of four adjacent channels. Round each grouped pixel weight to the nearest multiple of 1/Q for Q=16384. Discard out-of-frame contributions. The resulting integer operator is A, so the physical surrogate is A/Q. The Jacobian follows by writing the detector coordinate at unit object magnification as the lateral coordinate divided by d, and converting depth to ray length. The point deposition and linear interpolation are approximations.

The measured vector y initially represents the difference between the solid path and the inferred remaining material path. The solid reference is measured on the teaching disk. The prescribed center fit uses a six-sample squared-signal extrapolation at either edge of each selected physical row, then three center refinement steps. Nominal radius is 235.13 native pixels. Estimate the gain by the median measured-to-solid ratio over chord lengths 175 through 240 native cells in the selected rows. Infer path length by interpolating the corrected signal on the solid response curve. Keep deficits only where the ideal chord exceeds 40. Group into four-sample bins and use the project's single-precision normalized convention before conversion and rounding to native pixel-area units at resolution 1/Q. The stored y is the integer numerator. The vector m is the ideal chord sum minus y/Q, rounded to integer area units. The complete independent transformations are in [source_data.py](source_data.py).

Define the row residual r=(y−Ax)/Q. The joint uncertainty model requires both conditions below for every row, with its own nuisance slope β.

$$
\|r\|_2\le441,\qquad
\exists\beta\in[-0.10,0.10]\ \text{with}\ \|r-\beta m\|_2\le\epsilon.
$$

The second condition models a broad calibration drift along the inferred material chord. This removes one smooth nuisance direction from the tighter residual test. Merely requiring cancellation in that direction without the first condition gave zero detected local area in B01 and B02 in an initial search. An intersection can narrow the admissible set without independently tightening either radius.

The gain and drift radii were obtained on B01 through B04, using equispaced 4, 6, 8 and 12 source schedules over a half-turn, each starting at 0°,45°,90°,135°. Per selected row an admissible β minimizing the squared residual is the least-squares scalar clipped into its interval, or zero when m vanishes. The maximum measured residual norms were 400.711 for gain, 178.845 for drift against CT, and 288.123 for drift against CT and optical combined. Multiply each by 1.10 and round upward to obtain 441, 197 and 317. The intersection with 441 is retained at both drift radii.

## Lower bound

For any selected target region R, let c be its binary indicator. A missed-area query uses the complement of the predicted hole image as R. For each row choose two integer detector vectors p and q. With S=32768, the multipliers are p/S and q/S. Define

$$
h=\sum_j A_j^\top(p_j+q_j),\qquad
T_j=10(p_j+q_j)^\top y_j
-\left\lceil10Q\cdot441\,\|p_j\|_2\right\rceil
-\left\lceil10Q\epsilon\,\|q_j\|_2\right\rceil
-Q|q_j^\top m_j|.
$$

Then the following nonnegative lower bound holds for every admissible x.

$$
c^\top x\ \ge\
\frac{\max\{0,\ \sum_j T_j-10\sum_i[h_i-QS c_i]_+\}}{10QS}.
$$

The first residual bound implies pᵀr≤441‖p‖₂. The second gives qᵀr≤ε‖q‖₂+0.10|qᵀm|. Substitute y=Ax+Qr, add these inequalities and round each norm penalty upward. This gives ΣTⱼ≤10hᵀx. Since 0≤xᵢ≤1,

$$
h^\top x \le QS c^\top x + \sum_i [h_i-QS c_i]_+ .
$$

Rearrange and apply nonnegativity. The same calculation works simultaneously for every choice of R, including one selected by the reconstruction. No independence of the region and its source rows is assumed. The guarantee is deterministic conditional on the true image being feasible.

## Witness construction and numerical checks

A floating-point search used smooth approximations of the positive part and the Euclidean norms and a limited-memory quasi-Newton solver. It removed the component of q parallel to m for guidance, then rounded both multiplier vectors. The optimization is only a way to find candidates. The independent [checker](check.py) recomputes the bound using the actual rounded vectors, including the residual drift term from imperfect orthogonality. Integer square roots bound all norm penalties. The projection coefficients and calibrated vector are quantized from floating-point quantities. Exactness therefore begins with the **quantized model**. It does not extend to an unquantized scanner equation.

The checker bounds array sizes and integer magnitudes. Each row contributes at most 2Q times the largest detector weight to a cell. With six rows, each multiplier bounded by 8S, the summed positive-part terms are below 512²×6×2Q×16S, within a signed 64-bit integer. Larger squared norms and final numerators are handled as Python integers. The [negative controls](test_controls.py) confirm that zeroing a dual witness destroys the positive result and that substituting an empty one-view assignment is rejected.

For a separate single-view control, construct a binary pattern from the stored per-group prefix lengths. Verify its zero intersection with R and both error inequalities at the saved rational β. This establishes that a single view alone has an admissible zero-area explanation. A lower bound from all views and these feasible individual examples together establish an actual advantage in logical exclusion under the stated model. The same six separate images cannot be used as one joint explanation.

## Precedents

Optimization-based bounds for inverse problems and tomography are well established. [Stark](https://doi.org/10.1029/92JB00739) treats discretization and duality in inverse inference. [Quality bounds for binary tomography with arbitrary projection matrices](https://ir.cwi.nl/pub/22939/22939D.pdf) studies how far apart binary solutions may be given consistent projections. [Spal at NIST](https://www.nist.gov/publications/practical-intrinsic-error-bounds-x-ray-computed-tomography) develops regional intrinsic-error bounds. [Batlle et al.](https://arxiv.org/abs/2510.11708) address statistical calibration for multiple constrained inverse functionals. This package claims no new general duality theorem or statistical coverage. Its purpose is an explicit measurement-specific example carrying both lower-bound multipliers and opposing single-view binary constructions.
