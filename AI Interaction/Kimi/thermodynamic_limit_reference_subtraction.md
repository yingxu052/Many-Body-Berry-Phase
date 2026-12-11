# Thermodynamic limit of the reference-subtracted Berry holonomy

## Executive summary

The strongest defensible general statement is a **conditional theorem**: if the crossing and reference protocols remain in a uniformly gapped, unique-ground-state regime; if their common legs and endpoint gauge contributions cancel exactly; and if the periodic and antiperiodic transverse sectors are locally indistinguishable near every noncommon bend, then their subtracted Berry holonomy converges to its straight-cut value as the linear system size \(L\to\infty\). The general spectral-flow argument gives a stretched-exponential finite-size bound,
\[
|\epsilon_L|\leq \frac{C}{\pi}P(L)\exp\!\left[-c(L/\ell)^\alpha\right],
\qquad 0<\alpha\leq 1,
\]
with constants independent of the total system volume. Consequently, on the continuous branch anchored to the straight-cut result, \(\lim_{L\to\infty}\Theta_L=\Theta_*\pmod{2\pi}\). For the present topological branch, an independently established straight-cut value \(\Theta_*=-\pi/2\) therefore gives the limiting subtracted phase \(-\pi/2\), not merely a numerically extrapolated one.

This statement is deliberately narrower than three stronger claims with which it could be confused. It does **not** assert that either the crossing or reference Berry phase is individually quantized, because a remote boundary twist can contribute a nonquantized, extensive-system Berry connection even when all local observables are insensitive to that twist. It does **not** apply at a gapless transition or justify taking the critical and thermodynamic limits in the opposite order. It also does **not**, by itself, identify the limiting phase with defect monodromy: that interpretation additionally requires a gapped, local identification of the seam operations with defect Wilson-loop transport. The subtraction theorem and the defect-transport identification are separate steps with different hypotheses.

![Proof structure](references/thermodynamic_limit_proof_scheme.png)

| Claim | Strongest justified status |
|---|---|
| Subtracted holonomy has an exact thermodynamic limit | **Yes, conditionally**, under uniform-gap, locality, matching, and local-indistinguishability assumptions |
| General finite-size error | Stretched exponential, up to a polynomial prefactor |
| Exponential error for the quadratic BdG model | Available after establishing an analytic local defect-resolvent representation; not yet proved merely by the numerical fits |
| Individual crossing/reference phases become quantized | **No**; neither follows nor is needed |
| Limit at the critical point | **No**; the uniform-gap hypothesis fails |
| Limiting phase equals defect monodromy | Requires a separate Wilson-loop identification |

## Precise proposition and hypotheses

Let \(s\in\{P,A\}\) label the two transverse boundary sectors and let \(\lambda\) parametrize a fixed, smooth deformation path. Consider a family of finite-range, uniformly bounded lattice Hamiltonians \(H_{s,L}(\lambda)\), with range and interaction norm bounded independently of \(L\) and \(\lambda\). Assume that, in the selected even-parity sector, each Hamiltonian has a unique ground state and a spectral gap at least \(\Delta>0\), uniformly in \(s\), \(L\), and \(\lambda\). The crossing and reference paths must have exactly the same common legs and the same endpoint onsite-\(\mathbb Z_2\) gauge convention. Their noncommon legs are required to differ only through the distant transverse seam, while the support of \(\partial_\lambda H_{s,L}(\lambda)\) remains in a fixed bend region whose distance from that seam grows proportionally to \(L\). Total path length and \(\|\partial_\lambda H\|\) are bounded independently of \(L\), or grow slowly enough to be absorbed into the polynomial prefactor below.

The remaining hypothesis is **uniform local indistinguishability**: for every fixed-region observable \(O\) near a bend, the difference between its ground-state expectations in the two sectors vanishes with \(L\), with a bound uniform along the path. This is stronger than equality at one isolated parameter value but is physically standard in a gapped phase with a remote boundary-condition change. For finite-range, \(U(1)\)-symmetric gapped systems, exponential insensitivity of local observables and static or low-frequency responses to boundary twists has been proved; that result supports the hypothesis but does not itself control a Berry holonomy. [Watanabe](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F1803.06558&text=their%20dependence%20on%20the%20twisted%20angle%20is%20exponentially%20suppressed%20with%20the%20linear%20dimension%20of%20the%20system "citation") Quasi-adiabatic continuation supplies the complementary control of ground-state transport along a gapped path. [Hastings–Wen](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2Fcond-mat%2F0503554&text=This%20continuation%20takes%20local%20operators%20into%20local%20operators "citation")

| Hypothesis | Mathematical role | Why it cannot simply be dropped |
|---|---|---|
| Uniform gap \(\Delta>0\) | Controls the quasi-adiabatic generator and its tails | At criticality, long-range response can prevent volume-independent cancellation |
| Fixed finite range and bounded interaction strength | Gives locality estimates uniform in volume | Unbounded range or strength can connect the bend directly to the remote seam |
| Unique selected ground state | Defines a smooth Berry connection | Degeneracy requires non-Abelian holonomy and additional topological-order assumptions |
| Exact common-leg and endpoint matching | Removes global connection and gauge contributions | Local indistinguishability alone does not quantize an individual closed-cycle phase |
| Fixed bend geometry | Makes the residual response a fixed-support local observable | A deformation region growing with volume can invalidate volume-independent bounds |
| Local indistinguishability along the path | Makes the two sectors’ truncated connections equal up to small errors | Static equality at the endpoints is insufficient for an integral along the path |

**Proposition.** Under these hypotheses, there are constants \(C,c,\ell>0\), an exponent \(0<\alpha\leq1\), and an at-most-polynomial function \(P(L)\), all independent of the total number of lattice sites, such that the continuous lift of the subtracted phase obeys
\[
\left|\widetilde\Theta_L-\Theta_*\right|
\leq C P(L)e^{-c(L/\ell)^\alpha},
\qquad
|\epsilon_L|\leq \frac{C}{\pi}P(L)e^{-c(L/\ell)^\alpha}.
\]
Here \(\Theta_*\) is the exact value on the straight-cut anchor, and the lift is chosen continuously from that anchor rather than by jumping between principal-value branches. Equivalently, without choosing a lift, the distance from \(\Theta_L\) to \(\Theta_*+2\pi\mathbb Z\) obeys the same bound. Hence
\[
\lim_{L\to\infty}\Theta_L=\Theta_*\pmod{2\pi},
\qquad
\lim_{L\to\infty}e^{-i\Theta_L}=e^{-i\Theta_*}.
\]
Generic quasi-adiabatic estimates safely yield a stretched-exponential bound, generally with \(\alpha<1\); choosing \(\alpha=1\) requires stronger analyticity or resolvent control. This is the appropriate rigorous formulation of “quantization in the thermodynamic limit”: the finite-size phase need not be exactly quantized, but all deviation from the limiting discrete value disappears in the limit.

The value \(\Theta_*\) is an input to this proposition, not an output of the locality estimate. In the trivial branch, an exact straight-cut calculation or symmetry argument may give \(\Theta_*=0\). In the topological branch, if the straight-cut calculation fixes \(\Theta_*=-\pi/2\) on the chosen continuous branch, the proposition yields \(\Theta_L\to-\pi/2\pmod{2\pi}\). Antiunitary symmetries can restrict allowed finite-size values to discrete branches, but the proposition does not claim that those symmetries alone select the sign. The signed anchor and branch continuity are therefore essential parts of the statement. Numerical convergence at isolated parameters is consistent with the theorem but is not used as a hypothesis or as a substitute for the uniform-gap and locality conditions.

## Proof sketch from quasi-adiabatic locality

For a unique gapped ground state \(|\Omega_{s,L}(\lambda)\rangle\), choose its phase so that
\[
\partial_\lambda|\Omega_{s,L}(\lambda)\rangle
=-iD_{s,L}(\lambda)|\Omega_{s,L}(\lambda)\rangle,
\qquad
D_{s,L}(\lambda)=\int_{-\infty}^{\infty}dt\,W(t)
e^{iH_{s,L}(\lambda)t}\bigl[\partial_\lambda H_{s,L}(\lambda)\bigr]
e^{-iH_{s,L}(\lambda)t},
\]
where \(W\) is the standard quasi-adiabatic filter. The corresponding Berry connection is a ground-state expectation of \(D_{s,L}\), up to the fixed sign convention used for \(\theta\). Since \(\partial_\lambda H_{s,L}\) has support near the bend, Lieb–Robinson propagation and the uniform gap imply that \(D_{s,L}\) is quasi-local around that same region. The rigorous spectral-flow construction gives almost-exponentially decaying tails and extends to the thermodynamic limit for uniformly gapped paths. [Bachmann–Michalakis–Nachtergaele–Sims](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F1102.0842&text=almost%20exponentially "citation") Extended-system adiabatic theorems likewise provide errors independent of the number of degrees of freedom, which is precisely the type of volume uniformity needed here. [Bachmann–De Roeck–Fraas](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F1705.02838&text=an%20error%20bound%20that%20is%20independent%20of%20the%20number%20of%20degrees%20of%20freedom "citation")

The proof then truncates each noncommon connection generator to a neighborhood of its bend that excludes the remote seam. The truncation error is controlled by the quasi-local tails. The remaining operator has fixed support, so local indistinguishability bounds the difference between its expectation values in the \(P\) and \(A\) sectors. Integrating this uniform connection error along the fixed path bounds the mismatch of the noncommon holonomy contributions. The common legs \(X_{C,1}=X_{R,1}\) and \(Y_{C,2}=Y_{R,2}\), together with identical endpoint gauge terms, cancel **exactly**, not merely approximately. Consequently, the only surviving \(L\)-dependent contribution is the sum of the remote-sector truncation and local-expectation errors, which has the advertised stretched-exponential form. The closest rigorous analogue is the comparison of flux-space Berry loops used to prove Hall-conductance quantization with stretched-exponential finite-size corrections. [Hastings–Michalakis](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F0911.4706&text=decays%20as%20a%20stretched%20exponential%20in%20the%20linear%20size%20L "citation")

Several technical qualifications keep this proof sketch honest. The filter, truncation radius, and local-indistinguishability estimate must be chosen consistently so that the truncation neighborhood remains far from the seam as \(L\) grows; fixed bend geometry ensures that this is possible. All constants must be uniform along the entire path, not just at its endpoints. If the path length grows with \(L\), integration multiplies the local error by that length, which is why an at-most-polynomial prefactor or a growth restriction appears in the proposition. Finally, the argument controls a **difference of matched holonomies**. It does not replace the detailed straight-cut calculation, and it does not establish that the residual has an exponential rather than stretched-exponential decay unless the underlying locality and indistinguishability estimates are themselves exponential with compatible constants.

## Why matched subtraction is indispensable

Local indistinguishability says that a remote twist cannot be detected by fixed-support observables in a sufficiently large gapped system. A Berry phase, however, is an accumulated connection along a closed path and can carry global response information even when every static local expectation value is insensitive to the twist. Integer-quantum-Hall flux insertion is the standard warning: local bulk measurements need not detect an inserted remote flux at finite size, while adiabatic transport and Hall response remain nonzero. Thus the inference “the Hamiltonians differ only far away, therefore each Berry phase is unchanged” is invalid. The rigorous object must be constructed so that all potentially global contributions cancel before local indistinguishability is invoked.

The crossing/reference construction achieves precisely this cancellation. Identical first and last common legs remove the same connection integrals from the difference, while identical endpoint conventions remove state-phase ambiguities. Only the noncommon bends remain, and their parameter derivatives are localized away from the seam. The same design principle appears in microscopic definitions of anyon data, where movement operators are applied in different orders so that arbitrary operator phases cancel from the final comparison. That analogy supports the protocol logic, although it does not by itself prove that the present seam twists implement anyon Wilson loops. [Kawagoe–Levin](kimi-cite://web?url=https%3A%2F%2Flink.aps.org%2Faccepted%2F10.1103%2FPhysRevB.101.115113&text=This%20definition%20is%20manifestly%20independent%20of%20the%20phases%20of%20the%20three%20movement%20operators "citation")

| Logical step | What it establishes | What it does not establish |
|---|---|---|
| Common-leg cancellation | Exact removal of shared connection integrals | Nothing about the noncommon bends |
| Endpoint matching | Exact removal of arbitrary final-state phase conventions | Equality of separately defined crossing/reference phases |
| Quasi-adiabatic locality | Fixed-region form of each bend response, up to small tails | Sector independence of those local expectations |
| Local indistinguishability | Vanishing difference of truncated bend expectations | Quantization of an arbitrary individual Berry loop |
| Straight-cut anchor | Selection of the discrete limiting branch | Convergence away from that anchor |
| Wilson-loop identification | Physical interpretation as defect monodromy | The finite-size convergence estimate itself |

## Sharper exponential route for the quadratic BdG model

For the present finite-range free-fermion model, a stronger **exponential** estimate is plausible and can be reduced to a concrete analytic task. Write the occupied projector using a contour \(\Gamma\) that encloses the occupied spectrum and remains separated from all poles,
\[
P_{s,L}(\lambda)=\frac{1}{2\pi i}\oint_\Gamma
\bigl[z-h_{s,L}(\lambda)\bigr]^{-1}\,dz.
\]
If the bend perturbation has fixed finite rank or finite support, the resolvent identity expresses its local correction through a finite-dimensional defect matrix containing the translation-invariant Green function. Gapped local free-Fermi Hamiltonians have dedicated stability results, and their resolvents provide the natural analytic control for this construction. [Hastings](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F1706.02270&text=stability%20of%20free%20fermion%20Hamiltonians%20which%20are%20gapped%20and%20local "citation") The additional fact still to be proved is that, after exact common-leg and endpoint cancellation, every surviving term is a periodic momentum sum of a function analytic in a fixed strip around the real momentum axis.

Suppose this representation has been obtained for one surviving connection term, with
\[
S_P=\frac1L\sum_{k\in K_P}f(k),\qquad
S_A=\frac1L\sum_{k\in K_A}f(k),\qquad
f(k+2\pi)=f(k),
\]
and \(f\) bounded and analytic for \(|\operatorname{Im}k|<a\). With \(\widehat f_m=(2\pi)^{-1}\int_0^{2\pi}f(k)e^{-imk}\,dk\), Fourier summation gives the exact identities
\[
S_P=\sum_{q\in\mathbb Z}\widehat f_{qL},\qquad
S_A=\sum_{q\in\mathbb Z}(-1)^q\widehat f_{qL},\qquad
S_P-S_A=2\sum_{q\ \mathrm{odd}}\widehat f_{qL}.
\]
Analyticity implies \(|\widehat f_m|\leq M e^{-a|m|}\), and hence
\[
|S_P-S_A|\leq \frac{4M e^{-aL}}{1-e^{-2aL}}.
\]
This is a genuine exponential bound with a rate fixed by the analytic strip, not a fit to finite-size data. Geometric convergence of periodic analytic trapezoidal sums is a standard rigorous result. [Javed–Trefethen](kimi-cite://web?url=https%3A%2F%2Froyalsocietypublishing.org%2Frspa%2Farticle%2F470%2F2161%2F20130571%2F83917%2FA-trapezoidal-rule-error-bound-unifying-the-Euler&text=if%20f%20is%20periodic%20and%20analytic%2C%20the%20convergence%20is%20geometric "citation")

The free-fermion proof is therefore complete only after three model-specific checks: the bend correction must be expressed through such a defect resolvent; the occupied contour and analytic strip must remain uniform in \(L\) and along the path; and endpoint contributions must either cancel exactly or be included in the same periodic analytic representation. A uniform gap makes a fixed contour plausible, while finite-range hoppings make momentum analyticity plausible, but neither observation alone writes down the required representation for the full subtracted holonomy. Until that calculation is done, the defensible claim is **stretched exponential from general locality, with a clear route to exponential in the quadratic model**, rather than an unconditional assertion that the fitted exponential law has been mathematically proved.

## Criticality, order of limits, and defect interpretation

The theorem applies at each fixed parameter value for which the full protocol satisfies the uniform-gap hypothesis. If the gap closes as the transition is approached, the constants \(C,c,\ell\), the analytic strip, or the relevant localization length can deteriorate. The rigorous sequential statement is therefore
\[
\lim_{L\to\infty}\Theta_L(m)=\Theta_*(m)
\quad\text{for fixed gapped }m,
\]
with no assertion at the critical value. Along a parameter sequence \(m_L\) approaching criticality, convergence follows only if the explicit bound itself tends to zero, for example if \(P(L)e^{-c(m_L)[L/\ell(m_L)]^\alpha}\to0\). This condition formalizes the requirement that the system remain large compared with the relevant correlation or adiabatic localization scale. It also explains why a single finite-\(L\) fit close to the transition cannot establish the limiting statement.

The distinction between subtracted holonomy and defect monodromy is equally important. The proposition proves that the constructed scalar \(e^{-i\Theta_L}\) has an exact limit. To call that limit \(M_{vv}\), one must additionally prove that the physical seam operations are gapped implementations of the appropriate defect transport operators, that intermediate states remain in the intended defect sector, and that the endpoint comparison is precisely the Wilson-loop commutator defining monodromy. Infinite-volume flux-insertion work shows that rigorous transport and statistics statements are possible, but it also illustrates the extra structures and hypotheses involved. [Kapustin–Sopenko](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F2006.14151&text=We%20provide%20a%20rigorous%20versions%20of%20Laughlin%27s%20flux-insertion%20argument "citation") The clean manuscript logic is therefore “matched subtraction converges” followed by “under the transport identification, the limit equals monodromy,” rather than combining both into one unqualified claim.

| Regime or interpretation | Valid conclusion |
|---|---|
| Fixed gapped parameter, \(L\to\infty\) | Exact limiting subtracted holonomy, under the stated hypotheses |
| \(L\to\infty\) while approaching criticality | Convergence only if the explicit finite-size bound still tends to zero |
| Exactly at a gap-closing transition | No claim from this argument |
| General interacting finite-range model | Stretched-exponential estimate is the safe general form |
| Uniformly analytic quadratic model with the required defect representation | Exponential estimate |
| Monodromy interpretation | Requires an independent defect Wilson-loop identification |

## Manuscript-ready formulation

> **Thermodynamic-limit statement.** Suppose the crossing and reference protocols are implemented by finite-range Hamiltonians with a unique ground state in the selected parity sector and a spectral gap bounded below uniformly in system size and along every deformation path. Keep the bend geometry fixed, choose identical endpoint gauge conventions, and assume that the two transverse boundary sectors are locally indistinguishable in every fixed neighborhood of the noncommon bends. The common legs and endpoint contributions then cancel exactly. Quasi-adiabatic locality reduces each remaining bend contribution to a fixed-region ground-state expectation value, up to corrections decaying with the distance to the remote seam. It follows that the residual of the reference-subtracted holonomy obeys \(|\epsilon_L|\leq (C/\pi)P(L)e^{-c(L/\ell)^\alpha}\) for some \(0<\alpha\leq1\) and constants independent of the total system volume. Consequently, on the continuous branch connected to the straight-cut anchor, \(\lim_{L\to\infty}\Theta_L=\Theta_*\pmod{2\pi}\). In the topological branch, the independently established anchor \(\Theta_*=-\pi/2\) therefore implies \(\Theta_L\to-\pi/2\pmod{2\pi}\). For a quadratic Hamiltonian, if the remaining response admits a periodic analytic defect-resolvent representation, the estimate strengthens to \(|\epsilon_L|\leq C'e^{-c'L}\). These statements do not require quantization of either cycle separately, do not apply at a gapless critical point, and identify the limit with defect monodromy only after the seam operations are independently shown to implement the corresponding Wilson-loop transport.

For a main-text manuscript, the first three sentences and the limiting statement could be retained, with the explicit bound and free-fermion qualification moved to an appendix or supplementary note. This presentation makes the logical status clear to a referee: the thermodynamic-limit assertion follows from stated gapped-locality hypotheses, the discrete limiting value comes from the straight-cut anchor, and the exponential law is distinguished from the more general stretched-exponential estimate. The numerical results then serve as evidence that the simulated model realizes the assumed regime and as an estimate of its finite-size scale, rather than being asked to carry the entire proof. That division makes the claim both stronger and more defensible than an unqualified extrapolation from the available sizes.
