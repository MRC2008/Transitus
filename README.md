# Transitus

**Transitus** is an experimental Python prototype for searching for low-$\Delta v$, two-impulse transfers between two bound Keplerian orbits in three-dimensional space.

The programme uses a genetic algorithm (GA) to search over candidate transfer geometries. Each candidate describes a transfer orbit through four parameters, and its feasibility is assessed by reconstructing the corresponding Keplerian conic and checking whether it reaches the selected point on the target orbit.

Transitus is intended as an exploratory astrodynamics project. It is not a validated mission-design package, and its numerical search does not guarantee a globally optimal solution.

## Problem formulation

The model considers a spacecraft moving under the gravitational influence of a single fixed central body. The initial and target orbits are prescribed elliptic Keplerian orbits, and the transfer consists of:

1. an impulsive manoeuvre from the initial orbit;
2. a single Keplerian transfer arc;
3. an impulsive manoeuvre onto the target orbit.

The objective is to minimise the sum of the magnitudes of the two velocity changes,

$$
\Delta v_{\mathrm{total}} = \lVert \mathbf{v}_{t,1}-\mathbf{v}_{1}\rVert
+ \lVert \mathbf{v}_{2}-\mathbf{v}_{t,2}\rVert,
$$

where the subscripts $1$ and $2$ denote the departure and arrival points, respectively.

The target orbit is treated as an unoccupied orbit: the programme seeks a point on it, rather than requiring rendezvous with a target spacecraft. Consequently, no phasing or prescribed time-of-flight condition is imposed.

### Assumptions and scope

The present prototype assumes:

- a fixed central body with gravitational parameter $\mu$;
- a two-body Keplerian dynamical model;
- impulsive burns at departure and arrival;
- elliptic initial, target, and transfer orbits;
- negligible spacecraft mass and no finite-thrust modelling.

It does not model atmospheric drag, thrust arcs, third-body perturbations, radiation pressure, or other non-Keplerian effects. It does not impose a time-of-flight constraint or solve a rendezvous problem.

## Candidate representation

Each candidate is represented by four genes,

$$
(\nu_1,\nu_2,\mathcal{E},\gamma),
$$

with:

| Gene | Meaning |
|---|---|
| $\nu_1$ | True anomaly on the initial orbit, in radians |
| $\nu_2$ | True anomaly on the target orbit, in radians |
| $\mathcal{E}$ | Specific mechanical energy of the transfer orbit |
| $\gamma$ | Generalised signed flight angle at departure, in radians |

The transfer speed at departure follows from the vis-viva energy relation,

$$
v_{t,1}=\sqrt{2\left(\mathcal{E}+\frac{\mu}{r_1}\right)}.
$$

The departure velocity is resolved into radial and transverse components,

$$
v_r=v_{t,1}\sin\gamma,\qquad
v_\theta=v_{t,1}\cos\gamma.
$$

The angle $\gamma$ is defined over $[-\pi,\pi)$. Unlike the conventional flight-path-angle interval, this range permits the transverse component to change sign. Thus, the sign of $\cos\gamma$ also encodes the orientation of the transfer orbit's angular momentum. This allows the four-gene representation to distinguish the two senses of motion without introducing a separate prograde/retrograde Boolean gene.

For non-collinear endpoint position vectors, the two endpoint radii determine the transfer plane. The programme reconstructs the transfer conic from the departure Cartesian state, using its angular-momentum and eccentricity vectors, and tests whether the resulting orbit passes through the selected target position.

### Endpoint compatibility and repair

Not every combination of the four genes defines a transfer orbit that reaches the selected target point. The implementation therefore uses an endpoint-compatibility condition to repair the flight-angle gene after candidate generation, crossover, and mutation.

The current implementation searches for compatible values of $\gamma$ by scanning three intervals separated by the near-radial singularities and then applying bisection to detected sign changes. The inherited or mutated value of $\gamma$ is used to select the nearest detected root.

This is a numerical prototype method, not a proof that every compatible root will be found. In particular, a root that merely touches zero without changing sign may be missed by the scan.

## Collinear endpoint treatment

When the departure and arrival position vectors are collinear, they do not uniquely determine a transfer plane. The prototype therefore treats this geometry separately.

For **antiparallel** endpoint vectors, `CollinearPlaneSolver` sign-aligns the initial and target orbital-plane normals and samples transfer-plane inclinations between the two endpoint orbital planes. The default angular step is $1^\circ$, and the exact limiting inclination is included even when it does not fall on an integer-degree grid point.

Each sampled plane is tested for a bound transfer conic that reaches the target position. Valid samples are compared by total $\Delta v$, and the least-cost sampled solution is returned.

This is a discrete grid search: its result is the best among the sampled inclinations, not necessarily the continuous minimum. The present solver requires antiparallel endpoint vectors. Same-direction collinear endpoints are not handled by this solver.

## Genetic algorithm

The search maintains a population of feasible candidates and evolves it over a prescribed number of generations. The principal defaults are:

| Parameter | Default |
|---|---:|
| Population size | 360 |
| Number of generations | 200 |
| Elitism fraction | 0.20 |
| Random-immigrant fraction | 0.05 |
| Per-gene mutation probability | 0.15 |
| Tournament size | 3 |

At each generation, the best candidates are retained, new random feasible candidates are introduced, and the remaining population is replenished through crossover and mutation.

Crossover uses the six possible ways of choosing two of the four gene positions from one parent; the complementary two positions are inherited from the other parent. Thus, a mating pair can produce at most six distinct inheritance-pattern offspring in one crossover event. Parent selection is performed by tournament selection, and parents may be selected again in subsequent mating events.

Mutation is applied independently to each gene according to the configured mutation probability. Angular genes are wrapped into their prescribed intervals, while transfer energy is clipped to the configured search interval. Candidate repair is then attempted before evaluation.

The random seed can be set through `GAConfig.random_seed` for reproducibility. The command-line entry point currently leaves it unset, so runs use a non-fixed random seed.

## Installation

Transitus requires Python 3.10 or later and NumPy.

Install NumPy with:

```bash
python -m pip install numpy
```

No Lambert solver or external astrodynamics package is required.

## Running the prototype

Run the script from a terminal:

```bash
python transitus_ga_prototype_working.py
```

The programme requests the following orbital data.

### Initial orbit

- semimajor axis $a_1$;
- eccentricity $e_1$;
- gravitational parameter $\mu$.

The initial orbit is constructed in a reference orientation: its periapsis direction is the positive $x$-axis, and its periapsis velocity points along the positive $y$-axis. This fixes the initial orbital plane as the $xy$-plane.

### Target orbit

- target eccentricity vector $(e_x,e_y,e_z)$;
- target periapsis velocity vector $(v_x,v_y,v_z)$;
- target semimajor axis $a_2$, entered earlier in the prompt sequence.

The eccentricity vector specifies both the target eccentricity and the direction of periapsis. The periapsis velocity vector specifies the orientation and direction of motion of the target orbit. The programme checks that the supplied target periapsis velocity is consistent with the specified semimajor axis, eccentricity, and gravitational parameter.

For a circular target orbit, the eccentricity vector is zero; the programme uses the positive $x$-axis as its reference periapsis direction.

### Genetic-algorithm settings

The programme then requests the population size and number of generations. Pressing Enter accepts the defaults of 360 and 200, respectively.

All dimensional quantities must use one consistent unit system. For example, if distances are entered in kilometres and time in seconds, $\mu$ must be in $\mathrm{km^3\,s^{-2}}$, velocities in $\mathrm{km\,s^{-1}}$, and specific energies in $\mathrm{km^2\,s^{-2}}$.

The default transfer-semimajor-axis search interval is finite:

$$
0.25\min(a_1,a_2)\leq a_t\leq4\max(a_1,a_2).
$$

These bounds are heuristic search limits, not mathematically guaranteed bounds on the global optimum. They can be adjusted through `GAConfig.transfer_a_min` and `GAConfig.transfer_a_max` in the source code.

## Output

The programme prints the best candidate found, including:

- departure and arrival true anomalies;
- transfer specific mechanical energy;
- departure flight angle;
- transfer semimajor axis;
- transfer eccentricity;
- total two-impulse $\Delta v$;
- transfer-plane inclination for a solution evaluated by the collinear solver.

The programme also prints the best objective value and the number of valid candidates in each generation.

Trajectory plotting and export of the best candidate are not yet implemented.

## Numerical method and limitations

The prototype favours transparent geometric and orbital-mechanics calculations over a black-box transfer solver. It does not use Lambert's problem or numerical propagation to establish endpoint compatibility. Instead, it reconstructs the osculating transfer conic from the departure state and evaluates its radius at the target direction.

Several limitations should be borne in mind:

1. **A genetic algorithm is stochastic.** A run may converge to a local or otherwise suboptimal solution. Repeated runs with different seeds are advisable when assessing a result.
2. **The search domain is finite.** The default transfer-semimajor-axis bounds may exclude a better solution outside the selected interval.
3. **Flight-angle root detection is sampled.** The sign-change scan may fail to detect tangential roots or roots in narrow intervals.
4. **The collinear solver is discretised.** Its $1^\circ$ default grid can miss a lower-cost plane between samples. A finer grid or a continuous one-dimensional minimiser would be a natural refinement.
5. **The dynamical model is idealised.** Results apply to the stated two-body, impulsive-transfer model, not directly to a perturbed or operational spacecraft trajectory.
6. **No time-of-flight or rendezvous condition is imposed.** The objective is to reach any selected point on the target orbit with two impulses.

The reported result should therefore be interpreted as the best feasible candidate found within the configured model and search procedure, not as a certified global optimum.

## Project status

Transitus is an evolving prototype. Potential future developments include:

- improving the analytical or numerical treatment of endpoint compatibility;
- refining the collinear-plane optimisation;
- adding trajectory visualisation;
- exporting transfer states and orbital elements;
- performing systematic convergence and benchmark studies.

Contributions, critical review, and suggestions for improving the mathematical formulation and numerical methods are welcome.

## Licence

This project is licensed under the MIT Licence.
See the [LICENSE](LICENSE) file for details.
