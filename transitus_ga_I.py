"""
Transitus — genetic-algorithm prototype
========================================

Experimental prototype for two-impulse transfers between two bound Keplerian
orbits in a fixed-central-body, two-body model.

Candidate genes
---------------
    (nu1, nu2, energy, gamma)

    nu1    initial-orbit true anomaly [rad]
    nu2    target-orbit true anomaly [rad]
    energy specific mechanical energy of the transfer orbit [length^2/time^2]
    gamma  signed angle from the chosen positive transverse direction [rad]

IMPORTANT CONVENTION
-------------------
For non-collinear endpoint position vectors, the transfer plane is their
common plane. Its normal is initially constructed from r1 x r2. `gamma` is
allowed over [-pi, pi), rather than the conventional flight-path-angle
interval [-pi/2, pi/2). Its cosine therefore also encodes the sign of the
transverse velocity (and hence the two possible angular-momentum orientations).
Its sine encodes the radial component.

This convention is intentional: it allows the four-gene representation to
encode both senses of motion without a separate Boolean gene. It should be
reviewed against the precise convention adopted in the mathematical
derivation.

The collinear endpoint case is deliberately delegated to a placeholder
callback. The plane is underdetermined there and must be handled by the
separate one-dimensional optimisation discussed in the project.

No Lambert solver or Lagrange f/g coefficients are used here. The transfer
state is reconstructed from its initial Cartesian state using the eccentricity
vector and conic equations. The endpoint compatibility test is therefore
explicit and independent of numerical time propagation.

Dependencies: NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Optional
import math
import numpy as np


# ---------------------------------------------------------------------------
# Basic orbital mechanics
# ---------------------------------------------------------------------------

TAU = 2.0 * math.pi


def unit(vector: np.ndarray, *, tol: float = 1e-13) -> np.ndarray:
    """Return a unit vector, rejecting a numerically zero vector."""
    norm = float(np.linalg.norm(vector))
    if norm <= tol:
        raise ValueError("Cannot normalise a zero or near-zero vector.")
    return np.asarray(vector, dtype=float) / norm


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [0, 2*pi)."""
    return float(angle % TAU)


@dataclass(frozen=True)
class State:
    r: np.ndarray
    v: np.ndarray


@dataclass
class KeplerOrbit:
    """
    Bound Keplerian orbit specified by a periapsis state.

    `eccentricity_vector` points towards periapsis. `periapsis_velocity`
    must be perpendicular to the periapsis radius vector.
    """
    mu: float
    a: float
    eccentricity_vector: np.ndarray
    periapsis_velocity: np.ndarray
    periapsis_direction: np.ndarray

    def __post_init__(self) -> None:
        self.eccentricity_vector = np.asarray(
            self.eccentricity_vector, dtype=float
        )
        self.periapsis_velocity = np.asarray(
            self.periapsis_velocity, dtype=float
        )
        self.periapsis_direction = unit(
            np.asarray(self.periapsis_direction, dtype=float)
        )

        if self.mu <= 0 or self.a <= 0:
            raise ValueError("mu and semimajor axis must be positive.")

        self.e = float(np.linalg.norm(self.eccentricity_vector))
        if not (0.0 <= self.e < 1.0):
            raise ValueError("The supplied orbit must be elliptic (0 <= e < 1).")

        self.energy = -self.mu / (2.0 * self.a)
        self.rp = self.a * (1.0 - self.e)

        self.h_vec = np.cross(
            self.rp * self.periapsis_direction,
            self.periapsis_velocity,
        )
        self.h = float(np.linalg.norm(self.h_vec))
        if self.h <= 1e-13:
            raise ValueError("Periapsis state has negligible angular momentum.")

        expected_speed_sq = self.mu * (1.0 + self.e) / self.rp
        actual_speed_sq = float(np.dot(self.periapsis_velocity,
                                       self.periapsis_velocity))
        if not np.isclose(actual_speed_sq, expected_speed_sq,
                          rtol=1e-7, atol=1e-10):
            raise ValueError(
                "Periapsis velocity is inconsistent with mu, a and e."
            )

        radial_dot = float(np.dot(
            self.periapsis_velocity, self.periapsis_direction
        ))
        if abs(radial_dot) > 1e-8 * max(1.0, np.linalg.norm(self.periapsis_velocity)):
            raise ValueError("The supplied velocity is not perpendicular to periapsis radius.")

        self.h_hat = self.h_vec / self.h
        if self.e > 1e-12:
            self.p_hat = unit(self.eccentricity_vector)
        else:
            # For a circular orbit the eccentricity vector has no preferred
            # direction. Use the supplied periapsis direction as the reference.
            self.p_hat = self.periapsis_direction
        self.q_hat = unit(np.cross(self.h_hat, self.p_hat))

    def state_at_true_anomaly(self, nu: float) -> State:
        """Return inertial position and velocity at true anomaly nu."""
        p = self.h**2 / self.mu
        c, s = math.cos(nu), math.sin(nu)
        radius = p / (1.0 + self.e * c)

        r_hat = c * self.p_hat + s * self.q_hat
        r = radius * r_hat

        speed_scale = math.sqrt(self.mu / p)
        v = speed_scale * (
            -s * self.p_hat + (self.e + c) * self.q_hat
        )
        return State(r=r, v=v)


@dataclass(frozen=True)
class Candidate:
    nu1: float
    nu2: float
    energy: float
    gamma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.nu1, self.nu2, self.energy, self.gamma],
                        dtype=float)


@dataclass
class Evaluation:
    candidate: Candidate
    delta_v: float = math.inf
    valid: bool = False
    reason: str = "not evaluated"
    transfer_v1: Optional[np.ndarray] = None
    transfer_v2: Optional[np.ndarray] = None
    transfer_eccentricity: Optional[float] = None
    transfer_a: Optional[float] = None
    transfer_plane_inclination: Optional[float] = None


@dataclass
class GAConfig:
    population_size: int = 360
    generations: int = 200
    elite_fraction: float = 0.20
    immigrant_fraction: float = 0.05
    mutation_probability: float = 0.15
    mutation_angle_sigma: float = math.radians(5.0)
    mutation_gamma_sigma: float = math.radians(3.0)
    mutation_energy_fraction: float = 0.03
    tournament_size: int = 3
    random_seed: Optional[int] = None

    # Search domain for transfer semimajor axis. This is a user-chosen
    # finite search window, not a theorem about all possible optima.
    transfer_a_min: Optional[float] = None
    transfer_a_max: Optional[float] = None

    # Numerical tolerances for endpoint compatibility.
    plane_tolerance: float = 1e-8
    endpoint_relative_tolerance: float = 1e-6
    angular_momentum_tolerance: float = 1e-12

    # Number of attempts allowed when generating a valid random candidate.
    random_candidate_attempts: int = 5000


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------

class TransferEvaluator:
    def __init__(
        self,
        initial_orbit: KeplerOrbit,
        target_orbit: KeplerOrbit,
        config: GAConfig,
        collinear_solver: Optional[Callable] = None,
    ) -> None:
        self.initial = initial_orbit
        self.target = target_orbit
        self.mu = initial_orbit.mu
        self.config = config
        self.collinear_solver = collinear_solver

        if not np.isclose(initial_orbit.mu, target_orbit.mu):
            raise ValueError("Both orbits must use the same gravitational parameter.")

        a_min = config.transfer_a_min
        a_max = config.transfer_a_max
        if a_min is None:
            a_min = 0.25 * min(initial_orbit.a, target_orbit.a)
        if a_max is None:
            a_max = 4.0 * max(initial_orbit.a, target_orbit.a)
        if not (0.0 < a_min < a_max):
            raise ValueError("Require 0 < transfer_a_min < transfer_a_max.")

        self.a_min = float(a_min)
        self.a_max = float(a_max)
        # epsilon = -mu/(2a); energy_min is the more negative bound.
        self.energy_min = -self.mu / (2.0 * self.a_min)
        self.energy_max = -self.mu / (2.0 * self.a_max)

    def endpoint_residual(
        self, nu1: float, nu2: float, energy: float, gamma: float
    ) -> Optional[float]:
        """Signed relative radial miss at the target direction.

        A zero means the conic generated at the first endpoint reaches the
        second endpoint. None denotes a geometrically/numerically inadmissible
        trial. This scalar constraint is used to repair gamma after crossover
        and mutation; it is not a substitute for the final validity checks.
        """
        if not (self.energy_min <= energy <= self.energy_max):
            return None
        try:
            r1 = self.initial.state_at_true_anomaly(nu1).r
            r2 = self.target.state_at_true_anomaly(nu2).r
        except (ValueError, FloatingPointError):
            return None

        r1mag = float(np.linalg.norm(r1))
        r2mag = float(np.linalg.norm(r2))
        cross = np.cross(r1, r2)
        cross_norm = float(np.linalg.norm(cross))
        if cross_norm <= self.config.plane_tolerance * r1mag * r2mag:
            return None  # Collinear case is handled by its separate solver.

        speed_sq = 2.0 * (energy + self.mu / r1mag)
        if speed_sq <= 0.0:
            return None
        speed = math.sqrt(speed_sq)
        r1hat = r1 / r1mag
        h_hat = cross / cross_norm
        transverse_hat = unit(np.cross(h_hat, r1hat))
        v1 = speed * (
            math.sin(gamma) * r1hat + math.cos(gamma) * transverse_hat
        )
        h_vec = np.cross(r1, v1)
        h_mag = float(np.linalg.norm(h_vec))
        if h_mag <= self.config.angular_momentum_tolerance:
            return None

        e_vec = np.cross(v1, h_vec) / self.mu - r1hat
        e = float(np.linalg.norm(e_vec))
        if e >= 1.0:
            return None
        p = h_mag * h_mag / self.mu
        p_hat = e_vec / e if e > 1e-12 else r1hat
        q_hat = unit(np.cross(h_vec / h_mag, p_hat))

        hhat_actual = h_vec / h_mag
        if abs(float(np.dot(r2, hhat_actual))) / r2mag > self.config.plane_tolerance:
            return None
        r2hat = r2 / r2mag
        nu_target = math.atan2(float(np.dot(r2hat, q_hat)),
                               float(np.dot(r2hat, p_hat)))
        denominator = 1.0 + e * math.cos(nu_target)
        if denominator <= 0.0:
            return None
        predicted_radius = p / denominator
        return (predicted_radius - r2mag) / r2mag

    def compatible_gamma_roots(
        self, nu1: float, nu2: float, energy: float,
        preferred_gamma: Optional[float] = None,
    ) -> list[float]:
        """Find gamma values satisfying the endpoint constraint.

        A bracketed scan plus bisection is used as a transparent prototype.
        Replace/refine this with the project's analytically derived relation
        or derivative when it is ready. The radial (near-zero angular
        momentum) singularities at gamma = +/- pi/2 are excluded.
        """
        roots: list[float] = []
        eps = 1e-5
        intervals = [
            (-math.pi + eps, -math.pi / 2.0 - eps),
            (-math.pi / 2.0 + eps, math.pi / 2.0 - eps),
            (math.pi / 2.0 + eps, math.pi - eps),
        ]

        def add_root(value: float) -> None:
            value = ((value + math.pi) % TAU) - math.pi
            if all(abs(((value - old + math.pi) % TAU) - math.pi) > 1e-5
                   for old in roots):
                roots.append(value)

        for lo, hi in intervals:
            grid = np.linspace(lo, hi, 65)
            vals = [self.endpoint_residual(nu1, nu2, energy, float(g))
                    for g in grid]
            for i in range(len(grid) - 1):
                fa, fb = vals[i], vals[i + 1]
                if fa is None or fb is None:
                    continue
                if abs(fa) < 1e-10:
                    add_root(float(grid[i]))
                    continue
                if fa * fb > 0.0:
                    continue

                left, right = float(grid[i]), float(grid[i + 1])
                f_left = fa
                for _ in range(55):
                    middle = 0.5 * (left + right)
                    f_mid = self.endpoint_residual(nu1, nu2, energy, middle)
                    if f_mid is None:
                        break
                    if abs(f_mid) < 1e-11 or right - left < 1e-11:
                        left = right = middle
                        break
                    if f_left * f_mid <= 0.0:
                        right = middle
                    else:
                        left = middle
                        f_left = f_mid
                else:
                    middle = 0.5 * (left + right)
                root = 0.5 * (left + right)
                residual = self.endpoint_residual(nu1, nu2, energy, root)
                if residual is not None and abs(residual) < 1e-7:
                    add_root(root)

        if preferred_gamma is not None and roots:
            roots.sort(key=lambda g: abs(((g - preferred_gamma + math.pi) % TAU) - math.pi))
        else:
            roots.sort()
        return roots

    def repair_candidate(self, candidate: Candidate) -> Optional[Candidate]:
        """Project a four-gene candidate onto endpoint-compatible gamma roots.

        The inherited/mutated gamma chooses the nearest compatible root. This
        preserves its role as a branch preference while enforcing the endpoint
        constraint. If no root exists, the offspring is rejected.
        """
        roots = self.compatible_gamma_roots(
            candidate.nu1, candidate.nu2, candidate.energy,
            preferred_gamma=candidate.gamma,
        )
        if not roots:
            return None
        return Candidate(candidate.nu1 % TAU, candidate.nu2 % TAU,
                         candidate.energy, roots[0])

    def evaluate(self, candidate: Candidate) -> Evaluation:
        """Evaluate one four-gene candidate."""
        result = Evaluation(candidate=candidate)

        if not (self.energy_min <= candidate.energy <= self.energy_max):
            result.reason = "transfer energy outside configured search interval"
            return result

        if not (-math.pi <= candidate.gamma < math.pi):
            result.reason = "gamma outside [-pi, pi)"
            return result

        try:
            s1 = self.initial.state_at_true_anomaly(candidate.nu1)
            s2 = self.target.state_at_true_anomaly(candidate.nu2)
        except (ValueError, FloatingPointError) as exc:
            result.reason = f"endpoint state error: {exc}"
            return result

        r1, r2 = s1.r, s2.r
        r1mag = float(np.linalg.norm(r1))
        r2mag = float(np.linalg.norm(r2))
        r1hat = r1 / r1mag

        plane_cross = np.cross(r1, r2)
        cross_norm = float(np.linalg.norm(plane_cross))
        scale = r1mag * r2mag

        # Collinear endpoints: the endpoint vectors do not define a unique
        # transfer plane. Delegate to the user's separate derivative solver.
        if cross_norm <= self.config.plane_tolerance * scale:
            if self.collinear_solver is None:
                result.reason = "collinear endpoints: separate plane-angle solver required"
                return result

            delegated = self.collinear_solver(candidate, s1, s2, self.mu)
            return delegated if delegated is not None else result

        h_hat = plane_cross / cross_norm
        transverse_hat = unit(np.cross(h_hat, r1hat))

        speed_sq = 2.0 * (candidate.energy + self.mu / r1mag)
        if speed_sq <= 0.0:
            result.reason = "non-positive transfer speed squared"
            return result
        speed = math.sqrt(speed_sq)

        # Generalised signed flight angle:
        # radial component = v sin(gamma)
        # transverse component = v cos(gamma).
        # gamma outside +/- pi/2 reverses transverse direction.
        gamma = candidate.gamma
        transfer_v1 = speed * (
            math.sin(gamma) * r1hat
            + math.cos(gamma) * transverse_hat
        )

        h_vec = np.cross(r1, transfer_v1)
        h_mag = float(np.linalg.norm(h_vec))
        if h_mag <= self.config.angular_momentum_tolerance:
            result.reason = "near-radial transfer state"
            return result

        h2 = h_mag * h_mag
        eccentricity_vec = np.cross(transfer_v1, h_vec) / self.mu - r1hat
        eccentricity = float(np.linalg.norm(eccentricity_vec))
        if not (eccentricity < 1.0):
            result.reason = "transfer conic is not elliptic"
            return result

        p = h2 / self.mu
        if eccentricity > 1e-12:
            p_hat = eccentricity_vec / eccentricity
        else:
            p_hat = r1hat
        q_hat = unit(np.cross(h_vec / h_mag, p_hat))

        # Check that the target position lies in the transfer plane.
        target_plane_error = abs(float(np.dot(r2, h_vec / h_mag))) / r2mag
        if target_plane_error > self.config.plane_tolerance:
            result.reason = "target position is outside transfer plane"
            return result

        r2hat = r2 / r2mag
        cos_nu2 = float(np.clip(np.dot(r2hat, p_hat), -1.0, 1.0))
        sin_nu2 = float(np.dot(r2hat, q_hat))
        transfer_nu2 = math.atan2(sin_nu2, cos_nu2)

        denominator = 1.0 + eccentricity * math.cos(transfer_nu2)
        if denominator <= 0.0:
            result.reason = "invalid conic radius at target direction"
            return result

        predicted_r2 = p / denominator
        radial_error = abs(predicted_r2 - r2mag) / r2mag
        if radial_error > self.config.endpoint_relative_tolerance:
            result.reason = "transfer conic does not pass through target position"
            return result

        # Keplerian velocity at the target true anomaly.
        scale_v = math.sqrt(self.mu / p)
        transfer_v2 = scale_v * (
            -math.sin(transfer_nu2) * p_hat
            + (eccentricity + math.cos(transfer_nu2)) * q_hat
        )

        dv1 = float(np.linalg.norm(transfer_v1 - s1.v))
        dv2 = float(np.linalg.norm(transfer_v2 - s2.v))

        result.delta_v = dv1 + dv2
        result.valid = True
        result.reason = "valid"
        result.transfer_v1 = transfer_v1
        result.transfer_v2 = transfer_v2
        result.transfer_eccentricity = eccentricity
        result.transfer_a = -self.mu / (2.0 * candidate.energy)
        return result



# ---------------------------------------------------------------------------
# Antiparallel-collinear endpoint plane-angle solver
# ---------------------------------------------------------------------------

class CollinearPlaneSolver:
    """One-degree grid search over transfer-plane inclination.

    Orbital-plane normals are sign-aligned because a geometric plane is
    unoriented. The transfer plane is rotated about the common endpoint
    radius line. The exact limiting plane angle is always sampled.
    """

    def __init__(self, evaluator: TransferEvaluator, step_degrees: float = 1.0):
        if step_degrees <= 0:
            raise ValueError("step_degrees must be positive.")
        self.evaluator = evaluator
        self.step_degrees = float(step_degrees)
        self.samples: list[tuple[float, float]] = []

    def __call__(self, candidate, s1, s2, mu):
        return self.solve(candidate, s1, s2, mu)

    def solve(self, candidate, s1, s2, mu) -> Optional[Evaluation]:
        result = Evaluation(candidate=candidate)
        r1mag, r2mag = float(np.linalg.norm(s1.r)), float(np.linalg.norm(s2.r))
        if r1mag <= 0 or r2mag <= 0:
            result.reason = "zero endpoint radius"
            return result

        rhat, r2hat = s1.r / r1mag, s2.r / r2mag
        alignment = float(np.dot(rhat, r2hat))
        cross_norm = float(np.linalg.norm(np.cross(rhat, r2hat)))
        tol = self.evaluator.config.plane_tolerance
        if cross_norm > tol or alignment >= 0:
            result.reason = "collinear solver requires antiparallel endpoints"
            return result

        if not (self.evaluator.energy_min <= candidate.energy <= self.evaluator.energy_max):
            result.reason = "transfer energy outside configured search interval"
            return result
        if not (-math.pi <= candidate.gamma < math.pi):
            result.reason = "gamma outside [-pi, pi)"
            return result

        speed_sq = 2.0 * (candidate.energy + mu / r1mag)
        if speed_sq <= 0:
            result.reason = "non-positive transfer speed squared"
            return result
        speed = math.sqrt(speed_sq)

        h1 = unit(self.evaluator.initial.h_hat)
        h2 = unit(self.evaluator.target.h_hat)
        if float(np.dot(h1, h2)) < 0:
            h2 = -h2

        signed_angle = math.atan2(
            float(np.dot(rhat, np.cross(h1, h2))),
            float(np.clip(np.dot(h1, h2), -1.0, 1.0)),
        )
        alpha = abs(signed_angle)
        if alpha < 1e-12:
            inclinations = [0.0]
        else:
            n = int(math.floor(math.degrees(alpha) / self.step_degrees))
            inclinations = [math.radians(k * self.step_degrees) for k in range(n + 1)]
            if not math.isclose(inclinations[-1], alpha, rel_tol=0, abs_tol=1e-12):
                inclinations.append(alpha)

        sense = 1.0 if signed_angle >= 0 else -1.0
        valid = []
        for inc in inclinations:
            h_plane = math.cos(inc) * h1 + sense * math.sin(inc) * np.cross(rhat, h1)
            try:
                h_plane = unit(h_plane)
                t_hat = unit(np.cross(h_plane, rhat))
            except ValueError:
                continue

            v1_transfer = speed * (
                math.sin(candidate.gamma) * rhat
                + math.cos(candidate.gamma) * t_hat
            )
            h_vec = np.cross(s1.r, v1_transfer)
            hmag = float(np.linalg.norm(h_vec))
            if hmag <= self.evaluator.config.angular_momentum_tolerance:
                continue

            hhat = h_vec / hmag
            evec = np.cross(v1_transfer, h_vec) / mu - rhat
            ecc = float(np.linalg.norm(evec))
            if ecc >= 1:
                continue
            p = hmag * hmag / mu
            phat = evec / ecc if ecc > 1e-12 else rhat
            try:
                qhat = unit(np.cross(hhat, phat))
            except ValueError:
                continue

            if abs(float(np.dot(s2.r, hhat))) / r2mag > tol:
                continue
            nu2_transfer = math.atan2(
                float(np.dot(r2hat, qhat)), float(np.dot(r2hat, phat))
            )
            denom = 1.0 + ecc * math.cos(nu2_transfer)
            if denom <= 0:
                continue
            r2_pred = p / denom
            radial_error = abs(r2_pred - r2mag) / r2mag
            if radial_error > self.evaluator.config.endpoint_relative_tolerance:
                continue

            vscale = math.sqrt(mu / p)
            v2_transfer = vscale * (
                -math.sin(nu2_transfer) * phat
                + (ecc + math.cos(nu2_transfer)) * qhat
            )
            dv = float(np.linalg.norm(v1_transfer - s1.v)
                       + np.linalg.norm(v2_transfer - s2.v))
            valid.append((dv, inc, v1_transfer, v2_transfer, ecc))

        self.samples = [(item[0], item[1]) for item in valid]
        if not valid:
            result.reason = "no valid transfer plane on sampled inclination grid"
            return result

        best = min(valid, key=lambda item: item[0])
        result.delta_v = best[0]
        result.valid = True
        result.reason = "valid (collinear inclination grid search)"
        result.transfer_v1, result.transfer_v2 = best[2], best[3]
        result.transfer_eccentricity = best[4]
        result.transfer_a = -mu / (2.0 * candidate.energy)
        result.transfer_plane_inclination = best[1]
        return result


# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------

class GeneticTransferSearch:
    def __init__(self, evaluator: TransferEvaluator, config: GAConfig):
        self.evaluator = evaluator
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.best: Optional[Evaluation] = None
        self.history: list[float] = []

        if config.population_size < 6:
            raise ValueError("Population size should be at least 6.")
        if not (0.0 < config.elite_fraction < 1.0):
            raise ValueError("elite_fraction must lie between 0 and 1.")
        if not (0.0 <= config.immigrant_fraction < 1.0):
            raise ValueError("immigrant_fraction must lie in [0, 1).")
        if config.elite_fraction + config.immigrant_fraction >= 1.0:
            raise ValueError("Elite and immigrant fractions leave no room for offspring.")

        # The six valid two-from-each-parent inheritance masks.
        self.crossover_masks = list(combinations(range(4), 2))

    def random_candidate(self) -> Candidate:
        """Draw the three freely sampled genes; gamma is repaired afterwards."""
        nu1 = self.rng.uniform(0.0, TAU)
        nu2 = self.rng.uniform(0.0, TAU)
        energy = self.rng.uniform(
            self.evaluator.energy_min, self.evaluator.energy_max
        )
        gamma = self.rng.uniform(-math.pi, math.pi)
        return Candidate(nu1, nu2, energy, gamma)

    def random_valid_candidate(self) -> Evaluation:
        """Generate a random candidate and project gamma onto feasibility."""
        for _ in range(self.config.random_candidate_attempts):
            candidate = self.random_candidate()
            repaired = self.evaluator.repair_candidate(candidate)
            if repaired is None:
                continue
            evaluation = self.evaluator.evaluate(repaired)
            if evaluation.valid:
                return evaluation
        raise RuntimeError(
            "Could not generate a valid random candidate. The search domain "
            "may be too restrictive, or the gamma root scan may need a more "
            "appropriate bracket strategy."
        )

    def initialise(self) -> list[Evaluation]:
        population = []
        while len(population) < self.config.population_size:
            population.append(self.random_valid_candidate())
        return population

    @staticmethod
    def _rank(population: list[Evaluation]) -> list[Evaluation]:
        return sorted(
            (item for item in population if item.valid),
            key=lambda item: item.delta_v,
        )

    def _tournament(self, pool: list[Evaluation]) -> Evaluation:
        k = min(self.config.tournament_size, len(pool))
        indices = self.rng.choice(len(pool), size=k, replace=False)
        contestants = [pool[int(i)] for i in np.atleast_1d(indices)]
        return min(contestants, key=lambda item: item.delta_v)

    def crossover_pair(
        self, parent_a: Candidate, parent_b: Candidate
    ) -> list[Candidate]:
        """
        Produce up to six children.

        Each child inherits exactly two gene positions from parent A and the
        complementary two positions from parent B. Each of the six masks is
        used once. The parents' roles are not swapped in this mating event.
        """
        a = parent_a.as_array()
        b = parent_b.as_array()
        children = []

        for mask in self.crossover_masks:
            child = b.copy()
            child[list(mask)] = a[list(mask)]
            children.append(Candidate(*map(float, child)))

        return children

    def mutate(self, candidate: Candidate) -> Candidate:
        """Apply small, independently configurable mutations."""
        genes = candidate.as_array()

        if self.rng.random() < self.config.mutation_probability:
            genes[0] += self.rng.normal(0.0, self.config.mutation_angle_sigma)
        if self.rng.random() < self.config.mutation_probability:
            genes[1] += self.rng.normal(0.0, self.config.mutation_angle_sigma)
        if self.rng.random() < self.config.mutation_probability:
            energy_span = self.evaluator.energy_max - self.evaluator.energy_min
            genes[2] += self.rng.normal(
                0.0, self.config.mutation_energy_fraction * energy_span
            )
        if self.rng.random() < self.config.mutation_probability:
            genes[3] += self.rng.normal(0.0, self.config.mutation_gamma_sigma)

        genes[0] %= TAU
        genes[1] %= TAU
        genes[3] = ((genes[3] + math.pi) % TAU) - math.pi
        genes[2] = float(np.clip(
            genes[2], self.evaluator.energy_min, self.evaluator.energy_max
        ))

        return Candidate(*map(float, genes))

    def next_generation(self, population: list[Evaluation]) -> list[Evaluation]:
        ranked = self._rank(population)
        if not ranked:
            raise RuntimeError("The population contains no valid candidates.")

        n = self.config.population_size
        n_elite = max(1, int(round(n * self.config.elite_fraction)))
        n_immigrant = int(round(n * self.config.immigrant_fraction))
        n_elite = min(n_elite, n - n_immigrant - 1)

        elites = ranked[:n_elite]
        next_population = list(elites)

        # Random immigrants are newly generated candidates, not merely random
        # members of the old population. They are evaluated before joining
        # the breeding pool.
        immigrants = [
            self.random_valid_candidate() for _ in range(n_immigrant)
        ]
        next_population.extend(immigrants)

        breeding_pool = elites + immigrants
        if len(breeding_pool) < 2:
            breeding_pool = ranked[:max(2, min(len(ranked), n_elite))]

        # Each couple yields at most six children. Pair selection is with
        # replacement, allowing successful parents to reproduce more often.
        while len(next_population) < n:
            parent_a = self._tournament(breeding_pool)
            parent_b = self._tournament(breeding_pool)

            if parent_a is parent_b and len(breeding_pool) > 1:
                alternatives = [p for p in breeding_pool if p is not parent_a]
                parent_b = self._tournament(alternatives)

            children = self.crossover_pair(
                parent_a.candidate, parent_b.candidate
            )
            self.rng.shuffle(children)
            accepted_from_pair = 0

            for child in children:
                if len(next_population) >= n:
                    break
                child = self.mutate(child)
                repaired = self.evaluator.repair_candidate(child)
                if repaired is None:
                    continue
                evaluation = self.evaluator.evaluate(repaired)
                if evaluation.valid:
                    next_population.append(evaluation)
                    accepted_from_pair += 1

            # If the couple produces no feasible child, inject a fresh
            # random valid candidate rather than allowing the population to
            # shrink indefinitely.
            if len(next_population) < n and accepted_from_pair == 0:
                next_population.append(self.random_valid_candidate())

        return next_population[:n]

    def run(self, population: Optional[list[Evaluation]] = None) -> Evaluation:
        if population is None:
            population = self.initialise()

        for generation in range(self.config.generations + 1):
            ranked = self._rank(population)
            if not ranked:
                raise RuntimeError(f"No valid candidates in generation {generation}.")

            if self.best is None or ranked[0].delta_v < self.best.delta_v:
                self.best = ranked[0]

            self.history.append(self.best.delta_v)
            print(
                f"Generation {generation:4d} | "
                f"best Δv = {self.best.delta_v:.12g} | "
                f"valid = {len(ranked)}/{len(population)}"
            )

            if generation < self.config.generations:
                population = self.next_generation(population)

        return self.best


# ---------------------------------------------------------------------------
# Input and program entry point
# ---------------------------------------------------------------------------

def read_vector(prompt: str) -> np.ndarray:
    values = np.fromstring(input(prompt).strip(), sep=" ")
    if values.size != 3:
        raise ValueError("Please enter exactly three space-separated numbers.")
    return values.astype(float)


def build_orbits_from_input() -> tuple[KeplerOrbit, KeplerOrbit, float]:
    print("Enter orbital data in a consistent unit system.")
    a1 = float(input("Initial semimajor axis: "))
    a2 = float(input("Target semimajor axis: "))
    e1 = float(input("Initial eccentricity (0 <= e < 1): "))
    mu = float(input("Gravitational parameter mu: "))

    if not (a1 > 0 and a2 > 0 and 0 <= e1 < 1 and mu > 0):
        raise ValueError("Invalid initial orbital parameters.")

    initial_evec = np.array([e1, 0.0, 0.0])
    initial_rp_direction = np.array([1.0, 0.0, 0.0])
    initial_rp = a1 * (1.0 - e1)
    initial_vp = np.array([
        0.0,
        math.sqrt(mu * (1.0 + e1) / initial_rp),
        0.0,
    ])

    final_evec = read_vector("Target eccentricity vector (ex ey ez): ")
    final_e = float(np.linalg.norm(final_evec))
    if not (final_e < 1.0):
        raise ValueError("Target orbit must be elliptic (eccentricity < 1).")

    final_vp = read_vector("Target periapsis velocity vector (vx vy vz): ")
    final_rp_direction = (
        unit(final_evec) if final_e > 1e-12 else np.array([1.0, 0.0, 0.0])
    )

    initial = KeplerOrbit(
        mu=mu,
        a=a1,
        eccentricity_vector=initial_evec,
        periapsis_velocity=initial_vp,
        periapsis_direction=initial_rp_direction,
    )
    target = KeplerOrbit(
        mu=mu,
        a=a2,
        eccentricity_vector=final_evec,
        periapsis_velocity=final_vp,
        periapsis_direction=final_rp_direction,
    )

    # Validate the target periapsis state against the requested semimajor axis.
    target_energy_from_state = (
        0.5 * float(np.dot(final_vp, final_vp)) - mu / target.rp
    )
    if not np.isclose(target_energy_from_state, -mu / (2.0 * a2),
                      rtol=1e-7, atol=1e-10):
        raise ValueError("Target periapsis velocity is inconsistent with a2 and e2.")

    return initial, target, mu


def main() -> None:
    initial, target, mu = build_orbits_from_input()

    population_size = int(input("Population size [360]: ") or "360")
    generations = int(input("Number of generations [200]: ") or "200")

    # Search-window defaults are deliberately broad but finite. Adjust these
    # after inspecting the problem's scales; a finite window cannot guarantee
    # that a global optimum outside it has been found.
    config = GAConfig(
        population_size=population_size,
        generations=generations,
        random_seed=None,
    )

    evaluator = TransferEvaluator(initial, target, config)
    evaluator.collinear_solver = CollinearPlaneSolver(evaluator)
    search = GeneticTransferSearch(evaluator, config)
    best = search.run()

    print("\nBest candidate found")
    print("--------------------")
    print(f"Initial true anomaly : {math.degrees(best.candidate.nu1):.8f} deg")
    print(f"Final true anomaly   : {math.degrees(best.candidate.nu2):.8f} deg")
    print(f"Specific energy      : {best.candidate.energy:.12g}")
    print(f"Flight angle         : {math.degrees(best.candidate.gamma):.8f} deg")
    print(f"Transfer semimajor a : {best.transfer_a:.12g}")
    print(f"Transfer eccentricity: {best.transfer_eccentricity:.12g}")
    print(f"Total delta-v        : {best.delta_v:.12g}")
    if best.transfer_plane_inclination is not None:
        print("Transfer-plane angle : "
              f"{math.degrees(best.transfer_plane_inclination):.8f} deg")

    # Coming soon: trajectory plotting and export of the best candidate.


if __name__ == "__main__":
    main()
