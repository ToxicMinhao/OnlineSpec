"""Cumulative completed-event data and CPU fitting for the ADAPT predictor.

The fixed-scaler fit follows DFlash-Online PR74 (c6f86a6). A fitted candidate is
returned to the caller; this module never installs it in draft training.
"""

from collections import Counter
from copy import deepcopy
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from graduate.config.settings import FEATURE_NAMES, PredictorSettings
from graduate.training.continuation import FrozenPredictor


L2_PENALTY = 1e-3


def make_transition(name, rows, **metadata):
    """Bind completed labels to an event, preserving original response identities.

    A response revisited in a later event is a different training example. The
    internal ID includes the event so it receives its own response-level mass.
    """
    completed = []
    for source in rows:
        row = deepcopy(source)
        features = np.asarray(row["features"], dtype=np.float64)
        if (features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all()
                or row["target"] not in (0, 1)):
            raise ValueError("Completed observations need twelve finite features and a binary target.")
        if row.get("transition", name) != name:
            raise ValueError("Observation belongs to a different event.")
        source_id = str(row.get("source_record_id", row["record_id"]))
        row.update(transition=name, source_record_id=source_id,
                   record_id=json.dumps([name, source_id], separators=(",", ":")),
                   features=features.tolist(), target=int(row["target"]))
        completed.append(row)
    completed.sort(key=lambda row: (row["record_id"], row["anchor"], row["position"]))
    identities = [(row["record_id"], row["anchor"], row["position"]) for row in completed]
    if len(identities) != len(set(identities)):
        raise ValueError("A completed event contains duplicate follower observations.")
    return dict(metadata, transition=name, status="completed", rows=completed)


def sample_weights(rows):
    """Equal response mass, then equal blocks and equal followers within a block."""
    followers_per_block = Counter((row["record_id"], row["anchor"]) for row in rows)
    blocks_per_response = Counter(record_id for record_id, _ in followers_per_block)
    return np.asarray([
        1.0 / (len(blocks_per_response) * blocks_per_response[row["record_id"]]
               * followers_per_block[row["record_id"], row["anchor"]])
        for row in rows
    ], dtype=np.float64)


def logistic_objective(parameters, features, targets, weights):
    """Weighted BCE and L2 on standardized slopes; the intercept is unpenalized."""
    intercept, coefficients = parameters[0], parameters[1:]
    logits = intercept + features @ coefficients
    loss = np.dot(weights, np.logaddexp(0, logits) - targets * logits)
    loss += L2_PENALTY * np.dot(coefficients, coefficients) / 2
    residual = weights * (expit(logits) - targets)
    gradient = np.concatenate(([residual.sum()], features.T @ residual + L2_PENALTY * coefficients))
    return float(loss), gradient


def fit_predictor(rows, previous: PredictorSettings | None):
    """Fit completed rows; establish scaling once, then retain it in later fits.

    This deterministic CPU calculation neither uses nor advances training RNG.
    Empty/one-class histories and an unsuccessful numerical fit are recorded.
    """
    started = time.perf_counter()
    receipt = dict(status="skipped", rows=len(rows),
                   responses=len({row["record_id"] for row in rows}),
                   blocks=len({(row["record_id"], row["anchor"]) for row in rows}))

    def finish(model, **information):
        return model, dict(receipt, **information, wall_seconds=time.perf_counter() - started)

    if not rows:
        return finish(previous, reason="empty pooled history")
    features = np.asarray([row["features"] for row in rows], dtype=np.float64)
    targets = np.asarray([row["target"] for row in rows], dtype=np.float64)
    if np.unique(targets).size < 2:
        return finish(previous, reason="one target class")
    weights = sample_weights(rows)
    weights /= weights.sum()
    if previous is None:
        mean = weights @ features
        variance = weights @ ((features - mean) ** 2)
        scale = np.sqrt(variance)
        scale[np.ptp(features, axis=0) == 0] = 1.0
    else:
        mean, scale = np.asarray(previous.mean), np.asarray(previous.scale)
    standardized = (features - mean) / scale
    prevalence = float(weights @ targets)
    initial = np.zeros(len(FEATURE_NAMES) + 1, dtype=np.float64)
    initial[0] = np.log(prevalence / (1 - prevalence))
    try:
        fit = minimize(logistic_objective, initial, args=(standardized, targets, weights),
                       jac=True, method="L-BFGS-B",
                       options=dict(maxiter=2000, gtol=1e-9, ftol=1e-12))
    except (ValueError, FloatingPointError, RuntimeError) as error:
        return finish(previous, reason="optimizer failed", error=repr(error))
    receipt.update(message=str(fit.message), iterations=int(fit.nit), training_prevalence=prevalence)
    finite = np.isfinite(fit.x).all() and np.isfinite(fit.fun) and np.isfinite(fit.jac).all()
    if not finite or not fit.success:
        return finish(previous, reason="nonfinite optimizer result" if not finite else "optimizer unsuccessful")
    fitted = dict(intercept=float(fit.x[0]), coefficients=tuple(fit.x[1:].tolist()))
    if previous is None:
        candidate = PredictorSettings(feature_names=FEATURE_NAMES, mean=mean.tolist(),
                                      scale=scale.tolist(), **fitted)
    else:
        candidate = previous.model_copy(update=fitted)
    # The fit is FP64, but the existing scoring path consumes FP32 parameters.
    FrozenPredictor(candidate)
    return finish(candidate, status="fitted", objective=float(fit.fun),
                  gradient_max_abs=float(np.abs(fit.jac).max()))


class PredictorHistory:
    """Cumulative examples and the predictor available for the next event.

    A fresh run starts without a predictor. Imported predictors may have explicit
    seed observations; an empty seed does not reconstruct their original data.
    """

    def __init__(self, initial: PredictorSettings | None = None, transitions=(), *, version=None):
        self.schema = "graduate_predictor_history_v2"
        self.initial = initial
        self.candidate = initial
        self.initial_version = version if version is not None else ("imported" if initial is not None else None)
        self.version = self.initial_version
        if initial is None and self.version is not None:
            raise ValueError("A predictor version requires fitted parameters.")
        self.transitions = []
        self.fits = []
        for transition in transitions:
            if transition["status"] != "completed":
                raise ValueError("Only completed before/after observations may enter predictor history.")
            metadata = {key: value for key, value in transition.items()
                        if key not in ("transition", "status", "rows")}
            self._append(transition["transition"], transition["rows"], **metadata)
        self.seed_transitions = [item["transition"] for item in self.transitions]

    def _append(self, name, rows, **metadata):
        if name in {item["transition"] for item in self.transitions}:
            raise ValueError("This event is already in predictor history.")
        self.transitions.append(make_transition(name, rows, **metadata))

    def add_transition(self, name, rows, *, next_event, **metadata):
        """Fit completed observations for the next event, never the event just read."""
        if self.schema != "graduate_predictor_history_v2":
            raise ValueError("Step 2 shadow history cannot activate a predictor without explicit migration.")
        if type(next_event) is not int or next_event < 1:
            raise ValueError("The next predictor event must be a positive integer.")
        self._append(name, rows, **metadata)
        pooled = [row for transition in self.transitions for row in transition["rows"]]
        self.candidate, fit = fit_predictor(pooled, self.candidate)
        previous_version = self.version
        requested_version = f"P{next_event}"
        if fit["status"] == "fitted":
            self.version = requested_version
        fit.update(completed_transition=name,
                   fitting_transitions=[item["transition"] for item in self.transitions],
                   for_event=next_event, previous_version=previous_version,
                   requested_version=requested_version, version=self.version)
        self.fits.append(fit)
        return deepcopy(fit)

    def to_dict(self):
        return deepcopy(dict(schema=self.schema, retention="cumulative",
            initial=self.initial.model_dump(mode="json") if self.initial is not None else None,
            candidate=self.candidate.model_dump(mode="json") if self.candidate is not None else None,
            initial_version=self.initial_version, version=self.version,
            seed_transitions=self.seed_transitions, transitions=self.transitions, fits=self.fits))

    @classmethod
    def from_dict(cls, state):
        """Read this module's artifact; draft/optimizer recovery belongs elsewhere."""
        if (state["schema"] not in ("graduate_predictor_history_v1", "graduate_predictor_history_v2")
                or state["retention"] != "cumulative"):
            raise ValueError("Unsupported predictor history or retention rule.")
        initial = PredictorSettings.model_validate(state["initial"]) if state["initial"] is not None else None
        history = cls(initial, state["transitions"], version=state.get("initial_version"))
        history.candidate = (PredictorSettings.model_validate(state["candidate"])
                             if state["candidate"] is not None else None)
        if history.initial is not None and (history.candidate is None or
                (history.candidate.mean, history.candidate.scale) != (history.initial.mean, history.initial.scale)):
            raise ValueError("Predictor fitting must retain the original feature scaling.")
        history.seed_transitions = list(state["seed_transitions"])
        history.fits = deepcopy(state["fits"])
        # Step 2 histories remain readable for review, not silently deployable.
        if state["schema"] == "graduate_predictor_history_v1":
            history.schema = state["schema"]
            history.version = "legacy-shadow" if history.fits else history.initial_version
            return history
        transitions = [item["transition"] for item in history.transitions]
        seed_count = len(history.seed_transitions)
        if (history.seed_transitions != transitions[:seed_count]
                or len(history.fits) != len(transitions) - seed_count):
            raise ValueError("Predictor history needs one fit per completed nonseed transition.")
        previous_version = history.initial_version
        for index, fit in enumerate(history.fits, start=seed_count):
            fitted = fit["status"] == "fitted"
            expected_version = fit["requested_version"] if fitted else previous_version
            if (fit["completed_transition"] != transitions[index]
                    or fit["fitting_transitions"] != transitions[:index + 1]
                    or fit["status"] not in ("fitted", "skipped") or fit["previous_version"] != previous_version
                    or fit["requested_version"] != f"P{fit['for_event']}" or fit["version"] != expected_version):
                raise ValueError("Predictor fitting history has an inconsistent transition or version chain.")
            previous_version = expected_version
        history.version = state["version"]
        if history.version != previous_version or (history.candidate is None) != (history.version is None):
            raise ValueError("Saved predictor parameters and version disagree.")
        return history
