"""Synthetic data provider for independent null-subtracted single-input assays.

The endpoint below returns noisy single-input observations only. There is no
two-input lookup or evaluation-label access in the certification interface.
"""
import hashlib

import numpy as np

import two_parent_data as simulator
from cancelling_pulse_templates import amplitudes
from select_paired_time_policies import D,LEVELS,SIGMA,old


A,B = np.tanh(amplitudes(4))
EFFECTIVE = np.hypot(A,B)
CALIBRATION_DOSE = float(np.arctanh(EFFECTIVE))
WEIGHTS = np.array([A,B])/EFFECTIVE


class SingletonAssay:
    def __init__(self):
        self._means = {}
        self._matrices = [SIGMA*np.linalg.cholesky(old.covariance(r)).T for r in LEVELS]
        self.drawn = 0
        self.transcript = hashlib.sha256()

    def observe(self,seed,target,source,regime,n,rng):
        if seed not in self._means:
            world=simulator.network(seed)
            curves=simulator.exact_components(world)
            self._means[seed]=curves[:,:,0,:]*EFFECTIVE/np.tanh(.2)
        assert source!=target
        errors=rng.standard_normal((n,30))@self._matrices[regime]
        observed=self._means[seed][target,source]+errors
        self.transcript.update(np.asarray([seed,target,source,regime,n],dtype="<i8").tobytes())
        self.transcript.update(observed.astype("<f8",copy=False).tobytes())
        self.drawn+=n
        return observed
