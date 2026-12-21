/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_PREEMPTIVEUPDATE_H_
#define OOPS_ASSIMILATION_PREEMPTIVEUPDATE_H_

#include <memory>
#include <vector>

#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/base/Geometry.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/StateSet.h"
#include "oops/base/Variables.h"

namespace oops {
namespace preemptive {

/// Ensemble Kalman filter update of a forecast ensemble with the weights of the analysis
/// (Kalnay et al. 2007; Hotta et al. 2017): the local transform the solver computes from the
/// observations at the analysis time is applied to the perturbations \p fcPert of the
/// forecasts that started from the background members. The result \p anaPert has the same
/// meaning as the analysis perturbations of LocalEnsembleDA: the change of the mean included,
/// and the posterior inflation (RTPP/RTPS) of the assimilation applied. With the background
/// itself (lead time 0) it is the analysis.
template <typename MODEL, typename OBS>
void update(LocalEnsembleSolver<MODEL, OBS> & solver, const Geometry<MODEL> & geometry,
            const IncrementSet<MODEL> & fcPert, const Variables & incvars,
            std::unique_ptr<IncrementSet<MODEL>> & anaPert) {
  std::vector<int> members(fcPert.ens_size());
  for (size_t jj = 0; jj < members.size(); ++jj) members[jj] = jj;
  anaPert = std::make_unique<IncrementSet<MODEL>>(geometry, incvars, fcPert.times(),
                                                   fcPert.commTime(), members);
  solver.measurementUpdate(fcPert, *anaPert);
}

/// The members of the forecast from the analysis, in place of the forecast members \p fc, as
/// LocalEnsembleDA forms the analysis members: the forecast mean plus \p anaPert when the
/// increment variables are the state variables, else each member plus the change of its
/// perturbation (the other variables keep their forecast values). \p anaPert is used as
/// work space (no extra ensemble in memory).
template <typename MODEL>
void formMembers(StateSet<MODEL> & fc, const StateSet<MODEL> & fcMean,
                 const IncrementSet<MODEL> & fcPert, IncrementSet<MODEL> & anaPert) {
  if (anaPert.variables() == fc.variables()) {
    for (size_t jj = 0; jj < fc.ens_size(); ++jj) {
      for (size_t it = 0; it < fc.time_size(); ++it) fc(it, jj) = fcMean[it];
    }
    fc += anaPert;
  } else {
    anaPert -= fcPert;
    fc += anaPert;
  }
}

}  // namespace preemptive
}  // namespace oops

#endif  // OOPS_ASSIMILATION_PREEMPTIVEUPDATE_H_
