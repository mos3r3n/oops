/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LPFSOLVER_H_
#define OOPS_ASSIMILATION_LPFSOLVER_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/LETKFSolver.h"
#include "oops/assimilation/LocalObservations.h"
#include "oops/assimilation/LPFWeights.h"
#include "oops/util/Logger.h"
#include "oops/util/Timer.h"

namespace oops {


/// Local particle filter in the LETKF framework (solver: LPF): at every grid point the weights
/// of the local observations (R-localized, adaptive tempering) give the LNETF transform
/// (lpf::weights), optionally mixed with the LETKF transform: wa = a wa_PF + (1-a) wa_LETKF,
/// Wa = a Wa_PF + (1-a) Wa_LETKF (as Kotsuki et al. 2022 mix LPF and LETKF transforms).
/// Everything else is the LETKF's: local observations (dense or sparse localization, local
/// observation selection), posterior inflation (RTPP, RTPS); prior inflation ("mult") applies
/// to the LETKF part only.
///
/// With a hybrid covariance, scale-dependent localization or PF weights per model level the
/// transforms cannot be mixed (the PF weights apply to the members only, one set per grid
/// point): the analyses are blended instead, as "lpf" does with the LETKF and GETKF solvers
/// (AugmentedLocalEnsembleSolver::lpfBlendUpdate).
///
/// \code{.yaml}
/// local ensemble DA:
///   solver: LPF                       # or LETKF / GETKF with "lpf": blend of the analyses
///   lpf:
///     hybrid alpha: 0.5               # weight of the particle filter (1: pure PF)
///     target effective size: 0.5      # Neff/N of each tempering step
///     max tempering steps: 5
///     limit last step: true           # keep Neff/N >= target in the last step too (rest of
///                                     # the likelihood dropped); false: the last step takes all
///     random seed: 20261216           # rotations between tempering steps
///     vertical localization:          # optional: PF weights per model level (2D iterator)
///       model coordinate: height      # height | pressure; each observer's
///                                     # "lpf vertical localizations" give the factors
/// \endcode
template <typename MODEL, typename OBS>
class LocalParticleFilter : public DeterministicLETKF<MODEL, OBS> {
  typedef DeterministicLETKF<MODEL, OBS> Base_;
  typedef Departures<OBS>             Departures_;
  typedef Geometry<MODEL>             Geometry_;
  typedef GeometryIterator<MODEL>     GeometryIterator_;
  typedef IncrementSet<MODEL>         IncrementSet_;
  typedef ObsErrors<OBS>              ObsErrors_;
  typedef ObsSpaces<OBS>              ObsSpaces_;
  typedef StateSet<MODEL>             StateSet_;

 public:
  static const std::string classname() {return "oops::LocalParticleFilter";}

  LocalParticleFilter(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                      const eckit::Configuration & config, size_t nens,
                      const StateSet_ & xbmean, const Variables & incvars)
    : Base_(obspaces, geometry, config, nens, xbmean, incvars) {
    if (!this->lpfOptions()) {   // no "lpf" section: the defaults
      this->setupLpf(eckit::LocalConfiguration(), this->doCrossValidation);
    }
    if (this->lpfOptions()->twoStage) {
      throw eckit::BadValue("lpf.two-stage is for the LETKF and GETKF solvers (solver: "
                            "Deterministic LETKF or Deterministic GETKF)", Here());
    }
  }

  /// Blend of the analyses unless the transforms can be mixed
  bool lpfBlend() const override {
    return this->augmentedConfigured() || this->lpfOptions()->perLevel;
  }

  void measurementUpdate(const Eigen::VectorXd & dy, const ObsErrors_ & R,
                         const Departures_ & locvector, const IncrementSet_ & bkg_pert,
                         const GeometryIterator_ & i, IncrementSet_ & ana_pert) override {
    if (this->lpfBlend()) {   // pass 1 of the blend: the LETKF's
      Base_::measurementUpdate(dy, R, locvector, bkg_pert, i, ana_pert);
      return;
    }
    ASSERT(!this->hybridActive());
    const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(locvector);
    lpfWeights(dy, Yb, R);
    this->applyWeights(bkg_pert, ana_pert, i);
  }

  void sparseLocalUpdate(const LocalObservations & lo, const IncrementSet_ & bkg_pert,
                         const GeometryIterator_ & i, IncrementSet_ & ana_pert) override {
    if (this->lpfBlend()) {
      Base_::sparseLocalUpdate(lo, bkg_pert, i, ana_pert);
      return;
    }
    ASSERT(!this->hybridActive());
    const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
    lpfWeights(lo.dy, Yb, LocalDiagonalR(lo.invVar));
    this->applyWeights(bkg_pert, ana_pert, i);
  }

 private:
  /// wa_, Wa_ of the (hybrid) local particle filter
  template <typename OBSERR>
  void lpfWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yb, const OBSERR & R) {
    util::Timer timer(classname(), "computeWeights");
    const lpf::Options & o = *this->lpfOptions();
    Eigen::VectorXd waPF;
    Eigen::MatrixXd WaPF;
    const lpf::Result res = lpf::weights(dy, Yb.cast<double>(), R.local_invVarR(), o.target,
                                         o.maxSteps, o.rotations, waPF, WaPF, o.limitLast);
    ++npoints_;
    nsteps_ += res.steps;
    if (res.minNeff < minNeff_) minNeff_ = res.minNeff;
    if (res.unassimilated > 0.0) ++nlimited_;
    if (o.alpha < 1.0) {
      this->letkfWeights(dy, Yb, R);   // wa_, Wa_ of the LETKF
      this->wa_ = (o.alpha * waPF + (1.0 - o.alpha) * this->wa_.template cast<double>())
                  .template cast<float>();
      this->Wa_ = (o.alpha * WaPF + (1.0 - o.alpha) * this->Wa_.template cast<double>())
                  .template cast<float>();
    } else {
      this->wa_ = waPF.cast<float>();
      this->Wa_ = WaPF.cast<float>();
    }
  }

  size_t npoints_ = 0;
  size_t nsteps_ = 0;
  double minNeff_ = 1.0;
  size_t nlimited_ = 0;

 public:
  ~LocalParticleFilter() {
    if (npoints_ > 0) {
      Log::debug() << "LocalParticleFilter (this task): " << npoints_ << " local analyses, "
                   << static_cast<double>(nsteps_) / npoints_ << " tempering steps on average, "
                   << "smallest Neff/N " << minNeff_ << ", " << nlimited_
                   << " limited by 'max tempering steps'" << std::endl;
    }
  }
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_LPFSOLVER_H_
