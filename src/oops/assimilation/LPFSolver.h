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


/// Local particle filter in the LETKF framework: at every grid point the weights of the local
/// observations (R-localized, adaptive tempering) give the LNETF transform (lpf::weights),
/// optionally mixed with the LETKF transform: wa = a wa_PF + (1-a) wa_LETKF,
/// Wa = a Wa_PF + (1-a) Wa_LETKF (hybrid, as Kotsuki et al. 2022 mix LPF and LETKF transforms).
/// Everything else is the LETKF's: local observations (dense or sparse localization, local
/// observation selection), posterior inflation (RTPP, RTPS); prior inflation ("mult") applies
/// to the LETKF part only.
///
/// With a hybrid covariance or scale-dependent localization the analyses are blended instead of
/// the transforms, since the PF weights apply to the members only: the hybrid / SDL LETKF
/// analysis is computed first, unchanged (pass 1); then at every grid point the PF analysis of
/// the members (with its own posterior inflation) is blended into it,
/// xa = a xa_PF + (1-a) xa_hybrid, mean and members (pass 2). a = 0 gives the hybrid / SDL
/// LETKF, a = 1 the plain PF (the hybrid covariance and SDL then unused).
///
/// \code{.yaml}
/// local ensemble DA:
///   solver: LPF
///   lpf:
///     hybrid alpha: 0.5               # weight of the particle filter transform (1: pure PF)
///     target effective size: 0.5      # Neff/N of each tempering step
///     max tempering steps: 5
///     random seed: 20261216           # rotations between tempering steps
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
    const eckit::LocalConfiguration conf = config.has("local ensemble DA.lpf") ?
        eckit::LocalConfiguration(config, "local ensemble DA.lpf") : eckit::LocalConfiguration();
    alpha_ = conf.getDouble("hybrid alpha", 1.0);
    target_ = conf.getDouble("target effective size", 0.5);
    maxSteps_ = conf.getInt("max tempering steps", 5);
    rotations_ = lpf::meanPreservingRotations(nens, std::max(maxSteps_ - 1, 0),
                                              conf.getUnsigned("random seed", 20261216));
    if (!(alpha_ >= 0.0 && alpha_ <= 1.0)) {
      throw eckit::BadValue("lpf: 'hybrid alpha' must be in [0, 1]");
    }
    if (!(target_ > 0.0 && target_ <= 1.0)) {
      throw eckit::BadValue("lpf: 'target effective size' must be in (0, 1]");
    }
    if (maxSteps_ < 1) throw eckit::BadValue("lpf: 'max tempering steps' must be >= 1");
    if (this->doCrossValidation) {
      throw eckit::BadValue("lpf: cross validation is not supported");
    }
    Log::info() << "Local particle filter (LNETF transform, adaptive tempering): hybrid alpha "
                << alpha_ << ", target Neff/N " << target_ << ", at most " << maxSteps_
                << " steps" << std::endl;
  }

  /// Whole update: the plain path (PF transform per grid point, see below), or the blend of the
  /// hybrid / SDL analysis with the PF analysis
  void measurementUpdate(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert) override {
    if (!this->augmentedConfigured()) {
      Base_::measurementUpdate(bkg_pert, ana_pert);
      return;
    }
    if (this->useNergerRegulation()) {
      throw eckit::NotImplemented("lpf with a hybrid covariance or scale-dependent localization: "
                                  "Nerger regulation", Here());
    }
    if (alpha_ < 1.0) {
      // pass 1: the hybrid / SDL analysis (the local updates below defer to the LETKF's)
      blending_ = true;
      Base_::measurementUpdate(bkg_pert, ana_pert);
      blending_ = false;
      if (alpha_ == 0.0) return;   // the hybrid / SDL LETKF
    } else {
      Log::warning() << "lpf: hybrid alpha 1, the hybrid covariance / scale-dependent "
                     << "localization is not used" << std::endl;
      this->checkObsSpaceFinite();
      this->prepareUpdate();
    }
    blendParticleFilter(bkg_pert, ana_pert);
  }

  void measurementUpdate(const Eigen::VectorXd & dy, const ObsErrors_ & R,
                         const Departures_ & locvector, const IncrementSet_ & bkg_pert,
                         const GeometryIterator_ & i, IncrementSet_ & ana_pert) override {
    if (blending_) {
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
    if (blending_) {
      Base_::sparseLocalUpdate(lo, bkg_pert, i, ana_pert);
      return;
    }
    ASSERT(!this->hybridActive());
    const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
    lpfWeights(lo.dy, Yb, LocalDiagonalR(lo.invVar));
    this->applyWeights(bkg_pert, ana_pert, i);
  }

 private:
  /// Pass 2: at every grid point the PF analysis of the members (local observations of
  /// "obs localizations", the same selection), posterior inflation, blended into ana_pert
  /// (which holds the hybrid / SDL analysis; not read with alpha 1)
  void blendParticleFilter(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert) {
    util::Timer timer(classname(), "blendParticleFilter");
    this->prepareLocalObservations();
    std::vector<std::vector<size_t>> idx;
    std::vector<std::vector<double>> rho;
    std::vector<size_t> keep;
    for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
      this->localObservations(i, this->obsloc(), nullptr, idx, rho);
      for (size_t jj = 0; jj < idx.size(); ++jj) {   // factor 0 (dense form): not local
        size_t k = 0;
        for (size_t n = 0; n < idx[jj].size(); ++n) {
          if (rho[jj][n] > 0.0) {
            idx[jj][k] = idx[jj][n];
            rho[jj][k++] = rho[jj][n];
          }
        }
        idx[jj].resize(k);
        rho[jj].resize(k);
      }
      LocalObservations lo = this->gatherLocal(idx, rho);
      this->selectLocal(lo, keep, false);
      Eigen::VectorXd waPF;
      Eigen::MatrixXd WaPF;
      if (lo.size() > 0) {
        const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
        const lpf::Result res = lpf::weights(lo.dy, Yb.cast<double>(), lo.invVar, target_,
                                             maxSteps_, rotations_, waPF, WaPF);
        ++npoints_;
        nsteps_ += res.steps;
        if (res.minNeff < minNeff_) minNeff_ = res.minNeff;
      }
      for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
        Eigen::MatrixXd Xb;
        bkg_pert.packEigen(Xb, i, itime);
        Eigen::MatrixXd Xa = Xb;   // no local observations: the background
        if (lo.size() > 0) {
          const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xb, waPF);
          Xa = oops::LETKF_updateEnsemblePerturbation(Xb, WaPF);
          oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
          oops::ETKF_updateAnalysis(Xa, xa);
        }
        if (alpha_ < 1.0) {
          Eigen::MatrixXd Xh;
          ana_pert.packEigen(Xh, i, itime);
          ASSERT(Xh.rows() == Xa.rows() && Xh.cols() == Xa.cols());
          Xa = alpha_ * Xa + (1.0 - alpha_) * Xh;
        }
        ana_pert.setEigen(Xa, i, itime);
      }
    }
  }

  /// wa_, Wa_ of the (hybrid) local particle filter
  template <typename OBSERR>
  void lpfWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yb, const OBSERR & R) {
    util::Timer timer(classname(), "computeWeights");
    Eigen::VectorXd waPF;
    Eigen::MatrixXd WaPF;
    const lpf::Result res = lpf::weights(dy, Yb.cast<double>(), R.local_invVarR(), target_,
                                         maxSteps_, rotations_, waPF, WaPF);
    ++npoints_;
    nsteps_ += res.steps;
    if (res.minNeff < minNeff_) minNeff_ = res.minNeff;
    if (alpha_ < 1.0) {
      this->letkfWeights(dy, Yb, R);   // wa_, Wa_ of the LETKF
      this->wa_ = (alpha_ * waPF + (1.0 - alpha_) * this->wa_.template cast<double>())
                  .template cast<float>();
      this->Wa_ = (alpha_ * WaPF + (1.0 - alpha_) * this->Wa_.template cast<double>())
                  .template cast<float>();
    } else {
      this->wa_ = waPF.cast<float>();
      this->Wa_ = WaPF.cast<float>();
    }
  }

  double alpha_;
  double target_;
  int maxSteps_;
  std::vector<Eigen::MatrixXd> rotations_;   ///< between tempering steps (same everywhere)
  bool blending_ = false;                    ///< pass 1 of the blend: LETKF local updates
  size_t npoints_ = 0;
  size_t nsteps_ = 0;
  double minNeff_ = 1.0;

 public:
  ~LocalParticleFilter() {
    if (npoints_ > 0) {
      Log::debug() << "LocalParticleFilter (this task): " << npoints_ << " local analyses, "
                   << static_cast<double>(nsteps_) / npoints_ << " tempering steps on average, "
                   << "smallest Neff/N " << minNeff_ << std::endl;
    }
  }
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_LPFSOLVER_H_
