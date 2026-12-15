/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_GETKFSOLVER_H_
#define OOPS_ASSIMILATION_GETKFSOLVER_H_

#include <Eigen/Dense>
#include <cfloat>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "oops/assimilation/AugmentedLocalEnsembleSolver.h"
#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/gletkfInterface.h"
#include "oops/assimilation/LocalObservations.h"
#include "oops/base/Departures.h"
#include "oops/base/Geometry.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/StateSet.h"
#include "oops/generic/VerticalLocEV.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/util/Logger.h"
#include "oops/util/Timer.h"

namespace oops {
  class Variables;

/*!
 * An implementation of the GETKF from Lei 2018 JAMES
 *
 * Lei, L., Whitaker, J. S., & Bishop, C. ( 2018). Improving assimilation
 * of radiance observations by implementing model space localization in an
 * ensemble Kalman filter. Journal of Advances in Modeling Earth Systems, 10,
 * 3221– 3232. https://doi.org/10.1029/2018MS001468
 *
 * Columns: the members modulated with the vertical localization ("local ensemble DA.vertical
 * localization"). Optional hybrid covariance ("local ensemble DA.hybrid") and scale-dependent
 * localization ("local ensemble DA.scale dependent localization") from
 * AugmentedLocalEnsembleSolver, with the GETKF member update Xb + Z Wa (prior inflation in the
 * weights, as the plain GETKF).
 */
template <typename MODEL, typename OBS>
class DeterministicGETKF : public AugmentedLocalEnsembleSolver<MODEL, OBS> {
  typedef AugmentedLocalEnsembleSolver<MODEL, OBS> Base_;
  typedef Departures<OBS>             Departures_;
  typedef Geometry<MODEL>             Geometry_;
  typedef GeometryIterator<MODEL>     GeometryIterator_;
  typedef IncrementSet<MODEL>         IncrementSet_;
  typedef ObsErrors<OBS>              ObsErrors_;
  typedef ObsSpaces<OBS>              ObsSpaces_;
  typedef StateSet<MODEL>             StateSet_;

 public:
  static const std::string classname() {return "oops::DeterministicGETKF";}

  /// Constructor (allocates Wa, wa, computes VerticalLocEV_; hybrid / scale-dependent
  /// localization options in AugmentedLocalEnsembleSolver)
  DeterministicGETKF(ObsSpaces_ &,
                     const Geometry_ &,
                     const eckit::Configuration &,
                     size_t,
                     const StateSet_ &,
                     const Variables &);

  using Base_::measurementUpdate;

  /// Sparse localization: local update from the local observations (plain or hybrid)
  void sparseLocalUpdate(const LocalObservations &, const IncrementSet_ &,
                         const GeometryIterator_ &, IncrementSet_ &) override;
  bool sparseLocalUpdateAvailable() const override {return true;}

  /// entire KF update (computeWeights+applyWeights) for a grid point GeometryIterator_;
  /// the hybrid update when the static ensemble is in use
  void measurementUpdate(const Eigen::VectorXd &,
                         const ObsErrors_ &,
                         const Departures_ &,
                         const IncrementSet_ &,
                         const GeometryIterator_ &,
                         IncrementSet_ &) override;

 protected:
  bool fortranETKF_;

 private:
  /// Computes weights for ensemble update with local observations
  /// \param[in] omb      Observation departures (nlocalobs)
  /// \param[in] Yb       Ensemble perturbations for all the background memebers
  ///                     (nens*neig, nlocalobs)
  /// \param[in] YbOrig   Ensemble perturbations for the members to be updated (nens, nlocalobs)
  /// \param[in] invVarR  Inverse of observation error variances (nlocalobs)
  virtual void computeWeights(const Eigen::VectorXd & omb,
                              const Eigen::MatrixXf & Yb,
                              const Eigen::MatrixXf & YbOrig,
                              const ObsErrors_ & R);

  /// computeWeights for any local R (ObsErrors_ or LocalDiagonalR)
  template <typename OBSERR>
  void getkfWeights(const Eigen::VectorXd & omb, const Eigen::MatrixXf & Yb,
                    const Eigen::MatrixXf & YbOrig, const OBSERR & R);

  /// Applies weights and adds posterior inflation
  virtual void applyWeights(const IncrementSet_ &,
                            IncrementSet_ &,
                            const GeometryIterator_ &);
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
DeterministicGETKF<MODEL, OBS>::DeterministicGETKF(ObsSpaces_ & obspaces,
                                                   const Geometry_ & geometry,
                                                   const eckit::Configuration & config, size_t nens,
                                                   const StateSet_ & xbmean,
                                                   const Variables & incvars)
  : Base_(obspaces, geometry, config, nens, xbmean, incvars,
          config.getSubConfiguration("local ensemble DA.vertical localization"),
          false, config.getBool("local ensemble DA.fortran ETKF", true)),
    fortranETKF_(config.getBool("local ensemble DA.fortran ETKF", true)) {
  Log::trace() << "DeterministicGETKF<MODEL, OBS>::create starting" << std::endl;
  const eckit::LocalConfiguration localEnsConfig = config.getSubConfiguration("local ensemble DA");
  this->doCrossValidation = localEnsConfig.has("cross validation");

  if (this->doCrossValidation) {
    Log::trace() << "DeterministicGETKF<MODEL, OBS>::constructSubensembleSplitter starting"
                 << std::endl;
    const eckit::LocalConfiguration crossValidationConfig = localEnsConfig.getSubConfiguration(
                                                                           "cross validation");
    this->SubensembleSplitter_ = std::make_unique<oops::SubensembleSplitter>(this->nens_,
                                 this->neig_, crossValidationConfig);
    this->SubensembleSplitter_->split();
    this->nsubens_ = crossValidationConfig.getUnsigned("number of subensembles");
    Log::trace() << "DeterministicGETKF<MODEL, OBS>::constructSubensembleSplitter done"
                 << std::endl;
  }
  Log::trace() << "DeterministicGETKF<MODEL, OBS>::create done" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::computeWeights(const Eigen::VectorXd & dy,
                                                    const Eigen::MatrixXf & Yb,
                                                    const Eigen::MatrixXf & YbOrig,
                                                    const ObsErrors_ & R) {
  this->getkfWeights(dy, Yb, YbOrig, R);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERR>
void DeterministicGETKF<MODEL, OBS>::getkfWeights(const Eigen::VectorXd & dy,
                                                  const Eigen::MatrixXf & Yb,
                                                  const Eigen::MatrixXf & YbOrig,
                                                  const OBSERR & R) {
  // compute transformation matrix, save in Wa_, wa_
  // Yb(nobs,neig*nens), YbOrig(nobs,nens)
  util::Timer timer(classname(), "computeWeights");
  const float infl = this->inflopt_.getFloat("mult", 1.0);

  if (fortranETKF_) {
    // cast eigen<double> to eigen<float>
    const Eigen::VectorXf dy_f = dy.cast<float>();
    const Eigen::VectorXd invVarR = R.local_invVarR();
    const Eigen::VectorXf invVarR_f = invVarR.cast<float>();

    // call into GSI interface to compute Wa and wa
    const int nobsl = dy.size();
    const int getkf_inflation = 0;
    const int denkf = 0;
    const int getkf = 1;
    letkf_core_f90(nobsl, Yb.data(), YbOrig.data(), dy_f.data(),
                   this->wa_.data(), this->Wa_.data(),
                   invVarR_f.data(), this->nanal_, this->neig_,
                   getkf_inflation, denkf, getkf, infl);
  } else {
    oops::detGETKF_computeWeights(dy.cast<float>(), Yb, YbOrig,
                                  R, infl, this->useSVD_, this->wa_, this->Wa_);
  }
}


// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::sparseLocalUpdate(const LocalObservations & lo,
                                                       const IncrementSet_ & bkg_pert,
                                                       const GeometryIterator_ & i,
                                                       IncrementSet_ & ana_pert) {
  if (this->hybridActive()) {
    this->hybridLocalUpdate(lo, bkg_pert, i, ana_pert);
    return;
  }
  const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
  const Eigen::MatrixXf HZ = (this->HZb_)->packEigen(lo.idx);
  this->getkfWeights(lo.dy, HZ, Yb, LocalDiagonalR(lo.invVar));
  this->applyWeights(bkg_pert, ana_pert, i);
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::applyWeights(const IncrementSet_ & bkg_pert,
                                                  IncrementSet_ & ana_pert,
                                                  const GeometryIterator_ & i) {
  util::Timer timer(classname(), "applyWeights");
  oops::detETKF_applyWeights<MODEL>(bkg_pert,
                                    ana_pert,
                                    i,
                                    this->wa_,
                                    this->Wa_,
                                    this->inflopt_,
                                    &(this->vertloc_));
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::measurementUpdate(const Eigen::VectorXd & local_omb_vec,
                                                       const ObsErrors_ & R,
                                                       const Departures_ & locvector,
                                                       const IncrementSet_ & bkg_pert,
                                                       const GeometryIterator_ & i,
                                                       IncrementSet_ & ana_pert) {
  // hybrid: augmented columns [modulated ensemble, static anomalies]
  if (this->hybridActive()) {
    this->hybridLocalUpdate(local_omb_vec, R, locvector, bkg_pert, i, ana_pert);
    return;
  }
  // local observations once, shared by both packs
  const std::vector<std::vector<size_t>> idx = locvector.maskAndSerialIndices(locvector);
  const Eigen::MatrixXf local_Yb_mat_f = (this->Yb_)->packEigen(idx);
  const Eigen::MatrixXf local_HZ_mat_f = (this->HZb_)->packEigen(idx);
  this->computeWeights(local_omb_vec, local_HZ_mat_f, local_Yb_mat_f, R);
  this->applyWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

}  // namespace oops
#endif  // OOPS_ASSIMILATION_GETKFSOLVER_H_
