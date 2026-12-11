/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_GETKFSOLVER_H_
#define OOPS_ASSIMILATION_GETKFSOLVER_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"
#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/gletkfInterface.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/base/Departures.h"
#include "oops/base/DeparturesEnsemble.h"
#include "oops/base/Geometry.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/ObsEnsemble.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/Observations.h"
#include "oops/base/ObsLocalizations.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/StateSet.h"
#include "oops/generic/VerticalLocEV.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/interface/ObsDataVector.h"
#include "oops/util/ConfigFunctions.h"
#include "oops/util/Logger.h"
#include "oops/util/printRunStats.h"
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
 * Optional hybrid covariance ("local ensemble DA.hybrid"): the modulated dynamic ensemble is
 * augmented with the anomalies of a static (e.g. climatological) ensemble,
 *   Z = [ sqrt(alpha) Z_e , sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s ],
 * so that Z Z^T/(k-1) = alpha C o P_e + (1-alpha) f_s B_s, and the usual gain-form GETKF update
 *   xa = xb + Z wa,   Xa = Xb + Z Wa
 * is applied with the hybrid covariance (climatologically augmented LETKF, Kretschmer et al.
 * 2015; static-ensemble hybrid with adaptive weight after El Gharamti 2021 / DART). f_s and alpha
 * can be estimated from the innovations (see prepareUpdate). The static ensemble is not updated.
 */
template <typename MODEL, typename OBS>
class DeterministicGETKF : public LocalEnsembleSolver<MODEL, OBS> {
  typedef Departures<OBS>             Departures_;
  typedef DeparturesEnsemble<OBS>     DeparturesEnsemble_;
  typedef Geometry<MODEL>             Geometry_;
  typedef GeometryIterator<MODEL>     GeometryIterator_;
  typedef Increment<MODEL>            Increment_;
  typedef Increment4D<MODEL>          Increment4D_;
  typedef IncrementSet<MODEL>         IncrementSet_;
  typedef LinearModel<MODEL>          LinearModel_;
  typedef Model<MODEL>                Model_;
  typedef ModelAuxControl<MODEL>      ModelAux_;
  typedef ModelAuxIncrement<MODEL>    ModelAuxInc_;
  typedef ObsAuxControls<OBS>         ObsAux_;
  typedef ObsAuxIncrements<OBS>       ObsAuxInc_;
  typedef ObsDataVector<OBS, int>     ObsDataInt_;
  typedef ObsEnsemble<OBS>            ObsEnsemble_;
  typedef ObsError<OBS>               ObsError_;
  typedef ObsErrors<OBS>              ObsErrors_;
  typedef Observations<OBS>           Observations_;
  typedef Observers<MODEL, OBS>       Observers_;
  typedef ObserversTLAD<MODEL, OBS>   ObserversTLAD_;
  typedef ObsLocalizations<MODEL, OBS> ObsLocalizations_;
  typedef ObsSpaces<OBS>              ObsSpaces_;
  typedef PseudoModelState4D<MODEL>   PseudoModel_;
  typedef PseudoLinearModelIncrement4D<MODEL> PseudoLinearModel_;
  typedef State<MODEL>                State_;
  typedef StateSet<MODEL>             StateSet_;
  typedef VerticalLocEV<MODEL>        VerticalLocEV_;

 public:
  static const std::string classname() {return "oops::DeterministicGETKF";}

  /// Constructor (allocates Wa, wa, HZb_,
  /// saves options from the config, computes VerticalLocEV_)
  DeterministicGETKF(ObsSpaces_ &,
                     const Geometry_ &,
                     const eckit::Configuration &,
                     size_t,
                     const StateSet_ &,
                     const Variables &);

  Observations_ computeHofX(const StateSet_ &, size_t, bool) override;

  /// Hybrid only: estimate f_s and alpha and build the augmented H(Z) (no-op otherwise)
  void prepareUpdate() override;

  /// Also check the modulated (and static) H(x) perturbations for non-finite values
  void checkObsSpaceFinite() const override {
    LocalEnsembleSolver<MODEL, OBS>::checkObsSpaceFinite();
    for (size_t ii = 0; ii < nanal_; ++ii) {
      this->checkFiniteDepartures(HZb_->getData(ii), "modulated H(x) perturbations, column " +
                                  std::to_string(ii + 1));
    }
    for (size_t js = 0; HXs_ && js < nstaticCols_; ++js) {
      this->checkFiniteDepartures(HXs_->getData(js), "static H(x) perturbations, column " +
                                  std::to_string(js + 1));
    }
  }

  /// entire KF update (computeWeights+applyWeights) for a grid point GeometryIterator_
  void measurementUpdate(const Eigen::VectorXd &,
                         const ObsErrors_ &,
                         const Departures_ &,
                         const IncrementSet_ &,
                         const GeometryIterator_ &,
                         IncrementSet_ &) override;

 protected:
  Eigen::MatrixXf Wa_;  // transformation matrix for ens. perts. Xa_=Xf*Wa
  Eigen::VectorXf wa_;  // transformation matrix for ens. mean xa_=xf*wa
  size_t nens_;
  const Geometry_ & geometry_;
  VerticalLocEV_ vertloc_;
  size_t neig_;
  size_t nanal_;
  bool fortranETKF_;
  const bool useSVD_;

  std::unique_ptr<DeparturesEnsemble_> HZb_;

  // ---- hybrid (static ensemble) options and data ----
  bool hybrid_ = false;                       ///< "local ensemble DA.hybrid" present
  bool hybridActive_ = false;                 ///< augmented ensemble in use (prior update)
  eckit::LocalConfiguration hybConf_;         ///< "local ensemble DA.hybrid"
  bool modulateStatic_ = false;               ///< apply vertical modulation to static members
  size_t nstatic_ = 0;                        ///< number of static members N_s
  size_t nstaticCols_ = 0;                    ///< static columns (N_s, or neig*N_s if modulated)
  double hybWeight_ = 1.0;                    ///< alpha: weight of the dynamic covariance
  double hybScaling_ = 1.0;                   ///< f_s: scaling of the static covariance
  double colScaleDyn_ = 1.0;                  ///< sqrt(alpha)
  double colScaleStatic_ = 0.0;               ///< sqrt((1-alpha) f_s (k-1)/(N_s-1))
  std::unique_ptr<IncrementSet_> staticPert_;  ///< static anomalies (unscaled)
  std::unique_ptr<DeparturesEnsemble_> HXs_;   ///< static anomalies in obs space (unscaled)

 private:
  /// Hybrid: read the static members and form their anomalies X_s (ensemble geometry)
  void readStaticPerturbations();
  /// Hybrid: observe the static anomalies with \p observe(dx, out) (nonlinear or linear H),
  /// or read them from disk; fills HXs_ and updates the assimilated mask
  template <typename OBSERVE>
  void computeStaticHofX(size_t iteration, const Observations_ & yref, OBSERVE observe);
  void readStaticHofX(size_t iteration, const Observations_ & yref);
  /// Hybrid: global estimates of f_s and alpha from the innovations
  void computeHybridCoefficients();
  /// Copy the fields \p vars of \p src into \p dst (same geometry, interior points)
  static void copyVariables(const Increment_ & src, Increment_ & dst, const Variables & vars) {
    atlas::FieldSet fin, fout;
    src.toFieldSet(fin);
    dst.toFieldSet(fout);
    for (const std::string & var : vars.variables()) {
      atlas::Field in = fin[var];
      atlas::Field out = fout[var];
      ASSERT(in.shape(0) == out.shape(0) && in.shape(1) == out.shape(1));
      if (in.datatype() == atlas::array::DataType::kind<double>()) {
        const auto vin = atlas::array::make_view<double, 2>(in);
        auto vout = atlas::array::make_view<double, 2>(out);
        for (atlas::idx_t jj = 0; jj < in.shape(0); ++jj) {
          for (atlas::idx_t jl = 0; jl < in.shape(1); ++jl) vout(jj, jl) = vin(jj, jl);
        }
      } else {
        const auto vin = atlas::array::make_view<float, 2>(in);
        auto vout = atlas::array::make_view<float, 2>(out);
        for (atlas::idx_t jj = 0; jj < in.shape(0); ++jj) {
          for (atlas::idx_t jl = 0; jl < in.shape(1); ++jl) vout(jj, jl) = vin(jj, jl);
        }
      }
    }
    dst.fromFieldSet(fout);
  }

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
  : LocalEnsembleSolver<MODEL, OBS>(obspaces, geometry, config, nens, xbmean, incvars),
    nens_(nens),
    geometry_(geometry),
    vertloc_(config.getSubConfiguration("local ensemble DA.vertical localization"), xbmean[0],
             incvars),
    neig_(vertloc_.neig()),
    nanal_(neig_ * nens_),
    fortranETKF_(config.getBool("local ensemble DA.fortran ETKF", true)),
    useSVD_(this->svdRequested(config)) {
  Log::trace() << "DeterministicGETKF<MODEL, OBS>::create starting" << std::endl;
  // pre-allocate transformation matrices
  Wa_.resize(nanal_, nens);
  wa_.resize(nanal_);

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
  if (localEnsConfig.has("hybrid")) {
    hybrid_ = true;
    hybConf_ = localEnsConfig.getSubConfiguration("hybrid");
    modulateStatic_ = hybConf_.getBool("modulate static members", false);
    hybWeight_ = hybConf_.getDouble("weight", 0.5);
    if (hybWeight_ < 0.0 || hybWeight_ > 1.0) {
      throw eckit::BadValue("local ensemble DA.hybrid.weight must be in [0, 1]", Here());
    }
    if (fortranETKF_) {
      throw eckit::BadValue("local ensemble DA.hybrid requires `fortran ETKF: false` (the "
                            "Fortran GETKF core assumes neig*nens columns)", Here());
    }
    if (this->doCrossValidation) {
      throw eckit::NotImplemented("local ensemble DA.hybrid with cross validation", Here());
    }
    if (hybConf_.has("static members") == hybConf_.has("static perturbations")) {
      throw eckit::BadValue("local ensemble DA.hybrid needs exactly one of `static members` "
                            "(full states) or `static perturbations` (perturbation files)", Here());
    }
  }
  Log::trace() << "DeterministicGETKF<MODEL, OBS>::create done" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::readStaticPerturbations() {
  util::Timer timer(classname(), "readStaticPerturbations");
  if (hybConf_.has("static perturbations")) {
    // Perturbation files (e.g. NMC differences f24 - f12) read as increments of the increment
    // variables, with the same valid times as the background. For MPAS-JEDI, read them without
    // the model-to-analysis conversion ("transform model to analysis: false").
    // The files need only "static perturbation variables" (default: all increment variables);
    // the other increment variables get a zero static perturbation (e.g. hydrometeors).
    const Variables svars = hybConf_.has("static perturbation variables")
                            ? Variables(hybConf_, "static perturbation variables")
                            : this->incvars_;
    for (const std::string & var : svars.variables()) {
      if (!this->incvars_.has(var)) {
        throw eckit::BadValue("static perturbation variable " + var +
                              " is not an increment variable", Here());
      }
    }
    IncrementSet_ pin(geometry_, svars, this->xbmean_.times(),
                      hybConf_.getSubConfiguration("static perturbations"));
    nstatic_ = pin.ens_size();
    if (hybConf_.getBool("remove perturbation mean", true) && nstatic_ > 1) {
      const IncrementSet_ pmean = pin.ens_mean();
      for (size_t js = 0; js < nstatic_; ++js) {
        for (size_t it = 0; it < pin.time_size(); ++it) {
          pin(it, js) -= pmean(it, 0);
        }
      }
    }
    if (svars == this->incvars_) {
      staticPert_ = std::make_unique<IncrementSet_>(pin);
    } else {
      std::vector<int> members(nstatic_);
      std::iota(members.begin(), members.end(), 0);
      staticPert_ = std::make_unique<IncrementSet_>(geometry_, this->incvars_,
                                                    this->xbmean_.times(),
                                                    this->xbmean_.commTime(), members);
      staticPert_->zero();
      for (size_t js = 0; js < nstatic_; ++js) {
        for (size_t it = 0; it < pin.time_size(); ++it) {
          copyVariables(pin(it, js), (*staticPert_)(it, js), svars);
        }
      }
      Log::info() << "DeterministicGETKF hybrid: static perturbations for " << svars
                  << ", zero for the other increment variables" << std::endl;
    }
  } else {
    // Full states (e.g. "members from template"), with the same valid times as the background;
    // their mean is removed, so only the anomalies enter B_s.
    const StateSet_ xs(geometry_, hybConf_.getSubConfiguration("static members"));
    if (xs.times() != this->xbmean_.times()) {
      throw eckit::BadValue("local ensemble DA.hybrid.static members must have the same valid "
                            "times as the background ensemble", Here());
    }
    nstatic_ = xs.ens_size();
    const StateSet_ xsmean = xs.ens_mean();
    std::vector<int> members(nstatic_);
    std::iota(members.begin(), members.end(), 0);
    staticPert_ = std::make_unique<IncrementSet_>(xs, xsmean, this->incvars_, members);
  }
  if (nstatic_ < 2) {
    throw eckit::BadValue("local ensemble DA.hybrid needs at least 2 static members", Here());
  }
  nstaticCols_ = modulateStatic_ ? neig_ * nstatic_ : nstatic_;
  Log::info() << "DeterministicGETKF hybrid: " << nstatic_ << " static members, "
              << nstaticCols_ << " static columns" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERVE>
void DeterministicGETKF<MODEL, OBS>::computeStaticHofX(size_t iteration,
                                                       const Observations_ & yref,
                                                       OBSERVE observe) {
  util::Timer timer(classname(), "computeStaticHofX");
  readStaticPerturbations();
  HXs_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstaticCols_);
  const std::vector<util::DateTime> times = this->xbmean_.times();
  std::vector<int> evMembers(neig_);
  std::iota(evMembers.begin(), evMembers.end(), 0);
  IncrementSet_ Ztmp(geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
  Departures_ tmpDep(this->obspaces_);
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    Log::info() << " DeterministicGETKF::computeHofX starting static member " << js+1
                << std::endl;
    Increment4D_ dx(geometry_, this->incvars_, times);
    for (size_t it = 0; it < times.size(); ++it) dx[it] = (*staticPert_)(it, js);
    const size_t ncol = modulateStatic_ ? neig_ : 1;
    if (modulateStatic_) vertloc_.modulateIncrement(dx, Ztmp);
    for (size_t ieig = 0; ieig < ncol; ++ieig) {
      if (modulateStatic_) {
        for (size_t it = 0; it < times.size(); ++it) dx[it] = Ztmp(it, ieig);
      }
      observe(dx, tmpDep);          // H perturbation of the (unscaled) static anomaly
      this->updateAssimilatedMask(tmpDep);
      HXs_->setData(ii, tmpDep);
      Observations_ tmpObs(yref);
      tmpObs += tmpDep;
      tmpObs.save("hofxs" + std::to_string(iteration) + "_" + std::to_string(ieig+1) + "_" +
                  std::to_string(js+1));
      ++ii;
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::readStaticHofX(size_t iteration,
                                                    const Observations_ & yref) {
  util::Timer timer(classname(), "readStaticHofX");
  readStaticPerturbations();
  HXs_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstaticCols_);
  Observations_ ytmp(yref);
  const size_t ncol = modulateStatic_ ? neig_ : 1;
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    for (size_t ieig = 0; ieig < ncol; ++ieig) {
      ytmp.read("hofxs" + std::to_string(iteration) + "_" + std::to_string(ieig+1) + "_" +
                std::to_string(js+1));
      Departures_ tmpDep = ytmp - yref;
      this->updateAssimilatedMask(tmpDep);
      HXs_->setData(ii, tmpDep);
      ++ii;
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::computeHybridCoefficients() {
  util::Timer timer(classname(), "computeHybridCoefficients");
  // Per-observation variances over the assimilated observations; all global sums use
  // dot_product_with, which counts each observation once whatever the obs distribution.
  Departures_ d2(this->omb_);                       // innovation^2
  d2 *= this->omb_;
  Departures_ so2(this->R_->inverseVariance());     // obs error variance
  so2.invert();
  Departures_ se2(this->obspaces_);                 // dynamic ensemble variance of H(x)
  se2.zero();
  for (size_t iens = 0; iens < nens_; ++iens) {
    Departures_ tmp = this->Yb_->getData(iens);
    tmp *= this->Yb_->getData(iens);
    se2 += tmp;
  }
  se2 *= 1.0 / (nens_ - 1.0);
  Departures_ ss2(this->obspaces_);                 // static variance of H(x) (unscaled)
  ss2.zero();
  for (size_t js = 0; js < nstaticCols_; ++js) {
    Departures_ tmp = HXs_->getData(js);
    tmp *= HXs_->getData(js);
    ss2 += tmp;
  }
  // (k-1)/(N_s-1) so that sum over the columns matches B_s also with modulation, whose
  // columns are normalised like the dynamic modulated ensemble (sum over eigenvectors)
  ss2 *= 1.0 / (nstatic_ - 1.0);
  // common mask: an observation enters only if all four quantities are valid
  Departures_ valid(d2);
  valid *= so2;
  valid *= se2;
  valid *= ss2;
  d2.mask(valid);
  so2.mask(valid);
  se2.mask(valid);
  ss2.mask(valid);
  Departures_ ones(this->obspaces_);
  ones.ones();
  // Obs spaces used for the estimates: "estimation obs spaces" if given, else those with static
  // variance (e.g. radar reflectivity is left out when its static perturbations are zero, since
  // its innovations carry no information on B_s and would bias f_s and alpha).
  const std::vector<std::string> estNames =
      hybConf_.getStringVector("estimation obs spaces", std::vector<std::string>());
  std::vector<bool> use(this->obspaces_.size(), true);
  for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
    const std::string name = this->obspaces_[jj].obsname();
    const double ssj = ss2[jj].dot_product_with(ones[jj]);   // global, same on all tasks
    use[jj] = estNames.empty() ? (ssj > 0.0)
                               : (std::find(estNames.begin(), estNames.end(), name) !=
                                  estNames.end());
    Log::info() << "DeterministicGETKF hybrid: obs space " << name << " sum HBsH' = " << ssj
                << (use[jj] ? " (used for f_s, alpha)" : " (not used for f_s, alpha)") << std::endl;
  }
  auto dsum = [&](const Departures_ & aa, const Departures_ & bb) {
    double sum = 0.0;
    for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
      if (use[jj]) sum += aa[jj].dot_product_with(bb[jj]);
    }
    return sum;
  };
  const double sumd2 = dsum(d2, ones);
  const double sumso2 = dsum(so2, ones);
  const double sumss2 = dsum(ss2, ones);
  const double sumse2 = dsum(se2, ones);

  // f_s: scaling of the static covariance. "scaling" > 0: that value; < 0: estimated so that
  // the static covariance alone matches the innovation variance (DART hyb_scaling < 0).
  const double scaling = hybConf_.getDouble("scaling", 1.0);
  if (scaling > 0.0) {
    hybScaling_ = scaling;
  } else if (scaling < 0.0) {
    hybScaling_ = (sumss2 > 0.0) ? (sumd2 - sumso2) / sumss2 : 1.0;
    if (!(hybScaling_ > 0.0)) hybScaling_ = 1.0;
  } else {
    hybScaling_ = 1.0;
  }

  // alpha: prior from "weight file" (if it exists) or "weight"; with "adaptive weight" the
  // posterior mode of alpha given all innovations, assuming d_i ~ N(0, theta_i(alpha)),
  //   theta_i = so2_i + alpha se2_i + (1-alpha) f_s ss2_i,   alpha ~ N(m, sd^2),
  // found by bisection on the derivative of the log posterior over [0, 1].
  double prior = hybConf_.getDouble("weight", 0.5);
  const std::string wfile = hybConf_.getString("weight file", "");
  if (!wfile.empty()) {
    std::vector<double> buf(1, prior);
    const eckit::mpi::Comm & comm = geometry_.getComm();
    if (comm.rank() == 0) {
      std::ifstream in(wfile);
      double val;
      if (in >> val) buf[0] = val;
    }
    comm.broadcast(buf, 0);
    prior = buf[0];
  }
  hybWeight_ = std::min(1.0, std::max(0.0, prior));
  if (hybConf_.getBool("adaptive weight", false)) {
    const double sd = hybConf_.getDouble("weight sd", 0.1);
    const double v = sd * sd;
    const double fs = hybScaling_;
    Departures_ dl(se2);
    dl.axpy(-fs, ss2);
    auto score = [&](const double al) {
      Departures_ ith(so2);
      ith.axpy(al, se2);
      ith.axpy((1.0 - al) * fs, ss2);
      ith.invert();                                  // 1/theta
      Departures_ t(d2);
      t *= ith;
      t *= ith;                                      // d2/theta^2
      Departures_ u(ith);
      u -= t;                                        // 1/theta - d2/theta^2
      return -0.5 * dsum(dl, u) - (al - prior) / v;
    };
    if (score(0.0) <= 0.0) {
      hybWeight_ = 0.0;
    } else if (score(1.0) >= 0.0) {
      hybWeight_ = 1.0;
    } else {
      double lo = 0.0, hi = 1.0;
      for (size_t iter = 0; iter < 50; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (score(mid) > 0.0) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      hybWeight_ = 0.5 * (lo + hi);
    }
  }
  if (!wfile.empty() && geometry_.getComm().rank() == 0) {
    std::ofstream out(wfile);
    out << std::setprecision(10) << hybWeight_ << std::endl;
  }

  colScaleDyn_ = std::sqrt(hybWeight_);
  colScaleStatic_ = std::sqrt((1.0 - hybWeight_) * hybScaling_ * (nens_ - 1.0) /
                              (nstatic_ - 1.0));
  Log::info() << "DeterministicGETKF hybrid: sum d2 = " << sumd2 << ", sum R = " << sumso2
              << ", sum HPeH' = " << sumse2 << ", sum HBsH' = " << sumss2 << std::endl;
  Log::info() << "DeterministicGETKF hybrid: scaling f_s = " << hybScaling_
              << ", weight alpha = " << hybWeight_ << " (prior " << prior << ")" << std::endl;
  Log::test() << "Hybrid scaling f_s = " << hybScaling_ << ", weight alpha = " << hybWeight_
              << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::prepareUpdate() {
  if (!hybrid_ || !HXs_) return;
  util::Timer timer(classname(), "prepareUpdate");
  computeHybridCoefficients();

  // augmented H(Z) = [sqrt(alpha) H(Z_e), sqrt((1-alpha) f_s (k-1)/(N_s-1)) H(X_s)]
  auto HZaug = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nanal_ + nstaticCols_);
  for (size_t ii = 0; ii < nanal_; ++ii) {
    Departures_ tmp = HZb_->getData(ii);
    tmp *= colScaleDyn_;
    HZaug->setData(ii, tmp);
  }
  for (size_t js = 0; js < nstaticCols_; ++js) {
    Departures_ tmp = HXs_->getData(js);
    tmp *= colScaleStatic_;
    HZaug->setData(nanal_ + js, tmp);
  }
  HZb_ = std::move(HZaug);
  Wa_.resize(nanal_ + nstaticCols_, nens_);
  wa_.resize(nanal_ + nstaticCols_);
  hybridActive_ = true;
}

// -----------------------------------------------------------------------------
template <typename MODEL, typename OBS>
Observations<OBS> DeterministicGETKF<MODEL, OBS>::computeHofX(const StateSet_ & ens_xx,
                                                              size_t iteration, bool readFromFile) {
  util::Timer timer(classname(), "computeHofX");

  Observations_ yb_mean(this->obspaces_);
  Departures_ tmpDeps(this->obspaces_);

  // Initialize R_ anew for each iteration
  this->R_.reset(new ObsErrors_(this->observersconf_, this->obspaces_));

  if (readFromFile) {
    // compute/read H(x) for the original ensemble members
    // also computes omb_
    yb_mean = LocalEnsembleSolver<MODEL, OBS>::computeHofX(ens_xx, iteration, readFromFile);

    // initialize HZb_
    HZb_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nanal_);

    // reference for the modulated perturbations: H(xbmean) when the ensemble is recentred on a
    // control member (xbmean + Z_k(x_i - xbmean) are centred on xbmean), else mean H(x)
    Observations_ yref(yb_mean);
    if (this->useControl()) yref.read("hofx_y_mean_xb" + std::to_string(iteration));

    // read modulated ensemble
    Observations_ ytmp(yb_mean);
    size_t ii = 0;
    for (size_t iens = 0; iens < nens_; ++iens) {
      Log::info() << " DeterministicGETKF::computeHofX starting ensemble member "
                  << iens+1 << std::endl;
      util::printRunStats("DeterministicGETKF read hofx");
      for (size_t ieig = 0; ieig < neig_; ++ieig) {
        ytmp.read("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                      "_"+std::to_string(iens+1));
        HZb_->setData(ii, ytmp - yref);
        ii = ii + 1;
      }
    }
    // hybrid: static anomalies in obs space, relative to H(xbmean)
    if (hybrid_ && iteration == 0) {
      Observations_ yrefStatic(yb_mean);
      yrefStatic.read("hofx_y_mean_xb" + std::to_string(iteration));
      readStaticHofX(iteration, yrefStatic);
    }
  } else {
    const util::Duration default_tstep = (this->obspaces_.windowEnd()
                                        - this->obspaces_.windowStart()) * 2;
    const std::vector<util::DateTime> times = ens_xx.times();
    const util::Duration flength = times[times.size()-1] - times[0];

    ModelAux_ moderr(geometry_, eckit::LocalConfiguration());
    ModelAuxInc_  moderrinc(geometry_, eckit::LocalConfiguration());
    ObsAux_  obsaux(this->obspaces_, this->observersconf_);
    ObsAuxInc_  obsauxinc(this->obspaces_, this->observersconf_);

    Increment4D_ dx(geometry_, this->incvars_, times);
    std::vector<int> evMembers(neig_);
    std::iota(evMembers.begin(), evMembers.end(), 0);
    IncrementSet_ Ztmp(geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);

    size_t ii = 0;
    if (this->useLinearObserver()) {
      // set up postprocessors for the linear model run on ensemble perturbations
      PostProcessor<Increment_> posttl;
      PostProcessorTLAD<MODEL> posttrajtl;

      // save QC filters, obs bias, ob errors for the mean (H(x) is saved separately)
      eckit::LocalConfiguration config;
      config.set("save hofx", false);
      config.set("save qc", true);
      config.set("save obs errors", true);
      config.set("save obs bias", true);
      config.set("iteration", std::to_string(iteration));

      this->computeHofX4D(config, this->xbmean_, yb_mean, flength, default_tstep, obsaux, moderr,
                          *this->R_, this->qcflags_);

      // for linear H, yb_mean==y_mean_xb
      Observations_ y_mean_xb(yb_mean);
      y_mean_xb.save("hofx_y_mean_xb"+std::to_string(iteration));

      // QC flags and Obs errors are set to that of the H(mean(Xb))
      this->R_->save("ObsError");
      this->initializeAssimilatedMask();

      // initialize Yb_, obsloc_, and HZb_
      this->Yb_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nens_);
      this->obsloc_ = std::make_unique<ObsLocalizations_>(this->observersconf_, this->obspaces_);
      HZb_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nanal_);

      // calculate obs departures
      Observations_ yobs(this->obspaces_, "ObsValue");
      this->omb_ = yobs - yb_mean;
      // Need to mask out any missing departures as well as those that have failed QC
      this->updateAssimilatedMask(this->omb_);

      // add linearized H(x) to the linear model postprocessor
      this->linear_hofx_->initializeTL(posttrajtl);

      for (size_t iens = 0; iens < nens_; ++iens) {
        Log::info() << " DeterministicGETKF::computeHofX starting ensemble member "
                    << iens+1 << std::endl;
        util::printRunStats("DeterministicGETKF calculate hofx");
        Log::info() << " GETKFSolver::computeHofX starting ensemble member " << iens+1 << std::endl;
        util::printRunStats("GETKFSolver calculate hofx");
        tmpDeps.zero();
        // Setup PseudoLinearModelIncrement4D to run on ensemble perturbation
        for (size_t it = 0; it < times.size(); ++it) {
          dx(it, 0).diff(ens_xx(it, iens), this->xbmean_[it]);
        }
        // Approximate H(x) using linearized model and linearized observer
        this->applyLinearToPerturbations(dx, flength, default_tstep, obsauxinc, moderrinc,
                                      posttl, posttrajtl, tmpDeps);
        this->updateAssimilatedMask(tmpDeps);
        (this->Yb_)->setData(iens, tmpDeps);
        Observations_ tmpObs(yb_mean);
        tmpObs += (this->Yb_)->getData(iens);
        Log::test() << "H(x) for member " << iens+1 << ":" << std::endl << tmpObs << std::endl;
        tmpObs.save("hofx"+std::to_string(iteration)+"_"+std::to_string(iens+1));

        // observe modulated members
        vertloc_.modulateIncrement(dx, Ztmp);
        for (size_t ieig = 0; ieig < neig_; ++ieig) {
          Increment4D_ z_eig(geometry_, this->incvars_, times);
          for (size_t it = 0; it < times.size(); ++it) {
            z_eig[it] = Ztmp(it, ieig);
          }
          this->applyLinearToPerturbations(z_eig, flength, default_tstep, obsauxinc, moderrinc,
                                           posttl, posttrajtl, tmpDeps);
          this->updateAssimilatedMask(tmpDeps);
          HZb_->setData(ii, tmpDeps);
          Observations_ tmpObs(yb_mean);
          tmpObs += HZb_->getData(ii);
          tmpObs.save("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                        "_"+std::to_string(iens+1));
          ii = ii + 1;
        }
      }
      // hybrid: static anomalies observed with the linearized H around xbmean
      if (hybrid_ && iteration == 0) {
        computeStaticHofX(iteration, yb_mean,
                          [&](const Increment4D_ & dxs, Departures_ & out) {
                            out.zero();
                            this->applyLinearToPerturbations(dxs, flength, default_tstep,
                                                             obsauxinc, moderrinc, posttl,
                                                             posttrajtl, out);
                          });
      }
    } else {
      // compute/read H(x) for the original ensemble members
      // also computes omb_
      yb_mean = LocalEnsembleSolver<MODEL, OBS>::computeHofX(ens_xx, iteration, readFromFile);

      // initialize HZb_
      HZb_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nanal_);

      // reference for the modulated perturbations: H(xbmean) when the ensemble is recentred on
      // a control member (xbmean + Z_k(x_i - xbmean) are centred on xbmean), else mean H(x)
      Observations_ yref(yb_mean);
      if (this->useControl()) yref.read("hofx_y_mean_xb" + std::to_string(iteration));

      // don't save QC filters, obs bias, ob errors, h(x) for the modulated ensemble members
      eckit::LocalConfiguration config;
      config.set("save hofx", false);
      config.set("save qc", false);
      config.set("save obs errors", false);
      config.set("save obs bias", false);
      config.set("iteration", std::to_string(iteration));

      // use temporary objects for QC flags and obs errors for the modulated ensemble
      // members to avoid overwriting the ones from the mean H(x) calculation
      std::vector<ObsDataInt_> qcflags;
      for (size_t jobs = 0; jobs < this->obspaces_.size(); ++jobs) {
        ObsDataInt_ flags(this->obspaces_[jobs], this->obspaces_[jobs].obsvariables());
        qcflags.push_back(flags);
      }
      ObsErrors_ Rmat(this->observersconf_, this->obspaces_);
      // compute H(x) for the modulated ensemble members
      for (size_t iens = 0; iens < nens_; ++iens) {
        Log::info() << " DeterministicGETKF::computeHofX starting ensemble member "
                    << iens+1 << std::endl;
        util::printRunStats("DeterministicGETKF calculate hofx");
        for (size_t it = 0; it < times.size(); ++it) {
          dx(it, 0).diff(ens_xx(it, iens), this->xbmean_[it]);
        }
        vertloc_.modulateIncrement(dx, Ztmp);
        for (size_t ieig = 0; ieig < neig_; ++ieig) {
          StateSet_ tmpState = this->xbmean_;
          for (size_t it = 0; it < times.size(); ++it) {
            tmpState[it] += Ztmp(it, ieig);
          }
          Observations_ tmpObs(this->obspaces_);
          this->computeHofX4D(config, tmpState, tmpObs, flength, default_tstep, obsaux, moderr,
                              Rmat, qcflags);
          // mask H(x) ensemble perturbations - i.e. make sure that obs that have
          // failed QC on one ensemble member fail for all
          Departures_ tmpDep = tmpObs - yref;
          this->updateAssimilatedMask(tmpDep);
          HZb_->setData(ii, tmpDep);
          tmpObs.save("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                        "_"+std::to_string(iens+1));
          ii = ii + 1;
        }
      }
      // hybrid: static anomalies observed with the nonlinear H, H(xbmean + X_s) - H(xbmean)
      if (hybrid_ && iteration == 0) {
        Observations_ yrefStatic(yb_mean);
        yrefStatic.read("hofx_y_mean_xb" + std::to_string(iteration));
        computeStaticHofX(iteration, yrefStatic,
                          [&](const Increment4D_ & dxs, Departures_ & out) {
                            StateSet_ tmpState = this->xbmean_;
                            for (size_t it = 0; it < times.size(); ++it) {
                              tmpState[it] += dxs(it, 0);
                            }
                            Observations_ tmpObs(this->obspaces_);
                            this->computeHofX4D(config, tmpState, tmpObs, flength,
                                                default_tstep, obsaux, moderr, Rmat, qcflags);
                            out = tmpObs - yrefStatic;
                          });
      }
    }
  }

  // Apply the assimilated mask to the H(x) ensemble perturbations and mean
  // departures
  this->applyAssimilatedMask(this->omb_);
  this->applyAssimilatedMask(yb_mean);
  for (size_t iens = 0; iens < nanal_; ++iens) {
    tmpDeps.zero();
    tmpDeps = (this->HZb_)->getData(iens);
    this->applyAssimilatedMask(tmpDeps);
    (this->HZb_)->setData(iens, tmpDeps);
    if (iens < nens_) {
      tmpDeps.zero();
      tmpDeps = (this->Yb_)->getData(iens);
      this->applyAssimilatedMask(tmpDeps);
      (this->Yb_)->setData(iens, tmpDeps);
    }
  }
  if (HXs_) {
    for (size_t js = 0; js < nstaticCols_; ++js) {
      tmpDeps = HXs_->getData(js);
      this->applyAssimilatedMask(tmpDeps);
      HXs_->setData(js, tmpDeps);
    }
  }

  return yb_mean;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::computeWeights(const Eigen::VectorXd & dy,
                                                    const Eigen::MatrixXf & Yb,
                                                    const Eigen::MatrixXf & YbOrig,
                                                    const ObsErrors_ & R) {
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
                   invVarR_f.data(), nanal_, neig_,
                   getkf_inflation, denkf, getkf, infl);
  } else {
    oops::detGETKF_computeWeights(dy.cast<float>(), Yb, YbOrig,
                                  R, infl, useSVD_, wa_, Wa_);
  }
}


// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::applyWeights(const IncrementSet_ & bkg_pert,
                                                  IncrementSet_ & ana_pert,
                                                  const GeometryIterator_ & i) {
  util::Timer timer(classname(), "applyWeights");

  if (hybridActive_) {
    // as detETKF_applyWeights with vertical localization, but with the augmented ensemble
    // Xc = [sqrt(alpha) Z_e, sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s] at this grid point
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xb;
      bkg_pert.packEigen(Xb, i, itime);
      const Eigen::MatrixXd Xdyn = vertloc_.modulateIncrement(bkg_pert, i, itime);
      Eigen::MatrixXd Xs;
      if (modulateStatic_) {
        Xs = vertloc_.modulateIncrement(*staticPert_, i, itime);
      } else {
        staticPert_->packEigen(Xs, i, itime);
      }
      ASSERT(Xs.rows() == Xdyn.rows());
      ASSERT(static_cast<size_t>(Xdyn.cols() + Xs.cols()) == nanal_ + nstaticCols_);
      Eigen::MatrixXd Xc(Xdyn.rows(), Xdyn.cols() + Xs.cols());
      Xc << colScaleDyn_ * Xdyn, colScaleStatic_ * Xs;
      const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xc, wa_.cast<double>());
      Eigen::MatrixXd Xa = oops::GETKF_updateEnsemblePerturbation(Xb, Xc * Wa_.cast<double>());
      oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
      oops::ETKF_updateAnalysis(Xa, xa);
      ana_pert.setEigen(Xa, i, itime);
    }
    return;
  }

  oops::detETKF_applyWeights<MODEL>(bkg_pert,
                                    ana_pert,
                                    i,
                                    this->wa_,
                                    this->Wa_,
                                    this->inflopt_,
                                    &(vertloc_));
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::measurementUpdate(const Eigen::VectorXd & local_omb_vec,
                                                       const ObsErrors_ & R,
                                                       const Departures_ & locvector,
                                                       const IncrementSet_ & bkg_pert,
                                                       const GeometryIterator_ & i,
                                                       IncrementSet_ & ana_pert) {
  /*
  if (this->doCrossValidation) {
    throw eckit::NotImplemented(
          "Cross validation for deterministic GETKF not yet implemented",
          Here());
  }
  */
  const Eigen::MatrixXf local_Yb_mat_f = (this->Yb_)->packEigen(locvector);
  const Eigen::MatrixXf local_HZ_mat_f = (this->HZb_)->packEigen(locvector);
  this->computeWeights(local_omb_vec, local_HZ_mat_f, local_Yb_mat_f, R);
  this->applyWeights(bkg_pert, ana_pert, i);
}


}  // namespace oops
#endif  // OOPS_ASSIMILATION_GETKFSOLVER_H_
