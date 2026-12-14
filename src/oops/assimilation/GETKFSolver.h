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
#include "oops/base/LocalIncrement.h"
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
#include "oops/util/missingValues.h"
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
 * Prior multiplicative inflation ("inflation.mult") scales the dynamic columns only.
 * "perturbation update": "ensemble" (default) updates the members with the ensemble-only GETKF
 * gain, so their spread is reduced as P_e implies while the mean uses the hybrid gain; "hybrid"
 * applies the hybrid reduced gain to the members too (more spread reduction when f_s B_s > P_e).
 * 3D (single valid time) only.
 *
 * Optional scale-dependent localization ("local ensemble DA.scale dependent localization"): the
 * member perturbations are split into scale bands, X = X_1 + ... + X_{B-1} + X_res, where the
 * bands 1..B-1 are given as filtered members (e.g. large and medium scales) and the residual
 * (smallest scales) is what remains. Each band has its own vertical localization (modulation)
 * and its own observation localization rho_b, and the modulated columns of all bands are summed
 * (Buehner and Shlyaeva 2015 form, with cross-scale covariances):
 *   z_jk = sum_b E_bk o x_bj   (model space, analysis point),   y_jk(o) = sum_b a_b(o) H(E_bk o x_bj)
 * with a_b = rho_b ("localization method: Z", R unlocalized; Kotsuki et al. 2022) or
 * a_b = sqrt(rho_b / rho_max), R localized with rho_max = max_b rho_b ("R"; identical
 * localizations then reproduce the plain GETKF). The number of columns stays neig*k.
 *
 * LETKF mode: "solver: Deterministic LETKF" with "hybrid" or "scale dependent localization" is
 * created as this class with no vertical modulation (identity, neig = 1; vertical localization
 * through the observation localizations, as in the LETKF). The plain update is the LETKF itself;
 * hybrid/SDL members are updated with the gain form on the inflated prior sqrt(m) X_b, which
 * equals the LETKF symmetric-square-root update when the columns are the members.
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
    for (size_t b = 0; b < HZband_.size(); ++b) {
      for (size_t jc = 0; jc < HZband_[b]->size(); ++jc) {
        this->checkFiniteDepartures(HZband_[b]->getData(jc), "band " + bandNames_[b] +
                                    " H(x) perturbations, column " + std::to_string(jc + 1));
      }
    }
  }

  /// Whole local update. With "hybrid.static localization method" the static and ensemble
  /// parts get their own observation localization (see twoLocalizationUpdate); otherwise the
  /// common update of LocalEnsembleSolver.
  void measurementUpdate(const IncrementSet_ &, IncrementSet_ &) override;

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
  bool letkfMode_ = false;          ///< LETKF mode (no vertical modulation, see above)
  bool saveModulatedHofX_ = true;   ///< write hofxm<iter>_<eig>_<mem> to the obs spaces
  bool saveStaticHofX_ = true;      ///< write hofxs<iter>_<eig>_<j> to the obs spaces

  std::unique_ptr<DeparturesEnsemble_> HZb_;

  // ---- hybrid (static ensemble) options and data ----
  bool hybrid_ = false;                       ///< "local ensemble DA.hybrid" present
  bool hybridActive_ = false;                 ///< augmented ensemble in use (prior update)
  eckit::LocalConfiguration hybConf_;         ///< "local ensemble DA.hybrid"
  bool modulateStatic_ = false;               ///< apply vertical modulation to static members
  std::unique_ptr<VerticalLocEV_> vertlocStatic_;  ///< own vertical localization (optional)
  size_t neigStatic_ = 0;                     ///< eigenvectors used for the static members
  size_t nstatic_ = 0;                        ///< number of static members N_s
  size_t nstaticCols_ = 0;                    ///< static columns (N_s, or neig*N_s if modulated)
  double hybWeight_ = 1.0;                    ///< alpha: weight of the dynamic covariance
  double hybScaling_ = 1.0;                   ///< f_s: scaling of the static covariance
  double colScaleDyn_ = 1.0;                  ///< sqrt(alpha)
  double colScaleStatic_ = 0.0;               ///< sqrt((1-alpha) f_s (k-1)/(N_s-1))
  bool pertUpdateHybrid_ = false;             ///< members updated with the hybrid gain
  std::string staticLocMethod_;               ///< "", "Z" or "R": own obs loc. for static part
  std::unique_ptr<ObsLocalizations_> staticObsloc_;  ///< "static obs localizations"
  bool staticSubset_ = false;                 ///< staticPert_ holds staticVars_ only
  Variables staticVars_;                      ///< variables with static perturbations
  std::unique_ptr<IncrementSet_> staticPert_;  ///< static anomalies (unscaled)
  std::unique_ptr<DeparturesEnsemble_> HXs_;   ///< static anomalies in obs space (unscaled)

  // ---- scale-dependent localization (scale bands, sum form) ----
  bool sdl_ = false;                          ///< "local ensemble DA.scale dependent localization"
  bool sdlActive_ = false;                    ///< band H(x) available (prior update)
  std::string sdlMethod_ = "Z";               ///< "Z" or "R"
  std::vector<eckit::LocalConfiguration> bandConfs_;  ///< "bands" (residual not listed)
  std::vector<std::string> bandNames_;
  std::vector<std::unique_ptr<VerticalLocEV_>> bandVertloc_;  ///< null: the ensemble's
  std::vector<size_t> bandNeig_;              ///< eigenvectors of each band (<= neig_)
  std::vector<std::unique_ptr<IncrementSet_>> bandPert_;     ///< band anomalies (increment vars)
  std::vector<std::unique_ptr<DeparturesEnsemble_>> HZband_;  ///< modulated band H(x) perts.
  std::vector<std::unique_ptr<ObsLocalizations_>> bandObsloc_;  ///< per band
  std::vector<std::vector<bool>> bandUsed_;   ///< [band][obs space]: band seen by the obs space
  bool pertUpdateBands_ = false;              ///< members updated band by band ("bands")
  std::vector<eckit::LocalConfiguration> bandInfl_;  ///< posterior inflation of each band
  eckit::LocalConfiguration residInfl_;       ///< posterior inflation of the residual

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
  /// Hybrid: weights of the augmented ensemble (wa_, and Wa_ for the chosen perturbation update)
  void computeHybridWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & HZ,
                            const Eigen::MatrixXf & HXs, const Eigen::MatrixXf & YbOrig,
                            const ObsErrors_ & R);
  /// Hybrid: mean weights (Yc R^-1 Yc^T + (k-1) I)^-1 Yc R^-1 dy by Cholesky, in the smaller of
  /// ensemble space and local observation space
  Eigen::VectorXf hybridMeanWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yc,
                                    const ObsErrors_ & R) const;
  /// Hybrid: static anomalies at grid point \p i on the layout of \p bkg (incvars), modulated
  /// if "modulate static members"
  Eigen::MatrixXd staticLocal(const IncrementSet_ & bkg, const GeometryIterator_ & i,
                              size_t itime) const;
  /// Hybrid, two localizations: local update at grid point \p i
  void twoLocalizationUpdate(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert,
                             const GeometryIterator_ & i);
  /// Localization weights \p w on the observations selected by \p support (packEigen order),
  /// 0 where \p w has none; \p nmatched / \p nw: weights of \p w inside the support / in all
  Eigen::VectorXd alignLocalization(const Departures_ & w, const Departures_ & support,
                                    size_t & nmatched, size_t & nw) const;
  /// SDL: read the band members/perturbations (anomalies about the band mean)
  void readBands();
  /// SDL: observe the modulated bands of member \p iens with \p observe(dz, out) and subtract
  /// the bands from \p dx (which becomes the residual); fills HZband_
  template <typename OBSERVE>
  void observeBands(size_t iteration, size_t iens, Increment4D_ & dx,
                    const Observations_ & yref, OBSERVE observe);
  void readBandHofX(size_t iteration, const Observations_ & yref);
  /// SDL: local update at grid point \p i
  void sdlUpdate(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert,
                 const GeometryIterator_ & i);
  /// SDL: summed modulated columns at grid point \p i (model space)
  Eigen::MatrixXd sdlLocalColumns(const IncrementSet_ & bkg, const GeometryIterator_ & i,
                                  size_t itime) const;
  /// sqrt(mult) for the member update in LETKF mode (inflated prior), else 1
  double memberInflation() const {
    return letkfMode_ ? std::sqrt(this->inflopt_.getDouble("mult", 1.0)) : 1.0;
  }
  static bool localEnsConfigHasCV(const eckit::Configuration & config) {
    return config.has("local ensemble DA.cross validation");
  }
  /// "Deterministic LETKF" (LETKF mode)
  static bool isLETKF(const eckit::Configuration & config) {
    return config.getString("local ensemble DA.solver", "") == "Deterministic LETKF";
  }
  /// vertical localization: the configured one, identity in LETKF mode
  static eckit::LocalConfiguration vertLocConfig(const eckit::Configuration & config) {
    if (isLETKF(config)) {
      eckit::LocalConfiguration c;
      c.set("identity", true);
      return c;
    }
    return config.getSubConfiguration("local ensemble DA.vertical localization");
  }
  const VerticalLocEV_ & bandVertLoc(size_t b) const {
    return bandVertloc_[b] ? *bandVertloc_[b] : vertloc_;
  }
  /// Hybrid: vertical localization used to modulate the static members
  const VerticalLocEV_ & staticVertLoc() const {return vertlocStatic_ ? *vertlocStatic_ : vertloc_;}
  /// Hybrid: static anomaly \p js on the increment variables (zero where no static field)
  void staticIncrement(size_t js, Increment4D_ & dx) const;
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
    vertloc_(vertLocConfig(config), xbmean[0], incvars),
    neig_(vertloc_.neig()),
    nanal_(neig_ * nens_),
    fortranETKF_(config.getBool("local ensemble DA.fortran ETKF", !isLETKF(config))),
    useSVD_(this->svdRequested(config)) {
  Log::trace() << "DeterministicGETKF<MODEL, OBS>::create starting" << std::endl;
  letkfMode_ = isLETKF(config);
  if (letkfMode_) {
    Log::info() << "DeterministicGETKF: LETKF mode (no vertical modulation; vertical "
                << "localization through the obs localizations)" << std::endl;
    if (fortranETKF_) {
      throw eckit::BadValue("LETKF with hybrid or scale dependent localization needs "
                            "`fortran ETKF: false`", Here());
    }
    if (localEnsConfigHasCV(config)) {
      throw eckit::NotImplemented("LETKF mode (hybrid / scale dependent localization) with "
                                  "cross validation", Here());
    }
  }
  // Modulated and static H(x) are written to the obs spaces only for a later solver job
  // ("read HX from disk"); in a one-step run they can be skipped to save I/O and memory.
  saveModulatedHofX_ = config.getBool("driver.save modulated hofx", true);
  saveStaticHofX_ = config.getBool("driver.save static hofx", true);
  if (config.getBool("driver.run as observer only", false) &&
      !(saveModulatedHofX_ && saveStaticHofX_)) {
    throw eckit::BadValue("driver.run as observer only needs `save modulated hofx` and `save "
                          "static hofx` (the solver job reads them back)", Here());
  }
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
  // weight >= 1: the static part is switched off entirely (no static files read, no static
  // H(x), no augmented solve) and the plain GETKF is run; "keep static part at weight 1: true"
  // runs the hybrid code path at weight 1 anyway (tests). weight <= 0 is an error.
  bool hybridOff = false;
  if (localEnsConfig.has("hybrid")) {
    const eckit::LocalConfiguration hc = localEnsConfig.getSubConfiguration("hybrid");
    const double w = hc.getDouble("weight", 0.5);
    if (!(w > 0.0)) {
      throw eckit::BadValue("local ensemble DA.hybrid.weight must be > 0 (weight of the ensemble "
                            "covariance; 0 would discard the ensemble)", Here());
    }
    hybridOff = w >= 1.0 && !hc.getBool("keep static part at weight 1", false);
    if (hybridOff) {
      Log::info() << "DeterministicGETKF hybrid: weight = " << w << " >= 1, static part "
                  << "switched off; running the plain GETKF" << std::endl;
    }
  }
  if (localEnsConfig.has("hybrid") && !hybridOff) {
    hybrid_ = true;
    hybConf_ = localEnsConfig.getSubConfiguration("hybrid");
    modulateStatic_ = hybConf_.getBool("modulate static members", false);
    // optional vertical localization for the static members (e.g. broader and with fewer
    // eigenvectors than the ensemble's); implies modulation of the static members
    if (hybConf_.has("static vertical localization")) {
      modulateStatic_ = true;
      vertlocStatic_ = std::make_unique<VerticalLocEV_>(
          hybConf_.getSubConfiguration("static vertical localization"), xbmean[0], incvars);
    }
    if (letkfMode_ && modulateStatic_) {
      throw eckit::BadValue("LETKF hybrid: no `modulate static members` / `static vertical "
                            "localization` (vertical localization is in the obs localizations; "
                            "use `static obs localizations` for the static part)", Here());
    }
    neigStatic_ = vertlocStatic_ ? vertlocStatic_->neig() : neig_;
    if (modulateStatic_) {
      Log::info() << "DeterministicGETKF hybrid: static members modulated with " << neigStatic_
                  << " vertical eigenvectors ("
                  << (vertlocStatic_ ? "static vertical localization" : "ensemble's") << ")"
                  << std::endl;
    }
    hybWeight_ = std::min(1.0, hybConf_.getDouble("weight", 0.5));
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
    if (xbmean.times().size() != 1) {
      throw eckit::NotImplemented("local ensemble DA.hybrid is for 3D (one valid time) only",
                                  Here());
    }
    const std::string pupd = hybConf_.getString("perturbation update", "ensemble");
    if (pupd != "ensemble" && pupd != "hybrid") {
      throw eckit::BadValue("local ensemble DA.hybrid.perturbation update must be `ensemble` or "
                            "`hybrid`", Here());
    }
    pertUpdateHybrid_ = (pupd == "hybrid");
    // Separate observation localization for the static part ("static obs localizations" in
    // each observer; default: the same as "obs localizations"):
    //  Z: attenuation of the obs-space perturbations by each part's weights (Kotsuki et al.
    //     2022), R unlocalized;
    //  R: R-localization with the static weights, ensemble obs-space perturbations further
    //     attenuated by sqrt(f_ens / f_static) (static localization must be the broader one).
    staticLocMethod_ = hybConf_.getString("static localization method", "");
    if (!staticLocMethod_.empty() && staticLocMethod_ != "Z" && staticLocMethod_ != "R") {
      throw eckit::BadValue("local ensemble DA.hybrid.static localization method must be Z or R",
                            Here());
    }
  }
  if (localEnsConfig.has("scale dependent localization")) {
    const eckit::LocalConfiguration sc = localEnsConfig.getSubConfiguration(
                                           "scale dependent localization");
    if (hybrid_) {
      throw eckit::NotImplemented("scale dependent localization together with hybrid", Here());
    }
    if (fortranETKF_) {
      throw eckit::BadValue("scale dependent localization requires `fortran ETKF: false`", Here());
    }
    if (this->doCrossValidation) {
      throw eckit::NotImplemented("scale dependent localization with cross validation", Here());
    }
    if (this->useNergerRegulation()) {
      throw eckit::NotImplemented("scale dependent localization with Nerger regulation", Here());
    }
    if (xbmean.times().size() != 1) {
      throw eckit::NotImplemented("scale dependent localization is for 3D (one valid time) only",
                                  Here());
    }
    sdlMethod_ = sc.getString("localization method", "Z");
    if (sdlMethod_ != "Z" && sdlMethod_ != "R") {
      throw eckit::BadValue("scale dependent localization.localization method must be Z or R",
                            Here());
    }
    bandConfs_ = sc.getSubConfigurations("bands");
    if (bandConfs_.empty()) {
      throw eckit::BadValue("scale dependent localization needs at least one entry in `bands` "
                            "(the residual, smallest scales, is not listed)", Here());
    }
    for (const eckit::LocalConfiguration & bc : bandConfs_) {
      const std::string name = bc.getString("name");
      if (name == "residual" ||
          std::find(bandNames_.begin(), bandNames_.end(), name) != bandNames_.end()) {
        throw eckit::BadValue("scale dependent localization: band name `" + name +
                              "` is reserved or repeated", Here());
      }
      if (bc.has("members") == bc.has("perturbations")) {
        throw eckit::BadValue("scale dependent localization: band `" + name + "` needs exactly "
                              "one of `members` (filtered states) or `perturbations`", Here());
      }
      bandNames_.push_back(name);
      if (letkfMode_ && bc.has("vertical localization")) {
        throw eckit::BadValue("LETKF scale dependent localization: band `" + name + "` cannot "
                              "have a `vertical localization`; put a vertical localization in its "
                              "`band obs localizations`", Here());
      }
      if (bc.has("vertical localization")) {
        bandVertloc_.push_back(std::make_unique<VerticalLocEV_>(
            bc.getSubConfiguration("vertical localization"), xbmean[0], incvars));
      } else {
        bandVertloc_.push_back(nullptr);
      }
      bandNeig_.push_back(bandVertloc_.back() ? bandVertloc_.back()->neig() : neig_);
      if (bandNeig_.back() > neig_) {
        throw eckit::BadValue("scale dependent localization: band `" + name + "` has " +
                              std::to_string(bandNeig_.back()) + " vertical eigenvectors, more "
                              "than the residual's " + std::to_string(neig_) + " (the columns "
                              "are paired by eigenvector; give the band a broader vertical "
                              "localization or keep more eigenvectors for the residual)", Here());
      }
      Log::info() << "DeterministicGETKF scale dependent localization: band " << name << ", "
                  << bandNeig_.back() << " vertical eigenvectors ("
                  << (bandVertloc_.back() ? "own" : "ensemble's") << " vertical localization)"
                  << std::endl;
    }
    // Perturbation update: "full" (default) Xa = Xb + Xc Wa, then the posterior inflation of
    // "local ensemble DA.inflation"; "bands": Xa_g = X_g + Z_g Wa for every band g (residual
    // included), each with its own posterior inflation (band "inflation", "residual inflation";
    // default the global rtps/rtpp), then Xa = sum_g Xa_g. Without inflation both are identical
    // (the update is linear in the bands); RTPS per band is not.
    const std::string pupd = sc.getString("perturbation update", "full");
    if (pupd != "full" && pupd != "bands") {
      throw eckit::BadValue("scale dependent localization.perturbation update must be full or "
                            "bands", Here());
    }
    pertUpdateBands_ = (pupd == "bands");
    auto posteriorOnly = [this](const eckit::LocalConfiguration & c) {
      eckit::LocalConfiguration out;
      out.set("rtps", c.getDouble("rtps", this->inflopt_.getDouble("rtps", 0.0)));
      out.set("rtpp", c.getDouble("rtpp", this->inflopt_.getDouble("rtpp", 0.0)));
      if (c.has("mult")) {
        throw eckit::BadValue("scale dependent localization: per-band inflation takes rtps and "
                              "rtpp only (mult is global, local ensemble DA.inflation.mult)",
                              Here());
      }
      return out;
    };
    for (size_t b = 0; b < bandConfs_.size(); ++b) {
      bandInfl_.push_back(posteriorOnly(bandConfs_[b].getSubConfiguration("inflation")));
      if (pertUpdateBands_) {
        Log::info() << "DeterministicGETKF scale dependent localization: band " << bandNames_[b]
                    << " posterior inflation rtps = " << bandInfl_[b].getDouble("rtps")
                    << ", rtpp = " << bandInfl_[b].getDouble("rtpp") << std::endl;
      }
    }
    residInfl_ = posteriorOnly(sc.getSubConfiguration("residual inflation"));
    if (pertUpdateBands_) {
      Log::info() << "DeterministicGETKF scale dependent localization: members updated band by "
                  << "band; residual posterior inflation rtps = " << residInfl_.getDouble("rtps")
                  << ", rtpp = " << residInfl_.getDouble("rtpp") << std::endl;
    } else if (sc.has("residual inflation")) {
      throw eckit::BadValue("scale dependent localization: `residual inflation` needs "
                            "`perturbation update: bands`", Here());
    }
    for (const eckit::LocalConfiguration & bc : bandConfs_) {
      if (!pertUpdateBands_ && bc.has("inflation")) {
        throw eckit::BadValue("scale dependent localization: band `inflation` needs "
                              "`perturbation update: bands`", Here());
      }
    }
    Log::info() << "DeterministicGETKF scale dependent localization: residual band, " << neig_
                << " vertical eigenvectors; method " << sdlMethod_ << "; " << nanal_
                << " summed columns" << std::endl;
    sdl_ = true;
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
    staticVars_ = svars;
    if (svars == this->incvars_ || !modulateStatic_) {
      // stored on the static variables only; the other increment variables are zero and are
      // filled in locally (staticLocal, staticIncrement), which saves memory for a subset
      staticSubset_ = !(svars == this->incvars_);
      staticPert_ = std::make_unique<IncrementSet_>(pin);
      if (staticSubset_) {
        Log::info() << "DeterministicGETKF hybrid: static perturbations for " << svars
                    << ", zero for the other increment variables" << std::endl;
      }
    } else {
      // modulated static members need the full increment layout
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
    staticVars_ = this->incvars_;
    staticSubset_ = false;
    const StateSet_ xsmean = xs.ens_mean();
    std::vector<int> members(nstatic_);
    std::iota(members.begin(), members.end(), 0);
    staticPert_ = std::make_unique<IncrementSet_>(xs, xsmean, this->incvars_, members);
  }
  if (nstatic_ < 2) {
    throw eckit::BadValue("local ensemble DA.hybrid needs at least 2 static members", Here());
  }
  nstaticCols_ = modulateStatic_ ? neigStatic_ * nstatic_ : nstatic_;
  Log::info() << "DeterministicGETKF hybrid: " << nstatic_ << " static members, "
              << nstaticCols_ << " static columns" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::staticIncrement(size_t js, Increment4D_ & dx) const {
  for (size_t it = 0; it < staticPert_->time_size(); ++it) {
    if (staticSubset_) {
      dx[it].zero();
      copyVariables((*staticPert_)(it, js), dx[it], staticVars_);
    } else {
      dx[it] = (*staticPert_)(it, js);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd DeterministicGETKF<MODEL, OBS>::staticLocal(const IncrementSet_ & bkg,
                                                            const GeometryIterator_ & i,
                                                            size_t itime) const {
  if (modulateStatic_) return staticVertLoc().modulateIncrement(*staticPert_, i, itime);
  Eigen::MatrixXd Xs;
  if (!staticSubset_) {
    staticPert_->packEigen(Xs, i, itime);
    return Xs;
  }
  // place the static variables at their positions in the increment-variable column
  const LocalIncrement full = bkg(itime, 0).getLocal(i);
  const Variables & fvars = full.getVars();
  const std::vector<int> & flens = full.getVarLens();
  std::vector<size_t> foff(fvars.size(), 0);
  for (size_t jv = 1; jv < fvars.size(); ++jv) foff[jv] = foff[jv - 1] + flens[jv - 1];
  Xs = Eigen::MatrixXd::Zero(full.getVals().size(), nstatic_);
  for (size_t js = 0; js < nstatic_; ++js) {
    const LocalIncrement loc = (*staticPert_)(itime, js).getLocal(i);
    const Variables & svars = loc.getVars();
    const std::vector<int> & slens = loc.getVarLens();
    const std::vector<double> & vals = loc.getVals();
    size_t soff = 0;
    for (size_t jv = 0; jv < svars.size(); ++jv) {
      const size_t kv = fvars.find(svars[jv].name());
      ASSERT(slens[jv] == flens[kv]);
      for (int jl = 0; jl < slens[jv]; ++jl) Xs(foff[kv] + jl, js) = vals[soff + jl];
      soff += slens[jv];
    }
  }
  return Xs;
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
  std::vector<int> evMembers(neigStatic_);
  std::iota(evMembers.begin(), evMembers.end(), 0);
  IncrementSet_ Ztmp(geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
  Departures_ tmpDep(this->obspaces_);
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    Log::info() << " DeterministicGETKF::computeHofX starting static member " << js+1
                << std::endl;
    Increment4D_ dx(geometry_, this->incvars_, times);
    staticIncrement(js, dx);
    const size_t ncol = modulateStatic_ ? neigStatic_ : 1;
    if (modulateStatic_) staticVertLoc().modulateIncrement(dx, Ztmp);
    for (size_t ieig = 0; ieig < ncol; ++ieig) {
      if (modulateStatic_) {
        for (size_t it = 0; it < times.size(); ++it) dx[it] = Ztmp(it, ieig);
      }
      observe(dx, tmpDep);          // H perturbation of the (unscaled) static anomaly
      this->updateAssimilatedMask(tmpDep);
      HXs_->setData(ii, tmpDep);
      if (saveStaticHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxs" + std::to_string(iteration) + "_" + std::to_string(ieig+1) + "_" +
                    std::to_string(js+1));
      }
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
  const size_t ncol = modulateStatic_ ? neigStatic_ : 1;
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
void DeterministicGETKF<MODEL, OBS>::readBands() {
  util::Timer timer(classname(), "readBands");
  bandPert_.clear();
  std::vector<int> members(nens_);
  std::iota(members.begin(), members.end(), 0);
  for (size_t b = 0; b < bandConfs_.size(); ++b) {
    const eckit::LocalConfiguration & bc = bandConfs_[b];
    // band variables (default: all increment variables); the others are zero in the band, i.e.
    // entirely in the residual (e.g. hydrometeors, reflectivity)
    const Variables bvars = bc.has("variables") ? Variables(bc, "variables") : this->incvars_;
    for (const std::string & var : bvars.variables()) {
      if (!this->incvars_.has(var)) {
        throw eckit::BadValue("scale dependent localization: band variable " + var +
                              " is not an increment variable", Here());
      }
    }
    std::unique_ptr<IncrementSet_> pin;
    if (bc.has("members")) {
      // filtered full states, member j matching background member j; anomalies about their mean
      const StateSet_ xs(geometry_, bc.getSubConfiguration("members"));
      if (xs.times() != this->xbmean_.times()) {
        throw eckit::BadValue("scale dependent localization: band " + bandNames_[b] +
                              " members must have the background valid time", Here());
      }
      if (xs.ens_size() != nens_) {
        throw eckit::BadValue("scale dependent localization: band " + bandNames_[b] + " has " +
                              std::to_string(xs.ens_size()) + " members, the ensemble " +
                              std::to_string(nens_), Here());
      }
      const StateSet_ xsmean = xs.ens_mean();
      pin = std::make_unique<IncrementSet_>(xs, xsmean, bvars, members);
    } else {
      // filtered perturbation files (read without the model-to-analysis conversion)
      pin = std::make_unique<IncrementSet_>(geometry_, bvars, this->xbmean_.times(),
                                            bc.getSubConfiguration("perturbations"));
      if (pin->ens_size() != nens_) {
        throw eckit::BadValue("scale dependent localization: band " + bandNames_[b] + " has " +
                              std::to_string(pin->ens_size()) + " perturbations, the ensemble " +
                              std::to_string(nens_), Here());
      }
      if (bc.getBool("remove perturbation mean", true) && nens_ > 1) {
        const IncrementSet_ pmean = pin->ens_mean();
        for (size_t j = 0; j < nens_; ++j) {
          for (size_t it = 0; it < pin->time_size(); ++it) (*pin)(it, j) -= pmean(it, 0);
        }
      }
    }
    // full increment layout (needed for the modulation and the residual)
    auto full = std::make_unique<IncrementSet_>(geometry_, this->incvars_, this->xbmean_.times(),
                                                this->xbmean_.commTime(), members);
    full->zero();
    for (size_t j = 0; j < nens_; ++j) {
      for (size_t it = 0; it < pin->time_size(); ++it) {
        copyVariables((*pin)(it, j), (*full)(it, j), bvars);
      }
    }
    bandPert_.push_back(std::move(full));
    Log::info() << "DeterministicGETKF scale dependent localization: band " << bandNames_[b]
                << " read for " << bvars << std::endl;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERVE>
void DeterministicGETKF<MODEL, OBS>::observeBands(size_t iteration, size_t iens,
                                                  Increment4D_ & dx, const Observations_ & yref,
                                                  OBSERVE observe) {
  const std::vector<util::DateTime> times = this->xbmean_.times();
  Departures_ tmpDep(this->obspaces_);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    Increment4D_ db(geometry_, this->incvars_, times);
    for (size_t it = 0; it < times.size(); ++it) db[it] = (*bandPert_[b])(it, iens);
    std::vector<int> evMembers(bandNeig_[b]);
    std::iota(evMembers.begin(), evMembers.end(), 0);
    IncrementSet_ Zb(geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
    bandVertLoc(b).modulateIncrement(db, Zb);
    for (size_t ieig = 0; ieig < bandNeig_[b]; ++ieig) {
      Increment4D_ z(geometry_, this->incvars_, times);
      for (size_t it = 0; it < times.size(); ++it) z[it] = Zb(it, ieig);
      observe(z, tmpDep);
      this->updateAssimilatedMask(tmpDep);
      HZband_[b]->setData(iens * bandNeig_[b] + ieig, tmpDep);
      if (saveModulatedHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxmb" + std::to_string(iteration) + "_" + std::to_string(b+1) + "_" +
                    std::to_string(ieig+1) + "_" + std::to_string(iens+1));
      }
    }
    // the residual (smallest scales) is what the bands leave
    for (size_t it = 0; it < times.size(); ++it) dx[it] -= db[it];
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::readBandHofX(size_t iteration, const Observations_ & yref) {
  util::Timer timer(classname(), "readBandHofX");
  Observations_ ytmp(yref);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < bandNeig_[b]; ++ieig) {
        ytmp.read("hofxmb" + std::to_string(iteration) + "_" + std::to_string(b+1) + "_" +
                  std::to_string(ieig+1) + "_" + std::to_string(iens+1));
        Departures_ tmpDep = ytmp - yref;
        this->updateAssimilatedMask(tmpDep);
        HZband_[b]->setData(iens * bandNeig_[b] + ieig, tmpDep);
      }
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
  // Variances of H(x) for both parts on the same basis. "update" (default): the columns the
  // update uses, i.e. the vertically modulated ensemble HZb (and the static columns, modulated
  // if the static part is), so the estimates match the covariance actually applied, including
  // the effect of the vertical localization on each obs; "members": raw member perturbations
  // Yb for the ensemble (the static part still from its columns as used).
  const std::string vbasis = hybConf_.getString("estimation variances", "update");
  if (vbasis != "update" && vbasis != "members") {
    throw eckit::BadValue("local ensemble DA.hybrid.estimation variances must be update or "
                          "members", Here());
  }
  Departures_ se2(this->obspaces_);                 // dynamic ensemble variance of H(x)
  se2.zero();
  if (vbasis == "update") {
    for (size_t ii = 0; ii < nanal_; ++ii) {
      Departures_ tmp = HZb_->getData(ii);
      tmp *= HZb_->getData(ii);
      se2 += tmp;
    }
  } else {
    for (size_t iens = 0; iens < nens_; ++iens) {
      Departures_ tmp = this->Yb_->getData(iens);
      tmp *= this->Yb_->getData(iens);
      se2 += tmp;
    }
  }
  // as used in the update: prior multiplicative inflation applies to the dynamic part only
  se2 *= this->inflopt_.getDouble("mult", 1.0) / (nens_ - 1.0);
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
  // the same quantities normalised by the obs error variance (dimensionless, so that obs of
  // different units, e.g. surface pressure in Pa and winds in m/s, count alike)
  Departures_ rinv(so2);
  rinv.invert();
  Departures_ nobs(so2);   // 1 for every valid observation
  nobs *= rinv;
  Departures_ d2n(d2);
  d2n *= rinv;
  Departures_ sen(se2);
  sen *= rinv;
  Departures_ ssn(ss2);
  ssn *= rinv;
  // Obs spaces used for the estimates.
  //  f_s: "scaling obs spaces", else those with static variance (radar reflectivity has none when
  //       its static perturbations are zero, and would make f_s blow up);
  //  alpha: "weight obs spaces", else all (radar then pulls alpha towards the ensemble, which is
  //       the only covariance that can explain its innovations).
  // "estimation obs spaces" (older option) sets both.
  const std::vector<std::string> none;
  const std::vector<std::string> estNames = hybConf_.getStringVector("estimation obs spaces", none);
  const std::vector<std::string> fsNames = hybConf_.getStringVector("scaling obs spaces", estNames);
  const std::vector<std::string> alNames = hybConf_.getStringVector("weight obs spaces", estNames);
  auto listed = [](const std::vector<std::string> & names, const std::string & name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  std::vector<bool> useFs(this->obspaces_.size(), true);
  std::vector<bool> useAl(this->obspaces_.size(), true);
  for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
    const std::string name = this->obspaces_[jj].obsname();
    // global sums, same on all tasks
    const double nj = nobs[jj].dot_product_with(ones[jj]);
    const double ssj = ss2[jj].dot_product_with(ones[jj]);
    useFs[jj] = fsNames.empty() ? (ssj > 0.0) : listed(fsNames, name);
    useAl[jj] = alNames.empty() ? true : listed(alNames, name);
    // per-observation means in units of R: consistency needs d2/R ~ 1 + HPH'/R
    const double nn = std::max(nj, 1.0);
    Log::info() << "DeterministicGETKF hybrid: obs space " << name << " n = " << nj
                << ", mean d2/R = " << d2n[jj].dot_product_with(ones[jj]) / nn
                << ", mean HPeH'/R = " << sen[jj].dot_product_with(ones[jj]) / nn
                << ", mean HBsH'/R = " << ssn[jj].dot_product_with(ones[jj]) / nn
                << (useFs[jj] ? ", used" : ", not used") << " for f_s"
                << (useAl[jj] ? ", used" : ", not used") << " for alpha" << std::endl;
  }
  auto dsum = [&](const std::vector<bool> & use, const Departures_ & aa,
                  const Departures_ & bb) {
    double sum = 0.0;
    for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
      if (use[jj]) sum += aa[jj].dot_product_with(bb[jj]);
    }
    return sum;
  };
  // normalised sums (each observation counts in units of its own error variance)
  const double sumd2 = dsum(useFs, d2n, ones);
  const double sumso2 = dsum(useFs, nobs, ones);
  const double sumss2 = dsum(useFs, ssn, ones);
  const double sumse2 = dsum(useAl, sen, ones);

  // f_s: scaling of the static covariance. "scaling" > 0: that value; < 0: estimated so that
  // the static covariance alone matches the innovation variance (DART hyb_scaling < 0),
  //   f_s = sum(d2/R - 1) / sum(HBsH'/R).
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
  // lower bound of alpha (prior from the weight file and the adaptive estimate), so that the
  // ensemble covariance is never discarded
  const double wmin = hybConf_.getDouble("minimum weight", 0.1);
  if (!(wmin > 0.0 && wmin < 1.0)) {
    throw eckit::BadValue("local ensemble DA.hybrid.minimum weight must be in (0, 1)", Here());
  }
  if (hybConf_.getDouble("weight", 0.5) < wmin) {
    throw eckit::BadValue("local ensemble DA.hybrid.weight is below `minimum weight`", Here());
  }
  if (prior < wmin) {
    Log::info() << "DeterministicGETKF hybrid: weight " << prior << " from " << wfile
                << " raised to the minimum weight " << wmin << std::endl;
  }
  hybWeight_ = std::min(1.0, std::max(wmin, prior));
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
      return -0.5 * dsum(useAl, dl, u) - (al - prior) / v;
    };
    if (score(wmin) <= 0.0) {
      hybWeight_ = wmin;
    } else if (score(1.0) >= 0.0) {
      hybWeight_ = 1.0;
    } else {
      double lo = wmin, hi = 1.0;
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

  // dynamic columns carry the prior multiplicative inflation (applied to P_e only)
  colScaleDyn_ = std::sqrt(hybWeight_ * this->inflopt_.getDouble("mult", 1.0));
  colScaleStatic_ = std::sqrt((1.0 - hybWeight_) * hybScaling_ * (nens_ - 1.0) /
                              (nstatic_ - 1.0));
  Log::info() << "DeterministicGETKF hybrid (f_s obs spaces, in units of R): sum d2/R = "
              << sumd2 << ", n = " << sumso2 << ", sum HBsH'/R = " << sumss2
              << "; (alpha obs spaces) sum HPeH'/R = " << sumse2 << std::endl;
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
  // The augmented H(Z) = [sqrt(alpha infl) H(Z_e), sqrt((1-alpha) f_s (k-1)/(N_s-1)) H(X_s)] is
  // formed locally at each grid point (no global copy of the obs-space ensemble).
  wa_.resize(nanal_ + nstaticCols_);
  Wa_.resize(pertUpdateHybrid_ ? nanal_ + nstaticCols_ : nanal_, nens_);
  Log::info() << "DeterministicGETKF hybrid: members updated with the "
              << (pertUpdateHybrid_ ? "hybrid" : "ensemble-only") << " gain" << std::endl;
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

  // scale-dependent localization: bands for the prior update only (the posterior observer
  // runs on the analysis ensemble, for which the band files do not apply)
  const bool sdlNow = sdl_ && iteration == 0;
  // LETKF mode without bands: the unmodulated columns are the members, H(Z) = Yb (no extra H(x))
  const bool membersAsColumns = letkfMode_ && !sdlNow;
  if (sdlNow) {
    readBands();
    HZband_.clear();
    for (size_t b = 0; b < bandPert_.size(); ++b) {
      HZband_.push_back(std::make_unique<DeparturesEnsemble_>(this->obspaces_,
                                                             bandNeig_[b] * nens_));
    }
    Log::info() << "DeterministicGETKF scale dependent localization: hofxm<iter>_* hold the "
                << "residual band, hofxmb<iter>_<band>_* the bands" << std::endl;
  }

  if (readFromFile) {
    // compute/read H(x) for the original ensemble members
    // also computes omb_
    yb_mean = LocalEnsembleSolver<MODEL, OBS>::computeHofX(ens_xx, iteration, readFromFile);

    // initialize HZb_
    HZb_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nanal_);

    // reference for the modulated perturbations: H(xbmean) when the ensemble is recentred on a
    // control member (xbmean + Z_k(x_i - xbmean) are centred on xbmean), else mean H(x)
    Observations_ yref(yb_mean);
    if (this->useControl() || sdlNow) yref.read("hofx_y_mean_xb" + std::to_string(iteration));

    // read modulated ensemble
    Observations_ ytmp(yb_mean);
    size_t ii = 0;
    for (size_t iens = 0; membersAsColumns && iens < nens_; ++iens) {
      HZb_->setData(iens, this->Yb_->getData(iens));
    }
    for (size_t iens = 0; !membersAsColumns && iens < nens_; ++iens) {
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
    if (sdlNow) readBandHofX(iteration, yref);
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

        // scale bands (dx becomes the residual)
        if (sdlNow) {
          observeBands(iteration, iens, dx, yb_mean,
                       [&](const Increment4D_ & dz, Departures_ & out) {
                         out.zero();
                         this->applyLinearToPerturbations(dz, flength, default_tstep,
                                                          obsauxinc, moderrinc, posttl,
                                                          posttrajtl, out);
                       });
        }
        if (membersAsColumns) {
          HZb_->setData(iens, tmpDeps);
          ii = ii + 1;
          continue;
        }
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
          if (saveModulatedHofX_) {
            Observations_ tmpObs(yb_mean);
            tmpObs += HZb_->getData(ii);
            tmpObs.save("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                          "_"+std::to_string(iens+1));
          }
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
      if (this->useControl() || sdlNow) yref.read("hofx_y_mean_xb" + std::to_string(iteration));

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
        if (membersAsColumns) {
          HZb_->setData(iens, this->Yb_->getData(iens));
          ii = ii + 1;
          continue;
        }
        Log::info() << " DeterministicGETKF::computeHofX starting ensemble member "
                    << iens+1 << std::endl;
        util::printRunStats("DeterministicGETKF calculate hofx");
        for (size_t it = 0; it < times.size(); ++it) {
          dx(it, 0).diff(ens_xx(it, iens), this->xbmean_[it]);
        }
        // scale bands, H(xbmean + E_k o x_b) - H(xbmean); dx becomes the residual
        if (sdlNow) {
          observeBands(iteration, iens, dx, yref,
                       [&](const Increment4D_ & dz, Departures_ & out) {
                         StateSet_ tmpState = this->xbmean_;
                         for (size_t it = 0; it < times.size(); ++it) tmpState[it] += dz[it];
                         Observations_ tmpObs(this->obspaces_);
                         this->computeHofX4D(config, tmpState, tmpObs, flength, default_tstep,
                                             obsaux, moderr, Rmat, qcflags);
                         out = tmpObs - yref;
                       });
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
          if (saveModulatedHofX_) {
            tmpObs.save("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                          "_"+std::to_string(iens+1));
          }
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
  if (sdlNow) {
    for (size_t b = 0; b < HZband_.size(); ++b) {
      for (size_t jc = 0; jc < HZband_[b]->size(); ++jc) {
        tmpDeps = HZband_[b]->getData(jc);
        this->applyAssimilatedMask(tmpDeps);
        HZband_[b]->setData(jc, tmpDeps);
      }
    }
    sdlActive_ = true;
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

  if (letkfMode_) {
    // LETKF mode, static part off: the LETKF itself (Hunt et al. 2007)
    oops::detLETKF_computeWeights(dy.cast<float>(), YbOrig, R, (nens_ - 1) / infl, useSVD_,
                                  wa_, Wa_);
    return;
  }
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
Eigen::VectorXf DeterministicGETKF<MODEL, OBS>::hybridMeanWeights(const Eigen::VectorXd & dy,
                                                                  const Eigen::MatrixXf & Yc,
                                                                  const ObsErrors_ & R) const {
  // Yc: (ncols, nobs), R^-1 = diag(r). wa = (Yc R^-1 Yc^T + (k-1) I)^-1 Yc R^-1 dy
  //                                       = Yc (Yc^T Yc + (k-1) R)^-1 dy   (push-through)
  const Eigen::MatrixXd Y = Yc.cast<double>();
  const Eigen::VectorXd r = R.local_invVarR();
  const double c = nens_ - 1.0;
  Eigen::VectorXd w;
  if (Y.rows() <= Y.cols() || !(r.array() > 0.0).all()) {
    Eigen::MatrixXd A = Y * r.asDiagonal() * Y.transpose();
    A.diagonal().array() += c;
    const Eigen::VectorXd rhs = Y * r.cwiseProduct(dy);
    const Eigen::LLT<Eigen::MatrixXd> llt(A);
    w = (llt.info() == Eigen::Success) ? Eigen::VectorXd(llt.solve(rhs))
                                       : Eigen::VectorXd(A.ldlt().solve(rhs));
  } else {
    Eigen::MatrixXd B = Y.transpose() * Y;
    B.diagonal() += c * r.cwiseInverse();
    const Eigen::LLT<Eigen::MatrixXd> llt(B);
    const Eigen::VectorXd z = (llt.info() == Eigen::Success) ? Eigen::VectorXd(llt.solve(dy))
                                                            : Eigen::VectorXd(B.ldlt().solve(dy));
    w = Y * z;
  }
  return w.cast<float>();
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::computeHybridWeights(const Eigen::VectorXd & dy,
                                                          const Eigen::MatrixXf & HZ,
                                                          const Eigen::MatrixXf & HXs,
                                                          const Eigen::MatrixXf & YbOrig,
                                                          const ObsErrors_ & R) {
  util::Timer timer(classname(), "computeHybridWeights");
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << static_cast<float>(colScaleDyn_) * HZ, static_cast<float>(colScaleStatic_) * HXs;
  if (pertUpdateHybrid_) {
    // hybrid reduced gain for the members (Lei, Wang and Tan 2021): the members are the
    // inflated prior perturbations sqrt(m) X_b, updated with the reduced gain of P_hyb; m is
    // already in the dynamic columns of Yc
    const float sm = std::sqrt(this->inflopt_.getFloat("mult", 1.0));
    oops::detGETKF_computeWeights(dy.cast<float>(), Yc, sm * YbOrig, R, 1.0f, useSVD_,
                                  wa_, Wa_);
  } else {
    // mean: hybrid gain (Cholesky, no eigendecomposition of the augmented matrix);
    // members: the standard GETKF perturbation update with the dynamic ensemble only
    wa_ = hybridMeanWeights(dy, Yc, R);
    Eigen::VectorXf waDyn;
    const float infl = this->inflopt_.getFloat("mult", 1.0);
    if (letkfMode_) {
      // gain form on the inflated prior (= LETKF transform of the members)
      const float sm = static_cast<float>(memberInflation());
      oops::detGETKF_computeWeights(dy.cast<float>(), sm * HZ, sm * YbOrig, R, 1.0f, useSVD_,
                                    waDyn, Wa_);
    } else {
      oops::detGETKF_computeWeights(dy.cast<float>(), HZ, YbOrig, R, infl, useSVD_, waDyn, Wa_);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::applyWeights(const IncrementSet_ & bkg_pert,
                                                  IncrementSet_ & ana_pert,
                                                  const GeometryIterator_ & i) {
  util::Timer timer(classname(), "applyWeights");

  if (hybridActive_) {
    // Xc = [sqrt(alpha infl) Z_e, sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s] at this grid point;
    // mean xa = Xc wa; members Xb + Xc Wa ("hybrid") or Xb + Z_e Wa ("ensemble")
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xb;
      bkg_pert.packEigen(Xb, i, itime);
      const Eigen::MatrixXd Xdyn = vertloc_.modulateIncrement(bkg_pert, i, itime);
      const Eigen::MatrixXd Xs = staticLocal(bkg_pert, i, itime);
      ASSERT(Xs.rows() == Xdyn.rows());
      ASSERT(static_cast<size_t>(Xdyn.cols() + Xs.cols()) == nanal_ + nstaticCols_);
      Eigen::MatrixXd Xc(Xdyn.rows(), Xdyn.cols() + Xs.cols());
      Xc << colScaleDyn_ * Xdyn, colScaleStatic_ * Xs;
      const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xc, wa_.cast<double>());
      Eigen::MatrixXd Xa = pertUpdateHybrid_
        ? oops::GETKF_updateEnsemblePerturbation(
              std::sqrt(this->inflopt_.getDouble("mult", 1.0)) * Xb, Xc * Wa_.cast<double>())
        : oops::GETKF_updateEnsemblePerturbation(memberInflation() * Xb,
                                                 memberInflation() * Xdyn * Wa_.cast<double>());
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
                                    letkfMode_ ? nullptr : &(vertloc_));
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
  if (hybridActive_) {
    const Eigen::MatrixXf local_HXs_mat_f = HXs_->packEigen(locvector);
    this->computeHybridWeights(local_omb_vec, local_HZ_mat_f, local_HXs_mat_f, local_Yb_mat_f,
                               R);
  } else {
    this->computeWeights(local_omb_vec, local_HZ_mat_f, local_Yb_mat_f, R);
  }
  this->applyWeights(bkg_pert, ana_pert, i);
}


// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::VectorXd DeterministicGETKF<MODEL, OBS>::alignLocalization(const Departures_ & w,
                                                                  const Departures_ & support,
                                                                  size_t & nmatched,
                                                                  size_t & nw) const {
  const std::vector<std::vector<size_t>> idxS = support.maskAndSerialIndices(support);
  const std::vector<std::vector<size_t>> idxW = w.maskAndSerialIndices(w);
  const Eigen::VectorXd vw = w.packEigen(w);
  size_t ntot = 0;
  for (const auto & v : idxS) ntot += v.size();
  Eigen::VectorXd out = Eigen::VectorXd::Zero(ntot);
  nmatched = 0;
  nw = vw.size();
  size_t io = 0, offW = 0;
  for (size_t jj = 0; jj < idxS.size(); ++jj) {
    const std::vector<size_t> & is = idxS[jj];
    const std::vector<size_t> & iw = idxW[jj];
    size_t b = 0;
    for (size_t a = 0; a < is.size(); ++a, ++io) {
      while (b < iw.size() && iw[b] < is[a]) ++b;
      if (b < iw.size() && iw[b] == is[a]) {
        out[io] = vw[offW + b];
        ++nmatched;
      }
    }
    offW += iw.size();
  }
  return out;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::measurementUpdate(const IncrementSet_ & bkg_pert,
                                                       IncrementSet_ & ana_pert) {
  if (sdl_) {
    if (!sdlActive_) {
      throw eckit::BadValue("scale dependent localization: band H(x) missing (computeHofX "
                            "for the prior was not run)", Here());
    }
    this->checkObsSpaceFinite();
    this->prepareUpdate();
    // observation localization of each band: "band obs localizations.<name>" of each observer
    // (a list), default its "obs localizations"; an empty list: the band is not seen by that
    // obs space (e.g. radar with the large scales)
    const std::vector<eckit::LocalConfiguration> obsconfs0 =
        this->observersconf_.getSubConfigurations();
    ASSERT(obsconfs0.size() == this->obspaces_.size());
    bandObsloc_.clear();
    bandUsed_.assign(bandNames_.size(), std::vector<bool>(obsconfs0.size(), true));
    for (size_t b = 0; b < bandNames_.size(); ++b) {
      std::vector<eckit::LocalConfiguration> obsconfs = obsconfs0;
      for (size_t jj = 0; jj < obsconfs.size(); ++jj) {
        eckit::LocalConfiguration & oc = obsconfs[jj];
        const std::string key = "band obs localizations." + bandNames_[b];
        if (oc.has(key)) {
          const std::vector<eckit::LocalConfiguration> bl = oc.getSubConfigurations(key);
          bandUsed_[b][jj] = !bl.empty();
          oc.set("obs localizations", bl);
        }
        Log::info() << "DeterministicGETKF scale dependent localization: band " << bandNames_[b]
                    << (bandUsed_[b][jj] ? " used" : " not used") << " by obs space "
                    << this->obspaces_[jj].obsname()
                    << (oc.has(key) ? "" : " (its obs localizations)") << std::endl;
      }
      eckit::LocalConfiguration wrap;
      wrap.set("observers", obsconfs);
      const eckit::LocalConfiguration bandObsConf(wrap, "observers");
      bandObsloc_.push_back(std::make_unique<ObsLocalizations_>(bandObsConf, this->obspaces_));
    }
    for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
      this->sdlUpdate(bkg_pert, ana_pert, i);
    }
    return;
  }
  if (!hybrid_ || staticLocMethod_.empty()) {
    LocalEnsembleSolver<MODEL, OBS>::measurementUpdate(bkg_pert, ana_pert);
    return;
  }
  if (this->useNergerRegulation()) {
    throw eckit::NotImplemented("hybrid.static localization method with Nerger regulation",
                                Here());
  }
  this->checkObsSpaceFinite();
  this->prepareUpdate();
  ASSERT(hybridActive_);
  // static localizations: "static obs localizations" of each observer, else its
  // "obs localizations"
  std::vector<eckit::LocalConfiguration> obsconfs = this->observersconf_.getSubConfigurations();
  for (eckit::LocalConfiguration & oc : obsconfs) {
    if (oc.has("static obs localizations")) {
      oc.set("obs localizations", oc.getSubConfigurations("static obs localizations"));
    }
  }
  eckit::LocalConfiguration wrap;
  wrap.set("observers", obsconfs);
  const eckit::LocalConfiguration staticObsConf(wrap, "observers");
  staticObsloc_ = std::make_unique<ObsLocalizations_>(staticObsConf, this->obspaces_);
  Log::info() << "DeterministicGETKF hybrid: separate static obs localization, method "
              << staticLocMethod_ << std::endl;

  for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
    this->twoLocalizationUpdate(bkg_pert, ana_pert, i);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::twoLocalizationUpdate(const IncrementSet_ & bkg_pert,
                                                           IncrementSet_ & ana_pert,
                                                           const GeometryIterator_ & i) {
  // localization weights of both parts (missing outside each localization)
  Departures_ locE(this->obspaces_);
  locE.ones();
  this->obsloc().computeLocalization(i, locE);
  this->applyAssimilatedMask(locE);
  Departures_ locS(this->obspaces_);
  locS.ones();
  staticObsloc_->computeLocalization(i, locS);
  this->applyAssimilatedMask(locS);

  // local observations: those of the broader localization, which must contain the other
  size_t nmE = 0, nE = 0, nmS = 0, nS = 0;
  const Eigen::VectorXd fEonS = alignLocalization(locE, locS, nmE, nE);
  const Departures_ * support = &locS;
  Eigen::VectorXd fE, fS;
  if (nmE == nE) {
    fE = fEonS;
    fS = locS.packEigen(locS);
  } else {
    const Eigen::VectorXd fSonE = alignLocalization(locS, locE, nmS, nS);
    if (nmS != nS) {
      throw eckit::BadValue("hybrid: the static and ensemble obs localizations must be nested "
                            "(one must contain all observations of the other)", Here());
    }
    if (staticLocMethod_ == "R") {
      throw eckit::BadValue("hybrid.static localization method R needs the static obs "
                            "localization to be at least as broad as the ensemble one", Here());
    }
    support = &locE;
    fE = locE.packEigen(locE);
    fS = fSonE;
  }
  const Eigen::VectorXd dy = this->omb_.packEigen(*support);
  if (dy.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  ASSERT(fE.size() == dy.size() && fS.size() == dy.size());
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(*support);
  const Eigen::MatrixXf HZ = this->HZb_->packEigen(*support);
  const Eigen::MatrixXf HXs = HXs_->packEigen(*support);

  // obs-space perturbations of both parts with their localization; R for the mean
  Eigen::RowVectorXf wE(dy.size()), wS(dy.size());
  Departures_ locR(*support);
  if (staticLocMethod_ == "Z") {
    wE = fE.cast<float>().transpose();
    wS = fS.cast<float>().transpose();
    locR.ones();
    locR.mask(*support);              // unlocalized R on the local observations
  } else {
    for (Eigen::Index j = 0; j < dy.size(); ++j) {
      wE[j] = fS[j] > 0.0 ? static_cast<float>(std::sqrt(fE[j] / fS[j])) : 0.0f;
    }
    wS.setOnes();                     // R-localization with the static weights
  }
  this->R_->localize(locR);
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << ((static_cast<float>(colScaleDyn_) * HZ).array().rowwise() * wE.array()).matrix(),
        ((static_cast<float>(colScaleStatic_) * HXs).array().rowwise() * wS.array()).matrix();

  if (pertUpdateHybrid_) {
    // mean and members with the hybrid gain (R as above; YbOrig as the innovations)
    const float sm = std::sqrt(this->inflopt_.getFloat("mult", 1.0));
    oops::detGETKF_computeWeights(dy.cast<float>(), Yc, sm * Yb, *this->R_, 1.0f, useSVD_,
                                  wa_, Wa_);
  } else {
    wa_ = hybridMeanWeights(dy, Yc, *this->R_);
    // members: plain GETKF with the ensemble R-localization
    const Eigen::VectorXd dyE = this->omb_.packEigen(locE);
    if (dyE.size() == 0) {
      Wa_ = Eigen::MatrixXf::Zero(nanal_, nens_);
    } else {
      Departures_ locEr(locE);
      this->R_->localize(locEr);
      Eigen::VectorXf waDyn;
      const float infl = this->inflopt_.getFloat("mult", 1.0);
      const float sm = static_cast<float>(memberInflation());
      oops::detGETKF_computeWeights(dyE.cast<float>(), sm * this->HZb_->packEigen(locE),
                                    sm * this->Yb_->packEigen(locE), *this->R_,
                                    letkfMode_ ? 1.0f : infl, useSVD_, waDyn, Wa_);
    }
  }
  this->applyWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd DeterministicGETKF<MODEL, OBS>::sdlLocalColumns(const IncrementSet_ & bkg,
                                                                const GeometryIterator_ & i,
                                                                size_t itime) const {
  // z_jk = E_k o x_res,j + sum_b E_bk o x_bj  with x_res = x - sum_b x_b
  //      = E_k o x_j + sum_b (E_bk - E_k) o x_bj,
  // so only bands with their own vertical localization change the plain modulated columns
  Eigen::MatrixXd Xc = vertloc_.modulateIncrement(bkg, i, itime);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    if (!bandVertloc_[b]) continue;
    const size_t nb = bandNeig_[b];
    const Eigen::MatrixXd Zm = vertloc_.modulateIncrement(*bandPert_[b], i, itime);
    const Eigen::MatrixXd Zb = bandVertloc_[b]->modulateIncrement(*bandPert_[b], i, itime);
    ASSERT(Zm.rows() == Xc.rows() && Zb.rows() == Xc.rows());
    Xc -= Zm;
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < nb; ++ieig) {
        Xc.col(iens * neig_ + ieig) += Zb.col(iens * nb + ieig);
      }
    }
  }
  return Xc;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void DeterministicGETKF<MODEL, OBS>::sdlUpdate(const IncrementSet_ & bkg_pert,
                                               IncrementSet_ & ana_pert,
                                               const GeometryIterator_ & i) {
  const double miss = util::missingValue<double>();
  const size_t nb = bandPert_.size();
  // localization weights of the residual (g = 0, "obs localizations") and of the bands
  // (g = b + 1), serialized over all obs spaces; missing outside each localization
  std::vector<std::vector<double>> w(nb + 1);
  std::vector<size_t> sizes;
  {
    Departures_ loc(this->obspaces_);
    loc.ones();
    this->obsloc().computeLocalization(i, loc);
    this->applyAssimilatedMask(loc);
    sizes = loc.serialSizes();
    for (size_t jj = 0; jj < loc.size(); ++jj) loc[jj].serialize(w[0]);
  }
  for (size_t b = 0; b < nb; ++b) {
    Departures_ loc(this->obspaces_);
    loc.ones();
    bandObsloc_[b]->computeLocalization(i, loc);
    this->applyAssimilatedMask(loc);
    for (size_t jj = 0; jj < loc.size(); ++jj) {
      if (bandUsed_[b][jj]) {
        loc[jj].serialize(w[b + 1]);
      } else {
        w[b + 1].insert(w[b + 1].end(), sizes[jj], miss);
      }
    }
  }
  const size_t ntot = w[0].size();
  // local observations: those within any band's localization; rho_max = max_b rho_b
  std::vector<double> ref(ntot, miss);
  for (size_t g = 0; g <= nb; ++g) {
    ASSERT(w[g].size() == ntot);
    for (size_t n = 0; n < ntot; ++n) {
      if (w[g][n] != miss) ref[n] = (ref[n] == miss) ? w[g][n] : std::max(ref[n], w[g][n]);
    }
  }
  Departures_ support(this->obspaces_);
  {
    size_t idx = 0;
    for (size_t jj = 0; jj < support.size(); ++jj) support[jj].deserialize(ref, idx);
  }
  const Eigen::VectorXd dy = this->omb_.packEigen(support);
  if (dy.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  // band weights on the local observations (packEigen order), 0 where a band has none
  std::vector<Eigen::RowVectorXf> a(nb + 1);
  for (size_t g = 0; g <= nb; ++g) {
    std::vector<double> v(ntot, miss);
    for (size_t n = 0; n < ntot; ++n) {
      if (ref[n] == miss) continue;
      const double rho = (w[g][n] == miss) ? 0.0 : w[g][n];
      if (sdlMethod_ == "Z") {
        v[n] = rho;
      } else {
        v[n] = (ref[n] > 0.0) ? std::sqrt(rho / ref[n]) : 0.0;
      }
    }
    Departures_ dv(this->obspaces_);
    size_t idx = 0;
    for (size_t jj = 0; jj < dv.size(); ++jj) dv[jj].deserialize(v, idx);
    const Eigen::VectorXd pv = dv.packEigen(support);
    ASSERT(pv.size() == dy.size());
    a[g] = pv.cast<float>().transpose();
  }
  // R: unlocalized (Z) or localized with rho_max (R)
  Departures_ locR(support);
  if (sdlMethod_ == "Z") {
    locR.ones();
    locR.mask(support);
  }
  this->R_->localize(locR);

  // summed obs-space columns  y_jk = a_res o H(E_k o x_res,j) + sum_b a_b o H(E_bk o x_bj)
  const Eigen::MatrixXf HZres = this->HZb_->packEigen(support);
  Eigen::MatrixXf Yc = (HZres.array().rowwise() * a[0].array()).matrix();
  for (size_t b = 0; b < nb; ++b) {
    const Eigen::MatrixXf HZ = HZband_[b]->packEigen(support);
    const size_t nbe = bandNeig_[b];
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < nbe; ++ieig) {
        Yc.row(iens * neig_ + ieig).array() += HZ.row(iens * nbe + ieig).array() *
                                               a[b + 1].array();
      }
    }
  }
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(support);
  // plain GETKF weights with the summed columns (eigenproblem of size neig*k, as without SDL);
  // LETKF mode: gain form on the inflated prior, sm = sqrt(mult) in the columns (mean and
  // members), weights with mult 1
  const float infl = this->inflopt_.getFloat("mult", 1.0);
  const double sm = memberInflation();
  const float smf = static_cast<float>(sm);
  oops::detGETKF_computeWeights(dy.cast<float>(), smf * Yc, smf * Yb, *this->R_,
                                letkfMode_ ? 1.0f : infl, useSVD_, wa_, Wa_);

  for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
    Eigen::MatrixXd Xb;
    bkg_pert.packEigen(Xb, i, itime);
    if (pertUpdateBands_) {
      // band by band: Xa_g = X_g + Z_g Wa, posterior inflation of band g, Xa = sum_g Xa_g;
      // xa = sum_g Z_g wa (= Xc wa). Residual: X_res = Xb - sum_b X_b,
      // Z_res = E o Xb - sum_b E o X_b.
      const Eigen::MatrixXd Wd = sm * Wa_.cast<double>();
      const Eigen::VectorXd wd = sm * wa_.cast<double>();
      Eigen::MatrixXd Xres = Xb;
      Eigen::MatrixXd Zres = vertloc_.modulateIncrement(bkg_pert, i, itime);
      Eigen::MatrixXd Xa = Eigen::MatrixXd::Zero(Xb.rows(), Xb.cols());
      Eigen::VectorXd xa = Eigen::VectorXd::Zero(Xb.rows());
      for (size_t b = 0; b < bandPert_.size(); ++b) {
        Eigen::MatrixXd Xg;
        bandPert_[b]->packEigen(Xg, i, itime);
        ASSERT(Xg.rows() == Xb.rows() && Xg.cols() == Xb.cols());
        Xres -= Xg;
        Zres -= vertloc_.modulateIncrement(*bandPert_[b], i, itime);
        const size_t nbe = bandNeig_[b];
        const Eigen::MatrixXd Zm = bandVertLoc(b).modulateIncrement(*bandPert_[b], i, itime);
        Eigen::MatrixXd Zg = Eigen::MatrixXd::Zero(Xb.rows(), nanal_);
        for (size_t iens = 0; iens < nens_; ++iens) {
          for (size_t ieig = 0; ieig < nbe; ++ieig) {
            Zg.col(iens * neig_ + ieig) = Zm.col(iens * nbe + ieig);
          }
        }
        xa += Zg * wd;
        Eigen::MatrixXd Xag = oops::GETKF_updateEnsemblePerturbation(sm * Xg, Zg * Wd);
        oops::ETKF_posteriorInflation(Xg, Xag, bandInfl_[b]);
        Xa += Xag;
      }
      xa += Zres * wd;
      Eigen::MatrixXd Xar = oops::GETKF_updateEnsemblePerturbation(sm * Xres, Zres * Wd);
      oops::ETKF_posteriorInflation(Xres, Xar, residInfl_);
      Xa += Xar;
      oops::ETKF_updateAnalysis(Xa, xa);
      ana_pert.setEigen(Xa, i, itime);
      continue;
    }
    const Eigen::MatrixXd Xc = sm * sdlLocalColumns(bkg_pert, i, itime);
    const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xc, wa_.cast<double>());
    Eigen::MatrixXd Xa = oops::GETKF_updateEnsemblePerturbation(sm * Xb,
                                                                Xc * Wa_.cast<double>());
    oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
    oops::ETKF_updateAnalysis(Xa, xa);
    ana_pert.setEigen(Xa, i, itime);
  }
}

}  // namespace oops
#endif  // OOPS_ASSIMILATION_GETKFSOLVER_H_
