/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_AUGMENTEDLOCALENSEMBLESOLVER_H_
#define OOPS_ASSIMILATION_AUGMENTEDLOCALENSEMBLESOLVER_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"
#include "atlas/util/Earth.h"

#include "eckit/config/LocalConfiguration.h"
#include "eckit/container/KDTree.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/geometry/Point2.h"
#include "eckit/geometry/Point3.h"
#include "eckit/mpi/Comm.h"
#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/assimilation/LocalObservations.h"
#include "oops/assimilation/LPFOptions.h"
#include "oops/base/Departures.h"
#include "oops/base/DeparturesEnsemble.h"
#include "oops/base/Geometry.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/LocalIncrement.h"
#include "oops/base/ModelSpaceCovarianceBase.h"
#include "oops/base/ObsEnsemble.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/Observations.h"
#include "oops/base/ObsLocalizations.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/State4D.h"
#include "oops/base/StateSet.h"
#include "oops/generic/Diffusion.h"
#include "oops/generic/VerticalLocEV.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/interface/ObsDataVector.h"
#include "oops/util/ConfigFunctions.h"
#include "oops/util/ConfigHelpers.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "oops/util/printRunStats.h"
#include "oops/util/RandomSeed.h"
#include "oops/util/Timer.h"

namespace oops {
  class Variables;

/*!
 * Base of the deterministic LETKF and GETKF with two optional extensions, shared by both:
 *
 * Hybrid covariance ("local ensemble DA.hybrid"): the (modulated) dynamic ensemble is
 * augmented with the anomalies of a static (e.g. climatological) ensemble,
 *   Z = [ sqrt(alpha m) Z_e , sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s ],
 * so that Z Z^T/(k-1) = alpha m C o P_e + (1-alpha) f_s B_s, and the gain-form update
 *   xa = xb + Z wa,   Xa = Xb + Z Wa
 * is applied with the hybrid covariance (climatologically augmented LETKF, Kretschmer et al.
 * 2015; static-ensemble hybrid with adaptive weight after El Gharamti 2021 / DART). f_s and alpha
 * can be estimated from the innovations (see prepareUpdate). The static ensemble is not updated.
 * "perturbation update": "ensemble" (default, members with the ensemble-only gain) or "hybrid"
 * (members with the reduced gain of the hybrid covariance, Lei, Wang and Tan 2021).
 *
 * Scale-dependent localization ("local ensemble DA.scale dependent localization"): the member
 * perturbations are split into scale bands, X = X_1 + ... + X_{B-1} + X_res (bands from filtered
 * members, residual = what they leave), each with its own vertical and observation localization;
 * the columns of all bands are summed (Buehner and Shlyaeva 2015 form, cross-scale covariances
 * kept), z_jk = sum_b E_bk o x_bj, y_jk(o) = sum_b a_b(o) H(E_bk o x_bj), with a_b = rho_b
 * ("Z", R unlocalized; Kotsuki et al. 2022) or sqrt(rho_b / rho_max) and R localized with
 * rho_max ("R"). Members: "full" or band by band with per-band posterior inflation.
 *
 * The derived solver chooses the columns and the member update:
 *  - GETKF (Lei et al. 2018): vertically modulated columns (VerticalLocEV), member update
 *    Xb + Z Wa with the prior inflation in the weights (as the upstream GETKF);
 *  - LETKF (Hunt et al. 2007): no modulation (VerticalLocEV "identity: true", the columns are the
 *    members, vertical localization in the obs localizations), inflated member update
 *    sqrt(m) Xb + sqrt(m) Z Wa, which equals the LETKF transform when Z = Xb.
 * The plain update (nothing augmented) stays the derived solver's own.
 * 3D (single valid time) only for the extensions.
 */
namespace augmented_detail {
/// Copy the fields \p vars of \p src into \p dst (same geometry, interior points)
template <typename MODEL>
void copyVariables(const Increment<MODEL> & src, Increment<MODEL> & dst,
                 const Variables & vars) {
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
}  // namespace augmented_detail

template <typename MODEL, typename OBS>
class AugmentedLocalEnsembleSolver : public LocalEnsembleSolver<MODEL, OBS> {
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
  static const std::string classname() {return "oops::AugmentedLocalEnsembleSolver";}

  /// \p vertLocConf: vertical localization of the columns ("identity: true": none);
  /// \p inflatedMemberUpdate: members updated as sqrt(m) Xb + sqrt(m) Z Wa (LETKF);
  /// \p fortranETKF: the derived solver uses the Fortran core (not with the extensions)
  AugmentedLocalEnsembleSolver(ObsSpaces_ &, const Geometry_ &, const eckit::Configuration &,
                               size_t, const StateSet_ &, const Variables &,
                               const eckit::Configuration & vertLocConf,
                               bool inflatedMemberUpdate, bool fortranETKF);

  /// H(x) of the members and of the columns (modulated members, static anomalies, bands)
  Observations_ computeHofX(const StateSet_ &, size_t, bool) override;

  /// Hybrid only: estimate f_s and alpha and size the weights (no-op otherwise)
  void prepareUpdate() override;
  /// EnKF bias correction: alpha m H P_e H^T + (1-alpha) f_s H B_s H^T (the hybrid coefficients
  /// are estimated here, before the bias correction, instead of in prepareUpdate)
  void obsBackgroundCovariance(
      typename EnKFBiasCorrection<MODEL, OBS>::ObsCovarianceParts & parts) override;

  /// Hybrid, for solvers with their own update (sequential EAKF): the static part once
  /// prepareUpdate has run (alpha, f_s), its H(x) perturbations (static members x serial
  /// values, unscaled) and its anomalies at a grid point on the layout of \p bkg (unscaled)
  bool hybridInUse() const {return hybrid_ && HXs_ != nullptr;}
  double hybridWeight() const {return hybWeight_;}
  double hybridStaticScaling() const {return hybScaling_;}
  size_t hybridStaticSize() const {return nstatic_;}
  DeparturesEnsemble_ & hybridStaticHofX() {ASSERT(HXs_); return *HXs_;}
  Eigen::MatrixXd hybridStaticAt(const IncrementSet_ & bkg, const GeometryIterator_ & i,
                                 size_t itime) const {return staticLocal(bkg, i, itime);}

  /// Also check the column (modulated, static and band) H(x) perturbations for non-finite values
  void checkObsSpaceFinite() const override {
    LocalEnsembleSolver<MODEL, OBS>::checkObsSpaceFinite();
    // each task checks its values, then one reduction per ensemble of columns (not one global
    // dot product per column and obs space)
    for (const auto & col : columnPerturbations()) {
      int bad = col.first->allFinite() ? 0 : 1;
      this->geometry_.getComm().allReduceInPlace(bad, eckit::mpi::sum());
      if (bad > 0) {
        throw eckit::BadValue("AugmentedLocalEnsembleSolver: non-finite " + col.second, Here());
      }
    }
  }

  /// The assimilated mask also requires valid column perturbations (modulated, static, bands)
  void maskWithSolverPerturbations() override {
    for (const auto & col : columnPerturbations()) {
      for (size_t jc = 0; jc < col.first->size(); ++jc) {
        this->updateAssimilatedMask(col.first->getData(jc));
      }
    }
  }

  /// Whole local update: scale-dependent localization, or the hybrid with a separate static
  /// obs localization, have their own loops; otherwise the common loop of LocalEnsembleSolver
  /// (which calls the derived solver's local update, see hybridActive / hybridLocalUpdate)
  void measurementUpdate(const IncrementSet_ &, IncrementSet_ &) override;
  using LocalEnsembleSolver<MODEL, OBS>::measurementUpdate;

  /// EFSO and preemptive forecast with the solver's own Pa: the plain LETKF (members) and
  /// GETKF (modulated members)
  void checkImpactSupported(const std::string & method) const override {
    if (augmentedConfigured() || lpf_ || this->doCrossValidation) {
      throw eckit::NotImplemented("EFSO / preemptive forecast: not with 'hybrid', 'scale "
                                  "dependent localization', 'lpf' or 'cross validation'",
                                  Here());
    }
    if (method == "ensemble" && !vertloc_.identity()) {
      throw eckit::NotImplemented("EFSO method 'ensemble' is for the LETKF; use 'preemptive' "
                                  "with the GETKF", Here());
    }
    if (method != "preemptive" && method != "ensemble") {
      throw eckit::BadValue("EFSO method must be 'preemptive' or 'ensemble': " + method, Here());
    }
  }

 protected:
  /// EFSO contributions of the local observations at grid point \p i:
  ///  "preemptive": dy^T rho R^-1 HZ Pa Z^T g, Pa = [HZ^T rho R^-1 HZ + (N-1)/infl I]^-1 the
  ///                solver's own matrix, with the columns Z of the update (the members for the
  ///                LETKF, the modulated members for the GETKF): the impacts add up to the
  ///                change of the norm of the forecast that the same weights give;
  ///  "ensemble":   dy^T rho R^-1 Ya Xf^T g / (N-1)   (Kalnay et al. 2012; LETKF).
  /// For the GETKF the forecast of a modulated perturbation is taken as the modulated forecast
  /// perturbation (the vertical modes do not change in time).
  Eigen::MatrixXd localImpact(const Eigen::VectorXd & dy, const ObsErrors_ & R,
                              const std::vector<std::vector<size_t>> & idx,
                              const IncrementSet_ & fcPert, const Eigen::MatrixXd & gradient,
                              const GeometryIterator_ & i, const std::string & method) override {
    return localImpactImpl(dy, R, idx, fcPert, gradient, i, method);
  }
  Eigen::MatrixXd localImpact(const Eigen::VectorXd & dy, const LocalDiagonalR & R,
                              const std::vector<std::vector<size_t>> & idx,
                              const IncrementSet_ & fcPert, const Eigen::MatrixXd & gradient,
                              const GeometryIterator_ & i, const std::string & method) override {
    return localImpactImpl(dy, R, idx, fcPert, gradient, i, method);
  }

  template <typename OBSERR>
  Eigen::MatrixXd localImpactImpl(const Eigen::VectorXd & dy, const OBSERR & R,
                                  const std::vector<std::vector<size_t>> & idx,
                                  const IncrementSet_ & fcPert, const Eigen::MatrixXd & gradient,
                                  const GeometryIterator_ & i, const std::string & method) {
    util::Timer timer(classname(), "localImpact");
    // local forecast columns (nval x ncol) and their energy against the gradient (ncol x nterm)
    Eigen::MatrixXd Z;
    if (vertloc_.identity()) {
      fcPert.packEigen(Z, i, 0);
    } else {
      Z = vertloc_.modulateIncrement(fcPert, i, 0);
    }
    ASSERT(Z.rows() == gradient.rows());
    const Eigen::MatrixXd energy = Z.transpose() * gradient;
    Eigen::MatrixXd sensitivity;   // (nloc x nterm)
    if (method == "preemptive") {
      const Eigen::MatrixXf HZ = vertloc_.identity() ? this->Yb_->packEigen(idx)
                                                     : HZb_->packEigen(idx);
      const Eigen::MatrixXf HZRinv = oops::ETKF_YbRinv(HZ, R);              // HZ rho R^-1
      const float infl = this->inflopt_.getFloat("mult", 1.0);
      const Eigen::MatrixXf A = oops::ETKF_YbRinvYbpI(HZ, HZRinv, (nens_ - 1) / infl);
      const auto[eival, eivec] = useSVD_ ? oops::SingularValueDecomposition(A)
                                          : oops::Eigendecomposition(A);
      const Eigen::MatrixXd Pa = oops::ETKF_Pa(eival, eivec).template cast<double>();
      sensitivity = HZRinv.template cast<double>().transpose() * (Pa * energy);
    } else {
      const Eigen::MatrixXf Ya = this->Ya_->packEigen(idx);
      const Eigen::MatrixXf YaRinv = oops::ETKF_YbRinv(Ya, R);
      sensitivity = YaRinv.template cast<double>().transpose() * energy / (nens_ - 1.0);
    }
    ASSERT(sensitivity.rows() == dy.size());
    return (sensitivity.array().colwise() * dy.array()).matrix();
  }

  /// The augmented (hybrid) local update is to be used instead of the plain one
  bool hybridActive() const {return hybridActive_;}
  /// Hybrid covariance or scale-dependent localization configured (whatever the iteration)
  bool augmentedConfigured() const {return hybrid_ || sdl_;}

  /// Local particle filter options ("local ensemble DA.lpf"), nullptr if not configured
  const lpf::Options * lpfOptions() const {return lpf_.get();}
  /// Reads the local particle filter options (\p lpfConf: "local ensemble DA.lpf")
  void setupLpf(const eckit::Configuration & lpfConf, bool crossValidation);
  /// The analysis is the blend of this solver's analysis with the PF analysis of the members
  /// (lpfBlendUpdate); the LPF solver mixes the transforms itself without hybrid / SDL
  virtual bool lpfBlend() const {return lpf_ != nullptr;}
  /// Hybrid local update at grid point \p i (same arguments as the local measurementUpdate)
  void hybridLocalUpdate(const Eigen::VectorXd &, const ObsErrors_ &, const Departures_ &,
                         const IncrementSet_ &, const GeometryIterator_ &, IncrementSet_ &);
  /// Hybrid local update from the local observations (sparse localization)
  void hybridLocalUpdate(const LocalObservations &, const IncrementSet_ &,
                         const GeometryIterator_ &, IncrementSet_ &);

  Eigen::MatrixXf Wa_;  // transformation matrix for ens. perts.
  Eigen::VectorXf wa_;  // transformation matrix for ens. mean
  const size_t nens_;
  VerticalLocEV_ vertloc_;
  size_t neig_;
  size_t nanal_;
  const bool useSVD_;
  /// obs-space perturbations of the columns (modulated members; the members for the LETKF)
  std::unique_ptr<DeparturesEnsemble_> HZb_;

 private:
  const bool inflateMembers_;       ///< sqrt(m) Xb + sqrt(m) Z Wa member update (LETKF)
  bool saveModulatedHofX_ = true;   ///< write hofxm<iter>_<eig>_<mem> to the obs spaces
  bool saveStaticHofX_ = true;      ///< write hofxs<iter>_<eig>_<j> to the obs spaces

  // ---- hybrid (static ensemble) options and data ----
  bool hybrid_ = false;                       ///< "local ensemble DA.hybrid" present
  bool hybridActive_ = false;                 ///< augmented ensemble in use (prior update)

  // ---- local particle filter blend ("local ensemble DA.lpf") ----
  std::unique_ptr<lpf::Options> lpf_;
  std::unique_ptr<ObsLocalizations_> lpfVertLoc_;  ///< "lpf vertical localizations" of observers
  std::vector<bool> lpfVertUsed_;                  ///< obs space has lpf vertical localizations
  size_t lpfPoints_ = 0;      ///< local PF analyses (grid points or levels) on this task
  size_t lpfSteps_ = 0;       ///< their tempering steps
  double lpfMinNeff_ = 1.0;   ///< smallest Neff/N of a step
  double lpfLeft_ = 0.0;      ///< sum of the unassimilated likelihood fractions
  size_t lpfLimited_ = 0;     ///< local PF analyses with a part of the likelihood left
  /// The solver's update (hybrid / SDL / plain), without the PF blend
  void ensembleUpdate(const IncrementSet_ &, IncrementSet_ &);
  /// Pass 2 of the blend: the PF analysis of the members at every grid point (per model level
  /// with "lpf.vertical localization"), ana = a ana_PF + (1-a) ana
  void lpfBlendUpdate(const IncrementSet_ &, IncrementSet_ &);
  /// "lpf.two-stage": the PF on the PF observations, then the solver on the others
  void lpfTwoStageUpdate(const IncrementSet_ &, IncrementSet_ &);
  /// PF observations (serial, per obs space); returns their number over the tasks
  size_t lpfSelectObservations(std::vector<std::vector<char>> &) const;
  /// Two-stage: priors (members, modulated and band columns, innovations) of the other
  /// observations after the PF stage
  void lpfObsSpaceStage(const std::vector<std::vector<char>> &, DeparturesEnsemble_ &,
                        DeparturesEnsemble_ *, std::vector<std::unique_ptr<DeparturesEnsemble_>> &,
                        std::vector<std::vector<double>> &);
  // shared by the blend and the two-stage update
  std::vector<double> lpfZlev_;               ///< model levels (per level weights)
  size_t lpfLowest_ = 0;                      ///< index of the lowest model level
  std::vector<std::vector<double>> lpfVobs_;  ///< "lpf vertical localizations" coordinates
  void lpfResetStats();
  void lpfLogStats(const std::string &) const;
  /// per level weights: lpfVertLoc_, lpfZlev_, lpfLowest_, lpfVobs_ (after
  /// prepareLocalObservations)
  void lpfPrepareLevels();
  /// local observations of a grid point for the PF (restricted to the PF observations if given)
  LocalObservations lpfLocal(const GeometryIterator_ &, const std::vector<std::vector<char>> *);
  /// rows of each model level in the local column (per level weights)
  void lpfLevelRows(const IncrementSet_ &, const GeometryIterator_ &,
                    std::vector<std::vector<Eigen::Index>> &) const;
  /// PF transforms of a grid point: tr[0], or tr[level] (-1: none), into was / Was
  void lpfPointTransforms(const LocalObservations &, const std::vector<std::vector<Eigen::Index>> &,
                          std::vector<int> &, std::vector<Eigen::VectorXd> &,
                          std::vector<Eigen::MatrixXd> &);
  /// PF transform (mean weights wa, perturbation transform Wa) for the local observations lo
  /// with the localized inverse variances lo.invVar (all > 0)
  void lpfTransform(const LocalObservations & lo, Eigen::VectorXd & wa, Eigen::MatrixXd & Wa);
  /// Analysis (mean increment added to the members) of Xb with a PF transform, posterior
  /// inflation applied
  Eigen::MatrixXd lpfApply(const Eigen::MatrixXd & Xb, const Eigen::VectorXd & wa,
                           const Eigen::MatrixXd & Wa) const;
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
  bool hybridCoefficientsDone_ = false;       ///< alpha, f_s estimated (EnKF bias correction)
  bool pertUpdateHybrid_ = false;             ///< members updated with the hybrid gain
  std::string staticLocMethod_;               ///< "", "Z" or "R": own obs loc. for static part
  std::unique_ptr<ObsLocalizations_> staticObsloc_;  ///< "static obs localizations"
  std::vector<bool> staticUsed_;              ///< [obs space]: static part seen by the obs space
  bool staticSubset_ = false;                 ///< staticPert_ holds staticVars_ only
  Variables staticVars_;                      ///< variables with static perturbations
  std::unique_ptr<IncrementSet_> staticPert_;  ///< static anomalies (unscaled)
  std::unique_ptr<DeparturesEnsemble_> HXs_;   ///< static anomalies in obs space (unscaled)
  bool estimateFromMembers_ = true;           ///< f_s/alpha from raw members ("members")
  bool rawStaticHofX_ = false;                ///< H of the unmodulated static anomalies needed
  std::unique_ptr<DeparturesEnsemble_> HXsRaw_;  ///< unmodulated static anomalies in obs space

  // ---- scale-dependent localization (scale bands, sum form) ----
  bool sdl_ = false;                          ///< "local ensemble DA.scale dependent localization"
  bool sdlActive_ = false;                    ///< band H(x) available (prior update)
  std::string sdlMethod_ = "Z";               ///< "Z" or "R"
  std::vector<eckit::LocalConfiguration> bandConfs_;  ///< "bands" (residual not listed)
  std::vector<std::string> bandNames_;
  std::vector<std::unique_ptr<VerticalLocEV_>> bandVertloc_;  ///< null: the ensemble's
  std::vector<size_t> bandNeig_;              ///< eigenvectors of each band (<= neig_)
  std::vector<std::unique_ptr<IncrementSet_>> bandPert_;     ///< band anomalies (increment vars)
  std::vector<Variables> bandVars_;           ///< variables of each band
  bool bandsFiltered_ = false;                ///< bands filtered online from the members
  std::vector<double> bandFilterScale_;       ///< Gaussian std (m) of each band's low-pass
  std::vector<std::unique_ptr<Diffusion>> bandFilter_;  ///< low-pass of each band
  std::vector<std::unique_ptr<DeparturesEnsemble_>> HZband_;  ///< modulated band H(x) perts.
  std::vector<std::unique_ptr<ObsLocalizations_>> bandObsloc_;  ///< per band
  std::vector<std::vector<bool>> bandUsed_;   ///< [band][obs space]: band seen by the obs space
  bool pertUpdateBands_ = false;              ///< members updated band by band ("bands")
  std::vector<eckit::LocalConfiguration> bandInfl_;  ///< posterior inflation of each band
  eckit::LocalConfiguration residInfl_;       ///< posterior inflation of the residual

  /// Obs-space perturbations of the columns, besides Yb_ (modulated or member columns, static
  /// columns, raw static anomalies, bands), with a label: for checks and masking
  std::vector<std::pair<DeparturesEnsemble_ *, std::string>> columnPerturbations() const {
    std::vector<std::pair<DeparturesEnsemble_ *, std::string>> out;
    if (HZb_) out.emplace_back(HZb_.get(), "modulated H(x) perturbations");
    if (HXs_) out.emplace_back(HXs_.get(), "static H(x) perturbations");
    if (HXsRaw_) out.emplace_back(HXsRaw_.get(), "raw static H(x) perturbations");
    for (size_t b = 0; b < HZband_.size(); ++b) {
      out.emplace_back(HZband_[b].get(), "band " + bandNames_[b] + " H(x) perturbations");
    }
    return out;
  }

  // ---- setup (constructor) ----
  /// Checks shared by the extensions: no Fortran core, no cross validation, 3D
  void requireExtensionSupport(const std::string & what, bool fortranETKF,
                               bool crossValidation) const;
  /// Parse "local ensemble DA.hybrid"
  void setupHybrid(const eckit::Configuration & localEnsConfig, bool fortranETKF,
                   bool crossValidation);
  /// Parse "local ensemble DA.scale dependent localization"
  void setupScaleBands(const eckit::Configuration & localEnsConfig, bool fortranETKF,
                       bool crossValidation);

  // ---- reading anomalies (static members, scale bands) ----
  /// "\p key" variables of \p conf (default: all increment variables), checked
  Variables incrementSubset(const eckit::Configuration & conf, const std::string & key,
                            const std::string & what) const;
  /// Anomalies on \p vars from \p membersKey (full states minus their mean) or \p pertsKey
  /// (perturbation files, mean removed unless "remove perturbation mean: false") of \p conf
  std::unique_ptr<IncrementSet_> readAnomalies(const eckit::Configuration & conf,
                                               const std::string & membersKey,
                                               const std::string & pertsKey,
                                               const Variables & vars,
                                               const std::string & what) const;
  /// \p src (fields \p vars) on all increment variables, zero for the others
  std::unique_ptr<IncrementSet_> onIncrementVariables(const IncrementSet_ & src,
                                                      const Variables & vars) const;
  /// Hybrid: read the static members and form their anomalies X_s (ensemble geometry), or
  /// draw them from the static covariance ("static covariance")
  void readStaticPerturbations();
  /// Hybrid: "static sample size" samples of N(0, B_s) of "static covariance" (any oops/SABER
  /// covariance model with randomize), about the background, with the seed of the cycle
  std::unique_ptr<IncrementSet_> drawStaticSamples() const;
  /// Hybrid: observe the static anomalies with \p observe(dx, out) (nonlinear or linear H),
  /// or read them from disk; fills HXs_ and updates the assimilated mask
  template <typename OBSERVE>
  void computeStaticHofX(size_t iteration, const Observations_ & yref, OBSERVE observe);
  void readStaticHofX(size_t iteration, const Observations_ & yref);
  /// Hybrid: global estimates of f_s and alpha from the innovations
  void computeHybridCoefficients();
  /// Hybrid: weights of the augmented ensemble (wa_, and Wa_ for the chosen perturbation update)
  template <typename OBSERR>
  void computeHybridWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & HZ,
                            const Eigen::MatrixXf & HXs, const Eigen::MatrixXf & YbOrig,
                            const OBSERR & R);
  /// Hybrid: weights of the augmented columns \p Yc: wa_ and Wa_ ("perturbation update:
  /// hybrid", reduced gain of P_hyb for the members sqrt(m) Xb), or wa_ only ("ensemble"; Wa_
  /// then from columnWeights with the dynamic columns)
  template <typename OBSERR>
  void augmentedWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yc,
                        const Eigen::MatrixXf & YbOrig, const OBSERR & R);
  /// GETKF/LETKF weights (\p wa, Wa_) of the columns \p Y with the member innovations
  /// \p YbOrig: prior inflation in the weights (GETKF), or sqrt(m) in the columns and
  /// innovations with mult 1 (inflated member update, LETKF)
  template <typename OBSERR>
  void columnWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Y,
                     const Eigen::MatrixXf & YbOrig, const OBSERR & R, Eigen::VectorXf & wa);
  /// Hybrid: mean weights (Yc R^-1 Yc^T + (k-1) I)^-1 Yc R^-1 dy by Cholesky, in the smaller of
  /// ensemble space and local observation space
  template <typename OBSERR>
  Eigen::VectorXf hybridMeanWeights(const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yc,
                                    const OBSERR & R) const;
  /// Hybrid: static anomalies at grid point \p i on the layout of \p bkg (incvars), modulated
  /// if "modulate static members"
  Eigen::MatrixXd staticLocal(const IncrementSet_ & bkg, const GeometryIterator_ & i,
                              size_t itime) const;
  /// Hybrid, two localizations: local update at grid point \p i
  void twoLocalizationUpdate(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert,
                             const GeometryIterator_ & i);
  // ---- several observation localizations (scale bands, separate static localization) ----
  /// Obs localizations of a group of columns: "\p key" of each observer (a list), default its
  /// "obs localizations"; an empty list: the group does not see that obs space (\p used)
  std::unique_ptr<ObsLocalizations_> groupObsLocalizations(const std::string & key,
                                                           const std::string & label,
                                                           std::vector<bool> & used) const;
  /// Local observations of grid point \p i for groups of columns with their own localizations
  /// rho_g (\p locs[g], restricted to the obs spaces of \p used[g]; null: all): the union of
  /// their (assimilated) observations, with y - H(x) and the inverse variances, unlocalized
  /// for "Z" or localized with rho_max = max_g rho_g for "R". \p a[g]: weights of group g on
  /// these observations (packEigen order), rho_g for "Z" (Kotsuki et al. 2022) or
  /// sqrt(rho_g / rho_max) for "R" (so each group's effective localization is rho_g).
  /// Sparse or dense localization as LocalEnsembleSolver::localObservations.
  LocalObservations localGroups(const GeometryIterator_ & i,
                                const std::vector<const ObsLocalizations_ *> & locs,
                                const std::vector<const std::vector<bool> *> & used,
                                const std::string & method, std::vector<Eigen::RowVectorXf> & a);
  /// SDL: read the band members/perturbations (anomalies about the band mean), or filter the
  /// bands online from the anomalies of \p ens_xx ("filter")
  void readBands(const StateSet_ & ens_xx);
  /// SDL "filter": band b = S_b x - S_p x with S_b the diffusion low-pass of band b and p the
  /// previous band with the same variable (S_p = 0 for the first)
  void filterBands(const StateSet_ & ens_xx);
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
  /// sqrt(mult) with the inflated member update (LETKF), else 1
  double memberInflation() const {
    return inflateMembers_ ? std::sqrt(this->inflopt_.getDouble("mult", 1.0)) : 1.0;
  }
  /// Hybrid: members and mean at grid point \p i with the augmented weights
  void applyHybridWeights(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert,
                          const GeometryIterator_ & i);
  const VerticalLocEV_ & bandVertLoc(size_t b) const {
    return bandVertloc_[b] ? *bandVertloc_[b] : vertloc_;
  }
  /// Hybrid: vertical localization used to modulate the static members
  const VerticalLocEV_ & staticVertLoc() const {return vertlocStatic_ ? *vertlocStatic_ : vertloc_;}
  /// Hybrid: static anomaly \p js on the increment variables (zero where no static field)
  void staticIncrement(size_t js, Increment4D_ & dx) const;
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
AugmentedLocalEnsembleSolver<MODEL, OBS>::AugmentedLocalEnsembleSolver(
    ObsSpaces_ & obspaces, const Geometry_ & geometry, const eckit::Configuration & config,
    size_t nens, const StateSet_ & xbmean, const Variables & incvars,
    const eckit::Configuration & vertLocConf, bool inflatedMemberUpdate, bool fortranETKF)
  : LocalEnsembleSolver<MODEL, OBS>(obspaces, geometry, config, nens, xbmean, incvars),
    nens_(nens),
    vertloc_(vertLocConf, xbmean[0], incvars),
    neig_(vertloc_.neig()),
    nanal_(neig_ * nens_),
    useSVD_(this->svdRequested(config)),
    inflateMembers_(inflatedMemberUpdate) {
  Log::trace() << "AugmentedLocalEnsembleSolver<MODEL, OBS>::create starting" << std::endl;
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
  const bool crossValidation = localEnsConfig.has("cross validation");

  setupHybrid(localEnsConfig, fortranETKF, crossValidation);
  setupScaleBands(localEnsConfig, fortranETKF, crossValidation);
  if (localEnsConfig.has("lpf")) {
    setupLpf(eckit::LocalConfiguration(localEnsConfig, "lpf"), crossValidation);
  }
  Log::trace() << "AugmentedLocalEnsembleSolver<MODEL, OBS>::create done" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::requireExtensionSupport(const std::string & what,
                                                                       bool fortranETKF,
                                                                       bool crossValidation) const {
  if (fortranETKF) {
    throw eckit::BadValue(what + " requires `fortran ETKF: false` (the Fortran core assumes the "
                          "plain ensemble)", Here());
  }
  if (crossValidation) {
    throw eckit::NotImplemented(what + " with cross validation", Here());
  }
  if (this->xbmean_.times().size() != 1) {
    throw eckit::NotImplemented(what + " is for 3D (one valid time) only", Here());
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Variables AugmentedLocalEnsembleSolver<MODEL, OBS>::incrementSubset(
    const eckit::Configuration & conf, const std::string & key, const std::string & what) const {
  const Variables vars = conf.has(key) ? Variables(conf, key) : this->incvars_;
  for (const std::string & var : vars.variables()) {
    if (!this->incvars_.has(var)) {
      throw eckit::BadValue(what + ": " + var + " is not an increment variable", Here());
    }
  }
  return vars;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
std::unique_ptr<IncrementSet<MODEL>> AugmentedLocalEnsembleSolver<MODEL, OBS>::readAnomalies(
    const eckit::Configuration & conf, const std::string & membersKey,
    const std::string & pertsKey, const Variables & vars, const std::string & what) const {
  if (conf.has(membersKey) == conf.has(pertsKey)) {
    throw eckit::BadValue(what + " needs exactly one of `" + membersKey + "` (full states) or `"
                          + pertsKey + "` (perturbation files)", Here());
  }
  std::unique_ptr<IncrementSet_> anom;
  if (conf.has(membersKey)) {
    // full states (e.g. "members from template"): anomalies about their mean
    const StateSet_ xs(this->geometry_, conf.getSubConfiguration(membersKey));
    if (xs.times() != this->xbmean_.times()) {
      throw eckit::BadValue(what + ": `" + membersKey + "` must have the valid times of the "
                            "background", Here());
    }
    const StateSet_ xsmean = xs.ens_mean();
    std::vector<int> members(xs.ens_size());
    std::iota(members.begin(), members.end(), 0);
    anom = std::make_unique<IncrementSet_>(xs, xsmean, vars, members);
  } else {
    // perturbation files (e.g. NMC f24 - f12, filtered perturbations), valid times of the
    // background; for MPAS-JEDI read without the model-to-analysis conversion ("transform model
    // to analysis: false"). Their mean is removed unless "remove perturbation mean: false".
    anom = std::make_unique<IncrementSet_>(this->geometry_, vars, this->xbmean_.times(),
                                           conf.getSubConfiguration(pertsKey));
    if (conf.getBool("remove perturbation mean", true) && anom->ens_size() > 1) {
      const IncrementSet_ pmean = anom->ens_mean();
      for (size_t j = 0; j < anom->ens_size(); ++j) {
        for (size_t it = 0; it < anom->time_size(); ++it) (*anom)(it, j) -= pmean(it, 0);
      }
    }
  }
  return anom;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
std::unique_ptr<IncrementSet<MODEL>> AugmentedLocalEnsembleSolver<MODEL, OBS>::
    onIncrementVariables(const IncrementSet_ & src, const Variables & vars) const {
  std::vector<int> members(src.ens_size());
  std::iota(members.begin(), members.end(), 0);
  auto full = std::make_unique<IncrementSet_>(this->geometry_, this->incvars_,
                                              this->xbmean_.times(), this->xbmean_.commTime(),
                                              members);
  full->zero();
  for (size_t j = 0; j < src.ens_size(); ++j) {
    for (size_t it = 0; it < src.time_size(); ++it) {
      augmented_detail::copyVariables(src(it, j), (*full)(it, j), vars);
    }
  }
  return full;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::prepareUpdate() {
  if (!hybrid_ || !HXs_) return;
  util::Timer timer(classname(), "prepareUpdate");
  if (!hybridCoefficientsDone_) computeHybridCoefficients();
  hybridCoefficientsDone_ = true;
  // The augmented H(Z) = [sqrt(alpha infl) H(Z_e), sqrt((1-alpha) f_s (k-1)/(N_s-1)) H(X_s)] is
  // formed locally at each grid point (no global copy of the obs-space ensemble).
  wa_.resize(nanal_ + nstaticCols_);
  Wa_.resize(pertUpdateHybrid_ ? nanal_ + nstaticCols_ : nanal_, nens_);
  Log::info() << "Hybrid: members updated with the "
              << (pertUpdateHybrid_ ? "hybrid" : "ensemble-only") << " gain" << std::endl;
  hybridActive_ = true;
}

// -----------------------------------------------------------------------------
template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::obsBackgroundCovariance(
    typename EnKFBiasCorrection<MODEL, OBS>::ObsCovarianceParts & parts) {
  LocalEnsembleSolver<MODEL, OBS>::obsBackgroundCovariance(parts);   // members, with mult
  // vertical localization: the members' modulated columns H(Z) (GETKF), as the update uses them
  // (B_loc = mult Z Z^T / (N - 1)); not with scale-dependent localization, whose H(Z) hold the
  // residual band only
  const bool vloc = this->enkfbcconf_.getBool("vertical localization", true);
  if (vloc && HZb_ && neig_ > 1 && !sdl_) {
    parts[0].first = HZb_.get();
    Log::info() << "EnKF bias correction: vertically localized background covariance ("
                << neig_ << " modulated columns per member)" << std::endl;
  }
  if (!hybrid_ || !HXs_) return;
  // alpha and f_s from the prior innovations, as without bias correction; prepareUpdate keeps them
  if (!hybridCoefficientsDone_) computeHybridCoefficients();
  hybridCoefficientsDone_ = true;
  parts[0].second *= hybWeight_;
  const DeparturesEnsemble_ * hs = HXsRaw_ ? HXsRaw_.get() :
                                   (modulateStatic_ ? nullptr : HXs_.get());
  if (hs && nstatic_ > 1 && hybWeight_ < 1.0) {
    parts.emplace_back(hs, (1.0 - hybWeight_) * hybScaling_ / (nstatic_ - 1.0));
  } else if (!hs) {
    Log::warning() << "EnKF bias correction: the static part of the hybrid covariance is not "
                   << "included (only modulated static columns are available)" << std::endl;
  }
  Log::info() << "EnKF bias correction: background covariance alpha " << hybWeight_
              << " x members" << (parts.size() > 1 ? " + static part, scaling " +
                                  std::to_string(hybScaling_) : std::string("")) << std::endl;
}

// -----------------------------------------------------------------------------
template <typename MODEL, typename OBS>
Observations<OBS> AugmentedLocalEnsembleSolver<MODEL, OBS>::computeHofX(const StateSet_ & ens_xx,
                                                              size_t iteration, bool readFromFile) {
  util::Timer timer(classname(), "computeHofX");

  // Only the members' H(x) are needed (no column H(Z)): without vertical modulation and nothing
  // augmented (plain LETKF), and for the posterior observer (iteration > 0, which needs the
  // mean H(x) only; the modulated H(x) would cost neig times the members' H(x)).
  if ((vertloc_.identity() && !hybrid_ && !sdl_) || iteration > 0) {
    return LocalEnsembleSolver<MODEL, OBS>::computeHofX(ens_xx, iteration, readFromFile);
  }

  Observations_ yb_mean(this->obspaces_);
  Departures_ tmpDeps(this->obspaces_);

  // Initialize R_ anew for each iteration
  this->R_.reset(new ObsErrors_(this->observersconf_, this->obspaces_));

  // scale-dependent localization: bands for the prior update only (the posterior observer
  // runs on the analysis ensemble, for which the band files do not apply)
  const bool sdlNow = sdl_ && iteration == 0;
  // no vertical modulation and no bands: the columns are the members, H(Z) = Yb (no extra H(x))
  const bool membersAsColumns = vertloc_.identity() && !sdlNow;
  if (sdlNow) {
    readBands(ens_xx);
    HZband_.clear();
    for (size_t b = 0; b < bandPert_.size(); ++b) {
      HZband_.push_back(std::make_unique<DeparturesEnsemble_>(this->obspaces_,
                                                             bandNeig_[b] * nens_));
    }
    Log::info() << "Scale dependent localization: hofxm<iter>_* hold the "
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
      Log::info() << " computeHofX starting ensemble member "
                  << iens+1 << std::endl;
      util::printRunStats("LocalEnsembleDA read hofx");
      for (size_t ieig = 0; ieig < neig_; ++ieig) {
        ytmp.read("hofxm"+std::to_string(iteration)+"_"+std::to_string(ieig+1)+
                      "_"+std::to_string(iens+1));
        Departures_ tmpDep = ytmp - yref;
        this->updateAssimilatedMask(tmpDep);
        HZb_->setData(ii, tmpDep);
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

    ModelAux_ moderr(this->geometry_, eckit::LocalConfiguration());
    ModelAuxInc_  moderrinc(this->geometry_, eckit::LocalConfiguration());
    ObsAux_  obsaux(this->obspaces_, this->observersconf_);
    ObsAuxInc_  obsauxinc(this->obspaces_, this->observersconf_);

    Increment4D_ dx(this->geometry_, this->incvars_, times);
    std::vector<int> evMembers(neig_);
    std::iota(evMembers.begin(), evMembers.end(), 0);
    IncrementSet_ Ztmp(this->geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);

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
        Log::info() << " computeHofX starting ensemble member "
                    << iens+1 << std::endl;
        util::printRunStats("LocalEnsembleDA calculate hofx");
        Log::info() << " computeHofX starting ensemble member " << iens+1 << std::endl;
        util::printRunStats("LocalEnsembleDA calculate hofx");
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
          Increment4D_ z_eig(this->geometry_, this->incvars_, times);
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
        Log::info() << " computeHofX starting ensemble member "
                    << iens+1 << std::endl;
        util::printRunStats("LocalEnsembleDA calculate hofx");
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
  for (size_t iens = 0; iens < nens_; ++iens) {
    tmpDeps = (this->Yb_)->getData(iens);
    this->applyAssimilatedMask(tmpDeps);
    (this->Yb_)->setData(iens, tmpDeps);
  }
  for (const auto & col : columnPerturbations()) {
    for (size_t jc = 0; jc < col.first->size(); ++jc) {
      tmpDeps = col.first->getData(jc);
      this->applyAssimilatedMask(tmpDeps);
      col.first->setData(jc, tmpDeps);
    }
  }
  if (sdlNow) sdlActive_ = true;

  return yb_mean;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERR>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::augmentedWeights(const Eigen::VectorXd & dy,
                                                                const Eigen::MatrixXf & Yc,
                                                                const Eigen::MatrixXf & YbOrig,
                                                                const OBSERR & R) {
  if (pertUpdateHybrid_) {
    // hybrid reduced gain for the members (Lei, Wang and Tan 2021): the members are the
    // inflated prior perturbations sqrt(m) X_b, updated with the reduced gain of P_hyb; m is
    // already in the dynamic columns of Yc
    const float sm = std::sqrt(this->inflopt_.getFloat("mult", 1.0));
    oops::detGETKF_computeWeights(dy.cast<float>(), Yc, sm * YbOrig, R, 1.0f, useSVD_,
                                  wa_, Wa_);
  } else {
    // mean only: hybrid gain (Cholesky, no eigendecomposition of the augmented matrix)
    wa_ = hybridMeanWeights(dy, Yc, R);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERR>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::columnWeights(const Eigen::VectorXd & dy,
                                                             const Eigen::MatrixXf & Y,
                                                             const Eigen::MatrixXf & YbOrig,
                                                             const OBSERR & R,
                                                             Eigen::VectorXf & wa) {
  if (inflateMembers_) {
    // gain form on the inflated prior: sqrt(m) in the columns and the member innovations,
    // weights with mult 1 (= the LETKF transform when the columns are the members)
    const float sm = static_cast<float>(memberInflation());
    oops::detGETKF_computeWeights(dy.cast<float>(), sm * Y, sm * YbOrig, R, 1.0f, useSVD_,
                                  wa, Wa_);
  } else {
    // GETKF: prior inflation in the weights
    const float infl = this->inflopt_.getFloat("mult", 1.0);
    oops::detGETKF_computeWeights(dy.cast<float>(), Y, YbOrig, R, infl, useSVD_, wa, Wa_);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
std::unique_ptr<ObsLocalizations<MODEL, OBS>>
AugmentedLocalEnsembleSolver<MODEL, OBS>::groupObsLocalizations(const std::string & key,
                                                                const std::string & label,
                                                                std::vector<bool> & used) const {
  std::vector<eckit::LocalConfiguration> obsconfs = this->observersconf_.getSubConfigurations();
  ASSERT(obsconfs.size() == this->obspaces_.size());
  used.assign(obsconfs.size(), true);
  for (size_t jj = 0; jj < obsconfs.size(); ++jj) {
    eckit::LocalConfiguration & oc = obsconfs[jj];
    const bool own = oc.has(key);
    if (own) {
      const std::vector<eckit::LocalConfiguration> gl = oc.getSubConfigurations(key);
      used[jj] = !gl.empty();
      oc.set("obs localizations", gl);
    }
    Log::info() << label << (used[jj] ? " used" : " not used") << " by obs space "
                << this->obspaces_[jj].obsname()
                << (own ? "" : " (with its obs localizations)") << std::endl;
  }
  eckit::LocalConfiguration wrap;
  wrap.set("observers", obsconfs);
  const eckit::LocalConfiguration groupConf(wrap, "observers");
  return std::make_unique<ObsLocalizations_>(groupConf, this->obspaces_);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
LocalObservations AugmentedLocalEnsembleSolver<MODEL, OBS>::localGroups(
    const GeometryIterator_ & i, const std::vector<const ObsLocalizations_ *> & locs,
    const std::vector<const std::vector<bool> *> & used, const std::string & method,
    std::vector<Eigen::RowVectorXf> & a) {
  ASSERT(locs.size() == used.size());
  const size_t ng = locs.size();
  const size_t nspaces = this->obspaces_.size();
  // local observations of each group (serial indices, increasing) and their factors
  std::vector<std::vector<std::vector<size_t>>> gidx(ng);
  std::vector<std::vector<std::vector<double>>> grho(ng);
  for (size_t g = 0; g < ng; ++g) {
    this->localObservations(i, *locs[g], used[g], gidx[g], grho[g]);
  }
  // union per obs space (merge of the sorted lists); rho_max = max_g rho_g; group weights
  std::vector<std::vector<size_t>> idx(nspaces);
  std::vector<std::vector<double>> rmax(nspaces);
  std::vector<std::vector<std::vector<double>>> rg(ng,
                                                    std::vector<std::vector<double>>(nspaces));
  size_t nlocal = 0;
  for (size_t jj = 0; jj < nspaces; ++jj) {
    std::vector<size_t> pos(ng, 0);
    while (true) {
      size_t next = SIZE_MAX;
      for (size_t g = 0; g < ng; ++g) {
        if (pos[g] < gidx[g][jj].size()) next = std::min(next, gidx[g][jj][pos[g]]);
      }
      if (next == SIZE_MAX) break;
      double rm = 0.0;
      for (size_t g = 0; g < ng; ++g) {
        double r = 0.0;
        if (pos[g] < gidx[g][jj].size() && gidx[g][jj][pos[g]] == next) {
          r = grho[g][jj][pos[g]];
          ++pos[g];
        }
        rg[g][jj].push_back(r);
        rm = std::max(rm, r);
      }
      idx[jj].push_back(next);
      rmax[jj].push_back(rm);
      ++nlocal;
    }
  }
  // weights of each group: rho_g (Z) or sqrt(rho_g / rho_max) (R); R: unlocalized (Z) or
  // localized with rho_max (R)
  a.assign(ng, Eigen::RowVectorXf(nlocal));
  std::vector<std::vector<double>> rhoR(nspaces);
  size_t col = 0;
  for (size_t jj = 0; jj < nspaces; ++jj) {
    for (size_t k = 0; k < idx[jj].size(); ++k, ++col) {
      const double rm = rmax[jj][k];
      for (size_t g = 0; g < ng; ++g) {
        const double r = rg[g][jj][k];
        a[g][col] = static_cast<float>((method == "Z") ? r : (rm > 0.0 ? std::sqrt(r / rm) : 0.0));
      }
      rhoR[jj].push_back((method == "Z") ? 1.0 : rm);
    }
  }
  LocalObservations lo = this->gatherLocal(idx, rhoR);
  // ranking weight for the selection: rho_max (also with the Z method)
  size_t c = 0;
  for (size_t jj = 0; jj < nspaces; ++jj) {
    for (size_t k = 0; k < rmax[jj].size(); ++k) lo.rho[c++] = rmax[jj][k];
  }
  std::vector<size_t> keep;
  if (this->selectLocal(lo, keep)) {
    for (size_t g = 0; g < ng; ++g) {
      Eigen::RowVectorXf ag(keep.size());
      for (size_t k = 0; k < keep.size(); ++k) ag[k] = a[g][keep[k]];
      a[g] = ag;
    }
  }
  return lo;
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::measurementUpdate(const IncrementSet_ & bkg_pert,
                                                                 IncrementSet_ & ana_pert) {
  if (lpf_ && lpf_->twoStage) {
    lpfTwoStageUpdate(bkg_pert, ana_pert);
    return;
  }
  if (!this->lpfBlend()) {
    ensembleUpdate(bkg_pert, ana_pert);
    return;
  }
  if (this->useNergerRegulation()) {
    throw eckit::NotImplemented("lpf blend with Nerger regulation", Here());
  }
  if (lpf_->alpha < 1.0) {
    ensembleUpdate(bkg_pert, ana_pert);   // pass 1: this solver's analysis
    if (lpf_->alpha == 0.0) return;
  } else {
    Log::warning() << "lpf: hybrid alpha 1, the analysis is the particle filter's only (hybrid "
                   << "covariance, scale-dependent localization, GETKF modulation unused)"
                   << std::endl;
    this->checkObsSpaceFinite();
    this->prepareUpdate();
  }
  lpfBlendUpdate(bkg_pert, ana_pert);      // pass 2
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::ensembleUpdate(const IncrementSet_ & bkg_pert,
                                                              IncrementSet_ & ana_pert) {
  // plain or hybrid with one localization: the common loop of LocalEnsembleSolver, which calls
  // the derived solver's local update (hybridActive / hybridLocalUpdate)
  if (!sdl_ && !(hybrid_ && !staticLocMethod_.empty())) {
    LocalEnsembleSolver<MODEL, OBS>::measurementUpdate(bkg_pert, ana_pert);
    return;
  }
  // several localizations (scale bands, or a separate one for the static part): own loop
  if (this->useNergerRegulation()) {
    throw eckit::NotImplemented("Nerger regulation with several obs localizations (scale "
                                "dependent localization, hybrid.static localization method)",
                                Here());
  }
  if (sdl_ && !sdlActive_) {
    throw eckit::BadValue("scale dependent localization: band H(x) missing (computeHofX "
                          "for the prior was not run)", Here());
  }
  this->checkObsSpaceFinite();
  this->prepareUpdate();
  this->prepareLocalObservations();
  if (sdl_) {
    // "band obs localizations.<name>" of each observer, default its "obs localizations"
    bandObsloc_.clear();
    bandUsed_.assign(bandNames_.size(), std::vector<bool>());
    for (size_t b = 0; b < bandNames_.size(); ++b) {
      bandObsloc_.push_back(groupObsLocalizations("band obs localizations." + bandNames_[b],
                                                  "Scale dependent localization: band " +
                                                  bandNames_[b], bandUsed_[b]));
    }
    for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
      this->sdlUpdate(bkg_pert, ana_pert, i);
    }
    this->logSelection();
  } else {
    ASSERT(hybridActive_);
    // "static obs localizations" of each observer, default its "obs localizations"
    staticObsloc_ = groupObsLocalizations("static obs localizations",
                                          "Hybrid: static part (method " + staticLocMethod_ + ")",
                                          staticUsed_);
    for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
      this->twoLocalizationUpdate(bkg_pert, ana_pert, i);
    }
    this->logSelection();
  }
}

// -----------------------------------------------------------------------------

}  // namespace oops

// Member definitions by feature
#include "oops/assimilation/augmented/Hybrid.h"
#include "oops/assimilation/augmented/ParticleFilter.h"
#include "oops/assimilation/augmented/ScaleDependentLocalization.h"

#endif  // OOPS_ASSIMILATION_AUGMENTEDLOCALENSEMBLESOLVER_H_
