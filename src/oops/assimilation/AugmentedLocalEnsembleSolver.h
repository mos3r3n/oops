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
#include "oops/assimilation/LPFWeights.h"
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

 protected:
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupHybrid(
    const eckit::Configuration & localEnsConfig, bool fortranETKF, bool crossValidation) {
  // weight >= 1: the static part is switched off entirely (no static files read, no static
  // H(x), no augmented solve) and the plain LETKF/GETKF is run; "keep static part at weight 1:
  // true"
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
      Log::info() << "Hybrid: weight = " << w << " >= 1, static part "
                  << "switched off; running the plain solver" << std::endl;
    }
  }
  if (localEnsConfig.has("hybrid") && !hybridOff) {
    requireExtensionSupport("local ensemble DA.hybrid", fortranETKF, crossValidation);
    hybrid_ = true;
    hybConf_ = localEnsConfig.getSubConfiguration("hybrid");
    modulateStatic_ = hybConf_.getBool("modulate static members", false);
    // optional vertical localization for the static members (e.g. broader and with fewer
    // eigenvectors than the ensemble's); implies modulation of the static members
    if (hybConf_.has("static vertical localization")) {
      modulateStatic_ = true;
      vertlocStatic_ = std::make_unique<VerticalLocEV_>(
          hybConf_.getSubConfiguration("static vertical localization"), this->xbmean_[0],
          this->incvars_);
    }
    if (vertloc_.identity() && modulateStatic_) {
      throw eckit::BadValue("hybrid without vertical modulation (LETKF): no `modulate static "
                            "members` / `static vertical "
                            "localization` (vertical localization is in the obs localizations; "
                            "use `static obs localizations` for the static part)", Here());
    }
    neigStatic_ = vertlocStatic_ ? vertlocStatic_->neig() : neig_;
    if (modulateStatic_) {
      Log::info() << "Hybrid: static members modulated with " << neigStatic_
                  << " vertical eigenvectors ("
                  << (vertlocStatic_ ? "static vertical localization" : "ensemble's") << ")"
                  << std::endl;
    }
    hybWeight_ = std::min(1.0, hybConf_.getDouble("weight", 0.5));
    if (hybConf_.has("static members") == hybConf_.has("static perturbations")) {
      throw eckit::BadValue("local ensemble DA.hybrid needs exactly one of `static members` "
                            "(full states) or `static perturbations` (perturbation files)", Here());
    }
    const std::string pupd = hybConf_.getString("perturbation update", "ensemble");
    if (pupd != "ensemble" && pupd != "hybrid") {
      throw eckit::BadValue("local ensemble DA.hybrid.perturbation update must be `ensemble` or "
                            "`hybrid`", Here());
    }
    pertUpdateHybrid_ = (pupd == "hybrid");
    // Variances for the estimation of f_s and alpha: "members" (default) from the raw member
    // perturbations of both parts, H(x_j) - mean and H(xbmean + x_s) - H(xbmean), independent
    // of the vertical localization; "update" from the columns the update uses (modulated).
    const std::string vbasis = hybConf_.getString("estimation variances", "members");
    if (vbasis != "update" && vbasis != "members") {
      throw eckit::BadValue("local ensemble DA.hybrid.estimation variances must be members or "
                            "update", Here());
    }
    estimateFromMembers_ = (vbasis == "members");
    const bool estimating = hybConf_.getBool("adaptive weight", false) ||
                            hybConf_.getDouble("scaling", 1.0) < 0.0;
    // modulated static members: their raw H(x) costs one more H(x) per static member, only
    // when f_s or alpha is estimated
    rawStaticHofX_ = estimateFromMembers_ && modulateStatic_ && estimating;
    Log::info() << "Hybrid: f_s/alpha estimation variances from the "
                << (estimateFromMembers_ ? "raw members" : "update columns")
                << (rawStaticHofX_ ? " (raw static H(x) computed)" : "") << std::endl;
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
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupScaleBands(
    const eckit::Configuration & localEnsConfig, bool fortranETKF, bool crossValidation) {
  if (localEnsConfig.has("scale dependent localization")) {
    const eckit::LocalConfiguration sc = localEnsConfig.getSubConfiguration(
                                           "scale dependent localization");
    if (hybrid_) {
      throw eckit::NotImplemented("scale dependent localization together with hybrid", Here());
    }
    requireExtensionSupport("local ensemble DA.scale dependent localization", fortranETKF,
                            crossValidation);
    if (this->useNergerRegulation()) {
      throw eckit::NotImplemented("scale dependent localization with Nerger regulation", Here());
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
      if (vertloc_.identity() && bc.has("vertical localization")) {
        throw eckit::BadValue("scale dependent localization without vertical modulation (LETKF): "
                              "band `" + name + "` cannot "
                              "have a `vertical localization`; put a vertical localization in its "
                              "`band obs localizations`", Here());
      }
      if (bc.has("vertical localization")) {
        bandVertloc_.push_back(std::make_unique<VerticalLocEV_>(
            bc.getSubConfiguration("vertical localization"), this->xbmean_[0], this->incvars_));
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
      Log::info() << "Scale dependent localization: band " << name << ", "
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
        Log::info() << "Scale dependent localization: band " << bandNames_[b]
                    << " posterior inflation rtps = " << bandInfl_[b].getDouble("rtps")
                    << ", rtpp = " << bandInfl_[b].getDouble("rtpp") << std::endl;
      }
    }
    residInfl_ = posteriorOnly(sc.getSubConfiguration("residual inflation"));
    if (pertUpdateBands_) {
      Log::info() << "Scale dependent localization: members updated band by "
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
    Log::info() << "Scale dependent localization: residual band, " << neig_
                << " vertical eigenvectors; method " << sdlMethod_ << "; " << nanal_
                << " summed columns" << std::endl;
    sdl_ = true;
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readStaticPerturbations() {
  util::Timer timer(classname(), "readStaticPerturbations");
  // "static members" (full states) or "static perturbations" (files), on the "static
  // perturbation variables" (default: all increment variables); the other increment variables
  // get a zero static perturbation (e.g. hydrometeors)
  staticVars_ = incrementSubset(hybConf_, "static perturbation variables",
                                "local ensemble DA.hybrid.static perturbation variables");
  std::unique_ptr<IncrementSet_> pin = readAnomalies(hybConf_, "static members",
                                                     "static perturbations", staticVars_,
                                                     "local ensemble DA.hybrid");
  nstatic_ = pin->ens_size();
  staticSubset_ = !(staticVars_ == this->incvars_);
  if (!staticSubset_ || !modulateStatic_) {
    // stored on the static variables only; the other increment variables are zero and are
    // filled in locally (staticLocal, staticIncrement), which saves memory for a subset
    staticPert_ = std::move(pin);
  } else {
    // modulated static members need the full increment layout
    staticPert_ = onIncrementVariables(*pin, staticVars_);
    staticSubset_ = false;
  }
  if (!(staticVars_ == this->incvars_)) {
    Log::info() << "Hybrid: static perturbations for " << staticVars_
                << ", zero for the other increment variables" << std::endl;
  }
  if (nstatic_ < 2) {
    throw eckit::BadValue("local ensemble DA.hybrid needs at least 2 static members", Here());
  }
  nstaticCols_ = modulateStatic_ ? neigStatic_ * nstatic_ : nstatic_;
  Log::info() << "Hybrid: " << nstatic_ << " static members, "
              << nstaticCols_ << " static columns" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::staticIncrement(size_t js, Increment4D_ & dx) const {
  for (size_t it = 0; it < staticPert_->time_size(); ++it) {
    if (staticSubset_) {
      dx[it].zero();
      augmented_detail::copyVariables((*staticPert_)(it, js), dx[it], staticVars_);
    } else {
      dx[it] = (*staticPert_)(it, js);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::staticLocal(const IncrementSet_ & bkg,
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeStaticHofX(size_t iteration,
                                                       const Observations_ & yref,
                                                       OBSERVE observe) {
  util::Timer timer(classname(), "computeStaticHofX");
  readStaticPerturbations();
  HXs_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstaticCols_);
  if (rawStaticHofX_) HXsRaw_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstatic_);
  const std::vector<util::DateTime> times = this->xbmean_.times();
  std::vector<int> evMembers(neigStatic_);
  std::iota(evMembers.begin(), evMembers.end(), 0);
  IncrementSet_ Ztmp(this->geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
  Departures_ tmpDep(this->obspaces_);
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    Log::info() << " computeHofX starting static member " << js+1
                << std::endl;
    Increment4D_ dx(this->geometry_, this->incvars_, times);
    staticIncrement(js, dx);
    if (rawStaticHofX_) {
      // unmodulated anomaly, for the estimation of f_s and alpha
      observe(dx, tmpDep);
      this->updateAssimilatedMask(tmpDep);
      HXsRaw_->setData(js, tmpDep);
      if (saveStaticHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxsr" + std::to_string(iteration) + "_" + std::to_string(js+1));
      }
    }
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readStaticHofX(size_t iteration,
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
  if (rawStaticHofX_) {
    HXsRaw_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstatic_);
    for (size_t js = 0; js < nstatic_; ++js) {
      ytmp.read("hofxsr" + std::to_string(iteration) + "_" + std::to_string(js+1));
      Departures_ tmpDep = ytmp - yref;
      this->updateAssimilatedMask(tmpDep);
      HXsRaw_->setData(js, tmpDep);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readBands() {
  util::Timer timer(classname(), "readBands");
  bandPert_.clear();
  for (size_t b = 0; b < bandConfs_.size(); ++b) {
    const eckit::LocalConfiguration & bc = bandConfs_[b];
    const std::string what = "scale dependent localization: band " + bandNames_[b];
    // band variables (default: all increment variables); the others are zero in the band, i.e.
    // entirely in the residual (e.g. hydrometeors, reflectivity)
    const Variables bvars = incrementSubset(bc, "variables", what);
    // filtered members (member j matching background member j) or filtered perturbations
    const std::unique_ptr<IncrementSet_> pin = readAnomalies(bc, "members", "perturbations",
                                                             bvars, what);
    if (pin->ens_size() != nens_) {
      throw eckit::BadValue(what + " has " + std::to_string(pin->ens_size()) + " members, the "
                            "ensemble " + std::to_string(nens_), Here());
    }
    // full increment layout (needed for the modulation and the residual)
    bandPert_.push_back(onIncrementVariables(*pin, bvars));
    Log::info() << "Scale dependent localization: band " << bandNames_[b]
                << " read for " << bvars << std::endl;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERVE>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::observeBands(size_t iteration, size_t iens,
                                                  Increment4D_ & dx, const Observations_ & yref,
                                                  OBSERVE observe) {
  const std::vector<util::DateTime> times = this->xbmean_.times();
  Departures_ tmpDep(this->obspaces_);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    Increment4D_ db(this->geometry_, this->incvars_, times);
    for (size_t it = 0; it < times.size(); ++it) db[it] = (*bandPert_[b])(it, iens);
    std::vector<int> evMembers(bandNeig_[b]);
    std::iota(evMembers.begin(), evMembers.end(), 0);
    IncrementSet_ Zb(this->geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
    bandVertLoc(b).modulateIncrement(db, Zb);
    for (size_t ieig = 0; ieig < bandNeig_[b]; ++ieig) {
      Increment4D_ z(this->geometry_, this->incvars_, times);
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readBandHofX(
    size_t iteration, const Observations_ & yref) {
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeHybridCoefficients() {
  util::Timer timer(classname(), "computeHybridCoefficients");
  // Per-observation variances over the assimilated observations; all global sums use
  // dot_product_with, which counts each observation once whatever the obs distribution.
  Departures_ d2(this->omb_);                       // innovation^2
  d2 *= this->omb_;
  Departures_ so2(this->R_->inverseVariance());     // obs error variance
  so2.invert();
  // Variances of H(x) for both parts on the same basis. "members" (default): the raw member
  // perturbations of both parts (Yb; the unmodulated static anomalies), so the estimates do not
  // depend on the vertical localizations; "update": the columns the update uses (the modulated
  // HZb and the static columns as used), including the vertical localization's effect.
  Departures_ se2(this->obspaces_);                 // dynamic ensemble variance of H(x)
  se2.zero();
  if (!estimateFromMembers_) {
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
  // raw static anomalies when the static part is modulated (else HXs_ is already raw)
  const DeparturesEnsemble_ & HXest = HXsRaw_ ? *HXsRaw_ : *HXs_;
  if (estimateFromMembers_ && modulateStatic_ && !HXsRaw_) {
    Log::info() << "Hybrid: f_s and alpha fixed; the logged static variances are those of the "
                << "modulated static columns" << std::endl;
  }
  for (size_t js = 0; js < HXest.size(); ++js) {
    Departures_ tmp = HXest.getData(js);
    tmp *= HXest.getData(js);
    ss2 += tmp;
  }
  // 1/(N_s-1): raw anomalies, or the modulated columns summed over the eigenvectors (normalised
  // like the dynamic modulated ensemble)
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
    Log::info() << "Hybrid: obs space " << name << " n = " << nj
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
    const eckit::mpi::Comm & comm = this->geometry_.getComm();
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
    Log::info() << "Hybrid: weight " << prior << " from " << wfile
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
  if (!wfile.empty() && this->geometry_.getComm().rank() == 0) {
    std::ofstream out(wfile);
    out << std::setprecision(10) << hybWeight_ << std::endl;
  }

  // dynamic columns carry the prior multiplicative inflation (applied to P_e only)
  colScaleDyn_ = std::sqrt(hybWeight_ * this->inflopt_.getDouble("mult", 1.0));
  colScaleStatic_ = std::sqrt((1.0 - hybWeight_) * hybScaling_ * (nens_ - 1.0) /
                              (nstatic_ - 1.0));
  Log::info() << "Hybrid (f_s obs spaces, in units of R): sum d2/R = "
              << sumd2 << ", n = " << sumso2 << ", sum HBsH'/R = " << sumss2
              << "; (alpha obs spaces) sum HPeH'/R = " << sumse2 << std::endl;
  Log::info() << "Hybrid: scaling f_s = " << hybScaling_
              << ", weight alpha = " << hybWeight_ << " (prior " << prior << ")" << std::endl;
  Log::test() << "Hybrid scaling f_s = " << hybScaling_ << ", weight alpha = " << hybWeight_
              << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::prepareUpdate() {
  if (!hybrid_ || !HXs_) return;
  util::Timer timer(classname(), "prepareUpdate");
  computeHybridCoefficients();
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
    readBands();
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
Eigen::VectorXf AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridMeanWeights(
    const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yc, const OBSERR & R) const {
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
template <typename OBSERR>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeHybridWeights(const Eigen::VectorXd & dy,
                                                          const Eigen::MatrixXf & HZ,
                                                          const Eigen::MatrixXf & HXs,
                                                          const Eigen::MatrixXf & YbOrig,
                                                          const OBSERR & R) {
  util::Timer timer(classname(), "computeHybridWeights");
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << static_cast<float>(colScaleDyn_) * HZ, static_cast<float>(colScaleStatic_) * HXs;
  augmentedWeights(dy, Yc, YbOrig, R);
  if (!pertUpdateHybrid_) {
    // members: the plain GETKF/LETKF perturbation update with the dynamic ensemble only
    Eigen::VectorXf waDyn;
    columnWeights(dy, HZ, YbOrig, R, waDyn);
  }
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::applyHybridWeights(const IncrementSet_ & bkg_pert,
                                                                  IncrementSet_ & ana_pert,
                                                                  const GeometryIterator_ & i) {
  util::Timer timer(classname(), "applyHybridWeights");
  // Xc = [sqrt(alpha infl) Z_e, sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s] at this grid point;
  // mean xa = Xc wa; members sqrt(m) Xb + Xc Wa ("hybrid") or s Xb + s Z_e Wa ("ensemble",
  // s = sqrt(m) with the inflated member update, else 1)
  const double sm = std::sqrt(this->inflopt_.getDouble("mult", 1.0));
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
      ? oops::GETKF_updateEnsemblePerturbation(sm * Xb, Xc * Wa_.cast<double>())
      : oops::GETKF_updateEnsemblePerturbation(memberInflation() * Xb,
                                               memberInflation() * Xdyn * Wa_.cast<double>());
    oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
    oops::ETKF_updateAnalysis(Xa, xa);
    ana_pert.setEigen(Xa, i, itime);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridLocalUpdate(
    const Eigen::VectorXd & local_omb_vec, const ObsErrors_ & R, const Departures_ & locvector,
    const IncrementSet_ & bkg_pert, const GeometryIterator_ & i, IncrementSet_ & ana_pert) {
  ASSERT(hybridActive_);
  // local observations once, shared by the three packs
  const std::vector<std::vector<size_t>> idx = locvector.maskAndSerialIndices(locvector);
  const Eigen::MatrixXf local_Yb_mat_f = (this->Yb_)->packEigen(idx);
  const Eigen::MatrixXf local_HZ_mat_f = (this->HZb_)->packEigen(idx);
  const Eigen::MatrixXf local_HXs_mat_f = HXs_->packEigen(idx);
  this->computeHybridWeights(local_omb_vec, local_HZ_mat_f, local_HXs_mat_f, local_Yb_mat_f, R);
  this->applyHybridWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridLocalUpdate(const LocalObservations & lo,
                                                                 const IncrementSet_ & bkg_pert,
                                                                 const GeometryIterator_ & i,
                                                                 IncrementSet_ & ana_pert) {
  ASSERT(hybridActive_);
  const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
  const Eigen::MatrixXf HZ = (this->HZb_)->packEigen(lo.idx);
  const Eigen::MatrixXf HXs = HXs_->packEigen(lo.idx);
  this->computeHybridWeights(lo.dy, HZ, HXs, Yb, LocalDiagonalR(lo.invVar));
  this->applyHybridWeights(bkg_pert, ana_pert, i);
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

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::twoLocalizationUpdate(const IncrementSet_ & bkg_pert,
                                                           IncrementSet_ & ana_pert,
                                                           const GeometryIterator_ & i) {
  // local observations: the union of both localizations, weights a[0] (ensemble), a[1]
  // (static); R localized for the method (Z: unlocalized, R: with max(rho_e, rho_s))
  std::vector<Eigen::RowVectorXf> a;
  const LocalObservations lo = localGroups(i, {&this->obsloc(), staticObsloc_.get()},
                                           {nullptr, &staticUsed_}, staticLocMethod_, a);
  if (lo.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  const Eigen::VectorXd & dy = lo.dy;
  const LocalDiagonalR R(lo.invVar);
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(lo.idx);
  const Eigen::MatrixXf HZ = this->HZb_->packEigen(lo.idx);
  const Eigen::MatrixXf HXs = HXs_->packEigen(lo.idx);
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << ((static_cast<float>(colScaleDyn_) * HZ).array().rowwise() * a[0].array()).matrix(),
        ((static_cast<float>(colScaleStatic_) * HXs).array().rowwise() * a[1].array()).matrix();

  augmentedWeights(dy, Yc, Yb, R);
  if (!pertUpdateHybrid_) {
    // members: plain GETKF/LETKF with the ensemble R-localization
    std::vector<std::vector<size_t>> idxE;
    std::vector<std::vector<double>> rhoE;
    this->localObservations(i, this->obsloc(), nullptr, idxE, rhoE);
    LocalObservations loE = this->gatherLocal(idxE, rhoE);
    std::vector<size_t> keepE;
    this->selectLocal(loE, keepE, false);
    if (loE.size() == 0) {
      Wa_ = Eigen::MatrixXf::Zero(nanal_, nens_);
    } else {
      Eigen::VectorXf waDyn;
      columnWeights(loE.dy, this->HZb_->packEigen(loE.idx), this->Yb_->packEigen(loE.idx),
                    LocalDiagonalR(loE.invVar), waDyn);
    }
  }
  this->applyHybridWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::sdlLocalColumns(const IncrementSet_ & bkg,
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::sdlUpdate(const IncrementSet_ & bkg_pert,
                                               IncrementSet_ & ana_pert,
                                               const GeometryIterator_ & i) {
  const size_t nb = bandPert_.size();
  // local observations: the union of the localizations of the residual (g = 0, "obs
  // localizations") and of the bands (g = b + 1); weights a[g]; R localized for the method
  std::vector<const ObsLocalizations_ *> locs{&this->obsloc()};
  std::vector<const std::vector<bool> *> used{nullptr};
  for (size_t b = 0; b < nb; ++b) {
    locs.push_back(bandObsloc_[b].get());
    used.push_back(&bandUsed_[b]);
  }
  std::vector<Eigen::RowVectorXf> a;
  const LocalObservations lo = localGroups(i, locs, used, sdlMethod_, a);
  if (lo.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  const std::vector<std::vector<size_t>> & idx = lo.idx;

  // summed obs-space columns  y_jk = a_res o H(E_k o x_res,j) + sum_b a_b o H(E_bk o x_bj)
  const Eigen::MatrixXf HZres = this->HZb_->packEigen(idx);
  Eigen::MatrixXf Yc = (HZres.array().rowwise() * a[0].array()).matrix();
  for (size_t b = 0; b < nb; ++b) {
    const Eigen::MatrixXf HZ = HZband_[b]->packEigen(idx);
    const size_t nbe = bandNeig_[b];
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < nbe; ++ieig) {
        Yc.row(iens * neig_ + ieig).array() += HZ.row(iens * nbe + ieig).array() *
                                               a[b + 1].array();
      }
    }
  }
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(idx);
  // GETKF/LETKF weights with the summed columns (eigenproblem of size neig*k, as without SDL);
  // with the inflated member update (LETKF) sm = sqrt(mult) also scales the model-space columns
  columnWeights(lo.dy, Yc, Yb, LocalDiagonalR(lo.invVar), wa_);
  const double sm = memberInflation();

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

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupLpf(const eckit::Configuration & lpfConf,
                                                        const bool crossValidation) {
  if (crossValidation) throw eckit::BadValue("lpf: cross validation is not supported", Here());
  lpf_ = std::make_unique<lpf::Options>(lpfConf, static_cast<Eigen::Index>(nens_));
  Log::info() << "Local particle filter (LNETF transform, adaptive tempering): hybrid alpha "
              << lpf_->alpha << ", target Neff/N " << lpf_->target << ", at most "
              << lpf_->maxSteps << " steps, weights "
              << (lpf_->perLevel ? "per model level (" + lpf_->modelCoordinate + ")"
                                 : std::string("per grid point"))
              << (lpf_->twoStage ? std::string(", two-stage (PF observations first") +
                                   (lpf_->adaptive ? ", adaptive selection)" : ")")
                                 : std::string(", blend of the analyses")) << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfTransform(const LocalObservations & lo,
                                                            Eigen::VectorXd & wa,
                                                            Eigen::MatrixXd & Wa) {
  const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
  const lpf::Result res = lpf::weights(lo.dy, Yb.cast<double>(), lo.invVar, lpf_->target,
                                       lpf_->maxSteps, lpf_->rotations, wa, Wa,
                                       lpf_->limitLast);
  ++lpfPoints_;
  lpfSteps_ += res.steps;
  lpfLeft_ += res.unassimilated;
  if (res.unassimilated > 0.0) ++lpfLimited_;
  lpfMinNeff_ = std::min(lpfMinNeff_, res.minNeff);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfApply(const Eigen::MatrixXd & Xb,
                                                                   const Eigen::VectorXd & wa,
                                                                   const Eigen::MatrixXd & Wa)
                                                                   const {
  const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xb, wa);
  Eigen::MatrixXd Xa = oops::LETKF_updateEnsemblePerturbation(Xb, Wa);
  oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
  oops::ETKF_updateAnalysis(Xa, xa);
  return Xa;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfResetStats() {
  lpfPoints_ = lpfSteps_ = lpfLimited_ = 0;
  lpfMinNeff_ = 1.0;
  lpfLeft_ = 0.0;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLogStats(const std::string & what) const {
  std::vector<size_t> v{lpfPoints_, lpfSteps_, lpfLimited_};
  for (size_t & x : v) this->geometry_.getComm().allReduceInPlace(x, eckit::mpi::sum());
  double mn = lpfMinNeff_, left = lpfLeft_;
  this->geometry_.getComm().allReduceInPlace(mn, eckit::mpi::min());
  this->geometry_.getComm().allReduceInPlace(left, eckit::mpi::sum());
  Log::info() << "lpf " << what << ": " << v[0] << " local PF transforms, "
              << (v[0] > 0 ? static_cast<double>(v[1]) / v[0] : 0.0)
              << " tempering steps on average, smallest Neff/N " << mn << "; " << v[2]
              << " limited by 'max tempering steps' (mean unassimilated likelihood fraction "
              << (v[0] > 0 ? left / v[0] : 0.0) << ")" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfPrepareLevels() {
  // per model level: model levels and the observations' "lpf vertical localizations"
  // coordinates (after prepareLocalObservations)
  if (!lpf_->perLevel) return;
  const size_t nspaces = this->obspaces_.size();
  if (!lpfVertLoc_) {
    // "lpf vertical localizations" of each observer (none: the obs space acts on all levels)
    std::vector<eckit::LocalConfiguration> obsconfs = this->observersconf_.getSubConfigurations();
    ASSERT(obsconfs.size() == nspaces);
    lpfVertUsed_.assign(nspaces, false);
    for (size_t jj = 0; jj < nspaces; ++jj) {
      std::vector<eckit::LocalConfiguration> vl;
      if (obsconfs[jj].has("lpf vertical localizations")) {
        vl = obsconfs[jj].getSubConfigurations("lpf vertical localizations");
      }
      lpfVertUsed_[jj] = !vl.empty();
      obsconfs[jj].set("obs localizations", vl);
      Log::info() << "lpf: obs space " << this->obspaces_[jj].obsname()
                  << (lpfVertUsed_[jj] ? " localized vertically" :
                      " not localized vertically (acts on all levels)") << std::endl;
    }
    if (std::find(lpfVertUsed_.begin(), lpfVertUsed_.end(), true) == lpfVertUsed_.end()) {
      throw eckit::BadValue("lpf: 'vertical localization' needs 'lpf vertical localizations' "
                            "in at least one observer", Here());
    }
    eckit::LocalConfiguration wrap;
    wrap.set("observers", obsconfs);
    lpfVertLoc_ = std::make_unique<ObsLocalizations_>(
                    eckit::LocalConfiguration(wrap, "observers"), this->obspaces_);
  }
  std::string units = (lpf_->modelCoordinate == "height") ? "height" : "logp";
  lpfZlev_ = this->geometry_.verticalCoord(units);
  if (lpfZlev_.empty()) throw eckit::BadValue("lpf: the geometry has no vertical levels", Here());
  if (lpf_->modelCoordinate == "pressure") {
    for (double & z : lpfZlev_) z = std::exp(z);
  }
  lpfLowest_ = 0;
  for (size_t k = 1; k < lpfZlev_.size(); ++k) {
    const bool lower = (lpf_->modelCoordinate == "height") ? lpfZlev_[k] < lpfZlev_[lpfLowest_]
                                                           : lpfZlev_[k] > lpfZlev_[lpfLowest_];
    if (lower) lpfLowest_ = k;
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  lpfVobs_.assign(nspaces, std::vector<double>());
  for (size_t jj = 0; jj < nspaces; ++jj) {
    lpfVobs_[jj].assign(this->ombSerial_[jj].size(), nan);
    if (!lpfVertUsed_[jj]) continue;
    for (size_t n = 0; n < lpfVobs_[jj].size(); ++n) {
      double v;
      if (lpfVertLoc_->verticalCoordinate(jj, n, v)) lpfVobs_[jj][n] = v;
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
LocalObservations AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLocal(
    const GeometryIterator_ & i, const std::vector<std::vector<char>> * pf) {
  // local observations of "obs localizations" (factor 0 of the dense form: not local),
  // restricted to the PF observations \p pf (if given), local observation selection
  std::vector<std::vector<size_t>> idx;
  std::vector<std::vector<double>> rho;
  this->localObservations(i, this->obsloc(), nullptr, idx, rho);
  for (size_t jj = 0; jj < idx.size(); ++jj) {
    size_t k = 0;
    for (size_t n = 0; n < idx[jj].size(); ++n) {
      if (rho[jj][n] > 0.0 && (pf == nullptr || (*pf)[jj][idx[jj][n]])) {
        idx[jj][k] = idx[jj][n];
        rho[jj][k++] = rho[jj][n];
      }
    }
    idx[jj].resize(k);
    rho[jj].resize(k);
  }
  LocalObservations lo = this->gatherLocal(idx, rho);
  std::vector<size_t> keep;
  this->selectLocal(lo, keep, false);
  return lo;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLevelRows(
    const IncrementSet_ & bkg, const GeometryIterator_ & i,
    std::vector<std::vector<Eigen::Index>> & levelRows) const {
  // rows of the column: variable by variable, levels within; a variable with one level goes
  // with the lowest model level, one with nlev+1 (interfaces) with the level below
  const size_t nlev = lpfZlev_.size();
  const LocalIncrement gp = bkg(0, 0).getLocal(i);
  const std::vector<int> & lens = gp.getVarLens();
  std::vector<size_t> rowLevel;
  bool allSingle = true;
  for (const int L : lens) {
    const size_t len = static_cast<size_t>(L);
    if (len != 1) allSingle = false;
    for (size_t k = 0; k < len; ++k) {
      if (len == nlev) {
        rowLevel.push_back(k);
      } else if (len == 1) {
        rowLevel.push_back(lpfLowest_);
      } else if (len == nlev + 1) {
        rowLevel.push_back(std::min(k, nlev - 1));
      } else {
        throw eckit::BadValue("lpf: per level weights: a variable has " +
                              std::to_string(len) + " levels, the geometry " +
                              std::to_string(nlev), Here());
      }
    }
  }
  if (allSingle && nlev > 1) {
    throw eckit::BadValue("lpf: 'vertical localization' (weights per model level) needs "
                          "whole columns (geometry iterator dimension 2); with a 3D "
                          "iterator use 'obs localizations' with a vertical localization "
                          "instead", Here());
  }
  ASSERT(rowLevel.size() == gp.getVals().size());
  levelRows.assign(nlev, std::vector<Eigen::Index>());
  for (size_t r = 0; r < rowLevel.size(); ++r) {
    levelRows[rowLevel[r]].push_back(static_cast<Eigen::Index>(r));
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfPointTransforms(
    const LocalObservations & lo, const std::vector<std::vector<Eigen::Index>> & levelRows,
    std::vector<int> & tr, std::vector<Eigen::VectorXd> & was,
    std::vector<Eigen::MatrixXd> & Was) {
  // one transform for the grid point (tr[0]), or one per model level (tr[lev]; levels whose
  // vertical factors equal the previous level's share its transform); -1: none
  const size_t nspaces = this->obspaces_.size();
  const size_t nlev = lpfZlev_.size();
  tr.assign(lpf_->perLevel ? nlev : 1, -1);
  was.clear();
  Was.clear();
  if (lo.size() == 0) return;
  if (!lpf_->perLevel) {
    was.emplace_back();
    Was.emplace_back();
    lpfTransform(lo, was[0], Was[0]);
    tr[0] = 0;
    return;
  }
  Eigen::VectorXd f(lo.size()), fprev;
  std::vector<size_t> keep;
  int prev = -1;
  for (size_t lev = 0; lev < nlev; ++lev) {
    if (levelRows[lev].empty()) continue;
    size_t c = 0;
    for (size_t jj = 0; jj < nspaces; ++jj) {
      for (const size_t n : lo.idx[jj]) {
        f[c++] = lpfVertUsed_[jj] ? lpfVertLoc_->computeLocalization(
                   eckit::geometry::Point3(0.0, 0.0, lpfZlev_[lev]),
                   eckit::geometry::Point3(0.0, 0.0, lpfVobs_[jj][n]), jj) : 1.0;
      }
    }
    if (fprev.size() == f.size() && f == fprev) {
      tr[lev] = prev;
      continue;
    }
    fprev = f;
    keep.clear();
    for (size_t k = 0; k < lo.size(); ++k) {
      if (f[k] > 0.0) keep.push_back(k);
    }
    prev = -1;
    if (!keep.empty()) {
      LocalObservations lol = lo;
      lol.invVar = lo.invVar.cwiseProduct(f);
      lol.subset(keep);
      was.emplace_back();
      Was.emplace_back();
      lpfTransform(lol, was.back(), Was.back());
      prev = static_cast<int>(was.size()) - 1;
    }
    tr[lev] = prev;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfBlendUpdate(const IncrementSet_ & bkg_pert,
                                                              IncrementSet_ & ana_pert) {
  util::Timer timer(classname(), "lpfBlendUpdate");
  ASSERT(lpf_);
  const double alpha = lpf_->alpha;
  this->prepareLocalObservations();
  lpfResetStats();
  lpfPrepareLevels();
  const size_t nlev = lpfZlev_.size();

  std::vector<std::vector<Eigen::Index>> levelRows;
  std::vector<int> tr;
  std::vector<Eigen::VectorXd> was;
  std::vector<Eigen::MatrixXd> Was;
  for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
    const LocalObservations lo = lpfLocal(i, nullptr);
    if (lpf_->perLevel) lpfLevelRows(bkg_pert, i, levelRows);
    lpfPointTransforms(lo, levelRows, tr, was, Was);
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xb;
      bkg_pert.packEigen(Xb, i, itime);
      Eigen::MatrixXd Xa = Xb;   // no local observations: the background
      if (!lpf_->perLevel) {
        if (tr[0] >= 0) Xa = lpfApply(Xb, was[tr[0]], Was[tr[0]]);
      } else {
        for (size_t lev = 0; lev < nlev; ++lev) {
          if (tr[lev] < 0) continue;
          const std::vector<Eigen::Index> & rows = levelRows[lev];
          Eigen::MatrixXd Xbl(rows.size(), Xb.cols());
          for (size_t r = 0; r < rows.size(); ++r) Xbl.row(r) = Xb.row(rows[r]);
          const Eigen::MatrixXd Xal = lpfApply(Xbl, was[tr[lev]], Was[tr[lev]]);
          for (size_t r = 0; r < rows.size(); ++r) Xa.row(rows[r]) = Xal.row(r);
        }
      }
      if (alpha < 1.0) {
        Eigen::MatrixXd Xh;
        ana_pert.packEigen(Xh, i, itime);
        ASSERT(Xh.rows() == Xa.rows() && Xh.cols() == Xa.cols());
        Xa = alpha * Xa + (1.0 - alpha) * Xh;
      }
      ana_pert.setEigen(Xa, i, itime);
    }
  }
  lpfLogStats("blend (alpha " + std::to_string(alpha) + ")");
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
size_t AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfSelectObservations(
    std::vector<std::vector<char>> & pf) const {
  // PF observations: the assimilated observations of the "two-stage.obs spaces" (all obs
  // spaces if not given); with "selection: adaptive" only those whose prior ensemble is
  // non-Gaussian: at least "min fraction at minimum" of the members tied at the ensemble
  // minimum (a point mass, e.g. reflectivity of members without precipitation), or
  // |skewness| >= "skewness". Shift invariant: from the H(x) perturbations alone.
  const size_t ns = this->obspaces_.size();
  const double miss = util::missingValue<double>();
  for (const std::string & name : lpf_->pfSpaces) {
    size_t jj = 0;
    while (jj < ns && this->obspaces_[jj].obsname() != name) ++jj;
    if (jj == ns) throw eckit::BadValue("lpf two-stage: no obs space named " + name, Here());
  }
  const Eigen::MatrixXf & Y = this->Yb_->data();
  const double nm = static_cast<double>(Y.rows());
  pf.assign(ns, std::vector<char>());
  std::vector<size_t> cand(ns, 0), sel(ns, 0);
  for (size_t jj = 0; jj < ns; ++jj) {
    pf[jj].assign(this->ombSerial_[jj].size(), 0);
    const std::string & name = this->obspaces_[jj].obsname();
    if (!lpf_->pfSpaces.empty() &&
        std::find(lpf_->pfSpaces.begin(), lpf_->pfSpaces.end(), name) == lpf_->pfSpaces.end()) {
      continue;
    }
    const size_t off = this->Yb_->serialOffset(jj);
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (this->ivarSerial_[jj][n] == miss || this->ombSerial_[jj][n] == miss) continue;
      ++cand[jj];
      bool use = true;
      if (lpf_->adaptive) {
        const Eigen::VectorXd y = Y.col(off + n).template cast<double>();
        const double mn = y.minCoeff(), mx = y.maxCoeff();
        if (!(mx > mn)) {
          use = false;   // no spread: nothing for either filter
        } else {
          const double tol = 1.0e-6 * (mx - mn);
          const double atMin = (y.array() <= mn + tol).count() / nm;
          const Eigen::ArrayXd c = y.array() - y.mean();
          const double m2 = c.square().mean(), m3 = c.cube().mean();
          const double skew = m3 / std::pow(m2, 1.5);
          use = atMin >= lpf_->minFractionAtMinimum || std::abs(skew) >= lpf_->skewness;
        }
      }
      if (use) {
        pf[jj][n] = 1;
        ++sel[jj];
      }
    }
  }
  size_t total = 0;
  for (size_t jj = 0; jj < ns; ++jj) {
    this->geometry_.getComm().allReduceInPlace(cand[jj], eckit::mpi::sum());
    this->geometry_.getComm().allReduceInPlace(sel[jj], eckit::mpi::sum());
    total += sel[jj];
    if (cand[jj] > 0) {
      Log::info() << "lpf two-stage: obs space " << this->obspaces_[jj].obsname() << ": "
                  << sel[jj] << " of " << cand[jj] << " observations to the particle filter"
                  << (lpf_->adaptive ? " (non-Gaussian prior)" : "")
                  << " (summed over tasks, halo copies included)" << std::endl;
    }
  }
  return total;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfObsSpaceStage(
    const std::vector<std::vector<char>> & pf, DeparturesEnsemble_ & Yb2,
    DeparturesEnsemble_ * HZ2, std::vector<std::unique_ptr<DeparturesEnsemble_>> & HZband2,
    std::vector<std::vector<double>> & omb2) {
  // The priors of the other observations after the PF stage: at the location of each such
  // observation o, the PF transform (w_o, T_o) of the PF observations around it (pairs
  // localized as in the sequential solvers: "obs localizations" of the PF observation's obs
  // space, times its "lpf vertical localizations" with weights per level), applied as to the
  // members: Y' = T^T Y (members, modulated and band columns of each modulation index),
  // d' = d - Y^T w. Exact for an H linear over the ensemble; one transform per distinct
  // (location, vertical coordinates).
  util::Timer timer(classname(), "lpfObsSpaceStage");
  typedef GeometryIterator<OBS> ObservationIterator_;
  const size_t ns = this->obspaces_.size();
  const double miss = util::missingValue<double>();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Index nm = static_cast<Eigen::Index>(nens_);

  // (lon, lat, vertical coordinate of "obs localizations") of every serial observation, and
  // its "lpf vertical localizations" coordinate (per level only)
  std::vector<std::vector<eckit::geometry::Point3>> where(ns);
  for (size_t jj = 0; jj < ns; ++jj) {
    const size_t size = this->ombSerial_[jj].size();
    size_t nlocs = 0;
    for (ObservationIterator_ it = this->obspaces_[jj].begin();
         it != this->obspaces_[jj].end(); ++it) ++nlocs;
    if (nlocs == 0) continue;
    if (size % nlocs != 0) {
      throw eckit::BadValue("lpf two-stage: departures of " + this->obspaces_[jj].obsname() +
                            " are not a multiple of its locations", Here());
    }
    const size_t nv = size / nlocs;
    where[jj].reserve(size);
    size_t jloc = 0;
    for (ObservationIterator_ it = this->obspaces_[jj].begin();
         it != this->obspaces_[jj].end(); ++it, ++jloc) {
      const eckit::geometry::Point3 loc = *it;
      for (size_t v = 0; v < nv; ++v) {
        double vc;
        if (!this->obsloc().verticalCoordinate(jj, jloc * nv + v, vc)) vc = nan;
        where[jj].emplace_back(loc[0], loc[1], vc);
      }
    }
  }
  auto vlpf = [&](size_t jj, size_t n) {
    return lpf_->perLevel ? lpfVobs_[jj][n] : nan;
  };

  // PF observations on this task: KD-tree of their positions on the sphere
  struct PfTrait {
    typedef eckit::geometry::Point3 Point;
    typedef size_t Payload;
  };
  typedef eckit::KDTreeMemory<PfTrait> PfTree;
  std::vector<std::pair<size_t, size_t>> pfo;   // (obs space, serial index)
  std::vector<typename PfTree::Value> points;
  for (size_t jj = 0; jj < ns; ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (!pf[jj][n]) continue;
      eckit::geometry::Point3 xyz;
      atlas::util::Earth::convertSphericalToCartesian(
        eckit::geometry::Point2(where[jj][n][0], where[jj][n][1]), xyz);
      points.emplace_back(xyz, pfo.size());
      pfo.emplace_back(jj, n);
    }
  }
  PfTree tree;
  if (!points.empty()) tree.build(points.begin(), points.end());
  const double radius = atlas::util::Earth::radius();
  const double halfAngle = std::min(0.5 * lpf_->cutoff / radius, 1.5707963267948966);
  const double chord = 2.0 * radius * std::sin(halfAngle);   // search radius in 3D
  const Eigen::MatrixXf & Yorig = this->Yb_->data();

  // the other assimilated observations, grouped by (lon, lat, vertical coordinates)
  struct Other {
    double lon, lat, vloc, vlpf;
    size_t jj, n;
  };
  std::vector<Other> others;
  for (size_t jj = 0; jj < ns; ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (pf[jj][n] || this->ivarSerial_[jj][n] == miss || this->ombSerial_[jj][n] == miss) {
        continue;
      }
      others.push_back({where[jj][n][0], where[jj][n][1], where[jj][n][2], vlpf(jj, n), jj, n});
    }
  }
  // NaN-safe ordering and equality of the grouping key
  auto keyLess = [](double a, double b) {
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
    return a < b;
  };
  auto keyEq = [](double a, double b) {return (std::isnan(a) && std::isnan(b)) || a == b;};
  std::sort(others.begin(), others.end(), [&](const Other & a, const Other & b) {
    if (!keyEq(a.lon, b.lon)) return keyLess(a.lon, b.lon);
    if (!keyEq(a.lat, b.lat)) return keyLess(a.lat, b.lat);
    if (!keyEq(a.vloc, b.vloc)) return keyLess(a.vloc, b.vloc);
    return keyLess(a.vlpf, b.vlpf);
  });

  size_t ngroups = 0, nchanged = 0;
  Eigen::VectorXd w;
  Eigen::MatrixXd T;
  for (size_t g0 = 0; g0 < others.size(); ) {
    size_t g1 = g0 + 1;
    const Other & o = others[g0];
    while (g1 < others.size() && keyEq(others[g1].lon, o.lon) && keyEq(others[g1].lat, o.lat) &&
           keyEq(others[g1].vloc, o.vloc) && keyEq(others[g1].vlpf, o.vlpf)) ++g1;
    ++ngroups;
    // PF observations around o and their factors
    std::vector<size_t> q;
    std::vector<double> fq;
    if (!points.empty()) {
      eckit::geometry::Point3 xyz;
      atlas::util::Earth::convertSphericalToCartesian(eckit::geometry::Point2(o.lon, o.lat),
                                                      xyz);
      const auto close = tree.findInSphere(xyz, chord);
      const eckit::geometry::Point3 po(o.lon, o.lat, o.vloc);
      for (const auto & c : close) {
        const size_t k = c.payload();
        const size_t jq = pfo[k].first, nq = pfo[k].second;
        double f = this->obsloc().computeLocalization(
                     po, eckit::geometry::Point3(where[jq][nq][0], where[jq][nq][1],
                                                 where[jq][nq][2]), jq);
        if (f > 0.0 && lpf_->perLevel && lpfVertUsed_[jq]) {
          f *= lpfVertLoc_->computeLocalization(eckit::geometry::Point3(0.0, 0.0, o.vlpf),
                                                eckit::geometry::Point3(0.0, 0.0,
                                                                        lpfVobs_[jq][nq]), jq);
        }
        if (f > 0.0) {
          q.push_back(k);
          fq.push_back(f);
        }
      }
    }
    if (!q.empty()) {
      const Eigen::Index nq = static_cast<Eigen::Index>(q.size());
      Eigen::VectorXd dy(nq), iv(nq);
      Eigen::MatrixXd Ypf(nm, nq);
      for (Eigen::Index k = 0; k < nq; ++k) {
        const size_t jq = pfo[q[k]].first, n = pfo[q[k]].second;
        dy(k) = this->ombSerial_[jq][n];
        iv(k) = this->ivarSerial_[jq][n] * fq[k];
        Ypf.col(k) = Yorig.col(this->Yb_->serialOffset(jq) + n).template cast<double>();
      }
      const lpf::Result res = lpf::weights(dy, Ypf, iv, lpf_->target, lpf_->maxSteps,
                                           lpf_->rotations, w, T, lpf_->limitLast);
      ++lpfPoints_;
      lpfSteps_ += res.steps;
      lpfLeft_ += res.unassimilated;
      if (res.unassimilated > 0.0) ++lpfLimited_;
      lpfMinNeff_ = std::min(lpfMinNeff_, res.minNeff);
      // apply to every observation of the group
      for (size_t g = g0; g < g1; ++g) {
        const size_t jj = others[g].jj, n = others[g].n;
        const size_t col = this->Yb_->serialOffset(jj) + n;
        const Eigen::VectorXd y0 = Yorig.col(col).template cast<double>();
        omb2[jj][n] -= w.dot(y0);
        Yb2.data().col(col) = (T.transpose() * y0).template cast<float>();
        auto modulated = [&](DeparturesEnsemble_ & dst, const DeparturesEnsemble_ & src) {
          const Eigen::Index rows = src.data().rows();
          ASSERT(rows % nm == 0);
          const Eigen::Index nq2 = rows / nm;
          const size_t c2 = src.serialOffset(jj) + n;
          Eigen::VectorXd h(nm);
          for (Eigen::Index ieig = 0; ieig < nq2; ++ieig) {
            for (Eigen::Index iens = 0; iens < nm; ++iens) {
              h(iens) = src.data()(iens * nq2 + ieig, c2);
            }
            const Eigen::VectorXd ht = T.transpose() * h;
            for (Eigen::Index iens = 0; iens < nm; ++iens) {
              dst.data()(iens * nq2 + ieig, c2) = static_cast<float>(ht(iens));
            }
          }
        };
        if (HZ2) modulated(*HZ2, *HZb_);
        for (size_t b = 0; b < HZband2.size(); ++b) modulated(*HZband2[b], *HZband_[b]);
        ++nchanged;
      }
    }
    g0 = g1;
  }
  std::vector<size_t> v{others.size(), ngroups, nchanged};
  for (size_t & x : v) this->geometry_.getComm().allReduceInPlace(x, eckit::mpi::sum());
  Log::info() << "lpf two-stage: priors of " << v[2] << " of " << v[0]
              << " other observations changed by the PF stage (" << v[1]
              << " distinct locations; summed over tasks, halo copies included)" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfTwoStageUpdate(const IncrementSet_ & bkg_pert,
                                                                 IncrementSet_ & ana_pert) {
  // Stage 1: the local particle filter with the PF observations, from the members: at every
  // grid point (or model level) x' = x + X_b w, X' = X_b T (bands: X_b' = X_b T), and the
  // priors of the other observations transformed alike (lpfObsSpaceStage).
  // Stage 2: this solver (LETKF/GETKF, hybrid, SDL) with the other observations on X'.
  // Then the PF mean shift is added and the posterior inflation (rtps, rtpp) is applied
  // relative to the background, as for a single update.
  util::Timer timer(classname(), "lpfTwoStageUpdate");
  ASSERT(lpf_ && lpf_->twoStage);
  if (!this->sparseLoc_) {
    throw eckit::BadValue("lpf two-stage needs 'sparse localization: true'", Here());
  }
  if (this->useNergerRegulation()) {
    throw eckit::NotImplemented("lpf two-stage with Nerger regulation", Here());
  }
  if (pertUpdateBands_) {
    throw eckit::NotImplemented("lpf two-stage with 'scale dependent localization.perturbation "
                                "update: bands'", Here());
  }
  this->checkObsSpaceFinite();
  this->prepareLocalObservations();
  lpfResetStats();
  lpfPrepareLevels();
  std::vector<std::vector<char>> pf;
  if (lpfSelectObservations(pf) == 0) {
    Log::info() << "lpf two-stage: no observation for the particle filter, the solver alone"
                << std::endl;
    ensembleUpdate(bkg_pert, ana_pert);
    return;
  }
  const size_t nlev = lpfZlev_.size();

  // ---- stage 1, model space: X' (mid, bands bandMid) and the mean shifts ----
  IncrementSet_ mid(bkg_pert, true);
  std::vector<std::unique_ptr<IncrementSet_>> bandMid;
  for (const auto & bp : bandPert_) bandMid.push_back(std::make_unique<IncrementSet_>(*bp, true));
  std::vector<std::vector<Eigen::VectorXd>> shift;   // [grid point][time], empty: none
  std::vector<std::vector<Eigen::Index>> levelRows;
  std::vector<int> tr;
  std::vector<Eigen::VectorXd> was;
  std::vector<Eigen::MatrixXd> Was;
  auto transformRows = [&](const Eigen::MatrixXd & X, Eigen::MatrixXd & Xt, Eigen::VectorXd * d) {
    Xt = X;
    if (d) *d = Eigen::VectorXd::Zero(X.rows());
    for (size_t g = 0; g < tr.size(); ++g) {
      if (tr[g] < 0) continue;
      if (!lpf_->perLevel) {
        Xt = X * Was[tr[g]];
        if (d) *d = X * was[tr[g]];
        continue;
      }
      for (const Eigen::Index r : levelRows[g]) {
        Xt.row(r) = X.row(r) * Was[tr[g]];
        if (d) (*d)(r) = X.row(r).dot(was[tr[g]]);
      }
    }
  };
  {
    util::Timer timer2(classname(), "lpfTwoStage model space");
    for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
      shift.emplace_back();
      const LocalObservations lo = lpfLocal(i, &pf);
      if (lo.size() == 0) continue;
      if (lpf_->perLevel) lpfLevelRows(bkg_pert, i, levelRows);
      lpfPointTransforms(lo, levelRows, tr, was, Was);
      if (std::count(tr.begin(), tr.end(), -1) == static_cast<std::ptrdiff_t>(tr.size())) {
        continue;
      }
      for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
        Eigen::MatrixXd Xb, Xt;
        Eigen::VectorXd d;
        bkg_pert.packEigen(Xb, i, itime);
        transformRows(Xb, Xt, &d);
        mid.setEigen(Xt, i, itime);
        shift.back().push_back(d);
        for (size_t b = 0; b < bandPert_.size(); ++b) {
          Eigen::MatrixXd Xg, Xgt;
          bandPert_[b]->packEigen(Xg, i, itime);
          transformRows(Xg, Xgt, nullptr);
          bandMid[b]->setEigen(Xgt, i, itime);
        }
      }
    }
  }
  lpfLogStats("two-stage, model space");

  // ---- stage 1, observation space: priors of the other observations ----
  lpfResetStats();
  auto Yb2 = std::make_unique<DeparturesEnsemble_>(*this->Yb_);
  std::unique_ptr<DeparturesEnsemble_> HZ2;
  if (HZb_) HZ2 = std::make_unique<DeparturesEnsemble_>(*HZb_);
  std::vector<std::unique_ptr<DeparturesEnsemble_>> HZband2;
  for (const auto & h : HZband_) HZband2.push_back(std::make_unique<DeparturesEnsemble_>(*h));
  std::vector<std::vector<double>> omb2 = this->ombSerial_;
  lpfObsSpaceStage(pf, *Yb2, HZ2.get(), HZband2, omb2);
  lpfLogStats("two-stage, observation priors");

  // ---- stage 2: the solver with the other observations on X' ----
  const double miss = util::missingValue<double>();
  std::vector<std::vector<double>> iv2 = this->ivarSerial_;
  for (size_t jj = 0; jj < pf.size(); ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (pf[jj][n]) iv2[jj][n] = miss;   // assimilated in stage 1
    }
  }
  Departures_ ombSave(this->omb_);
  auto ivSave = std::make_unique<Departures_>(*this->invVarR_);
  for (size_t jj = 0; jj < pf.size(); ++jj) {
    size_t k = 0;
    this->omb_[jj].deserialize(omb2[jj], k);
    k = 0;
    (*this->invVarR_)[jj].deserialize(iv2[jj], k);
  }
  std::swap(this->Yb_, Yb2);
  std::swap(HZb_, HZ2);
  std::swap(HZband_, HZband2);
  std::swap(bandPert_, bandMid);
  const eckit::LocalConfiguration inflSave = this->inflopt_;
  this->inflopt_.set("rtps", 0.0);
  this->inflopt_.set("rtpp", 0.0);
  auto restore = [&]() {
    this->inflopt_ = inflSave;
    std::swap(bandPert_, bandMid);
    std::swap(HZband_, HZband2);
    std::swap(HZb_, HZ2);
    std::swap(this->Yb_, Yb2);
    this->invVarR_ = std::move(ivSave);
    this->omb_ = ombSave;
  };
  try {
    ensembleUpdate(mid, ana_pert);
  } catch (...) {
    restore();
    throw;
  }
  restore();

  // ---- PF mean shift; posterior inflation relative to the background ----
  size_t ip = 0;
  for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i, ++ip) {
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xa, Xb;
      ana_pert.packEigen(Xa, i, itime);
      if (!shift[ip].empty()) Xa.colwise() += shift[ip][itime];
      const Eigen::VectorXd xa = Xa.rowwise().mean();
      Xa.colwise() -= xa;
      bkg_pert.packEigen(Xb, i, itime);
      oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
      oops::ETKF_updateAnalysis(Xa, xa);
      ana_pert.setEigen(Xa, i, itime);
    }
  }
  ASSERT(ip == shift.size());
}

}  // namespace oops
#endif  // OOPS_ASSIMILATION_AUGMENTEDLOCALENSEMBLESOLVER_H_
