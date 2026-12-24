/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LOCALENSEMBLESOLVER_H_
#define OOPS_ASSIMILATION_LOCALENSEMBLESOLVER_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"
#include "oops/assimilation/AdaptiveInflation.h"
#include "oops/assimilation/EFSOCalculator.h"
#include "oops/assimilation/EFSOMovingLocalization.h"
#include "oops/assimilation/EnKFBiasCorrection.h"
#include "oops/assimilation/LocalEnsembleDAConfig.h"
#include "oops/assimilation/LocalObservations.h"
#include "oops/assimilation/SubensembleSplitter.h"
#include "oops/base/Departures.h"
#include "oops/base/DeparturesEnsemble.h"
#include "oops/base/Geometry.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/LinearModel.h"
#include "oops/base/LocalIncrement.h"
#include "oops/base/Model.h"
#include "oops/base/ObsAuxControls.h"
#include "oops/base/ObsEnsemble.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/Observations.h"
#include "oops/base/Observers.h"
#include "oops/base/ObserversTLAD.h"
#include "oops/base/ObsLocalizations.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/State.h"
#include "oops/base/StateSet.h"
#include "oops/base/TrajectorySaver.h"
#include "oops/generic/PseudoLinearModelIncrement4D.h"
#include "oops/generic/PseudoModelState4D.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/interface/ModelAuxControl.h"
#include "oops/interface/ObsDataVector.h"
#include "oops/interface/ObsVector.h"
#include "oops/util/abor1_cpp.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "oops/util/Timer.h"

namespace oops {
  class Variables;

/// \brief Base class for local ensemble solvers
template <typename MODEL, typename OBS>
class LocalEnsembleSolver {
  typedef Observers<MODEL, OBS>       Observers_;
  typedef ObserversTLAD<MODEL, OBS>   ObserversTLAD_;
  typedef Departures<OBS>             Departures_;
  typedef DeparturesEnsemble<OBS>     DeparturesEnsemble_;
  typedef Geometry<MODEL>             Geometry_;
  typedef GeometryIterator<MODEL>     GeometryIterator_;
  typedef IncrementSet<MODEL>         IncrementSet_;
  typedef ObsAuxControls<OBS>         ObsAux_;
  typedef ObsAuxIncrements<OBS>       ObsAuxInc_;
  typedef ObsDataVector<OBS, int>     ObsDataInt_;
  typedef ObsEnsemble<OBS>            ObsEnsemble_;
  typedef ObsError<OBS>               ObsError_;
  typedef ObsErrors<OBS>              ObsErrors_;
  typedef Observations<OBS>           Observations_;
  typedef ObsLocalizations<MODEL, OBS> ObsLocalizations_;
  typedef ObsSpaces<OBS>              ObsSpaces_;
  typedef PseudoModelState4D<MODEL>   PseudoModel_;
  typedef PseudoLinearModelIncrement4D<MODEL> PseudoLinearModel_;
  typedef State<MODEL>                State_;
  typedef StateSet<MODEL>             StateSet_;
  typedef State4D<MODEL>              State4D_;
  typedef Increment<MODEL>            Increment_;
  typedef Increment4D<MODEL>          Increment4D_;
  typedef LinearModel<MODEL>          LinearModel_;
  typedef Model<MODEL>                Model_;
  typedef ModelAuxControl<MODEL>      ModelAux_;
  typedef ModelAuxIncrement<MODEL>    ModelAuxInc_;
  typedef ObsDataVector<OBS, int>     ObsData_;
  typedef std::vector<std::shared_ptr<ObsData_>> ObsDataVec_;

 public:
  static const std::string classname() {return "oops::LocalEnsembleSolver";}

  /// initialize solver with \p obspaces, \p geometry, full \p config and \p nens ensemble size
  /// \p xbmean state is used if an implementation needs a reference state
  /// solver will use a list of analysis variables specified in \p incvars
  LocalEnsembleSolver(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                      const eckit::Configuration & config, size_t nens, const StateSet_ & xbmean,
                      const Variables & incvars);
  virtual ~LocalEnsembleSolver() = default;

  /// EnKF bias correction of the observers with "obs bias.enkf bc" (EnKFBiasCorrection): the
  /// coefficient update (written to their "obs bias.output file") and the inflation of their
  /// observation errors for the update. After computeHofX (and computeControlInnovations) of
  /// iteration 0, before measurementUpdate; does nothing without "enkf bc".
  /// \p writeOutput false: the posterior coefficients are not written (EFSO, preemptive
  /// forecast: they replay an assimilation and must not overwrite its output).
  void enkfBiasCorrection(const bool writeOutput = true) {
    if (!enkfbc_) enkfbc_ = std::make_unique<EnKFBiasCorrection<MODEL, OBS>>(
        obspaces_, observersconf_, enkfbcconf_);
    if (!enkfbc_->active()) return;
    enkfbc_->writeOutput(writeOutput);
    ASSERT(R_ && invVarR_ && Yb_);
    typename EnKFBiasCorrection<MODEL, OBS>::ObsCovarianceParts parts;
    obsBackgroundCovariance(parts);
    enkfbc_->update(omb_, parts, *invVarR_, *R_, geometry_.getComm());
    posteriorObsAux_ = enkfbc_->posterior();
  }
  /// The bias with the posterior coefficients (null without EnKF bias correction)
  std::shared_ptr<const ObsAux_> posteriorObsAux() const {return posteriorObsAux_;}
  /// Bias of the H(x) of this solver (e.g. the posterior observer): \p aux instead of the
  /// coefficients of the "obs bias.input file" (null: those)
  void setObsAux(std::shared_ptr<const ObsAux_> aux) {obsAuxOverride_ = std::move(aux);}

  /// computes ensemble H(\p xx), returns mean H(\p xx), saves as hofx \p iteration
  virtual Observations_ computeHofX(const StateSet_ & xx, size_t iteration,
                      bool readFromDisk);

  /// Dual-resolution control member: replace the innovations by those of the control member
  /// \p xc, observed on its own geometry \p ctlGeom (e.g. higher resolution than the ensemble):
  /// omb_ = y - H(xc). Must be called after computeHofX for the same \p iteration. The QC flags,
  /// obs errors and obs bias of H(xc) replace those saved for H(xbmean); observations rejected
  /// by the earlier ensemble H(x) remain rejected. Saves H(xc) as hofx_control<iteration>, or
  /// reads it from there if \p readFromDisk. Returns H(xc) (masked).
  Observations_ computeControlInnovations(const Geometry_ & ctlGeom, const StateSet_ & xc,
                                          size_t iteration, bool readFromDisk);

  /// update background ensemble \p bg to analysis ensemble \p an for all points on this PE
  virtual void measurementUpdate(const IncrementSet_ & bg,
                                 IncrementSet_ & an);

  /// Spatially varying adaptive prior inflation ("local ensemble DA.adaptive inflation",
  /// AdaptiveInflation): the Bayesian update of the inflation fields of \p infl at every grid
  /// point of this task from the local observations, with the prior (inflated) ensemble
  /// perturbations \p bg and their H(x) perturbations, as DART filter_assim with inf_flavor 2
  /// or 5 (prior inflation). The same for every solver, before or after measurementUpdate:
  /// at a grid point the local observations update each state value's inflation in turn
  /// (serial order of the obs spaces), with the localization factor rho and the prior
  /// correlation of the observation and the value, gamma = rho |corr|. Unlike DART, where each
  /// observation's prior is the one after the earlier observations, all observations use the
  /// background H(x) (as the LETKF uses them).
  void updateAdaptiveInflation(const IncrementSet_ & bg, AdaptiveInflation<MODEL> & infl) const;

  /// Hook called once on every task at the start of measurementUpdate(bg, an), after all
  /// innovations (including those of a control member) and masks are final. Solvers can use it
  /// for set-up that needs global reductions over the observations. Default: nothing, but
  /// refuse a hybrid (static ensemble) configuration, which only the deterministic GETKF uses.
  /// Stop with the obs space name if the innovations, obs errors or H(x) perturbations hold
  /// non-finite values: NaN/Inf are not missing values, so they pass QC and the assimilated
  /// mask and would turn the analysis into NaN. Called once on every task before the update.
  virtual void checkObsSpaceFinite() const {
    checkFiniteDepartures(omb_, "innovations (y - H(x))");
    checkFiniteDepartures(*invVarR_, "obs error inverse variances");
    for (size_t iens = 0; iens < Yb_->size(); ++iens) {
      checkFiniteDepartures(Yb_->getData(iens),
                            "H(x) perturbations of member " + std::to_string(iens + 1));
    }
  }

  /// Restrict the assimilated mask to observations with valid values in every obs-space
  /// perturbation of the solver other than Yb_ (e.g. modulated or static columns), after the
  /// mask has been rebuilt (computeControlInnovations). Default: nothing.
  virtual void maskWithSolverPerturbations() {}

  /// Background covariance of the observation priors as the update uses it, for the EnKF bias
  /// correction: the members' perturbations with the prior multiplicative inflation (the hybrid
  /// solvers weight them and add the static part)
  virtual void obsBackgroundCovariance(
      typename EnKFBiasCorrection<MODEL, OBS>::ObsCovarianceParts & parts) {
    ASSERT(Yb_ && Yb_->size() > 1);
    parts.clear();
    parts.emplace_back(Yb_.get(), inflopt_.getDouble("mult", 1.0) / (Yb_->size() - 1.0));
  }

  virtual void prepareUpdate() {
    if (hybridRequested_) {
      throw eckit::NotImplemented("`local ensemble DA.hybrid` (static ensemble) is only "
                                  "implemented for the deterministic LETKF and GETKF", Here());
    }
    if (sdlRequested_) {
      throw eckit::NotImplemented("`local ensemble DA.scale dependent localization` is only "
                                  "implemented for the deterministic LETKF and GETKF", Here());
    }
  }

  /// update background ensemble \p bg to analysis ensemble \p an at a grid point location \p i
  virtual void measurementUpdate(const Eigen::VectorXd &,
                                 const ObsErrors_ &,
                                 const Departures_ &,
                                 const IncrementSet_ &,
                                 const GeometryIterator_ &,
                                 IncrementSet_ &) = 0;

  /// Local update at grid point \p i from the local observations \p lo (sparse localization,
  /// "local ensemble DA.sparse localization"); only for solvers that return true from
  /// sparseLocalUpdateAvailable
  virtual void sparseLocalUpdate(const LocalObservations &, const IncrementSet_ &,
                                 const GeometryIterator_ &, IncrementSet_ &) {
    throw eckit::NotImplemented("sparse local update not implemented for this solver", Here());
  }
  /// The solver implements sparseLocalUpdate for the current options
  virtual bool sparseLocalUpdateAvailable() const {return false;}

  /// copy \p an[\p i] = \p bg[\p i] (e.g. when there are no local observations to update state)
  virtual void copyLocalIncrement(const IncrementSet_ & bg,
                                  const GeometryIterator_ & i,
                                  IncrementSet_ & an) const;

  /// apply posterior inflation to a local ensemble
  void posteriorInflation(const Eigen::MatrixXd & Xb, Eigen::MatrixXd & Xa) const;

  /// accessor to obs localizations
  const ObsLocalizations_ & obsloc() const {return *obsloc_;}

  // ---- ensemble forecast sensitivity to observations (EnsembleForecastSensitivity) ----

  /// \brief Stops with a message if this solver, as configured, has no EFSO (\p method
  /// "preemptive" or "ensemble"); "preemptive" also checks the preemptive forecast.
  virtual void checkImpactSupported(const std::string & method) const {
    throw eckit::NotImplemented("EFSO and the preemptive forecast are implemented for the "
                                "deterministic LETKF and GETKF only", Here());
  }

  /// \brief EFSO: impact of every assimilated observation on a forecast-error norm.
  /// \details Loops over the grid points as measurementUpdate does, with the same observation
  /// localization (and Nerger regulation), and adds the impacts of the local observations to
  /// \p efso. \p fcPert holds the forecast perturbations at the verification time: from the
  /// background members for method "preemptive", from the analysis members for "ensemble".
  /// \p gradient is (1/2) C (e_a + e_b); \p termOfVariable gives the EFSO term (index into
  /// efso.terms()) of each increment variable; variables not listed are left out.
  /// \p moving (if active): moving localization, the local observations of each grid point
  /// are those of its upstream point (needs sparse localization at any location).
  void computeImpact(const IncrementSet_ & fcPert, const Increment_ & gradient,
                     const std::map<std::string, std::size_t> & termOfVariable,
                     EFSOCalculator<OBS> & efso, const std::string & method,
                     const efso::MovingLocalization<MODEL> & moving =
                         efso::MovingLocalization<MODEL>());

  /// \brief Method "ensemble": reads the analysis members' H(x) (groups <prefix><i>).
  void readPosteriorHofX(const std::string & prefix, size_t nens);

  /// \brief A gradient increment at grid point \p i, split by term: (nval x nterm), zero
  /// outside each term. Rows follow the layout of Increment::getLocal(i).
  Eigen::MatrixXd localGradient(const Increment_ & gradient, const GeometryIterator_ & i,
                                const std::map<std::string, std::size_t> & termOfVariable,
                                std::size_t nterm) const;

  /// \brief obs - mean(H(x)) and the mask of the assimilated observations.
  const Departures_ & omb() const {return omb_;}
  Departures_ assimilatedMask() const {
    Departures_ mask(obspaces_);
    mask.ones();
    applyAssimilatedMask(mask);
    return mask;
  }
  /// \brief The members' H(x) perturbations (raw, members x serial values) and the inverse
  /// observation-error variances of the assimilated observations (missing elsewhere), after
  /// computeHofX and the EnKF bias correction: the observations of the preemptive forecast with
  /// flow-dependent localization.
  const DeparturesEnsemble_ & obsPerturbations() const {ASSERT(Yb_); return *Yb_;}
  const Departures_ & assimilatedInverseVariance() const {ASSERT(invVarR_); return *invVarR_;}
  bool useLinearObserver() const { return useLinearObserver_; }
  bool useControl() const { return useControl_; }

  /// Enable Nerger et al. 2012 observation localization regulation
  bool useNergerRegulation() const { return useNergerRegulation_; }

 protected:
  const Geometry_  & geometry_;   ///< Geometry associated with the updated states
  const ObsSpaces_ & obspaces_;   ///< ObsSpaces used in the update
  Departures_ omb_;               ///< obs - mean(H(x)); set in computeHofX method
  std::unique_ptr<DeparturesEnsemble_> Yb_;   ///< ensemble perturbations in the observation space;
                                              ///< set in computeHofX method
  std::unique_ptr<ObsErrors_>  R_;         ///< observation errors, set in computeHofX method
  std::unique_ptr<EnKFBiasCorrection<MODEL, OBS>> enkfbc_;   ///< EnKF bias correction
  /// EnKF bias correction: keep the predictors of the H(x) just computed (iteration 0)
  void keepEnKFBCPredictors(const size_t iteration, const std::string & source) {
    if (iteration != 0) return;
    if (!enkfbc_) enkfbc_ = std::make_unique<EnKFBiasCorrection<MODEL, OBS>>(
        obspaces_, observersconf_, enkfbcconf_);
    if (enkfbc_->active()) enkfbc_->keepPredictors(source);
  }
  /// H(x) read from disk: the observation errors (and with them the QC: missing errors) of
  /// the update are those after the filters of H(mean(Xb)), which the run that wrote the files
  /// saved as EffectiveError<iteration>. The group "ObsError" holds those of the last H(x) of
  /// that run: with "do posterior observer" those of the posterior (iteration 1), after its
  /// filters. Without EffectiveError<iteration> (no filters, an older run) "ObsError" is used.
  void readUpdateObsErrors(const size_t iteration) {
    const std::string group = "EffectiveError" + std::to_string(iteration);
    for (size_t jj = 0; jj < obspaces_.size(); ++jj) {
      // only a missing group falls back to ObsError: an error reading a group that is there
      // (a variable missing, a read failure) stops the run (catching every exception here
      // would have assimilated with the wrong errors after a warning)
      if (!obspaces_[jj].has(group)) {
        Log::warning() << "H(x) read from disk: " << obspaces_[jj].obsname() << " has no "
                       << group << ", the obs errors are those of ObsError" << std::endl;
        continue;
      }
      const ObsVector<OBS> err(obspaces_[jj], group);
      (*R_)[jj].update(err);
      Log::info() << "H(x) read from disk: " << obspaces_[jj].obsname() << " obs errors from "
                  << group << std::endl;
    }
  }

  /// EnKF bias correction, H(x) read from disk: the predictors kept in the obs files
  void readEnKFBCPredictors(const size_t iteration) {
    if (iteration != 0) return;
    if (!enkfbc_) enkfbc_ = std::make_unique<EnKFBiasCorrection<MODEL, OBS>>(
        obspaces_, observersconf_, enkfbcconf_);
    if (enkfbc_->active()) enkfbc_->usePredictorsFromFiles();
  }
  std::shared_ptr<const ObsAux_> posteriorObsAux_;  ///< posterior bias (EnKF bias correction)
  std::shared_ptr<const ObsAux_> obsAuxOverride_;   ///< bias of the H(x), if not from the files
  std::unique_ptr<Departures_> invVarR_;   ///< inverse observation error variance for assimilated
                                           ///< observations; set in initializeAssimilatedMask
  std::vector<ObsDataInt_> qcflags_;  ///< quality control flags
  std::unique_ptr<ObserversTLAD_> linear_hofx_;  ///< linear observer
  eckit::LocalConfiguration inflopt_;
  int unperturbedIdx_;  ///< For stochastic filters: ensemble member index where obs are
                        ///< (optionally) unperturbed

  const StateSet_ & xbmean_;     ///< ensemble mean or a control member that will be used to
                                 ///< center the prior ensemble
  const Variables incvars_;
  const eckit::LocalConfiguration obsconf_;  ///< configuration for observations
  const eckit::LocalConfiguration observersconf_;  ///< configuration for observations.observers
  /// "local ensemble DA.enkf bias correction" (anchoring, tile size)
  const eckit::LocalConfiguration enkfbcconf_;
  std::unique_ptr<ObsLocalizations_> obsloc_;          ///< observation space localization

  bool doCrossValidation;  ///< cross validation trigger
  size_t nsubens_;  ///< no. of subensembles
  std::unique_ptr<oops::SubensembleSplitter> SubensembleSplitter_;  ///< pointer to splitter

  bool useNergerRegulation_;  ///< toggle for Nerger observation localisation regulation

  // ---- local observations without the dense obs-space vectors (sparse localization) ----
  bool sparseLoc_ = false;     ///< "local ensemble DA.sparse localization"
  bool checkSparse_ = false;   ///< "local ensemble DA.check sparse localization"
  std::vector<std::vector<double>> ombSerial_;    ///< omb_ serialized per obs space
  std::vector<std::vector<double>> ivarSerial_;   ///< invVarR_ (assimilated mask) serialized
  std::unique_ptr<Departures_> denseLoc_;         ///< work vector of the dense fallback

  /// Serialize omb_ and the assimilated inverse variances (once, before the grid-point loop)
  void prepareLocalObservations();
  /// Local observations of grid point \p i under \p loc, restricted to the obs spaces with
  /// \p used (null: all) and to the assimilated observations: serial indices per obs space
  /// (increasing) and their localization factors. Sparse localization where the obs space's
  /// localizations have it (and "sparse localization" is on), else the dense form for that
  /// obs space. \p centre (EFSO moving localization): localize around this location instead
  /// of the grid point, sparse form only.
  void localObservations(const GeometryIterator_ & i, const ObsLocalizations_ & loc,
                         const std::vector<bool> * used,
                         std::vector<std::vector<size_t>> & idx,
                         std::vector<std::vector<double>> & rho,
                         const eckit::geometry::Point3 * centre = nullptr);
  /// y - H(x) and the inverse variances times \p rhoR (R-localization) on \p idx
  LocalObservations gatherLocal(const std::vector<std::vector<size_t>> & idx,
                                const std::vector<std::vector<double>> & rhoR) const;

  // ---- local observation selection ("local ensemble DA.local observation selection") ----
  std::string selCriterion_;                  ///< "" (none), "localization" or "spread"
  size_t selMax_ = 0;                         ///< "max nobs" per grid point (0: no limit)
  std::vector<size_t> selMaxSpace_;           ///< [obs space] "max nobs per obs space" (0: none)
  size_t selPoints_ = 0, selBefore_ = 0, selAfter_ = 0;  ///< statistics
  /// Keep at most "max nobs" local observations (and at most "max nobs per obs space" of each
  /// obs space), the highest ranked by the criterion: "localization" the localization weight
  /// rho (ECMWF, Hamrud et al. 2015), "spread" the ensemble variance of H(x) over the localized
  /// obs error variance, sum_j Yb_j^2 rho / sigma_o^2 (the observations that reduce
  /// tr(P_a) most in ensemble space; Navarro, Buehner and Bedard, ECCC). Returns false (lo
  /// unchanged) when nothing is removed, else the kept positions (increasing) in \p keep.
  /// \p count: include in the statistics
  bool selectLocal(LocalObservations & lo, std::vector<size_t> & keep, bool count = true);
  /// Log the selection statistics (all tasks) and reset them
  void logSelection();

  void checkFiniteDepartures(const Departures_ & dep, const std::string & what) const {
    for (size_t jj = 0; jj < dep.size(); ++jj) {
      const double dot = dep[jj].dot_product_with(dep[jj]);   // global: same on all tasks
      if (!std::isfinite(dot)) {
        throw eckit::BadValue("LocalEnsembleSolver: non-finite " + what + " in obs space " +
                              obspaces_[jj].obsname(), Here());
      }
    }
  }

  /// Create a mask that excludes observations which will not be assimilated (e.g. failed QC) using
  /// a single ensemble member.
  void initializeAssimilatedMask() {
    // Inverse variances have missing values where obs have failed QC, though R_
    // is only valid for a single ensemble member
    invVarR_ = std::make_unique<Departures_>(R_->inverseVariance());
  }
  /// Update departures for assimilated observations by masking with \p mask
  /// (e.g. nonzero QC flags or missing obs) - should only be done in the
  /// computeHofX method.
  void updateAssimilatedMask(const Departures_ & mask) { invVarR_->mask(mask); }
  /// Apply the assimilated mask to a departures vector \p dep - missing values
  /// in the mask will become missing in the departures.
  void applyAssimilatedMask(Departures_ & dep) const { dep.mask(*invVarR_); }

  /// EFSO contributions (nloc x nterm) of the local observations at grid point \p i, given
  /// their departures, localized R (the dense ObsErrors or, sparse localization, the local
  /// diagonal), serial indices per obs space, the forecast perturbations and the local
  /// gradient (localGradient). Solvers with EFSO override these.
  virtual Eigen::MatrixXd localImpact(const Eigen::VectorXd &, const ObsErrors_ &,
                                      const std::vector<std::vector<size_t>> &,
                                      const IncrementSet_ &, const Eigen::MatrixXd &,
                                      const GeometryIterator_ &, const std::string &) {
    throw eckit::NotImplemented("EFSO is not implemented for this local ensemble solver",
                                Here());
  }
  virtual Eigen::MatrixXd localImpact(const Eigen::VectorXd &, const LocalDiagonalR &,
                                      const std::vector<std::vector<size_t>> &,
                                      const IncrementSet_ &, const Eigen::MatrixXd &,
                                      const GeometryIterator_ &, const std::string &) {
    throw eckit::NotImplemented("EFSO is not implemented for this local ensemble solver",
                                Here());
  }
  std::unique_ptr<DeparturesEnsemble_> Ya_;   ///< EFSO "ensemble": analysis perts in obs space
  /// Apply the assimilated mask to a observations vector \p obs - missing
  /// values in the mask will become missing in the observations.
  void applyAssimilatedMask(Observations_ & obs) const {
    for (size_t jobs = 0; jobs < obs.size(); ++jobs) {
      obs[jobs].mask((*invVarR_)[jobs]);
    }
  }
  /// Apply the non-linear observation operator to the background state \p xx and store the result
  /// in \p yy. If \ref useLinearObserver() returns true, the observation operator is also
  /// linearized about the background state \p xx (cf \ref applyLinearToPerturbations).
  void computeHofX4D(const eckit::Configuration & config, const StateSet_ & xx, Observations_ & yy,
                     const util::Duration & flength, const util::Duration & default_tstep,
                     const ObsAux_ & obsaux, const ModelAux_ & moderr,
                     ObsErrors_ & R, std::vector<ObsDataInt_> & qcflags);
  /// Runs a linear model on 4D perturbations from the ensemble mean ( \p xx - \ref xbmean_ ) and
  /// applies a linearized observation operator \ref linear_hofx_ to background departures in the
  /// ensemble \ref Yb_ at ensemble index \p iens .
  /// Intended for following the procedure from Shlyaeva, A., & Whitaker, J. S. (2018)
  /// https://doi.org/10.1029/2018MS001309 where the linearized observation operator is applied to
  /// ensemble perturbations. In more detail, the obs operator is linearized about the mean state
  /// (H^tilde in eq. 6) - this happens in \ref computeHofX4D when \ref useLinearObserver() returns
  /// true. This is applied to the ensemble perturbations from the mean (X) (Eq 6.). The result is
  /// added to the application of the nonlinear observation operator to the mean state (Eq. 5).
  void applyLinearToPerturbations(const Increment4D_ & dx, const util::Duration & flength,
                                  const util::Duration & default_tstep,
                                  const ObsAuxInc_ & obsauxinc, const ModelAuxInc_ & moderrinc,
                                  const PostProcessor<Increment_> & posttl,
                                  const PostProcessorTLAD<MODEL> & posttrajtl,
                                  Departures_ & tmpDeps);
  /// Read pre-calculated HofX \p y_mean_xb from disk for each observation ensemble member \p obsens
  /// of size \p nens at \p iteration.
  void readHofX(ObsEnsemble_ & obsens, const size_t nens, const size_t iteration,
                Observations_ & y_mean_xb);
  /// Return true if the config requests SVD for the inverse analysis error covariance
  /// decomposition, false if eigendecomposition is requested. The string can be either
  /// "singular value decomposition" or "svd" (case insensitive) for SVD, and "eigendecomposition"
  /// for eigendecomposition (also case insensitive and default).
  const bool svdRequested(const eckit::Configuration & config) {
    std::string method =
        config.getString("local ensemble DA.inverse analysis error covariance decomposition method",
                         "eigendecomposition");
    std::transform(method.begin(), method.end(), method.begin(), ::tolower);
    // Assert all alphabetic characters in string are lowercase
    assert(std::all_of(method.begin(), method.end(),
                       [](unsigned char c) { return !std::isalpha(c) || std::islower(c); }));
    return (method == "singular value decomposition" || method == "svd");
  }

 private:
  // compute local inverse R vector with optional Nerger regulation
  Departures_ computeNergerLocalR(const Departures_ & locvector) const;
  bool useLinearObserver_;
  /// "driver.use control member": the ensemble has been recentred on xbmean_ (the control on
  /// the ensemble geometry), so modulated (GETKF) H(x) perturbations are taken relative to
  /// H(xbmean_) rather than to the ensemble-mean H(x)
  bool useControl_;
  /// "local ensemble DA.hybrid" present (static ensemble hybrid covariance)
  bool hybridRequested_;
  /// "local ensemble DA.scale dependent localization" present
  bool sdlRequested_;
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
LocalEnsembleSolver<MODEL, OBS>::LocalEnsembleSolver(ObsSpaces_ & obspaces,
                                                     const Geometry_ & geometry,
                                                     const eckit::Configuration & config,
                                                     size_t nens,
                                                     const StateSet_ & xbmean,
                                                     const Variables & incvars)
  : geometry_(geometry),
    obspaces_(obspaces),
    omb_(obspaces_),
    inflopt_(config.getSubConfiguration("local ensemble DA.inflation")),
    xbmean_(xbmean),
    incvars_(incvars),
    obsconf_(config, "observations"),
    observersconf_(obsconf_, "observers"),
    enkfbcconf_(config.getSubConfiguration("local ensemble DA.enkf bias correction")),
    nsubens_(1) {
  // keys and combination of methods checked in one place, and the method logged
  localens::checkConfiguration(config);
  Log::info() << localens::summary(config);

  // initialize and print options

  useLinearObserver_ = config.getBool("local ensemble DA.use linear observer", false);
  useControl_ = config.getBool("driver.use control member", false);
  hybridRequested_ = config.has("local ensemble DA.hybrid");
  sdlRequested_ = config.has("local ensemble DA.scale dependent localization");
  if (config.has("local ensemble DA.unperturbed obs ensemble member index")) {
    unperturbedIdx_ = config.getInt("local ensemble DA.unperturbed obs ensemble member index");
    if (unperturbedIdx_ < 0 || unperturbedIdx_ >= static_cast<int>(nens)) {
      const std::string e = "unperturbed obs ensemble member index out of bounds " +
                            std::to_string(unperturbedIdx_) + " for ensemble size " +
                            std::to_string(nens) + "\nMust be in the closed interval [0, " +
                            std::to_string(nens - 1) + "]";
      oops::Log::error() << e << std::endl;
      throw eckit::BadParameter(e);
    }
  } else {
    unperturbedIdx_ = -1;  // no unperturbed member
  }
  useNergerRegulation_ = config.getBool("local ensemble DA.use nerger regulation", false);
  sparseLoc_ = config.getBool("local ensemble DA.sparse localization", false);
  checkSparse_ = config.getBool("local ensemble DA.check sparse localization", false);
  if (config.has("local ensemble DA.local observation selection")) {
    const eckit::LocalConfiguration sel(config, "local ensemble DA.local observation selection");
    selCriterion_ = sel.getString("criterion", "localization");
    if (selCriterion_ != "localization" && selCriterion_ != "spread") {
      throw eckit::BadValue("local observation selection.criterion must be localization or "
                            "spread", Here());
    }
    selMax_ = sel.getUnsigned("max nobs", 0);
    selMaxSpace_.assign(obspaces_.size(), 0);
    if (sel.has("max nobs per obs space")) {
      const eckit::LocalConfiguration per(sel, "max nobs per obs space");
      for (const std::string & name : per.keys()) {
        size_t jj = 0;
        while (jj < obspaces_.size() && obspaces_[jj].obsname() != name) ++jj;
        if (jj == obspaces_.size()) {
          throw eckit::BadValue("local observation selection: no obs space named " + name,
                                Here());
        }
        selMaxSpace_[jj] = per.getUnsigned(name);
      }
    }
    if (!sparseLoc_) {
      throw eckit::BadValue("local observation selection needs `sparse localization: true`",
                            Here());
    }
    if (useNergerRegulation_) {
      throw eckit::NotImplemented("local observation selection with Nerger regulation", Here());
    }
    Log::info() << "Local observation selection: criterion " << selCriterion_ << ", max nobs "
                << selMax_ << (sel.has("max nobs per obs space") ? ", per obs space limits" : "")
                << std::endl;
  }
  if (sparseLoc_) {
    Log::info() << "Sparse localization: local observations from the localizations' sparse "
                << "form where available" << (checkSparse_ ? ", checked against the dense form"
                                                         : "") << std::endl;
  }
  Log::info() << "Nerger et al. (2012) observation localization regulation: " <<
                 (useNergerRegulation_ ? "ON" : "OFF (default)") << std::endl;
  Log::info() << "Multiplicative inflation will be applied with multCoeff=" <<
                 inflopt_.getDouble("mult", 1.0) << std::endl;
  const double rtpp = inflopt_.getDouble("rtpp", 0.0);
  const double rtps = inflopt_.getDouble("rtps", 0.0);
  if (rtpp > 0.0 && rtpp <= 1.0) {
      Log::info() << "RTPP inflation will be applied with rtppCoeff=" <<
                    rtpp << std::endl;
  } else {
      Log::info() << "RTPP not applied: rtppCoeff is out of bounds (0,1], rtppCoeff="
                  << rtpp << std::endl;
  }
  if (rtps > 0.0) {
    Log::info() << "RTPS inflation will be applied with rtpsCoeff=" <<
                    rtps << std::endl;
  } else {
    Log::info() << "RTPS not applied: rtpsCoeff is <=0, rtpsCoeff="
                << rtps << std::endl;
  }
  for (size_t jj = 0; jj < obspaces_.size(); ++jj) {
    ObsDataInt_ qcflags(obspaces_[jj], obspaces_[jj].obsvariables());
    qcflags_.push_back(qcflags);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
typename LocalEnsembleSolver<MODEL, OBS>::Departures_
LocalEnsembleSolver<MODEL, OBS>::computeNergerLocalR(
  const Departures_ & locvector) const {
  // Nerger et al. (2012) observation localization regulation applied to R matrix
  // Currently only supports diagonal R

  Log::trace() << "LocalEnsembleSolver<MODEL, OBS>::computeNergerLocalR starting" << std::endl;

  if (!invVarR_) {
    oops::Log::error() << "invVarR_ not initialized before computeNergerLocalR. \n"
                       << "Fail because this implies that observation error is a \n"
                       << "correlated matrix not diagonal" << std::endl;
    throw std::logic_error("invVarR_ is null");
  }
  const Eigen::VectorXd invVarR_local = invVarR_->packEigen(locvector);
  const Eigen::MatrixXd Yb_local = this->Yb_->packEigen(locvector).template cast<double>();

  // VarP_i = (1/(nens-1)) * sum_m Yb[m]_i^2, or the diagonal of background covariance error
  // per local observation
  const Eigen::ArrayXd VarP_local = Yb_local.array().square().colwise().sum().transpose() /
                                     static_cast<double>(Yb_local.rows() - 1);

  // gammaNerger_i = VarP_i / VarR_i = VarP_i * invVarR_i, per local observation
  const Eigen::ArrayXd gammaNerger_local = VarP_local * invVarR_local.array();

  // betaNerger_i = 1 + gammaNerger_i * (1 - loc_i), per local observation
  const Eigen::ArrayXd loc_local = locvector.packEigen(locvector).array();
  const Eigen::ArrayXd betaNerger_arr = 1.0 + gammaNerger_local * (1.0 - loc_local);

  // Build nergerBeta Departures_: 1 at non-local obs, betaNerger_i at local obs positions
  Departures_ nergerBeta(obspaces_);
  nergerBeta.ones();
  const std::vector<std::vector<size_t>> localIndices =
      nergerBeta.maskAndSerialIndices(locvector);
  const std::vector<size_t> serialSizes = nergerBeta.serialSizes();
  std::vector<double> betaVec;
  betaVec.reserve(nergerBeta.serialSize());
  for (size_t ii = 0; ii < nergerBeta.size(); ++ii) {
    nergerBeta[ii].serialize(betaVec);
  }
  size_t iStart = 0;
  size_t iObs = 0;
  for (size_t ii = 0; ii < localIndices.size(); ++ii) {
    for (const size_t idx : localIndices[ii]) {
      betaVec[idx + iStart] = betaNerger_arr(iObs++);
    }
    iStart += serialSizes[ii];
  }
  ASSERT(iObs == static_cast<size_t>(betaNerger_arr.size()));
  size_t deserIdx = 0;
  for (size_t ii = 0; ii < nergerBeta.size(); ++ii) {
    nergerBeta[ii].deserialize(betaVec, deserIdx);
  }
  return nergerBeta;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::updateAdaptiveInflation(const IncrementSet_ & bg,
                                                              AdaptiveInflation<MODEL> & infl)
                                                              const {
  ASSERT(Yb_ && invVarR_);
  if (bg.time_size() != 1) {
    throw eckit::NotImplemented("adaptive inflation: one time slot (3D) only", Here());
  }
  const int nens = static_cast<int>(bg.ens_size());
  if (nens < 2) throw eckit::BadValue("adaptive inflation needs two members or more", Here());
  const inflation::Settings & set = infl.settings();
  const double miss = util::missingValue<double>();
  size_t npoints = 0, nupdates = 0;
  Eigen::MatrixXd X;
  for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
    Departures_ locvector(this->obspaces_);
    locvector.ones();
    this->obsloc().computeLocalization(i, locvector);
    this->applyAssimilatedMask(locvector);
    const Eigen::VectorXd rho = locvector.packEigen(locvector);
    if (rho.size() == 0) continue;
    const Eigen::VectorXd dy = omb_.packEigen(locvector);
    const Eigen::VectorXd iv = invVarR_->packEigen(locvector);
    const Eigen::MatrixXd Yb = Yb_->packEigen(locvector).template cast<double>();  // nens x nobs
    bg.packEigen(X, i, 0);                                                         // nvals x nens
    LocalIncrement gpMean = infl.mean().getLocal(i);
    LocalIncrement gpSd = infl.sd().getLocal(i);
    const LocalIncrement gpBase = infl.applied().getLocal(i);
    std::vector<double> lm = gpMean.getVals(), ls = gpSd.getVals();
    const std::vector<double> & lb = gpBase.getVals();
    ASSERT(lm.size() == static_cast<size_t>(X.rows()) && ls.size() == lm.size());
    ++npoints;
    for (Eigen::Index jv = 0; jv < X.rows(); ++jv) {
      if (lm[jv] == miss || ls[jv] == miss || lb[jv] == miss) continue;
      const Eigen::VectorXd xp = X.row(jv).transpose().array() - X.row(jv).mean();
      const double xvar = xp.squaredNorm();
      if (!(xvar > 0.0)) continue;
      for (Eigen::Index k = 0; k < rho.size(); ++k) {
        if (!(rho(k) > 0.0) || !(iv(k) > 0.0)) continue;
        const Eigen::VectorXd yp = Yb.col(k).array() - Yb.col(k).mean();
        const double yvar = yp.squaredNorm();
        if (!(yvar > 0.0)) continue;
        const double correl = std::max(-1.0, std::min(1.0, xp.dot(yp) / std::sqrt(xvar * yvar)));
        inflation::updateVarying(set, lm[jv], ls[jv], lb[jv], 0.0, yvar / (nens - 1.0),
                                 dy(k), 1.0 / iv(k), nens, rho(k), correl);
        ++nupdates;
      }
    }
    gpMean.setVals(lm);
    gpSd.setVals(ls);
    infl.mean().setLocal(gpMean, i);
    infl.sd().setLocal(gpSd, i);
  }
  Log::info() << "Adaptive inflation: " << nupdates << " updates at " << npoints
              << " grid points with observations (this task)" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::measurementUpdate
(const IncrementSet_ & bkg_pert, IncrementSet_ & ana_pert) {
  this->checkObsSpaceFinite();
  this->prepareUpdate();
  if (sparseLoc_ && !useNergerRegulation_ && this->sparseLocalUpdateAvailable()) {
    // local observations as indices and factors, without the dense obs-space vectors
    prepareLocalObservations();
    std::vector<std::vector<size_t>> idx;
    std::vector<std::vector<double>> rho;
    for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
      localObservations(i, this->obsloc(), nullptr, idx, rho);
      LocalObservations lo = gatherLocal(idx, rho);
      if (checkSparse_) {
        Departures_ locvector(this->obspaces_);
        locvector.ones();
        this->obsloc().computeLocalization(i, locvector);
        this->applyAssimilatedMask(locvector);
        const Eigen::VectorXd dyDense = this->omb_.packEigen(locvector);
        R_->localize(locvector);
        const Eigen::VectorXd ivDense = R_->local_invVarR();
        if (dyDense.size() != lo.dy.size() || ivDense.size() != lo.invVar.size() ||
            (lo.size() > 0 && ((dyDense - lo.dy).cwiseAbs().maxCoeff() >
                                 1.0e-12 * (1.0 + dyDense.cwiseAbs().maxCoeff()) ||
                               (ivDense - lo.invVar).cwiseAbs().maxCoeff() >
                                 1.0e-8 * (1.0 + ivDense.cwiseAbs().maxCoeff())))) {
          throw eckit::BadValue("sparse localization differs from the dense form at a grid "
                                "point: " + std::to_string(lo.size()) + " vs " +
                                std::to_string(dyDense.size()) + " local observations", Here());
        }
      }
      std::vector<size_t> keep;
      selectLocal(lo, keep);
      if (lo.size() == 0) {
        this->copyLocalIncrement(bkg_pert, i, ana_pert);
      } else {
        this->sparseLocalUpdate(lo, bkg_pert, i, ana_pert);
      }
    }
    logSelection();
    return;
  }
  if (!selCriterion_.empty()) {
    throw eckit::NotImplemented("local observation selection needs the sparse local update "
                                "(deterministic LETKF/GETKF, no Nerger regulation or cross "
                                "validation)", Here());
  }
  for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
    // create the local subset of observations
    Departures_ locvector(this->obspaces_);
    locvector.ones();
    this->obsloc().computeLocalization(i, locvector);
    this->applyAssimilatedMask(locvector);
    const Eigen::VectorXd local_omb_vec = this->omb_.packEigen(locvector);
    if (local_omb_vec.size() == 0) {
      // no obs. so no need to update Wa_ and wa_
      // ana_pert[i] = bkg_pert[i]
      this->copyLocalIncrement(bkg_pert,
                               i,
                               ana_pert);
    } else {
      if (useNergerRegulation_) {
        const Departures_ localizationMask(locvector);
        const Departures_ nergerBeta = this->computeNergerLocalR(locvector);
        ASSERT(locvector.serialSize() == nergerBeta.serialSize());
        locvector /= nergerBeta;
        locvector.mask(localizationMask);
    }
    R_->localize(locvector);

    this->measurementUpdate(local_omb_vec,
                            *R_,
                            locvector,
                            bkg_pert,
                            i,
                            ana_pert);
  }
}
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::prepareLocalObservations() {
  util::Timer timer(classname(), "prepareLocalObservations");
  ombSerial_.assign(obspaces_.size(), std::vector<double>());
  ivarSerial_.assign(obspaces_.size(), std::vector<double>());
  for (size_t jj = 0; jj < obspaces_.size(); ++jj) {
    omb_[jj].serialize(ombSerial_[jj]);
    (*invVarR_)[jj].serialize(ivarSerial_[jj]);
    ASSERT(ombSerial_[jj].size() == ivarSerial_[jj].size());
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::localObservations(const GeometryIterator_ & i,
                                                        const ObsLocalizations_ & loc,
                                                        const std::vector<bool> * used,
                                                        std::vector<std::vector<size_t>> & idx,
                                                        std::vector<std::vector<double>> & rho,
                                                        const eckit::geometry::Point3 * centre) {
  const double miss = util::missingValue<double>();
  const size_t nspaces = obspaces_.size();
  ASSERT(ombSerial_.size() == nspaces);
  idx.assign(nspaces, std::vector<size_t>());
  rho.assign(nspaces, std::vector<double>());
  std::vector<size_t> index;
  std::vector<double> value;
  std::vector<double> dense;
  for (size_t jj = 0; jj < nspaces; ++jj) {
    if (used && !(*used)[jj]) continue;
    const std::vector<double> & omb = ombSerial_[jj];
    const std::vector<double> & ivar = ivarSerial_[jj];
    auto assimilated = [&](size_t n) {return ivar[n] != miss && omb[n] != miss;};
    size_t size = 0;
    const bool sparse = centre ? loc.computeLocalizationSparse(*centre, jj, index, value, size)
                               : (sparseLoc_ && loc.computeLocalizationSparse(i, jj, index,
                                                                             value, size));
    if (centre && !sparse) {
      throw eckit::NotImplemented("EFSO moving localization: the localizations of obs space " +
                                  obspaces_[jj].obsname() + " have no sparse form at a "
                                  "location", Here());
    }
    if (sparse) {
      if (size != omb.size()) {
        throw eckit::BadValue("sparse localization: obs space " + obspaces_[jj].obsname() +
                              " has " + std::to_string(omb.size()) + " values, the "
                              "localization " + std::to_string(size), Here());
      }
      idx[jj].reserve(index.size());
      rho[jj].reserve(index.size());
      for (size_t k = 0; k < index.size(); ++k) {
        ASSERT(k == 0 || index[k] > index[k - 1]);
        if (assimilated(index[k])) {
          idx[jj].push_back(index[k]);
          rho[jj].push_back(value[k]);
        }
      }
    } else {
      // dense form, this obs space only
      if (!denseLoc_) {
        denseLoc_ = std::make_unique<Departures_>(obspaces_);
      }
      loc.computeLocalization(i, jj, (*denseLoc_)[jj]);
      dense.clear();
      (*denseLoc_)[jj].serialize(dense);
      ASSERT(dense.size() == omb.size());
      for (size_t n = 0; n < dense.size(); ++n) {
        if (dense[n] != miss && assimilated(n)) {
          idx[jj].push_back(n);
          rho[jj].push_back(dense[n]);
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
LocalObservations LocalEnsembleSolver<MODEL, OBS>::gatherLocal(
    const std::vector<std::vector<size_t>> & idx,
    const std::vector<std::vector<double>> & rhoR) const {
  LocalObservations lo;
  lo.idx = idx;
  size_t n = 0;
  for (const auto & v : idx) n += v.size();
  lo.dy.resize(n);
  lo.invVar.resize(n);
  lo.rho.resize(n);
  lo.ivar0.resize(n);
  size_t col = 0;
  for (size_t jj = 0; jj < idx.size(); ++jj) {
    ASSERT(rhoR[jj].size() == idx[jj].size());
    for (size_t k = 0; k < idx[jj].size(); ++k) {
      if (!(rhoR[jj][k] > 0.0)) {
        throw eckit::BadValue("Localization weights must be positive (observation of obs space "
                              + obspaces_[jj].obsname() + ")", Here());
      }
      lo.dy[col] = ombSerial_[jj][idx[jj][k]];
      lo.ivar0[col] = ivarSerial_[jj][idx[jj][k]];
      lo.rho[col] = rhoR[jj][k];
      lo.invVar[col] = rhoR[jj][k] * lo.ivar0[col];
      ++col;
    }
  }
  return lo;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
bool LocalEnsembleSolver<MODEL, OBS>::selectLocal(LocalObservations & lo,
                                                  std::vector<size_t> & keep, bool count) {
  keep.clear();
  const size_t n = lo.size();
  if (selCriterion_.empty() || n == 0) return false;
  if (count) {
    ++selPoints_;
    selBefore_ += n;
  }
  // is any limit exceeded?
  bool exceeded = selMax_ > 0 && n > selMax_;
  for (size_t jj = 0; jj < lo.idx.size() && !exceeded; ++jj) {
    exceeded = selMaxSpace_[jj] > 0 && lo.idx[jj].size() > selMaxSpace_[jj];
  }
  if (!exceeded) {
    if (count) selAfter_ += n;
    return false;
  }
  // ranking
  Eigen::VectorXd score;
  if (selCriterion_ == "localization") {
    score = lo.rho;
  } else {
    const Eigen::MatrixXf Yb = Yb_->packEigen(lo.idx);   // (members, local obs)
    score = Yb.cast<double>().colwise().squaredNorm().transpose();
    score.array() *= lo.ivar0.array() * lo.rho.array();
  }
  auto byScore = [&score](size_t a, size_t b) {
    return score[a] > score[b] || (score[a] == score[b] && a < b);
  };
  // per obs space limits, then the total limit
  std::vector<size_t> cand;
  cand.reserve(n);
  size_t start = 0;
  for (size_t jj = 0; jj < lo.idx.size(); ++jj) {
    const size_t nj = lo.idx[jj].size();
    std::vector<size_t> pos(nj);
    std::iota(pos.begin(), pos.end(), start);
    if (selMaxSpace_[jj] > 0 && nj > selMaxSpace_[jj]) {
      std::partial_sort(pos.begin(), pos.begin() + selMaxSpace_[jj], pos.end(), byScore);
      pos.resize(selMaxSpace_[jj]);
    }
    cand.insert(cand.end(), pos.begin(), pos.end());
    start += nj;
  }
  if (selMax_ > 0 && cand.size() > selMax_) {
    std::partial_sort(cand.begin(), cand.begin() + selMax_, cand.end(), byScore);
    cand.resize(selMax_);
  }
  std::sort(cand.begin(), cand.end());
  keep.swap(cand);
  lo.subset(keep);
  if (count) selAfter_ += lo.size();
  return true;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::logSelection() {
  if (selCriterion_.empty()) return;
  std::vector<size_t> v{selPoints_, selBefore_, selAfter_};
  for (size_t & x : v) geometry_.getComm().allReduceInPlace(x, eckit::mpi::sum());
  Log::info() << "Local observation selection (" << selCriterion_ << "): " << v[0]
              << " grid points with local observations, mean local observations "
              << (v[0] > 0 ? static_cast<double>(v[1]) / v[0] : 0.0) << " -> "
              << (v[0] > 0 ? static_cast<double>(v[2]) / v[0] : 0.0) << std::endl;
  selPoints_ = selBefore_ = selAfter_ = 0;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::computeHofX4D(const eckit::Configuration & config,
                                                    const StateSet_ & xx, Observations_ & yy,
                                                    const util::Duration & flength,
                                                    const util::Duration & default_tstep,
                                                    const ObsAux_ & obsaux,
                                                    const ModelAux_ & moderr,
                                                    ObsErrors_ & Rmat,
                                                    std::vector<ObsDataInt_> & qcflags) {
  // Setup pseudo model to run on ensemble mean
  State_ init_xx = xx[0];
  std::unique_ptr<PseudoModel_> pseudomodel(new PseudoModel_(xx, default_tstep));
  const Model_ model(std::move(pseudomodel));

  // setup nonlinear postprocessor nonlinear observers
  PostProcessor<State_> post;
  Observers_ hofx(this->obspaces_, this->obsconf_);

  // initialize nonlinear model postprocessor
  hofx.initialize(this->geometry_, obsaux, Rmat, post, config);

  if (useLinearObserver()) {
    // Set up linear observer
    linear_hofx_ = std::make_unique<ObserversTLAD_>(obspaces_, obsconf_);
    // Set up linear postprocessor
    PostProcessorTLAD<MODEL> posttraj;
    // add linearized H(x) to the nonlinear model postprocessor
    linear_hofx_->initializeTraj(this->geometry_, obsaux, posttraj);
    // create TrajectorySaver with hofx_linear, and enroll in post
    post.enrollProcessor(new TrajectorySaver<MODEL>(eckit::LocalConfiguration(),
                                                    this->geometry_, posttraj));
  }

  // run nonlinear model on the ensemble mean
  model.forecast(init_xx, moderr, flength, post);

  // compute nonlinear H(x)
  hofx.finalize(yy, qcflags);

  if (useLinearObserver()) {
    // set the background state to linearise H about.
    linear_hofx_->finalizeTraj(qcflags);
  }
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::applyLinearToPerturbations(
    const Increment4D_ & dx, const util::Duration & flength, const util::Duration & default_tstep,
    const ObsAuxInc_ & obsauxinc, const ModelAuxInc_ & moderrinc,
    const PostProcessor<Increment_> & posttl, const PostProcessorTLAD<MODEL> & posttrajtl,
    Departures_ & tmpDeps) {
  Increment_ init_dx = dx[0];
  std::unique_ptr<PseudoLinearModel_> pseudolinearmodel =
        std::make_unique<PseudoLinearModel_>(dx, default_tstep);
  const LinearModel_ linear_model(std::move(pseudolinearmodel));
  // run linear model on the ensemble perturbation, compute linear H*dx
  linear_model.forecastTL(init_dx, moderrinc, flength, posttl, posttrajtl);
  linear_hofx_->finalizeTL(obsauxinc, tmpDeps);
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::readHofX(ObsEnsemble_ & obsens, const size_t nens,
                                               const size_t iteration,
                                               Observations_ & y_mean_xb) {
  for (size_t jj = 0; jj < nens; ++jj) {
    obsens[jj].read("hofx"+std::to_string(iteration)+"_"+std::to_string(jj+1));
    Log::test() << "H(x) for member " << jj+1 << ":" << std::endl << obsens[jj] << std::endl;
  }
  y_mean_xb.read("hofx_y_mean_xb"+std::to_string(iteration));
}

// -----------------------------------------------------------------------------
template <typename MODEL, typename OBS>
Observations<OBS> LocalEnsembleSolver<MODEL, OBS>::computeHofX(
                                                   const StateSet_ & ens_xx,
                                                   size_t iteration,
                                                   bool readFromDisk) {
  util::Timer timer(classname(), "computeHofX");

  const size_t nens = ens_xx.ens_size();
  ObsEnsemble_ obsens(obspaces_, nens);
  Observations_ y_mean_xb(obspaces_);

  // Initialize R_ anew for each iteration
  R_.reset(new ObsErrors_(this->observersconf_, this->obspaces_));

  if (readFromDisk) {
    readHofX(obsens, nens, iteration, y_mean_xb);
    readEnKFBCPredictors(iteration);
    readUpdateObsErrors(iteration);
    initializeAssimilatedMask();
  } else {
    // compute and save H(x)

    std::vector<util::DateTime> times =
        useLinearObserver() ? ens_xx.times() : xbmean_.times();
    util::Duration flength = times[times.size() - 1] - times[0];
    // default_tstep = 2*observation window is passed to PseudoModel as the default
    // pseudomodel time step. It is only used when StateSet has a single state, to enable
    // processing of all observations in the specified window regardless of where in
    // the time window the state is. Observations in
    // ( max(winbgn, xx.time - tstep/2); min(winend, xx.time + tstep/2) ] are
    // processed in H(x).
    util::Duration default_tstep = (obspaces_.windowEnd() - obspaces_.windowStart()) * 2;
    const ModelAux_ moderr(geometry_, eckit::LocalConfiguration());
    const ModelAuxInc_  moderrinc(geometry_, eckit::LocalConfiguration());
    const ObsAux_ obsauxRead(obspaces_, observersconf_);
    const ObsAux_ & obsaux = obsAuxOverride_ ? *obsAuxOverride_ : obsauxRead;
    const ObsAuxInc_  obsauxinc(obspaces_, observersconf_);

    // set up postprocessors for the linear model run on ensemble perturbations
    PostProcessor<Increment_> posttl;
    PostProcessorTLAD<MODEL> posttrajtl;

    // save QC filters, obs bias, ob errors for H(mean(Xb) (H(x_i) are saved separately)
    eckit::LocalConfiguration config;
    config.set("save hofx", false);
    config.set("save qc", true);
    config.set("save obs errors", true);
    config.set("save obs bias", true);
    config.set("iteration", std::to_string(iteration));

    // run the model forecast on the background ensemble mean and optionally linearise the observer
    // about this trajectory. save obs errors and qc flags for H(mean(Xb))
    computeHofX4D(config, xbmean_, y_mean_xb, flength, default_tstep, obsaux, moderr,
                  *R_, qcflags_);
    // EnKF bias correction: predictors of the background mean state (before the members)
    keepEnKFBCPredictors(iteration, "background mean state");
    y_mean_xb.save("hofx_y_mean_xb"+std::to_string(iteration));
    // QC flags and Obs errors are set to that of the H(mean(Xb))
    R_->save("ObsError");
    initializeAssimilatedMask();

    // save hofx means that hofx will be written out into ObsSpace;
    // if run computeHofX4D several times with save hofx on,
    // the hofx will be overwritten,
    // unless each time specifying iteration differently in the passed config.
    config.set("save hofx", false);
    config.set("save qc", false);
    config.set("save obs errors", false);
    config.set("save obs bias", false);

    if (useLinearObserver()) {
      // initialize Yb_ and obsloc_
      Yb_ = std::make_unique<DeparturesEnsemble_>(obspaces_, nens);
      obsloc_ = std::make_unique<ObsLocalizations_>(observersconf_, obspaces_);
      // add linearized H(x) to the linear model postprocessor
      linear_hofx_->initializeTL(posttrajtl);
    }
    Departures_ tmpDeps(this->obspaces_);

    // use temporary objects for QC flags and obs errors for ensemble members
    // to avoid overwriting the ones from the H(mean(Xb)) calculation
    std::vector<ObsDataInt_> qcflags;
    for (size_t jobs = 0; jobs < obspaces_.size(); ++jobs) {
      ObsDataInt_ flags(obspaces_[jobs], obspaces_[jobs].obsvariables());
      qcflags.push_back(flags);
    }
    ObsErrors_ Rmat(observersconf_, obspaces_);

    for (size_t jj = 0; jj < nens; ++jj) {
      if (useLinearObserver()) {
        // Setup PseudoLinearModelIncrement4D to run on ensemble perturbation
        Increment4D_ dx(geometry_, ens_xx.variables(), times);
        for (size_t it = 0; it < times.size(); ++it) {
          dx(it, 0).diff(ens_xx(it, jj), xbmean_[it]);
        }

        // Approximate H(x_i) (obsens[jj]) around the ensemble mean using linearized model and
        // linearized observer. Firstly, apply the linearized obs operator to this ensemble member's
        // background perturbation from the ensemble mean.
        applyLinearToPerturbations(dx, flength, default_tstep, obsauxinc, moderrinc, posttl,
                                   posttrajtl, tmpDeps);
        // Secondly, add this to the ensemble mean in observation space (calculated with the
        // nonlinear obs operator) giving the approximate H(x_i)
        updateAssimilatedMask(tmpDeps);
        Yb_->setData(jj, tmpDeps);
        obsens[jj] = y_mean_xb;
        obsens[jj] += Yb_->getData(jj);
      } else {
        // These are recalculated for each ensemble member
        times = ens_xx.times();
        flength = times[times.size()-1] - times[0];
        default_tstep = (obspaces_.windowEnd() - obspaces_.windowStart()) * 2;

        const ModelAux_ moderr(geometry_, eckit::LocalConfiguration());
        const ObsAux_ obsauxRead(obspaces_, observersconf_);
        const ObsAux_ & obsaux = obsAuxOverride_ ? *obsAuxOverride_ : obsauxRead;

        // Construct a single-member StateSet and populate it from ens_xx
        StateSet_ member_xx(geometry_, ens_xx.variables(), times, ens_xx.commTime());
        for (size_t it = 0; it < times.size(); ++it) {
          member_xx(it, 0) = ens_xx(it, jj);
        }

        computeHofX4D(config, member_xx, obsens[jj], flength, default_tstep,
                      obsaux, moderr, Rmat, qcflags);
      }
      Log::test() << "H(x) for member " << jj+1 << ":" << std::endl << obsens[jj] << std::endl;
      obsens[jj].save("hofx"+std::to_string(iteration)+"_"+std::to_string(jj+1));
    }
  }
  // calculate H(x) ensemble mean
  Observations_ yb_mean(obsens.mean());

  // treat the special case of nens=1
  // default option: xbmean_=mean(xb) then yb_mean == y_mean_xb and action below is a tautology
  // if use control member==true: xbmean_ was read from the controll member,
  //                              then using H(xbmean_) is expected by downstream applications
  if (nens == 1) {yb_mean = y_mean_xb;}

  // calculate obs departures
  Observations_ yobs(obspaces_, "ObsValue");
  omb_ = yobs - yb_mean;
  // Need to mask out any missing departures as well as those that have failed QC
  updateAssimilatedMask(omb_);

  // Calculating observation ensemble perturbations when either HofX is read in or a non-linear
  // observer is used. When a linear observer is used, observation ensemble perturbations are
  // implicitly calculated.
  // Also make sure that obs that have missing values in one ensemble member fail for all
  // (this is for the case where different QC procedures are done on different
  // ensemble members).
  Departures_ tmpDeps(this->obspaces_);
  if (readFromDisk || (!useLinearObserver())) {
    // initialize Yb_ and obsloc_
    Yb_ = std::make_unique<DeparturesEnsemble_>(obspaces_, nens);
    obsloc_ = std::make_unique<ObsLocalizations_>(observersconf_, obspaces_);
    for (size_t iens = 0; iens < Yb_->size(); ++iens) {
      tmpDeps = obsens[iens] - yb_mean;
      updateAssimilatedMask(tmpDeps);
      Yb_->setData(iens, tmpDeps);
    }
  }
  // apply assimilated mask to the observation ensemble perturbations
  for (size_t iens = 0; iens < Yb_->size(); ++iens) {
    tmpDeps = Yb_->getData(iens);
    applyAssimilatedMask(tmpDeps);
    Yb_->setData(iens, tmpDeps);
  }
  // apply assimilated mask to the mean departures
  applyAssimilatedMask(omb_);
  applyAssimilatedMask(yb_mean);

  // return mean H(x)
  return yb_mean;
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Observations<OBS> LocalEnsembleSolver<MODEL, OBS>::computeControlInnovations(
                                                   const Geometry_ & ctlGeom,
                                                   const StateSet_ & xc,
                                                   size_t iteration,
                                                   bool readFromDisk) {
  util::Timer timer(classname(), "computeControlInnovations");
  ASSERT(Yb_);  // computeHofX must have been called first

  Observations_ ycontrol(obspaces_);
  const std::string hofxName = "hofx_control" + std::to_string(iteration);
  if (readFromDisk) {
    ycontrol.read(hofxName);
  } else {
    // Nonlinear H(x) of the control on its own geometry. GetValues redistributes the obs
    // locations to the tasks owning them on ctlGeom, so the obs distribution is unchanged.
    const std::vector<util::DateTime> times = xc.times();
    const util::Duration flength = times[times.size() - 1] - times[0];
    const util::Duration default_tstep = (obspaces_.windowEnd() - obspaces_.windowStart()) * 2;
    State_ init_xx = xc[0];
    std::unique_ptr<PseudoModel_> pseudomodel(new PseudoModel_(xc, default_tstep));
    const Model_ model(std::move(pseudomodel));
    const ModelAux_ moderr(ctlGeom, eckit::LocalConfiguration());
    const ObsAux_ obsauxRead(obspaces_, observersconf_);
    const ObsAux_ & obsaux = obsAuxOverride_ ? *obsAuxOverride_ : obsauxRead;

    // QC flags, obs errors and obs bias of H(xc) overwrite those saved for H(xbmean)
    eckit::LocalConfiguration config;
    config.set("save hofx", false);
    config.set("save qc", true);
    config.set("save obs errors", true);
    config.set("save obs bias", true);
    config.set("iteration", std::to_string(iteration));

    R_.reset(new ObsErrors_(observersconf_, obspaces_));
    PostProcessor<State_> post;
    Observers_ hofx(obspaces_, obsconf_);
    hofx.initialize(ctlGeom, obsaux, *R_, post, config);
    model.forecast(init_xx, moderr, flength, post);
    hofx.finalize(ycontrol, qcflags_);
    // EnKF bias correction: predictors of the control member (replace the mean state's)
    keepEnKFBCPredictors(iteration, "control member");
    ycontrol.save(hofxName);
    R_->save("ObsError");
  }

  // Rebuild the assimilated mask from the control's QC / obs errors, the control departures and
  // the (already masked) ensemble H(x) perturbations, i.e. an observation is assimilated only if
  // it passed QC for the control and has valid H(x) for every member.
  initializeAssimilatedMask();
  Observations_ yobs(obspaces_, "ObsValue");
  omb_ = yobs - ycontrol;
  updateAssimilatedMask(omb_);
  Departures_ tmpDeps(obspaces_);
  for (size_t iens = 0; iens < Yb_->size(); ++iens) {
    tmpDeps = Yb_->getData(iens);
    updateAssimilatedMask(tmpDeps);
  }
  // and valid for every other obs-space perturbation the solver uses (modulated, static, bands)
  maskWithSolverPerturbations();
  for (size_t iens = 0; iens < Yb_->size(); ++iens) {
    tmpDeps = Yb_->getData(iens);
    applyAssimilatedMask(tmpDeps);
    Yb_->setData(iens, tmpDeps);
  }
  applyAssimilatedMask(omb_);
  applyAssimilatedMask(ycontrol);
  // (the other perturbations need no re-masking: the local update packs them through a
  // localization vector that has the assimilated mask applied)
  return ycontrol;
}
// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::computeImpact(
    const IncrementSet_ & fcPert, const Increment_ & gradient,
    const std::map<std::string, std::size_t> & termOfVariable,
    EFSOCalculator<OBS> & efso, const std::string & method,
    const efso::MovingLocalization<MODEL> & moving) {
  util::Timer timer(classname(), "computeImpact");
  this->checkImpactSupported(method);
  this->checkObsSpaceFinite();
  if (method == "ensemble" && !Ya_) {
    throw eckit::UserError("EFSO method 'ensemble' needs readPosteriorHofX first", Here());
  }
  const std::size_t nterm = efso.terms().size();
  if (moving.active() && !(sparseLoc_ && !useNergerRegulation_ &&
                            this->sparseLocalUpdateAvailable())) {
    throw eckit::NotImplemented("EFSO moving localization needs 'sparse localization: true' "
                                "(and no Nerger regulation)", Here());
  }
  if (sparseLoc_ && !useNergerRegulation_ && this->sparseLocalUpdateAvailable()) {
    // the local observations exactly as measurementUpdate takes them: sparse localization
    // and the same local observation selection; with moving localization, those of the
    // upstream point
    prepareLocalObservations();
    std::vector<std::vector<size_t>> idx;
    std::vector<std::vector<double>> rho;
    double maxShift = 0.0, sumShift = 0.0;
    size_t npoints = 0;
    for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
      if (moving.active()) {
        double shift = 0.0;
        const eckit::geometry::Point3 centre = moving.centre(i, shift);
        maxShift = std::max(maxShift, shift);
        sumShift += shift;
        ++npoints;
        localObservations(i, this->obsloc(), nullptr, idx, rho, &centre);
      } else {
        localObservations(i, this->obsloc(), nullptr, idx, rho);
      }
      LocalObservations lo = gatherLocal(idx, rho);
      std::vector<size_t> keep;
      selectLocal(lo, keep, false);
      if (lo.size() == 0) continue;
      const Eigen::MatrixXd g = this->localGradient(gradient, i, termOfVariable, nterm);
      const Eigen::MatrixXd contribution =
          this->localImpact(lo.dy, LocalDiagonalR(lo.invVar), lo.idx, fcPert, g, i, method);
      efso.accumulate(lo.idx, contribution);
    }
    if (moving.active()) {
      const eckit::mpi::Comm & comm = geometry_.getComm();
      comm.allReduceInPlace(maxShift, eckit::mpi::max());
      comm.allReduceInPlace(sumShift, eckit::mpi::sum());
      comm.allReduceInPlace(npoints, eckit::mpi::sum());
      Log::info() << "EFSO moving localization: displacement mean "
                  << (npoints ? sumShift / npoints : 0.0) / 1000.0 << " km, max "
                  << maxShift / 1000.0 << " km (the observation halo must cover the "
                  << "localization radius plus the displacement)" << std::endl;
    }
  } else {
    if (!selCriterion_.empty()) {
      throw eckit::NotImplemented("EFSO with local observation selection needs the sparse "
                                  "local update", Here());
    }
    for (GeometryIterator_ i = geometry_.begin(); i != geometry_.end(); ++i) {
      // the local observations and their localization, as in measurementUpdate
      Departures_ locvector(this->obspaces_);
      locvector.ones();
      this->obsloc().computeLocalization(i, locvector);
      this->applyAssimilatedMask(locvector);
      const Eigen::VectorXd local_omb_vec = this->omb_.packEigen(locvector);
      if (local_omb_vec.size() == 0) continue;
      const std::vector<std::vector<size_t>> idx = locvector.maskAndSerialIndices(locvector);
      if (useNergerRegulation_) {
        const Departures_ localizationMask(locvector);
        const Departures_ nergerBeta = this->computeNergerLocalR(locvector);
        locvector /= nergerBeta;
        locvector.mask(localizationMask);
      }
      R_->localize(locvector);
      const Eigen::MatrixXd g = this->localGradient(gradient, i, termOfVariable, nterm);
      const Eigen::MatrixXd contribution =
          this->localImpact(local_omb_vec, *R_, idx, fcPert, g, i, method);
      efso.accumulate(idx, contribution);
    }
  }
  efso.finalize();
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::readPosteriorHofX(const std::string & prefix,
                                                        size_t nens) {
  ObsEnsemble_ obsens(obspaces_, nens);
  for (size_t jj = 0; jj < nens; ++jj) obsens[jj].read(prefix + std::to_string(jj + 1));
  const Observations_ mean = obsens.mean();
  Ya_ = std::make_unique<DeparturesEnsemble_>(obspaces_, nens);
  for (size_t jj = 0; jj < nens; ++jj) {
    Departures_ tmp = obsens[jj] - mean;
    applyAssimilatedMask(tmp);
    Ya_->setData(jj, tmp);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd LocalEnsembleSolver<MODEL, OBS>::localGradient(
    const Increment_ & gradient, const GeometryIterator_ & i,
    const std::map<std::string, std::size_t> & termOfVariable, std::size_t nterm) const {
  const LocalIncrement local = gradient.getLocal(i);
  const std::vector<double> & vals = local.getVals();
  const Variables & vars = local.getVars();
  // Values per variable, in the layout of getLocal: its own lengths when it gives them (MPAS
  // 2D iterator: nVertLevels for every variable, a 2D field padded with missing values), else
  // one each (3D iterator) or the variable's levels.
  std::vector<size_t> sizes(vars.size(), 1);
  const std::vector<int> & lens = local.getVarLens();
  if (lens.size() == vars.size() &&
      static_cast<size_t>(std::accumulate(lens.begin(), lens.end(), 0)) == vals.size()) {
    for (size_t jv = 0; jv < vars.size(); ++jv) sizes[jv] = static_cast<size_t>(lens[jv]);
  } else if (vals.size() != vars.size()) {
    sizes = geometry_.variableSizes(vars);
  }
  Eigen::MatrixXd g = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(vals.size()),
                                            static_cast<Eigen::Index>(nterm));
  // Padding (missing values) stays 0: the forecast columns and increments hold padding at the
  // same rows, which then adds nothing to Z' g or dx' g.
  const double missing = util::missingValue<double>();
  size_t row = 0;
  for (size_t jv = 0; jv < vars.size(); ++jv) {
    const auto term = termOfVariable.find(vars[jv].name());
    for (size_t jl = 0; jl < sizes[jv]; ++jl, ++row) {
      if (term != termOfVariable.end() && vals[row] != missing && std::isfinite(vals[row])) {
        g(row, term->second) = vals[row];
      }
    }
  }
  if (row != vals.size()) {
    throw eckit::BadValue("EFSO localGradient: " + std::to_string(vals.size()) +
                          " values at a grid point, but the variable sizes add up to " +
                          std::to_string(row), Here());
  }
  return g;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void LocalEnsembleSolver<MODEL, OBS>::copyLocalIncrement(const IncrementSet_ & bkg_pert,
                                                         const GeometryIterator_ & i,
                                                         IncrementSet_ & ana_pert) const {
  // ana_pert[i]=bkg_pert[i]
  for (size_t itime=0; itime < bkg_pert.time_size(); ++itime) {
    for (size_t iens=0; iens < bkg_pert.ens_size(); ++iens) {
      LocalIncrement gp = bkg_pert(itime, iens).getLocal(i);
      ana_pert(itime, iens).setLocal(gp, i);
    }
  }
}

// -----------------------------------------------------------------------------

/// \brief factory for LocalEnsembleSolver solvers
template <typename MODEL, typename OBS>
class LocalEnsembleSolverFactory {
  typedef Geometry<MODEL>           Geometry_;
  typedef ObsSpaces<OBS>            ObsSpaces_;
  typedef StateSet<MODEL>           StateSet_;
 public:
  static std::unique_ptr<LocalEnsembleSolver<MODEL, OBS>> create(ObsSpaces_ &, const Geometry_ &,
                                                        const eckit::Configuration &,
                                                        size_t, const StateSet_ &,
                                                        const Variables &);
  virtual ~LocalEnsembleSolverFactory() = default;
 protected:
  explicit LocalEnsembleSolverFactory(const std::string &);
 private:
  virtual LocalEnsembleSolver<MODEL, OBS> * make(ObsSpaces_ &, const Geometry_ &,
                                        const eckit::Configuration &, size_t,
                                        const StateSet_ &, const Variables &) = 0;
  static std::map < std::string, LocalEnsembleSolverFactory<MODEL, OBS> * > & getMakers() {
    static std::map < std::string, LocalEnsembleSolverFactory<MODEL, OBS> * > makers_;
    return makers_;
  }
};

// -----------------------------------------------------------------------------

template<class MODEL, class OBS, class T>
class LocalEnsembleSolverMaker : public LocalEnsembleSolverFactory<MODEL, OBS> {
  typedef Geometry<MODEL>           Geometry_;
  typedef ObsSpaces<OBS>            ObsSpaces_;
  typedef StateSet<MODEL>           StateSet_;

  virtual LocalEnsembleSolver<MODEL, OBS> * make(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                                        const eckit::Configuration & conf, size_t nens,
                                        const StateSet_ & xbmean, const Variables & incvars)
    { return new T(obspaces, geometry, conf, nens, xbmean, incvars); }
 public:
  explicit LocalEnsembleSolverMaker(const std::string & name)
    : LocalEnsembleSolverFactory<MODEL, OBS>(name) {}
};

// =============================================================================

template <typename MODEL, typename OBS>
LocalEnsembleSolverFactory<MODEL, OBS>::LocalEnsembleSolverFactory(const std::string & name) {
  if (getMakers().find(name) != getMakers().end()) {
    throw std::runtime_error(name + " already registered in local ensemble solver factory.");
  }
  getMakers()[name] = this;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
std::unique_ptr<LocalEnsembleSolver<MODEL, OBS>>
LocalEnsembleSolverFactory<MODEL, OBS>::create(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                                  const eckit::Configuration & conf, size_t nens,
                                  const StateSet_ & xbmean, const Variables & incvars) {
  Log::trace() << "LocalEnsembleSolver<MODEL, OBS>::create starting" << std::endl;
  const std::string id = conf.getString("local ensemble DA.solver");
  typename std::map<std::string, LocalEnsembleSolverFactory<MODEL, OBS>*>::iterator
    jloc = getMakers().find(id);
  if (jloc == getMakers().end()) {
    Log::error() << id << " does not exist in local ensemble solver factory." << std::endl;
    Log::error() << "Local ensemble solver factory has "
                 << getMakers().size() << " elements:" << std::endl;
    for (typename std::map<std::string, LocalEnsembleSolverFactory<MODEL, OBS>*>::const_iterator
         jj = getMakers().begin(); jj != getMakers().end(); ++jj) {
       Log::error() << "A " << jj->first << " LocalEnsembleSolver" << std::endl;
    }
    throw std::runtime_error(id + " does not exist in local ensemble solver factory.");
  }
  std::unique_ptr<LocalEnsembleSolver<MODEL, OBS>>
    ptr(jloc->second->make(obspaces, geometry, conf, nens, xbmean, incvars));
  Log::trace() << "LocalEnsembleSolver<MODEL, OBS>::create done" << std::endl;
  return ptr;
}

// -----------------------------------------------------------------------------

}  // namespace oops
#endif  // OOPS_ASSIMILATION_LOCALENSEMBLESOLVER_H_
