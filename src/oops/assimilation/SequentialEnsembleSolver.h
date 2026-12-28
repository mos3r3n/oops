/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_SEQUENTIALENSEMBLESOLVER_H_
#define OOPS_ASSIMILATION_SEQUENTIALENSEMBLESOLVER_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/base/Geometry.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/Observations.h"
#include "oops/base/Observers.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/StateSet.h"

#include "oops/assimilation/AugmentedLocalEnsembleSolver.h"
#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/generic/qceff/QuantileConservingUpdate.h"
#include "oops/generic/qceff/SamplingErrorCorrection.h"

#include "oops/util/abor1_cpp.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "oops/util/Timer.h"

namespace oops {

namespace detail {
/// OBS::ObsSpace has distribution()->patchObs (e.g. ioda): with overlapping distributions
/// (Halo, InefficientDistribution) an observation is on several tasks, and the sequential
/// solvers must assimilate it once, on the task that owns it (its patch)
template <typename T, typename = void>
struct HasPatchObs : std::false_type {};
template <typename T>
struct HasPatchObs<T, std::void_t<decltype(std::declval<const T &>().distribution()->patchObs(
    std::declval<std::vector<bool> &>()))>> : std::true_type {};
template <typename T>
bool patchObs(const T & os, std::vector<bool> & patch, std::true_type) {
  os.distribution()->patchObs(patch);
  return true;
}
template <typename T>
bool patchObs(const T &, std::vector<bool> &, std::false_type) {return false;}
}  // namespace detail


/// This implements the parallel algorithm for sequential ensemble DA as
/// described in:
///
/// Anderson, J. L., & Collins, N. (2007). Scalable implementations of ensemble
/// filter algorithms for data assimilation. Journal of Atmospheric and Oceanic
/// Technology, 24(8), 1452-1463.
///
/// Options (all solvers derived from this class, e.g. EAKF, QCEFF):
/// \code{.yaml}
/// local ensemble DA:
///   sequential:
///     observation order: location      # "as read" (default) or "location": sorted by obs
///                                      # space, variable, location and value, independent
///                                      # of the number of tasks
///     probit regression: true          # default false; QCEFF Part II (Anderson 2023)
///     horizontal cutoff: 300.e3        # [m], optional: largest horizontal distance with a
///                                      # nonzero localization (e.g. the GC99 lengthscale);
///                                      # grid columns and observations are then searched in
///                                      # a latitude band, for geometries with (lon, lat) in
///                                      # degrees. Default: all are scanned
///     state transform: rank histogram  # probit transform of the state: rank histogram
///                                      # (default) or kde (DART kde_distribution_mod;
///                                      # observations: as their QCEFF prior)
///     state bounds:                    # bounded state variables (probit regression)
///     - variables: [qrain, qsnow, qgraupel]
///       lower bound: 0.0
///       bound tolerance: 0.0           # default 0 (exact equality, as DART)
///     - variables: [cloud_area_fraction_in_atmosphere_layer]
///       transform: beta                # rank histogram | kde (default: state transform,
///       lower bound: 0.0               #   lower bound only) | beta | uniform (DART
///       upper bound: 1.0               #   probit_transform_mod, on [lower, upper], default
///                                      #   [0, 1]; beta: moments fit, uniform if none)
///     sampling error correction:       # optional (Anderson 2012, DART)
///       table file: Data/sampling_error_correction_table.nc   # DART's table, with an
///                                      # entry for the ensemble size
/// \endcode
///
/// Sampling error correction multiplies each regression coefficient (observation onto state,
/// and onto the observations not assimilated yet, as DART) by (E[rho | r] / r) alpha, r the
/// sample correlation of the two prior ensembles, from DART's table (SamplingErrorCorrection).
///
/// With probit regression, every observation prior ensemble and every state value (each
/// grid point, level and variable) is mapped to z = Phi^-1(F(x)), F the bounded normal
/// rank histogram (BNRH) CDF of its prior ensemble as in DART (with a lower bound, if any).
/// The increments of each observation are computed in physical space (obsEnsembleUpdate),
/// mapped to probit space with the prior transform of that observation, and regressed
/// linearly in probit space onto the other observations and the state, which are mapped back
/// at the end. Values with no prior spread are not transformed.
///
/// Hybrid covariance ("local ensemble DA.hybrid", EAKF only), as DART's hybrid EAKF (El Gharamti
/// 2021, DART hybrid-main): the static anomalies X_s and their H(x) come from
/// AugmentedLocalEnsembleSolver (static members, perturbation files or samples of a static B;
/// weight alpha and scaling f_s fixed or estimated from the innovations). For each observation
/// the prior variance is alpha var_e + (1 - alpha) f_s var_s, which gives the EAKF observation
/// increments, and every regression coefficient (onto the state and the observations not
/// assimilated yet) is [alpha cov_e + (1 - alpha) f_s cov_s] / that variance, with the same
/// localization. "update static part: true" (default): the static anomalies (state and
/// observation priors) get the same square-root update as the members' perturbations (scaled
/// by sqrt(R / (P_h + R)) in observation space, regressed with the hybrid coefficients), so
/// that cov_s decreases with the observations already assimilated: the serial EnSRF of the
/// augmented ensemble, whose mean equals the hybrid LETKF's without localization.
/// "update static part: false": the static part stays the prior during the whole loop (DART's
/// hybrid EAKF); with a dominant static part the same static covariance then corrects the mean
/// again for every nearby observation and overshoots. The prior inflation (mult) applies to the
/// members.
///
/// TODO(Travis) We are using LocalEnsembleSolver as base class for SequentialEnsembleSolver
/// mainly to  use the hofx code. Instead, LocalEnsembleSolver should have common
/// components (which is most of it), pulled out into an EnsembleSolver class
template <typename MODEL, typename OBS>
class SequentialEnsembleSolver : public AugmentedLocalEnsembleSolver<MODEL, OBS> {
  typedef AugmentedLocalEnsembleSolver<MODEL, OBS> Base_;
  typedef Departures<OBS>             Departures_;
  typedef Geometry<MODEL>             Geometry_;
  typedef GeometryIterator<MODEL>     GeometryIterator_;
  typedef GeometryIterator<OBS>       ObservationIterator_;
  typedef IncrementSet<MODEL>         IncrementSet_;
  typedef ObsErrors<OBS>              ObsErrors_;
  typedef ObsSpace<OBS>               ObsSpace_;
  typedef ObsSpaces<OBS>              ObsSpaces_;
  typedef ObsVector<OBS>              ObsVector_;
  typedef StateSet<MODEL>             StateSet_;

 public:
  static const std::string classname() {return "oops::SequentialEnsembleSolver";}

  SequentialEnsembleSolver(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                      const eckit::Configuration & config, size_t nens, const StateSet_ & xbmean,
                      const Variables & incvars);

  virtual ~SequentialEnsembleSolver() = default;

  /// update background ensemble \p bg to analysis ensemble \p an for all points on this PE
  void measurementUpdate(const IncrementSet_ & bg,
                         IncrementSet_ & an) override;

  // IGNORE THIS, hack for compiling purposes only
  void measurementUpdate(const Eigen::VectorXd &,
                         const ObsErrors_ &,
                         const Departures_ &,
                         const IncrementSet_ &,
                         const GeometryIterator_ &,
                         IncrementSet_ &)  override {
    ABORT("SequentialEnsembleSolver::measurementUpdate(6) should never be called");
  }

 protected:
  /// Update the observation prior ensemble for a single observation, this is the
  /// core of the sequential DA update and implementation varies based on
  /// the flavor of sequential DA being used.
  ///
  /// \param yb_k Observation ensemble perturbations priors
  /// \param yo_k Observation value of the k-th observation; the prior members are
  ///             yo_k - omb_k + (yb_k - mean(yb_k)), for filters that need full values
  /// \param omb_k Observation minus background mean (innovation) for the k-th observation
  /// \param oberr_variance_k Observation error variance for the k-th observation
  /// \param obsspace_k Index of the obs space of the k-th observation
  /// \param obsvar_k Index of the simulated variable (within its obs space)
  /// \param delta_y_k Output observation ensemble increment for the k-th observation
  ///                  to be updated in-place by the derived class implementation
  virtual void obsEnsembleUpdate(const Eigen::VectorXf & yb_k,
                                 const double yo_k,
                                 const double omb_k,
                                 const double oberr_variance_k,
                                 const size_t obsspace_k,
                                 const size_t obsvar_k,
                                 Eigen::VectorXf & delta_y_k) = 0;

  /// Hybrid: observation increments of the members with the prior variance \p priorVariance
  /// (alpha var_e + (1 - alpha) f_s var_s) instead of the ensemble variance (EAKF only)
  virtual void obsEnsembleUpdateHybrid(const Eigen::VectorXf & /*yb_k*/,
                                       const double /*omb_k*/,
                                       const double /*oberr_variance_k*/,
                                       const double /*priorVariance*/,
                                       Eigen::VectorXf & /*delta_y_k*/) {
    throw eckit::NotImplemented("local ensemble DA.hybrid: only the EAKF among the "
                                "sequential solvers", Here());
  }

  /// Called once after the loop over all observations (statistics of derived classes)
  virtual void finalizeUpdate() {}

  /// Probit transform (kind and bounds) of the observations of obs space \p jspace;
  /// default: rank histogram without bound
  virtual qceff::TransformSpec obsTransform(const size_t /*jspace*/) const {
    return qceff::TransformSpec();
  }

 private:
  struct StateBound {
    std::vector<std::string> variables;
    qceff::TransformSpec spec;
  };

  /// Probit transform of the state variable \p var: its "state bounds" entry, or the
  /// "state transform" without bound
  qceff::TransformSpec stateTransform(const std::string & var) const {
    for (const StateBound & sb : stateBounds_) {
      if (std::find(sb.variables.begin(), sb.variables.end(), var) != sb.variables.end()) {
        return sb.spec;
      }
    }
    qceff::TransformSpec spec;
    spec.kind = stateKde_ ? qceff::TransformSpec::Kind::Kde :
                            qceff::TransformSpec::Kind::RankHistogram;
    return spec;
  }

  /// no vertical modulation (the hybrid static anomalies as they are)
  static eckit::LocalConfiguration noVerticalModulation() {
    eckit::LocalConfiguration c;
    c.set("identity", true);
    return c;
  }

  bool orderByLocation_;
  bool probit_;
  bool updateStatic_ = true;   ///< hybrid: square-root update of the static anomalies too
  bool stateKde_;   ///< probit transform of the state: KDE (true) or rank histogram
  double cutoff_;   ///< horizontal cutoff [m] for the spatial pruning (<= 0: none)
  std::vector<StateBound> stateBounds_;
  /// sampling error correction of the regression coefficients (null: none)
  std::unique_ptr<qceff::SamplingErrorCorrection> sec_;
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
SequentialEnsembleSolver<MODEL, OBS>::SequentialEnsembleSolver(ObsSpaces_ & obspaces,
                                                     const Geometry_ & geometry,
                                                     const eckit::Configuration & config,
                                                     size_t nens,
                                                     const StateSet_ & xbmean,
                                                     const Variables & incvars)
      : Base_(obspaces, geometry, config, nens, xbmean, incvars, noVerticalModulation(), false,
              false),
        orderByLocation_(false), probit_(false), stateKde_(false), cutoff_(0.0)
{
  for (const std::string key : {"scale dependent localization", "lpf"}) {
    if (config.has("local ensemble DA." + key)) {
      throw eckit::NotImplemented("`local ensemble DA." + key + "` is not implemented for the "
                                  "sequential solvers (EAKF, QCEFF): use the deterministic LETKF "
                                  "or GETKF", Here());
    }
  }
  if (config.has("local ensemble DA.hybrid") &&
      config.getString("local ensemble DA.solver", "") != "EAKF") {
    throw eckit::NotImplemented("`local ensemble DA.hybrid` among the sequential solvers: the "
                                "EAKF only", Here());
  }
  const eckit::LocalConfiguration seq = config.has("local ensemble DA.sequential") ?
      eckit::LocalConfiguration(config, "local ensemble DA.sequential") :
      eckit::LocalConfiguration();
  const std::string order = seq.getString("observation order", "as read");
  if (order == "location") {
    orderByLocation_ = true;
  } else if (order != "as read") {
    throw eckit::BadValue("sequential: 'observation order' must be 'as read' or 'location'");
  }
  probit_ = seq.getBool("probit regression", false);
  updateStatic_ = config.getBool("local ensemble DA.hybrid.update static part", true);
  if (probit_ && config.has("local ensemble DA.hybrid")) {
    throw eckit::NotImplemented("`local ensemble DA.hybrid` with `sequential.probit regression`",
                                Here());
  }
  cutoff_ = seq.getDouble("horizontal cutoff", 0.0);
  const std::string stateTransform = seq.getString("state transform", "rank histogram");
  if (stateTransform == "kde") {
    stateKde_ = true;
  } else if (stateTransform != "rank histogram") {
    throw eckit::BadValue("sequential: 'state transform' must be 'rank histogram' or 'kde'");
  }
  if (seq.has("state bounds")) {
    for (const eckit::LocalConfiguration & bc : seq.getSubConfigurations("state bounds")) {
      qceff::TransformSpec spec;
      const std::string kind = bc.getString("transform", stateTransform);
      if (kind == "rank histogram" || kind == "kde") {
        spec.kind = kind == "kde" ? qceff::TransformSpec::Kind::Kde :
                                    qceff::TransformSpec::Kind::RankHistogram;
        if (bc.has("upper bound")) {
          throw eckit::BadValue("sequential: 'state bounds.upper bound' needs 'transform: beta'"
                                " or 'uniform' (the rank histogram and KDE have a lower bound "
                                "only)");
        }
        spec.hasBound = true;
        spec.bound = bc.getDouble("lower bound");
        spec.tol = bc.getDouble("bound tolerance", 0.0);
      } else if (kind == "beta" || kind == "uniform") {
        // on [lower bound, upper bound], default [0, 1] (DART: the standard beta)
        spec.kind = kind == "beta" ? qceff::TransformSpec::Kind::Beta :
                                     qceff::TransformSpec::Kind::Uniform;
        spec.hasBound = true;
        spec.bound = bc.getDouble("lower bound", 0.0);
        spec.upper = bc.getDouble("upper bound", 1.0);
        if (!(spec.upper > spec.bound)) {
          throw eckit::BadValue("sequential: 'state bounds': upper bound must exceed the lower");
        }
      } else {
        throw eckit::BadValue("sequential: 'state bounds.transform' must be 'rank histogram', "
                              "'kde', 'beta' or 'uniform'");
      }
      stateBounds_.push_back({bc.getStringVector("variables"), spec});
    }
  }
  if (!stateBounds_.empty() && !probit_) {
    throw eckit::BadValue("sequential: 'state bounds' are used by 'probit regression: true'");
  }
  if (seq.has("sampling error correction")) {
    const std::string table = seq.getString("sampling error correction.table file");
    sec_ = std::make_unique<qceff::SamplingErrorCorrection>(table, nens);
    Log::info() << "Sequential ensemble DA: sampling error correction (Anderson 2012) for "
                << "ensemble size " << nens << " from " << table << std::endl;
  }
  Log::info() << "Sequential ensemble DA: observation order " << order
              << (probit_ ? (stateKde_ ? ", regression in probit space (state: KDE transforms)"
                                       : ", regression in probit space (state: rank histogram "
                                         "transforms)") : ", linear regression") << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void SequentialEnsembleSolver<MODEL, OBS>::measurementUpdate(const IncrementSet_ & bkg_pert,
                                                             IncrementSet_ & ana_pert) {
  // NOTE: assumes the obspaces share this communicator; oops::ObsSpace has no
  // portable spatial-comm accessor to assert it.
  const eckit::mpi::Comm & comm = this->geometry_.getComm();

  // initialize analysis ensemble to background ensemble
  ana_pert = bkg_pert;

  // prep the local variables that are needed
  // observations used: assimilated, and valid in omb, yo, R and every member's H(x), so that
  // all packed vectors hold the same observations in the same order
  Departures_ mask(this->obspaces_);
  mask.ones();
  this->applyAssimilatedMask(mask);
  const Observations<OBS> yobs(this->obspaces_, "ObsValue");
  Observations<OBS> yzero(yobs);
  yzero.zero();
  const Departures_ yodep = yobs - yzero;
  mask.mask(yodep);
  mask.mask(this->omb_);
  mask.mask(*this->invVarR_);
  for (size_t jm = 0; jm < this->Yb_->size(); ++jm) mask.mask(this->Yb_->getData(jm));
  // hybrid: alpha and f_s (fixed, or estimated from the innovations) before the loop
  if (this->hybridInUse()) this->prepareUpdate();
  const bool hybrid = this->hybridInUse();
  if (hybrid) {
    for (size_t js = 0; js < this->hybridStaticHofX().size(); ++js) {
      mask.mask(this->hybridStaticHofX().getData(js));
    }
  }
  // only the observations this task owns (patch): a distribution with halos (Halo,
  // InefficientDistribution) has an observation on several tasks, which would assimilate it
  // several times
  {
    size_t nhalo = 0;
    const double missing = util::missingValue<double>();
    for (size_t jj = 0; jj < mask.size(); ++jj) {
      const typename OBS::ObsSpace & os = this->obspaces_[jj].obsspace();
      size_t nlocs = 0;
      for (ObservationIterator_ it = this->obspaces_[jj].begin();
           it != this->obspaces_[jj].end(); ++it) ++nlocs;
      std::vector<bool> patch(nlocs, true);
      if (!detail::patchObs(os, patch,
                            detail::HasPatchObs<typename OBS::ObsSpace>{})) continue;
      std::vector<double> vals;
      mask[jj].serialize(vals);
      if (nlocs == 0 || vals.size() % nlocs != 0) continue;
      const size_t nv = vals.size() / nlocs;
      for (size_t jl = 0; jl < nlocs; ++jl) {
        if (patch[jl]) continue;
        for (size_t jv = 0; jv < nv; ++jv) {
          if (vals[jl * nv + jv] != missing) ++nhalo;
          vals[jl * nv + jv] = missing;
        }
      }
      size_t index = 0;
      mask[jj].deserialize(vals, index);
    }
    comm.allReduceInPlace(nhalo, eckit::mpi::sum());
    if (nhalo > 0) {
      Log::info() << "Sequential ensemble DA: " << nhalo << " halo copies of observations "
                  << "skipped (each observation is assimilated once, by its owner)" << std::endl;
    }
  }
  Eigen::VectorXd omb = this->omb_.packEigen(mask);
  Eigen::VectorXd yo = yodep.packEigen(mask);
  Eigen::MatrixXf yb = (this->Yb_)->packEigen(mask);
  // hybrid: static H(x) anomalies (static members x observations); weights of the
  // two covariances, alpha (members) and (1 - alpha) f_s (static)
  Eigen::MatrixXf ys;
  const size_t nstat = hybrid ? this->hybridStaticSize() : 0;
  const double wEns = hybrid ? this->hybridWeight() : 1.0;
  const double wStat = hybrid ? (1.0 - this->hybridWeight()) * this->hybridStaticScaling() : 0.0;
  if (hybrid) {
    ys = this->hybridStaticHofX().packEigen(mask);
    ASSERT(static_cast<size_t>(ys.rows()) == nstat && ys.cols() == omb.size());
    Log::info() << "Sequential ensemble DA: hybrid EAKF, " << nstat << " static members, "
                << "weight alpha " << wEns << ", static scaling f_s "
                << this->hybridStaticScaling() << ", static part "
                << (updateStatic_ ? "updated" : "not updated (DART)") << std::endl;
  }
  Eigen::VectorXd invVarR = this->invVarR_->packEigen(mask);
  ASSERT(yo.size() == omb.size() && invVarR.size() == omb.size() && yb.cols() == omb.size());
  std::vector<double> maskVec;  // 1.0 where valid, some other crazy number where masked out
  std::vector<size_t> maskSize;  // serialized size per obs space
  for (size_t i = 0; i < mask.size(); ++i) {
    std::vector<double> maskVecSub;
    mask[i].serialize(maskVecSub);
    maskSize.push_back(maskVecSub.size());
    maskVec.insert(maskVec.end(), maskVecSub.begin(), maskVecSub.end());
  }

  // sanity check, we have more than 1 ensemble member, right!?
  if (yb.rows() <= 1) {
    ABORT("SequentialEnsembleSolver::measurementUpdate requires more than 1 ensemble member");
  }

  // create a copy of the locations for the local obs.
  // I COULD have just used the iterator in the loops later, but the iterator
  // gets complicated when there are multiple obs spaces and obs spaces with
  // more than one variable, so i'm just throwing all that annoyance together
  // here instead.
  std::vector<eckit::geometry::Point3> locations;
  std::vector<size_t> obsSpaceOf;   // obs space index of each packed observation
  std::vector<size_t> obsVarOf;     // simulated variable index (within its obs space)
  locations.reserve(omb.size());
  obsSpaceOf.reserve(omb.size());
  obsVarOf.reserve(omb.size());
  std::vector<double>::iterator maskVecItr = maskVec.begin();
  for (size_t obSpaceIdx = 0; obSpaceIdx < this->obspaces_.size(); obSpaceIdx++) {
    const ObsSpace_ & obspace = this->obspaces_[obSpaceIdx];
    // variables per location: from the serialized vector (the variables of the departures,
    // e.g. the assimilated ones, may differ from the simulated ones)
    size_t nlocs = 0;
    for (ObservationIterator_ iter = obspace.begin(); iter != obspace.end(); ++iter) ++nlocs;
    if (nlocs == 0) {
      maskVecItr += maskSize[obSpaceIdx];
      continue;
    }
    if (maskSize[obSpaceIdx] % nlocs != 0) {
      ABORT("SequentialEnsembleSolver: departures size is not a multiple of the locations");
    }
    const size_t nObspaceVars = maskSize[obSpaceIdx] / nlocs;
    size_t jloc = 0;
    for (ObservationIterator_ iter = obspace.begin(); iter != obspace.end(); ++iter, ++jloc) {
      // the serialized mask is (location, variable) ordered, one entry per variable
      for (size_t jj = 0; jj < nObspaceVars; jj++) {
        if (*maskVecItr == 1.0) {
          // third coordinate: the vertical coordinate of the observation (element) if its
          // localization has one (vertical localization, e.g. per channel for radiances),
          // else NaN (no vertical localization of this observation)
          const eckit::geometry::Point3 loc = *iter;
          double vcoord = std::numeric_limits<double>::quiet_NaN();
          if (!this->obsloc().verticalCoordinate(obSpaceIdx, jloc * nObspaceVars + jj,
                                                 vcoord)) {
            vcoord = std::numeric_limits<double>::quiet_NaN();
          }
          locations.emplace_back(loc[0], loc[1], vcoord);
          obsSpaceOf.push_back(obSpaceIdx);
          obsVarOf.push_back(jj);
        }
        ++maskVecItr;
      }
    }
  }
  ASSERT(static_cast<Eigen::Index>(locations.size()) == omb.size());
  {
    size_t nvert = 0;
    for (const auto & loc : locations) if (!std::isnan(loc[2])) ++nvert;
    comm.allReduceInPlace(nvert, eckit::mpi::sum());
    if (nvert > 0) {
      Log::info() << "Sequential ensemble DA: " << nvert << " observations with a vertical "
                  << "coordinate (vertical localization; needs a 3D geometry iterator, e.g. "
                  << "MPAS 'iterator dimension: 3')" << std::endl;
    }
  }

  // global order of the observations: (owner task, local index)
  const int nobs_local = omb.size();
  int nobs_global;
  comm.allReduce(nobs_local, nobs_global, eckit::mpi::sum());
  std::vector<std::pair<int, int>> obsOrder;
  obsOrder.reserve(nobs_global);
  {
    std::vector<int> peRecvCount(comm.size());
    std::vector<int> peDispls(comm.size());
    comm.allGather(nobs_local, peRecvCount.begin(), peRecvCount.end());
    int sum = 0;
    for (size_t i = 0; i < peRecvCount.size(); ++i) {
      peDispls[i] = sum;
      sum += peRecvCount[i];
    }
    if (!orderByLocation_) {
      // as read: in task order, then local order (depends on the number of tasks)
      for (size_t pe = 0; pe < peRecvCount.size(); ++pe) {
        for (int j = 0; j < peRecvCount[pe]; ++j) obsOrder.emplace_back(pe, j);
      }
    } else {
      // sorted by obs space, variable, location and value: the same order for any number
      // of tasks (identical observations commute)
      constexpr int nkey = 6;
      std::vector<double> keysLocal(nkey * nobs_local);
      for (int j = 0; j < nobs_local; ++j) {
        keysLocal[nkey * j] = obsSpaceOf[j];
        keysLocal[nkey * j + 1] = obsVarOf[j];
        for (size_t jc = 0; jc < 3; ++jc) {
          // no NaN in the keys (strict weak ordering): NaN vertical coordinate -> lowest
          const double v = locations[j][jc];
          keysLocal[nkey * j + 2 + jc] = std::isnan(v) ? -std::numeric_limits<double>::max() : v;
        }
        keysLocal[nkey * j + 5] = yo(j);
      }
      std::vector<int> keyCounts(comm.size()), keyDispls(comm.size());
      for (size_t i = 0; i < keyCounts.size(); ++i) {
        keyCounts[i] = nkey * peRecvCount[i];
        keyDispls[i] = nkey * peDispls[i];
      }
      std::vector<double> keys(nkey * static_cast<size_t>(nobs_global));
      comm.allGatherv(keysLocal.begin(), keysLocal.end(), keys.begin(),
                      keyCounts.data(), keyDispls.data());
      std::vector<size_t> perm(nobs_global);
      std::iota(perm.begin(), perm.end(), 0);
      std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
        return std::lexicographical_compare(keys.begin() + nkey * a,
                                            keys.begin() + nkey * (a + 1),
                                            keys.begin() + nkey * b,
                                            keys.begin() + nkey * (b + 1));
      });
      for (const size_t g : perm) {
        // owner: the last task whose displacement is <= g (tasks without observations share
        // the displacement of the next task, which comes after them)
        const int pe = std::upper_bound(peDispls.begin(), peDispls.end(),
                                        static_cast<int>(g)) - peDispls.begin() - 1;
        obsOrder.emplace_back(pe, static_cast<int>(g) - peDispls[pe]);
      }
    }
  }

  // grid points of this PE and their locations, computed once (dereferencing a geometry
  // iterator can be expensive, e.g. a call to Fortran)
  std::vector<GeometryIterator_> gridIters;
  std::vector<eckit::geometry::Point3> gridPoints;
  for (GeometryIterator_ geomItr = this->geometry_.begin();
       geomItr != this->geometry_.end(); ++geomItr) {
    gridIters.push_back(geomItr);
    gridPoints.push_back(*geomItr);
  }
  // columns: grid points with the same horizontal location (3D iterators, e.g. MPAS
  // 'iterator dimension: 3'). The horizontal localization of a column is computed once per
  // observation, and its points are visited only if it is > 0. The points of a column are
  // sorted by their vertical coordinate (z, when all are finite: sorted), so that the vertical
  // localization of an observation is evaluated only from its level outward, until it is 0.
  struct Column {
    eckit::geometry::Point3 point;
    std::vector<size_t> members;
    std::vector<double> z;
    bool sorted = false;
  };
  std::vector<Column> columns;
  {
    std::map<std::pair<double, double>, size_t> colIndex;
    for (size_t ig = 0; ig < gridPoints.size(); ++ig) {
      const std::pair<double, double> key(gridPoints[ig][0], gridPoints[ig][1]);
      auto it = colIndex.find(key);
      if (it == colIndex.end()) {
        it = colIndex.emplace(key, columns.size()).first;
        columns.push_back({eckit::geometry::Point3(key.first, key.second,
                                                   std::numeric_limits<double>::quiet_NaN()),
                           {}});
      }
      columns[it->second].members.push_back(ig);
    }
    for (Column & col : columns) {
      col.sorted = col.members.size() > 1;
      for (const size_t ig : col.members) {
        if (!std::isfinite(gridPoints[ig][2])) col.sorted = false;
      }
      if (!col.sorted) continue;
      std::stable_sort(col.members.begin(), col.members.end(), [&](size_t a, size_t b) {
        return gridPoints[a][2] < gridPoints[b][2];});
      for (const size_t ig : col.members) col.z.push_back(gridPoints[ig][2]);
    }
  }

  const Eigen::Index nmem = yb.rows();
  const size_t ntimes = ana_pert.time_size();

  // the local state ensemble of every grid point, packed once and kept in memory during the
  // loop (one pack per point instead of one per point and observation), written back at the end
  std::vector<std::vector<Eigen::MatrixXd>> Xc(gridIters.size(),
                                               std::vector<Eigen::MatrixXd>(ntimes));
  {
    util::Timer timer(classname(), "packState");
    for (size_t ig = 0; ig < gridIters.size(); ++ig) {
      for (size_t itime = 0; itime < ntimes; ++itime) {
        ana_pert.packEigen(Xc[ig][itime], gridIters[ig], itime);
      }
    }
  }

  // hybrid: the static anomalies of every grid point (unscaled)
  std::vector<std::vector<Eigen::MatrixXd>> Xs;
  if (hybrid) {
    Xs.assign(gridIters.size(), std::vector<Eigen::MatrixXd>(ntimes));
    for (size_t ig = 0; ig < gridIters.size(); ++ig) {
      for (size_t itime = 0; itime < ntimes; ++itime) {
        Xs[ig][itime] = this->hybridStaticAt(bkg_pert, gridIters[ig], itime);
        ASSERT(Xs[ig][itime].rows() == Xc[ig][itime].rows());
      }
    }
  }

  // prior multiplicative inflation ("inflation: mult", as the LETKF's prior covariance
  // factor): state and observation prior perturbations scaled by sqrt(mult)
  const double mult = this->inflopt_.getDouble("mult", 1.0);
  if (mult > 0.0 && mult != 1.0) {
    const double s = std::sqrt(mult);
    for (auto & Xt : Xc) for (Eigen::MatrixXd & X : Xt) X *= s;
    yb *= static_cast<float>(s);
    Log::info() << "Sequential ensemble DA: prior multiplicative inflation " << mult << std::endl;
  }

  // spatial pruning (optional): columns and local observations sorted by latitude; for an
  // observation, only those within the latitude band of the cutoff, and within the cutoff by
  // the haversine distance (1% margin), are passed to the localization
  const double earthRadius = 6371229.0;
  const double deg = 3.14159265358979323846 / 180.0;
  const double cutAngle = cutoff_ > 0.0 ? 1.01 * cutoff_ / earthRadius : 0.0;
  const double havCut = std::pow(std::sin(0.5 * std::min(cutAngle, 3.14159265358979323846)), 2);
  auto withinCutoff = [&](const eckit::geometry::Point3 & a, const eckit::geometry::Point3 & b) {
    const double dlat = (a[1] - b[1]) * deg, dlon = (a[0] - b[0]) * deg;
    const double hav = std::pow(std::sin(0.5 * dlat), 2) + std::cos(a[1] * deg) *
                       std::cos(b[1] * deg) * std::pow(std::sin(0.5 * dlon), 2);
    return hav <= havCut;
  };
  std::vector<size_t> colByLat(columns.size()), obsByLat(nobs_local);
  std::vector<double> colLat(columns.size()), obsLat(nobs_local);
  std::iota(colByLat.begin(), colByLat.end(), 0);
  std::iota(obsByLat.begin(), obsByLat.end(), 0);
  if (cutoff_ > 0.0) {
    std::sort(colByLat.begin(), colByLat.end(), [&](size_t a, size_t b) {
      return columns[a].point[1] < columns[b].point[1];});
    std::sort(obsByLat.begin(), obsByLat.end(), [&](size_t a, size_t b) {
      return locations[a][1] < locations[b][1];});
    for (size_t i = 0; i < colByLat.size(); ++i) colLat[i] = columns[colByLat[i]].point[1];
    for (size_t i = 0; i < obsByLat.size(); ++i) obsLat[i] = locations[obsByLat[i]][1];
  }
  // range [first, last) of a latitude-sorted list within the band of an observation
  auto band = [&](const std::vector<double> & lats, const double lat, size_t & first,
                  size_t & last) {
    if (cutoff_ <= 0.0) {
      first = 0;
      last = lats.size();
      return;
    }
    const double dl = cutAngle / deg;
    first = std::lower_bound(lats.begin(), lats.end(), lat - dl) - lats.begin();
    last = std::upper_bound(lats.begin(), lats.end(), lat + dl) - lats.begin();
  };

  // probit transforms: observations (local) and state (grid point, time, value).
  // Observation priors become full probit values (or full physical values where there is
  // no spread); the state holds probit values (or full physical values) until the end.
  std::vector<qceff::ProbitTransform> obsT;
  std::vector<std::vector<std::vector<qceff::ProbitTransform>>> stateT;
  std::unique_ptr<IncrementSet_> meanInc;
  if (probit_) {
    util::Timer timer(classname(), "probitTransforms");
    obsT.resize(nobs_local);
    std::vector<double> full(nmem), z(nmem);
    size_t nactive = 0, nobsFallback = 0;
    for (int j = 0; j < nobs_local; ++j) {
      const double pmean = yb.col(j).template cast<double>().mean();
      const double ybar = yo(j) - omb(j);
      for (Eigen::Index i = 0; i < nmem; ++i) full[i] = ybar + (yb(i, j) - pmean);
      if (obsT[j].fit(this->obsTransform(obsSpaceOf[j]), full.data(), full.size())) {
        obsT[j].priorProbit(full.data(), full.size(), z.data());
        ++nactive;
        if (obsT[j].fellBack()) ++nobsFallback;
      } else {
        z = full;
      }
      for (Eigen::Index i = 0; i < nmem; ++i) yb(i, j) = z[i];
    }

    // ensemble mean (or control) values at the grid points
    meanInc = std::make_unique<IncrementSet_>(this->geometry_, ana_pert.variables(),
                                              this->xbmean_);
    stateT.resize(gridIters.size());
    size_t nstate = 0, nstateActive = 0, nstateFallback = 0;
    for (size_t ig = 0; ig < gridIters.size(); ++ig) {
      stateT[ig].resize(ntimes);
      for (size_t itime = 0; itime < ntimes; ++itime) {
        Eigen::MatrixXd & X = Xc[ig][itime];
        Eigen::MatrixXd M;
        meanInc->packEigen(M, gridIters[ig], itime);
        // variable of each value at this grid point
        const LocalIncrement gp = ana_pert(itime, 0).getLocal(gridIters[ig]);
        const std::vector<int> & varlens = gp.getVarLens();
        std::vector<qceff::TransformSpec> spec(X.rows());
        size_t row = 0;
        for (size_t jv = 0; jv < varlens.size(); ++jv) {
          const qceff::TransformSpec s = stateTransform(gp.getVars()[jv].name());
          for (int jl = 0; jl < varlens[jv] && row < static_cast<size_t>(X.rows()); ++jl) {
            spec[row] = s;
            ++row;
          }
        }
        stateT[ig][itime].resize(X.rows());
        for (Eigen::Index iv = 0; iv < X.rows(); ++iv) {
          for (Eigen::Index i = 0; i < nmem; ++i) full[i] = X(iv, i) + M(iv, 0);
          qceff::ProbitTransform & T = stateT[ig][itime][iv];
          if (T.fit(spec[iv], full.data(), full.size())) {
            T.priorProbit(full.data(), full.size(), z.data());
            ++nstateActive;
            if (T.fellBack()) ++nstateFallback;
          } else {
            z = full;
          }
          for (Eigen::Index i = 0; i < nmem; ++i) X(iv, i) = z[i];
          ++nstate;
        }
      }
    }
    size_t counts[6] = {nactive, static_cast<size_t>(nobs_local), nstateActive, nstate,
                        nobsFallback, nstateFallback};
    for (size_t & c : counts) comm.allReduceInPlace(c, eckit::mpi::sum());
    Log::info() << "Probit transforms: " << counts[0] << " of " << counts[1]
                << " observations, " << counts[2] << " of " << counts[3]
                << " state values (the others have no prior spread)" << std::endl;
    if (counts[4] + counts[5] > 0) {
      Log::info() << "Probit transforms: beta replaced by uniform (moments admit no beta) for "
                  << counts[4] << " observations and " << counts[5] << " state values"
                  << std::endl;
    }
  }

  // one broadcast per observation: prior (perturbations, or full probit values), increments
  // and location
  // (and obs space)
  std::vector<double> bcast(2 * nmem + 4 + nstat + (nstat > 0 ? 1 : 0));
  // hybrid, for the current observation: its static anomalies (centred), the blended prior
  // variance alpha var_e + (1 - alpha) f_s var_s and the increments of the static anomalies
  // (update static part)
  Eigen::VectorXd ys_k_dev(nstat), ds_k(nstat);
  double priorVarHybrid = 0.0;
  const bool updateStatic = hybrid && updateStatic_;
  std::vector<bool> assimilated(nobs_local, false);
  std::vector<double> phys(nmem);

  // diagnostics: time computing (not waiting for the broadcast) on this task, localization
  // evaluations at grid points, and points skipped by the vertical pruning
  double busy = 0.0;
  size_t nvert = 0, nupdated = 0;
  // the state update of one grid point by the current observation
  auto updatePoint = [&](const size_t ig, const double localization,
                         const Eigen::VectorXf & ybDev, const double ybDev2,
                         const Eigen::VectorXf & dy) {
    for (size_t itime = 0; itime < ntimes; ++itime) {
      Eigen::MatrixXd & Xa = Xc[ig][itime];
      // regression between observation and state ensembles
      Eigen::VectorXd beta = (Xa * ybDev.template cast<double>()) / ybDev2;
      // hybrid: [alpha cov_e + (1 - alpha) f_s cov_s] / (alpha var_e + (1 - alpha) f_s var_s)
      Eigen::VectorXd betaHyb;
      if (hybrid) {
        betaHyb = (wEns * (Xa * ybDev.template cast<double>()) / (nmem - 1.0) +
                   wStat * (Xs[ig][itime] * ys_k_dev) / (nstat - 1.0)) / priorVarHybrid;
      }
      if (sec_) {
        // sample correlations of the members (Xa: perturbations, or full values with probit
        // regression); with the hybrid the correction factor of the members' correlation
        // multiplies the hybrid coefficient (as DART)
        for (Eigen::Index iv = 0; iv < Xa.rows(); ++iv) {
          const double xvar = (Xa.row(iv).array() - Xa.row(iv).mean()).matrix().squaredNorm();
          double r = (xvar > 0.0) ? beta(iv) * std::sqrt(ybDev2 / xvar) : 0.0;
          r = std::max(-1.0, std::min(1.0, r));
          if (hybrid) {
            betaHyb(iv) = sec_->correct(betaHyb(iv), r);
          } else {
            beta(iv) = sec_->correct(beta(iv), r);
          }
        }
      }
      if (hybrid) beta = betaHyb;
      Xa.noalias() += localization * beta * dy.transpose().template cast<double>();
      if (updateStatic) Xs[ig][itime].noalias() += localization * beta * ds_k.transpose();
    }
    ++nupdated;
  };

  // iterate globally over each observation sequentially
  for (Eigen::Index kk = 0; kk < nobs_global; ++kk)  {
    // determine which PE this should be coming from
    const size_t obSourcePE = obsOrder[kk].first;
    const bool obOwnedByThisPE = obSourcePE == comm.rank();
    const int jown = obsOrder[kk].second;

    // observation prior ensemble and increments, for the current observation
    // (to be calculated by the owner PE and then broadcast to all PEs)
    Eigen::VectorXf yb_k(nmem);
    Eigen::VectorXf delta_y_k(nmem);
    eckit::geometry::Point3 y_location;
    size_t y_space = 0;

    // calculate the observation increment (if PE owns this ob)
    if (obOwnedByThisPE) {
      if (jown < 0 || jown >= nobs_local || assimilated[jown]) {
        ABORT("SequentialEnsembleSolver: wrong local observation index");
      }

      // note, sanity check is done to ob error variance to make sure it is a
      // non-zero positive number, just in case.
      const double oberr_k = std::max(1.0 / invVarR(jown), 1e-12);
      yb_k = yb.col(jown);
      y_location = locations[jown];
      y_space = obsSpaceOf[jown];

      if (hybrid) {
        // blended prior variance, EAKF increments of the members with it
        const Eigen::VectorXf ysk = ys.col(jown);
        const double ve = (yb_k.array() - yb_k.mean()).matrix().squaredNorm() / (nmem - 1.0);
        const double vs = (ysk.array() - ysk.mean()).matrix().squaredNorm() / (nstat - 1.0);
        const double ph = wEns * ve + wStat * vs;
        if (ph > 0.0) {
          this->obsEnsembleUpdateHybrid(yb_k, omb(jown), oberr_k, ph, delta_y_k);
        } else {
          delta_y_k.setZero();
        }
        for (size_t js = 0; js < nstat; ++js) bcast[2 * nmem + 4 + js] = ysk(js);
        bcast[2 * nmem + 4 + nstat] = oberr_k;
      } else if (!probit_) {
        // calculate the observation ensemble increments (if PE owns this ob)
        this->obsEnsembleUpdate(yb_k, yo(jown), omb(jown), oberr_k,
                                obsSpaceOf[jown], obsVarOf[jown], delta_y_k);
      } else {
        // physical prior members, increments in physical space, then in probit space
        const qceff::ProbitTransform & T = obsT[jown];
        for (Eigen::Index i = 0; i < nmem; ++i) {
          phys[i] = T.active() ? T.value(yb_k(i)) : yb_k(i);
        }
        const double pmean = std::accumulate(phys.begin(), phys.end(), 0.0) / nmem;
        Eigen::VectorXf pert(nmem), dy(nmem);
        for (Eigen::Index i = 0; i < nmem; ++i) pert(i) = phys[i] - pmean;
        this->obsEnsembleUpdate(pert, yo(jown), yo(jown) - pmean, oberr_k,
                                obsSpaceOf[jown], obsVarOf[jown], dy);
        for (Eigen::Index i = 0; i < nmem; ++i) {
          if (!T.active()) {
            delta_y_k(i) = dy(i);
          } else {
            const double ya = phys[i] + dy(i);
            delta_y_k(i) = (T.atBound(phys[i]) && T.atBound(ya)) ? 0.0f :
                           static_cast<float>(T.probit(ya) - yb_k(i));
          }
        }
      }
      assimilated[jown] = true;

      for (Eigen::Index im = 0; im < nmem; ++im) {
        bcast[im] = yb_k(im);
        bcast[nmem + im] = delta_y_k(im);
      }
      for (size_t jc = 0; jc < 3; ++jc) bcast[2 * nmem + jc] = y_location[jc];
      bcast[2 * nmem + 3] = y_space;
    }

    // broadcast the packed data to all PEs
    comm.broadcast(bcast.data(), bcast.size(), obSourcePE);
    if (!obOwnedByThisPE) {
      for (Eigen::Index im = 0; im < nmem; ++im) {
        yb_k(im) = bcast[im];
        delta_y_k(im) = bcast[nmem + im];
      }
      y_location = eckit::geometry::Point3(bcast[2 * nmem], bcast[2 * nmem + 1],
                                           bcast[2 * nmem + 2]);
      y_space = static_cast<size_t>(bcast[2 * nmem + 3]);
    }

    const auto tStart = std::chrono::steady_clock::now();
    // compute deviations for observation ensemble, and squared norm, for use later.
    // Explicit recentering is required: yb_k is not guaranteed to have zero mean at
    // this point (verified empirically — omitting the subtraction changes analysis
    // answers in the L95 and QG tests).
    Eigen::VectorXf yb_k_dev = yb_k.array() - yb_k.mean();
    double yb_k_dev2 = yb_k_dev.squaredNorm();
    if (hybrid) {
      for (size_t js = 0; js < nstat; ++js) ys_k_dev(js) = bcast[2 * nmem + 4 + js];
      ys_k_dev.array() -= ys_k_dev.mean();
      priorVarHybrid = wEns * yb_k_dev2 / (nmem - 1.0) +
                       wStat * ys_k_dev.squaredNorm() / (nstat - 1.0);
      ds_k.setZero();
      if (updateStatic && priorVarHybrid > 0.0) {
        // the square-root (EAKF) reduction of the static anomalies in observation space
        const double r = bcast[2 * nmem + 4 + nstat];
        ds_k = (std::sqrt(r / (priorVarHybrid + r)) - 1.0) * ys_k_dev;
      }
    }

    // if there is no spread in the obs ensemble, skip it. otherwise, update the
    // subsequent obs ensembles and state ensemble (hybrid: no spread in either part).
    // The members' own spread is still needed for their regression (yb_k_dev2 > 0 is not
    // required with the hybrid: the members are then shifted by the static part alone).
    if (hybrid ? (priorVarHybrid > 0.0) : (yb_k_dev2 > 0.0)) {
      if (yb_k_dev2 <= 0.0) yb_k_dev2 = 1.0;   // hybrid only: no division by zero below
      // iterate over the observation prior ensembles on this PE not assimilated yet (within
      // the latitude band of the cutoff, if given)
      size_t ofirst, olast;
      band(obsLat, y_location[1], ofirst, olast);
      for (size_t io = ofirst; io < olast; ++io) {
        const size_t jj = obsByLat[io];
        if (assimilated[jj]) continue;
        if (cutoff_ > 0.0 && !withinCutoff(locations[jj], y_location)) continue;
        // calculate localization between the two obs, with the localization of the obs
        // space of the observation being assimilated (the product over all obs spaces made
        // it rho^(number of obs spaces))
        double localization = this->obsloc().computeLocalization(locations[jj], y_location,
                                                                 y_space);

        // if localization > 0.0, update the observation prior ensemble
        if (localization > 0.0)  {
          Eigen::VectorXf yb_j = yb.col(jj);
          Eigen::VectorXf delta_y_j(delta_y_k.size());

          // calculate regression between the two observation ensembles
          double beta = yb_k_dev.dot(yb_j) / yb_k_dev2;
          double betaHyb = 0.0;
          if (hybrid) {
            const Eigen::VectorXf ysj = ys.col(jj);
            betaHyb = (wEns * yb_k_dev.dot(yb_j) / (nmem - 1.0) +
                       wStat * ys_k_dev.dot(ysj.template cast<double>()) / (nstat - 1.0)) /
                      priorVarHybrid;
          }
          if (sec_) {
            const double jvar = (yb_j.array() - yb_j.mean()).matrix().squaredNorm();
            double r = (jvar > 0.0) ? beta * std::sqrt(yb_k_dev2 / jvar) : 0.0;
            r = std::max(-1.0, std::min(1.0, r));
            if (hybrid) {
              betaHyb = sec_->correct(betaHyb, r);
            } else {
              beta = sec_->correct(beta, r);
            }
          }
          if (hybrid) beta = betaHyb;

          delta_y_j = localization * beta * delta_y_k;
          if (!probit_) {
            // update the observation prior ensembles, and omb.
            // ensure mean of the delta_y_j is zero, since omb is updated separately with
            // the mean
            const double delta_mean = delta_y_j.mean();
            delta_y_j.array() -= delta_mean;
            omb(jj) -= delta_mean;
          }
          yb_j += delta_y_j;
          yb.col(jj) = yb_j;
          if (updateStatic) {
            ys.col(jj) += (localization * beta * ds_k).template cast<float>();
          }
        }
      }

      // state ensemble update, column by column
      const bool obsHasVertical = !std::isnan(y_location[2]);
      // vertical pruning: the localization is the horizontal factor of the column times the
      // vertical factor, the latter being the localization at the observation's horizontal
      // position (horizontal factor 1 at distance 0 is checked); the vertical factor does not
      // increase away from the observation's level, so each sorted column is scanned from
      // that level up and down until it is 0
      const bool pruneVertical = obsHasVertical &&
          this->obsloc().computeLocalization(
            eckit::geometry::Point3(y_location[0], y_location[1],
                                    std::numeric_limits<double>::quiet_NaN()),
            y_location, y_space) == 1.0;
      auto verticalFactor = [&](const size_t ig) {
        ++nvert;
        return this->obsloc().computeLocalization(
                 eckit::geometry::Point3(y_location[0], y_location[1], gridPoints[ig][2]),
                 y_location, y_space);
      };
      size_t cfirst, clast;
      band(colLat, y_location[1], cfirst, clast);
      for (size_t ic = cfirst; ic < clast; ++ic) {
        const Column & col = columns[colByLat[ic]];
        if (cutoff_ > 0.0 && !withinCutoff(col.point, y_location)) continue;
        double hloc = -1.0;   // horizontal localization of the column (NaN third coordinate:
                              // no vertical part), for columns of more than one point
        if (col.members.size() > 1) {
          hloc = this->obsloc().computeLocalization(col.point, y_location, y_space);
          if (hloc <= 0.0) continue;
        }
        if (pruneVertical && col.sorted) {
          const size_t nz = col.members.size();
          const size_t k0 = std::lower_bound(col.z.begin(), col.z.end(), y_location[2]) -
                            col.z.begin();
          for (size_t k = k0; k < nz; ++k) {          // at and above the observation
            const double v = verticalFactor(col.members[k]);
            if (v <= 0.0) break;
            updatePoint(col.members[k], hloc * v, yb_k_dev, yb_k_dev2, delta_y_k);
          }
          for (size_t k = k0; k-- > 0;) {             // below
            const double v = verticalFactor(col.members[k]);
            if (v <= 0.0) break;
            updatePoint(col.members[k], hloc * v, yb_k_dev, yb_k_dev2, delta_y_k);
          }
          continue;
        }
        for (const size_t ig : col.members) {
          // calculate localization between this grid point and the observation
          // location, and skip update if localization <= 0.0
          double localization = hloc;
          if (hloc < 0.0 || obsHasVertical) {
            ++nvert;
            localization = this->obsloc().computeLocalization(gridPoints[ig], y_location,
                                                              y_space);
          }
          if (localization <= 0.0) continue;
          updatePoint(ig, localization, yb_k_dev, yb_k_dev2, delta_y_k);
        }
      }  // end of state ensemble update
    }
    busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  }
  {
    // load balance of the observation loop: compute time per task (the rest is waiting)
    double bmax = busy, bsum = busy;
    comm.allReduceInPlace(bmax, eckit::mpi::max());
    comm.allReduceInPlace(bsum, eckit::mpi::sum());
    size_t counts[2] = {nvert, nupdated};
    for (size_t & c : counts) comm.allReduceInPlace(c, eckit::mpi::sum());
    const double bmean = bsum / comm.size();
    Log::info() << "Sequential ensemble DA: observation loop compute time per task: max "
                << bmax << " s, mean " << bmean << " s (load imbalance max/mean "
                << (bmean > 0.0 ? bmax / bmean : 0.0) << "); " << counts[0]
                << " localizations at grid points, " << counts[1] << " grid point updates"
                << std::endl;
  }

  // back from probit space (physical values minus the mean, or control), posterior
  // inflation, and write the local state ensembles back
  const bool posteriorInflation = this->inflopt_.getDouble("rtps", 0.0) > 0.0 ||
                                  this->inflopt_.getDouble("rtpp", 0.0) > 0.0;
  {
    util::Timer timer(classname(), "unpackState");
    for (size_t ig = 0; ig < gridIters.size(); ++ig) {
      for (size_t itime = 0; itime < ntimes; ++itime) {
        Eigen::MatrixXd & Z = Xc[ig][itime];
        if (probit_) {
          Eigen::MatrixXd M;
          meanInc->packEigen(M, gridIters[ig], itime);
          for (Eigen::Index iv = 0; iv < Z.rows(); ++iv) {
            const qceff::ProbitTransform & T = stateT[ig][itime][iv];
            for (Eigen::Index i = 0; i < nmem; ++i) {
              const double x = T.active() ? T.value(Z(iv, i)) : Z(iv, i);
              Z(iv, i) = x - M(iv, 0);
            }
          }
        }
        // posterior inflation (RTPP, RTPS) of the analysis perturbations about the analysis
        // mean, relative to the (uninflated) background perturbations, as the LETKF
        if (posteriorInflation) {
          Eigen::MatrixXd Xb;
          bkg_pert.packEigen(Xb, gridIters[ig], itime);
          const Eigen::VectorXd meanA = Z.rowwise().mean();
          Eigen::MatrixXd A = Z.colwise() - meanA;
          ETKF_posteriorInflation(Xb, A, this->inflopt_);
          Z = A.colwise() + meanA;
        }
        ana_pert.setEigen(Z, gridIters[ig], itime);
      }
    }
  }

  this->finalizeUpdate();
}

// -----------------------------------------------------------------------------

}  // namespace oops
#endif  // OOPS_ASSIMILATION_SEQUENTIALENSEMBLESOLVER_H_
