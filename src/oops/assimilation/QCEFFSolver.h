/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_QCEFFSOLVER_H_
#define OOPS_ASSIMILATION_QCEFFSOLVER_H_

#include <array>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/assimilation/EAKFSolver.h"
#include "oops/assimilation/SequentialEnsembleSolver.h"
#include "oops/generic/qceff/QuantileConservingUpdate.h"
#include "oops/util/Logger.h"

namespace oops {

/// Quantile-conserving ensemble filter (Anderson 2022, 2023, 2024) in the sequential
/// two-step framework: the observation prior ensemble of each observation is updated by
/// a quantile-conserving filter with a normal likelihood. By default the prior is the rank
/// histogram of the ensemble (Anderson 2010), so its shape is set by the ensemble itself;
/// only a physical lower bound may be given. Parametric priors (normal, gamma, lognormal,
/// optionally with a point mass at a lower bound) are available. The increments are then
/// regressed onto the remaining observation priors and the state, as in the EAKF
/// (SequentialEnsembleSolver).
/// With all priors normal the update is the EAKF.
///
/// \code{.yaml}
/// local ensemble DA:
///   solver: QCEFF
///   qceff:
///     default: {prior: rank histogram}  # optional; the rank histogram is the default
///     obs spaces:                       # by obs space name (obs space.name)
///     - name: Radar reflectivity
///       lower bound: -10.0              # physical bound; members there form a point mass
///       likelihood: ensemble            # ensemble (DART, default) | exact
///     - name: Aircraft
///       prior: kde                      # kernel density estimate (DART), smooth prior
///     - name: Radiosonde
///       prior: normal                   # rank histogram | normal | gamma | lognormal
///     - name: Precipitation
///       prior: gamma                    # parametric: lower bound default 0,
///       point mass at bound: true       #   point mass at bound default false
///     - name: Cloud fraction
///       prior: beta                     # bounded on both sides: beta (moments fit; uniform
///       lower bound: 0.0                #   if the moments admit none) or uniform, on
///       upper bound: 1.0                #   [lower, upper], default [0, 1]
///     # bound tolerance: members <= bound + tolerance are at the bound (default 0)
///     quadrature points: 2000           # default 2000
/// \endcode
template<typename MODEL, typename OBS>
class QCEFFSolver : public SequentialEnsembleSolver<MODEL, OBS> {
  typedef Geometry<MODEL>   Geometry_;
  typedef ObsSpaces<OBS>    ObsSpaces_;
  typedef StateSet<MODEL>   StateSet_;

 public:
  static const std::string classname() {return "oops::QCEFFSolver";}

  QCEFFSolver(ObsSpaces_ & obspaces, const Geometry_ & geometry,
              const eckit::Configuration & config, size_t nens,
              const StateSet_ & xbmean, const Variables & incvars);

  virtual ~QCEFFSolver() = default;

 protected:
  void obsEnsembleUpdate(const Eigen::VectorXf & yb_k,
                         const double yo_k,
                         const double omb_k,
                         const double oberr_variance_k,
                         const size_t obsspace_k,
                         const size_t obsvar_k,
                         Eigen::VectorXf & delta_y_k) override;

  void finalizeUpdate() override;

  /// the observation prior's kind and bounds: KDE, beta or uniform as the prior; else the
  /// rank histogram with the prior's lower bound
  qceff::TransformSpec obsTransform(const size_t jspace) const override {
    const qceff::Distribution & d = dist_[jspace];
    qceff::TransformSpec spec;
    spec.kind = d.prior == qceff::Prior::Kde ? qceff::TransformSpec::Kind::Kde :
                d.prior == qceff::Prior::Beta ? qceff::TransformSpec::Kind::Beta :
                d.prior == qceff::Prior::Uniform ? qceff::TransformSpec::Kind::Uniform :
                qceff::TransformSpec::Kind::RankHistogram;
    spec.hasBound = d.hasBound;
    spec.bound = d.bound;
    spec.tol = d.boundTolerance;
    spec.upper = d.upperBound;
    return spec;
  }

 private:
  static qceff::Distribution readDistribution(const eckit::Configuration & conf);

  std::vector<qceff::Distribution> dist_;   ///< per obs space
  size_t nquad_;
  std::vector<double> yb_, ya_;              ///< work arrays (full values)
  /// per obs space and status: number of observations
  std::vector<std::array<size_t, static_cast<size_t>(qceff::Status::NStatus)>> counts_;
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
QCEFFSolver<MODEL, OBS>::QCEFFSolver(ObsSpaces_ & obspaces, const Geometry_ & geometry,
                                     const eckit::Configuration & config, size_t nens,
                                     const StateSet_ & xbmean, const Variables & incvars)
  : SequentialEnsembleSolver<MODEL, OBS>(obspaces, geometry, config, nens, xbmean, incvars),
    nquad_(2000)
{
  const eckit::LocalConfiguration qconf = config.has("local ensemble DA.qceff") ?
      eckit::LocalConfiguration(config, "local ensemble DA.qceff") :
      eckit::LocalConfiguration();
  nquad_ = qconf.getUnsigned("quadrature points", 2000);
  if (nquad_ < 100) throw eckit::BadValue("qceff: 'quadrature points' must be >= 100");

  const qceff::Distribution defaultDist = qconf.has("default") ?
      readDistribution(eckit::LocalConfiguration(qconf, "default")) : qceff::Distribution();
  dist_.assign(obspaces.size(), defaultDist);
  std::vector<bool> found(obspaces.size(), false);
  std::vector<eckit::LocalConfiguration> spaceConfs;
  if (qconf.has("obs spaces")) spaceConfs = qconf.getSubConfigurations("obs spaces");
  for (const eckit::LocalConfiguration & sconf : spaceConfs) {
    const std::string name = sconf.getString("name");
    bool matched = false;
    for (size_t jj = 0; jj < obspaces.size(); ++jj) {
      if (obspaces[jj].obsname() == name) {
        dist_[jj] = readDistribution(sconf);
        found[jj] = true;
        matched = true;
      }
    }
    if (!matched) throw eckit::BadValue("qceff: no obs space named '" + name + "'");
  }
  counts_.resize(obspaces.size());
  for (auto & c : counts_) c.fill(0);

  Log::info() << "QCEFF priors:" << std::endl;
  for (size_t jj = 0; jj < obspaces.size(); ++jj) {
    const qceff::Distribution & d = dist_[jj];
    const std::string prior = d.prior == qceff::Prior::Normal ? "normal (EAKF)" :
                              d.prior == qceff::Prior::Gamma ? "gamma" :
                              d.prior == qceff::Prior::Lognormal ? "lognormal" :
                              d.prior == qceff::Prior::Kde ? "kde" :
                              d.prior == qceff::Prior::Beta ? "beta" :
                              d.prior == qceff::Prior::Uniform ? "uniform" : "rank histogram";
    Log::info() << "  " << obspaces[jj].obsname() << ": " << prior;
    if (d.hasBound) {
      Log::info() << ", lower bound " << d.bound
                  << (d.pointMass ? ", point mass at the bound" : "");
      if (d.prior == qceff::Prior::Beta || d.prior == qceff::Prior::Uniform) {
        Log::info() << ", upper bound " << d.upperBound;
      }
    }
    Log::info() << (found[jj] ? "" : " (default)") << std::endl;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
qceff::Distribution QCEFFSolver<MODEL, OBS>::readDistribution(const eckit::Configuration & c) {
  qceff::Distribution d;
  d.prior = qceff::priorFromString(c.getString("prior", "rank histogram"));
  // members <= bound + tolerance are at the bound; 0 (exact equality) as in DART, since
  // the units vary (e.g. mixing ratios of 1e-8 kg/kg are not at the bound)
  d.boundTolerance = c.getDouble("bound tolerance", 0.0);
  if (d.prior == qceff::Prior::Kde) {
    // kernel density estimate (DART kde_distribution_mod): only the physical bound is given
    d.hasBound = c.has("lower bound");
    d.bound = c.getDouble("lower bound", 0.0);
    d.pointMass = true;
  } else if (d.prior == qceff::Prior::RankHistogram) {
    // shape from the ensemble; only the physical bound (if any) is given. Members at the
    // bound always form a point mass.
    d.hasBound = c.has("lower bound");
    d.bound = c.getDouble("lower bound", 0.0);
    d.pointMass = true;
    const std::string like = c.getString("likelihood", "ensemble");
    if (like != "ensemble" && like != "exact") {
      throw eckit::BadValue("qceff: 'likelihood' must be 'ensemble' (DART) or 'exact'");
    }
    d.exactLikelihood = like == "exact";
  } else if (d.prior == qceff::Prior::Beta || d.prior == qceff::Prior::Uniform) {
    // bounded on both sides, default [0, 1] (DART: the standard beta); members outside are
    // taken at the bounds and members at a bound stay there
    d.hasBound = true;
    d.bound = c.getDouble("lower bound", 0.0);
    d.upperBound = c.getDouble("upper bound", 1.0);
    if (!(d.upperBound > d.bound)) {
      throw eckit::BadValue("qceff: 'upper bound' must exceed 'lower bound'");
    }
    if (c.getBool("point mass at bound", false)) {
      throw eckit::BadValue("qceff: no point mass with a beta or uniform prior");
    }
  } else if (d.prior == qceff::Prior::Normal) {
    if (c.has("lower bound") || c.getBool("point mass at bound", false)) {
      throw eckit::BadValue("qceff: a normal prior has no bound");
    }
  } else {
    d.hasBound = true;
    d.bound = c.getDouble("lower bound", 0.0);
    d.pointMass = c.getBool("point mass at bound", false);
  }
  return d;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void QCEFFSolver<MODEL, OBS>::obsEnsembleUpdate(const Eigen::VectorXf & yb_k,
                                                const double yo_k,
                                                const double omb_k,
                                                const double oberr_variance_k,
                                                const size_t obsspace_k,
                                                const size_t /*obsvar_k*/,
                                                Eigen::VectorXf & delta_y_k) {
  // normal prior: the EAKF, with the same arithmetic as EAKFSolver
  if (dist_[obsspace_k].prior == qceff::Prior::Normal) {
    EAKFSolver<MODEL, OBS>::eakfIncrement(yb_k, omb_k, oberr_variance_k, delta_y_k);
    ++counts_[obsspace_k][static_cast<size_t>(qceff::Status::Updated)];
    return;
  }

  // full prior members: mean H(x) (yo - omb) plus the perturbations about their mean
  const Eigen::Index n = yb_k.size();
  const double pertMean = yb_k.cast<double>().mean();
  const double ybar = yo_k - omb_k;
  yb_.resize(n);
  for (Eigen::Index i = 0; i < n; ++i) yb_[i] = ybar + (yb_k(i) - pertMean);

  const qceff::Status st = qceff::update(yb_, yo_k, oberr_variance_k, dist_[obsspace_k],
                                         ya_, nquad_);
  ++counts_[obsspace_k][static_cast<size_t>(st)];
  for (Eigen::Index i = 0; i < n; ++i) delta_y_k(i) = ya_[i] - yb_[i];
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void QCEFFSolver<MODEL, OBS>::finalizeUpdate() {
  const eckit::mpi::Comm & comm = this->geometry_.getComm();
  Log::info() << "QCEFF observation updates (all tasks):" << std::endl;
  for (size_t jj = 0; jj < counts_.size(); ++jj) {
    for (size_t is = 0; is < counts_[jj].size(); ++is) {
      size_t total = counts_[jj][is];
      comm.allReduceInPlace(total, eckit::mpi::sum());
      if (total > 0) {
        Log::info() << "  " << this->obspaces_[jj].obsname() << ": " << total << " "
                    << qceff::statusName(static_cast<qceff::Status>(is)) << std::endl;
      }
    }
    counts_[jj].fill(0);
  }
}

// -----------------------------------------------------------------------------

}  // namespace oops

#endif  // OOPS_ASSIMILATION_QCEFFSOLVER_H_
