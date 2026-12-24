/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_RUNS_PREEMPTIVEFORECAST_H_
#define OOPS_RUNS_PREEMPTIVEFORECAST_H_

#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/assimilation/EFSOReduction.h"
#include "oops/assimilation/ETKFLinearAlgebra.h"
#include "oops/assimilation/instantiateLocalEnsembleSolverFactory.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/assimilation/ObsPatchGeometry.h"
#include "oops/assimilation/PreemptiveFlow.h"
#include "oops/assimilation/PreemptiveUpdate.h"
#include "oops/base/Geometry.h"
#include "oops/base/Increment.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/State.h"
#include "oops/base/StateSet.h"
#include "oops/base/Variables.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/util/DateTime.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "oops/util/parameters/OptionalParameter.h"
#include "oops/util/parameters/Parameter.h"
#include "oops/util/parameters/Parameters.h"
#include "oops/util/parameters/RequiredParameter.h"
#include "oops/util/TimeWindow.h"

namespace oops {

// -----------------------------------------------------------------------------
/// \brief Parameters of the "preemptive" section.

class PreemptiveOutputParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(PreemptiveOutputParameters, Parameters)
 public:
  /// mean of the preemptive forecast (write configuration of a state)
  OptionalParameter<eckit::LocalConfiguration> mean{"mean", this};
  /// its members (write configuration of an ensemble, "%{member}%" in the name)
  OptionalParameter<eckit::LocalConfiguration> members{"members", this};
};

class PreemptiveForecastItemParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(PreemptiveForecastItemParameters, Parameters)
 public:
  /// forecasts from the background members, as many as the background
  RequiredParameter<eckit::LocalConfiguration> ensemble{"ensemble", this};
  /// optional state at the forecast time (one time) to verify against: error of the mean
  /// forecast from the background and of the preemptive forecast
  OptionalParameter<eckit::LocalConfiguration> verification{"verification", this};
  /// optional real forecast from the analysis mean (one time): distance of the preemptive
  /// forecast mean to it, relative to the change from the forecast from the background
  OptionalParameter<eckit::LocalConfiguration> fromAnalysis{"from analysis", this};
  Parameter<PreemptiveOutputParameters> output{"output", {}, this};
};

/// Flow-dependent localization (Brook, Bishop and Protat 2026; oops/assimilation/PreemptiveFlow.h)
class PreemptiveFlowParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(PreemptiveFlowParameters, Parameters)
 public:
  /// horizontal smoothing scale (km) of the members and of their H(x); 0: no smoothing
  Parameter<double> smoothingScale{"smoothing scale", 100.0, this};
  /// fraction of the mean smoothed variance added before normalizing: fades the update where
  /// the smoothed spread is small
  Parameter<double> smoothingEpsilon{"smoothing epsilon", 0.01, this};
  /// standard deviation of the H(x) smoothing in the vertical coordinate that the obs
  /// localizations of each obs space give (UFO: "Vertical localization"); 0: horizontal only
  Parameter<double> observationVerticalStd{"observation vertical std", 0.0, this};
  /// the H(x) smoothing in the logarithm of that vertical coordinate (pressure)
  Parameter<bool> observationVerticalLog{"observation vertical log", false, this};
  /// the observation errors are divided by this, in (0, 1]
  Parameter<double> influence{"influence", 1.0, this};
  /// relaxation of the whole update to the forecast, in [0, 1)
  Parameter<double> rtbf{"rtbf", 0.0, this};
  /// update the ensemble mean only (the members keep their perturbations)
  Parameter<bool> meanOnly{"mean only", false, this};
};

class PreemptiveParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(PreemptiveParameters, Parameters)
 public:
  RequiredParameter<std::vector<PreemptiveForecastItemParameters>> forecasts{"forecasts", this};
  /// "distance": the weights of the assimilation at each grid point (its localization);
  /// "flow": flow-dependent localization (section "flow")
  Parameter<std::string> localization{"localization", "distance", this};
  Parameter<PreemptiveFlowParameters> flow{"flow", {}, this};
};

// -----------------------------------------------------------------------------

/// \brief Preemptive forecast: the update of the LETKF/GETKF applied to forecasts.
///
/// The forecasts that started from the background members are updated with the local weights
/// the assimilation computed from the observations at the analysis time (Kalnay et al. 2007,
/// "no-cost smoother"; Hotta et al. 2017, "proactive QC"): x_f^a(i) = mean(x_f^b) + X_f^b W(i),
/// to first order the forecasts from the analysis members, without running them. A lead time
/// < 0 (states before the analysis time) gives the no-cost smoother; 0 gives the analysis
/// itself, to rounding.
///
/// "geometry", "time window", "background", "observations", "local ensemble DA",
/// "increment variables" and "driver" are those of the assimilation (obsdatain = its obsout
/// files, which hold hofx0_<i>, EffectiveError0 and EffectiveQC0; "driver.read HX from disk",
/// default true here). The weights are those of the assimilation: the same solver,
/// localization, observation selection, inflation and EnKF bias correction. The "preemptive"
/// section lists the forecasts (PreemptiveParameters):
///
///   preemptive:
///     forecasts:
///     - ensemble: {...}               # forecasts from the background members
///       verification: {...}           # optional: state to verify against
///       from analysis: {...}          # optional: real forecast from the analysis mean
///       output:
///         mean: {...}                 # optional
///         members: {...}              # optional
///
/// The forecast ensembles may have several times (e.g. hourly output of the same run).
/// Not with "driver.use control member" (the dual-resolution control): the members are
/// centred on their own mean.
///
/// "localization: flow" (Brook, Bishop and Protat 2026, arXiv:2611.34977): instead of the
/// weights of the assimilation at each grid point, one gain-form ETKF for all observations with
/// the modulated ensemble of the smoothed members (PreemptiveFlow.h), whose localization is
/// taken from the H(x) at the observation time and from the forecast at each forecast time, so
/// that it moves with the flow. The observations, H(x), QC, errors and EnKF bias correction are
/// those of the assimilation; its obs localizations only give the vertical coordinate of the
/// H(x) smoothing; its posterior inflation (rtpp, rtps) is applied, its prior inflation (mult)
/// is not. The grid-point values must be columns of the same layout at every point (MPAS:
/// "iterator dimension: 2"), smoothed level by level.
///
///   preemptive:
///     localization: flow
///     flow:
///       smoothing scale: 100.          # km
///       smoothing epsilon: 0.01
///       observation vertical std: 0.   # vertical coordinate units; 0: horizontal only
///       observation vertical log: false
///       influence: 1.                  # obs errors / influence
///       rtbf: 0.                       # relaxation to the forecast
///       mean only: false
template <typename MODEL, typename OBS>
class PreemptiveForecast : public Application {
  typedef Geometry<MODEL>                  Geometry_;
  typedef Increment<MODEL>                 Increment_;
  typedef IncrementSet<MODEL>              IncrementSet_;
  typedef LocalEnsembleSolver<MODEL, OBS>  LocalSolver_;
  typedef ObsSpaces<OBS>                   ObsSpaces_;
  typedef State<MODEL>                     State_;
  typedef StateSet<MODEL>                  StateSet_;

 public:
  explicit PreemptiveForecast(const eckit::mpi::Comm & comm = oops::mpi::world())
    : Application(comm) {
    instantiateLocalEnsembleSolverFactory<MODEL, OBS>();
  }

  virtual ~PreemptiveForecast() = default;

  int execute(const eckit::Configuration & fullConfig) const override {
    PreemptiveParameters params;
    params.validateAndDeserialize(eckit::LocalConfiguration(fullConfig, "preemptive"));
    if (fullConfig.getBool("driver.use control member", false)) {
      throw eckit::NotImplemented("preemptive forecast with 'driver.use control member'",
                                  Here());
    }
    const bool testPrints = fullConfig.getBool("driver.do test prints", true);

    const Geometry_ geometry(eckit::LocalConfiguration(fullConfig, "geometry"),
                             this->getComm());

    // ---- observations at the analysis time ----
    const util::TimeWindow timeWindow(fullConfig.getSubConfiguration("time window"));
    eckit::LocalConfiguration obsConfig =
        fullConfig.getSubConfiguration("observations").getSubConfiguration("observers");
    if (fullConfig.getBool("driver.update obs config with geometry info", true)) {
      updateObsConfigWithPatchGeometry(geometry, obsConfig);
    }
    const eckit::mpi::Comm & time = oops::mpi::myself();
    ObsSpaces_ obsdb(obsConfig, this->getComm(), timeWindow, time);

    // ---- the solver of the assimilation, with its H(x) and innovations ----
    // (the solver keeps a reference to the background mean; the members are released)
    std::unique_ptr<LocalSolver_> solver;
    std::unique_ptr<StateSet_> bkgMean;
    size_t nens = 0;
    Variables incvars;
    {
      const StateSet_ bkg(geometry, eckit::LocalConfiguration(fullConfig, "background"));
      nens = bkg.ens_size();
      bkgMean = std::make_unique<StateSet_>(bkg.ens_mean());
      incvars = fullConfig.has("increment variables")
                ? Variables(fullConfig, "increment variables") : bkg.variables();
      solver = LocalEnsembleSolverFactory<MODEL, OBS>::create(obsdb, geometry, fullConfig,
                                                              nens, *bkgMean, incvars);
      // the plain deterministic LETKF/GETKF (no hybrid, SDL, lpf, cross validation, EAKF):
      // their update is a transform of the input perturbations by weights that depend on the
      // observations only
      solver->checkImpactSupported("preemptive");
      solver->computeHofX(bkg, 0, fullConfig.getBool("driver.read HX from disk", true));
    }
    // EnKF bias correction as in the assimilation, without rewriting its output files
    solver->enkfBiasCorrection(false);

    // flow-dependent localization: one solve for all forecasts
    const std::string localization = params.localization.value();
    if (localization != "distance" && localization != "flow") {
      throw eckit::BadValue("preemptive.localization must be 'distance' or 'flow': " +
                            localization, Here());
    }
    const PreemptiveFlowParameters & flowParams = params.flow.value();
    const eckit::LocalConfiguration inflopt =
        fullConfig.getSubConfiguration("local ensemble DA.inflation");
    std::unique_ptr<preemptive::flow::Solution> flowSolution;
    if (localization == "flow") {
      flowSolution = std::make_unique<preemptive::flow::Solution>(
          flowSolve(*solver, obsdb, nens, flowParams, inflopt, fullConfig));
    }

    // ---- each forecast ----
    const std::vector<PreemptiveForecastItemParameters> & items = params.forecasts.value();
    std::vector<int> members(nens);
    std::iota(members.begin(), members.end(), 0);
    for (size_t jf = 0; jf < items.size(); ++jf) {
      const PreemptiveForecastItemParameters & item = items[jf];
      StateSet_ fc(geometry, item.ensemble.value());
      if (fc.ens_size() != nens) {
        throw eckit::UserError("preemptive.forecasts: the ensemble must have as many members "
                               "as the background", Here());
      }
      for (size_t jj = 0; jj < nens; ++jj) {
        for (size_t jt = 0; jt < fc.time_size(); ++jt) {
          if (fc(jt, jj).validTime() != fc(jt, 0).validTime()) {
            throw eckit::UserError("preemptive.forecasts: the members of an ensemble must be "
                                   "valid at the same times", Here());
          }
        }
      }
      const StateSet_ fcMean = fc.ens_mean();
      const IncrementSet_ fcPert(fc, fcMean, incvars, members);
      if (flowSolution) {
        flowUpdate(*flowSolution, geometry, fcPert, incvars, flowParams, inflopt, fc);
      } else {
        std::unique_ptr<IncrementSet_> anaPert;
        preemptive::update(*solver, geometry, fcPert, incvars, anaPert);
        preemptive::formMembers(fc, fcMean, fcPert, *anaPert);
      }
      const StateSet_ paMean = fc.ens_mean();
      Log::info() << "Preemptive forecast " << jf + 1 << " valid at " << fc[0].validTime()
                  << " formed" << std::endl;
      if (testPrints) {
        for (size_t jt = 0; jt < fc.time_size(); ++jt) {
          Log::test() << "Preemptive forecast " << jf + 1 << " mean:" << paMean[jt] << std::endl;
        }
        for (size_t jj = 0; jj < nens; ++jj) {
          for (size_t jt = 0; jt < fc.time_size(); ++jt) {
            Log::test() << "Preemptive forecast " << jf + 1 << " member " << jj + 1 << ":"
                        << fc(jt, jj) << std::endl;
          }
        }
      }

      diagnostics(jf, geometry, incvars, fcMean, paMean, item);

      // ---- output ----
      const PreemptiveOutputParameters & out = item.output.value();
      if (out.mean.value() != boost::none) {
        eckit::LocalConfiguration conf(*out.mean.value());
        conf.set("member", 0);
        paMean.write(conf);
      }
      if (out.members.value() != boost::none) fc.write(*out.members.value());
    }
    return 0;
  }

 private:
  typedef typename OBS::ObsSpace ObsSpaceImpl_;

  /// Flow-dependent localization, observation side: the assimilated observations of the
  /// solver with their smoothed, normalized H(x) perturbations, and the coefficients of the
  /// modulated members. Logs the fit to the observations before and after the update.
  preemptive::flow::Solution flowSolve(const LocalSolver_ & solver, const ObsSpaces_ & obsdb,
                                       const size_t nens, const PreemptiveFlowParameters & fp,
                                       const eckit::LocalConfiguration & inflopt,
                                       const eckit::Configuration & fullConfig) const {
    namespace pf = preemptive::flow;
    const eckit::mpi::Comm & comm = this->getComm();
    const double eps = fp.smoothingEpsilon.value();
    const double influence = fp.influence.value();
    const double rtbf = fp.rtbf.value();
    const double vstd = fp.observationVerticalStd.value();
    if (!(influence > 0.0 && influence <= 1.0)) {
      throw eckit::BadValue("preemptive.flow.influence must be in (0, 1]", Here());
    }
    if (!(rtbf >= 0.0 && rtbf < 1.0)) {
      throw eckit::BadValue("preemptive.flow.rtbf must be in [0, 1)", Here());
    }
    if (fp.smoothingScale.value() < 0.0 || eps < 0.0 || vstd < 0.0) {
      throw eckit::BadValue("preemptive.flow: smoothing scale, smoothing epsilon and "
                            "observation vertical std must not be negative", Here());
    }
    if (nens < 2) throw eckit::BadValue("preemptive.flow: two members or more", Here());
    if (inflopt.getDouble("mult", 1.0) != 1.0) {
      Log::warning() << "Preemptive flow localization: the prior multiplicative inflation "
                     << "(mult) of the assimilation is not applied" << std::endl;
    }
    if (fullConfig.has("local ensemble DA.adaptive inflation")) {
      Log::warning() << "Preemptive flow localization: the adaptive inflation of the "
                     << "assimilation is not applied" << std::endl;
    }
    // size of the eigenproblem in the modulated-ensemble space: N(N+1)(N+2)/6
    const size_t nmod = nens * (nens + 1) * (nens + 2) / 6;
    if (nmod > 20000) {
      throw eckit::UserError("preemptive.flow: " + std::to_string(nens) + " members give " +
                             std::to_string(nmod) + " modulated members, too many (at most "
                             "48 members)", Here());
    }
    // the H(x) smoothing needs the neighbours of every observation on its task
    const double smoothKm = fp.smoothingScale.value();
    const std::vector<eckit::LocalConfiguration> observers =
        fullConfig.getSubConfiguration("observations").getSubConfigurations("observers");
    for (const auto & ob : observers) {
      const std::string dist = ob.getString("obs space.distribution.name", "RoundRobin");
      const std::string name = ob.getString("obs space.name", "");
      if (comm.size() > 1 && smoothKm > 0.0 && dist != "Halo" &&
          dist != "InefficientDistribution") {
        throw eckit::UserError("preemptive.flow: obs space " + name + " has distribution " +
                               dist + ": the H(x) smoothing needs 'Halo' (halo size of at "
                               "least 2.2 x smoothing scale) or 'InefficientDistribution'",
                               Here());
      }
      if (dist == "Halo" && smoothKm > 0.0 &&
          ob.getDouble("obs space.distribution.halo size", 0.0) <
            3.0 * preemptive::flow::kKernelStd * smoothKm * 1000.0) {
        Log::warning() << "Preemptive flow localization: obs space " << name << ": halo size "
                       << "below 3 x 0.72 x smoothing scale, the H(x) near the patch edges "
                       << "are smoothed with part of their neighbours" << std::endl;
      }
    }
    const double miss = util::missingValue<double>();
    const Eigen::MatrixXf & Yb = solver.obsPerturbations().data();   // members x serial
    ASSERT(static_cast<size_t>(Yb.rows()) == nens);

    // ---- the assimilated values held by this task ----
    std::vector<double> lon, lat, z, dep, err;
    std::vector<size_t> group, col;
    std::vector<char> owned;
    std::vector<size_t> nvarsOf(obsdb.size(), 0);
    std::vector<size_t> groupStart(obsdb.size() + 1, 0);
    std::vector<std::vector<eckit::geometry::Point3>> locs(obsdb.size());
    std::vector<std::vector<bool>> patch(obsdb.size());
    std::vector<std::vector<double>> ombS(obsdb.size()), ivS(obsdb.size());
    const bool withIds = efso::HasLocationIds<ObsSpaceImpl_>::value;
    for (size_t jj = 0; jj < obsdb.size(); ++jj) {
      solver.omb()[jj].serialize(ombS[jj]);
      solver.assimilatedInverseVariance()[jj].serialize(ivS[jj]);
      for (auto it = obsdb[jj].begin(); it != obsdb[jj].end(); ++it) locs[jj].push_back(*it);
      const size_t nloc = locs[jj].size();
      const size_t nser = ombS[jj].size();
      if (nser > 0 && (nloc == 0 || nser % nloc != 0)) {
        throw eckit::BadValue("preemptive.flow: obs space " + obsdb[jj].obsname() + " has " +
                              std::to_string(nser) + " values for " + std::to_string(nloc) +
                              " locations", Here());
      }
      nvarsOf[jj] = nloc > 0 ? nser / nloc : 0;
      patch[jj].assign(nloc, comm.rank() == 0);
      if constexpr (efso::HasLocationIds<ObsSpaceImpl_>::value) {
        if (nloc > 0) obsdb[jj].obsspace().distribution()->patchObs(patch[jj]);
      }
    }
    if (!withIds) {
      // every task must hold every observation (owned by task 0)
      size_t nmin = 0, nmax = 0;
      for (size_t jj = 0; jj < obsdb.size(); ++jj) nmax += ombS[jj].size();
      nmin = nmax;
      comm.allReduceInPlace(nmin, eckit::mpi::min());
      comm.allReduceInPlace(nmax, eckit::mpi::max());
      if (nmin != nmax) {
        throw eckit::NotImplemented("preemptive.flow: these obs spaces have no location ids, so "
                                    "every task must hold all observations", Here());
      }
    }
    comm.allReduceInPlace(nvarsOf.begin(), nvarsOf.end(), eckit::mpi::max());
    for (size_t jj = 0; jj < obsdb.size(); ++jj) groupStart[jj + 1] = groupStart[jj] + nvarsOf[jj];
    for (size_t jj = 0; jj < obsdb.size(); ++jj) {
      const size_t nser = ombS[jj].size();
      const size_t nvars = nvarsOf[jj];
      const size_t offset = solver.obsPerturbations().serialOffset(jj);
      for (size_t n = 0; n < nser; ++n) {
        const double iv = ivS[jj][n];
        if (iv == miss || !(iv > 0.0) || ombS[jj][n] == miss || !std::isfinite(ombS[jj][n])) {
          continue;
        }
        const eckit::geometry::Point3 & p = locs[jj][n / nvars];
        lon.push_back(p[0]);
        lat.push_back(p[1]);
        // vertical coordinate of the smoothing (none: NaN, taken as 0 as in MPAS-STAT)
        const double nan = std::numeric_limits<double>::quiet_NaN();
        double vc = nan;
        if (vstd > 0.0 && (!solver.obsloc().verticalCoordinate(jj, n, vc) || vc == miss ||
                           !std::isfinite(vc))) {
          vc = nan;
        }
        if (vstd > 0.0 && fp.observationVerticalLog.value() && std::isfinite(vc)) {
          vc = vc > 0.0 ? std::log(vc) : nan;
        }
        z.push_back(vc);
        group.push_back(groupStart[jj] + n % nvars);
        col.push_back(offset + n);
        owned.push_back(patch[jj][n / nvars] ? 1 : 0);
        dep.push_back(ombS[jj][n]);
        err.push_back(1.0 / std::sqrt(iv) / influence);
      }
    }
    const size_t nheld = lon.size();
    Eigen::MatrixXd ypert(nheld, nens);
    for (size_t r = 0; r < nheld; ++r) ypert.row(r) = Yb.col(col[r]).transpose().cast<double>();

    // ---- smoothed, normalized H(x) perturbations; floors per obs space and variable ----
    Eigen::MatrixXd ws = pf::smoothObservations(lon, lat, z, group, ypert,
                                                fp.smoothingScale.value(), vstd);
    const size_t ngroup = groupStart.back();
    std::vector<double> gsum(ngroup, 0.0), gcount(ngroup, 0.0);
    for (size_t r = 0; r < nheld; ++r) {
      if (!owned[r]) continue;
      gsum[group[r]] += ws.row(r).squaredNorm();
      gcount[group[r]] += 1.0;
    }
    comm.allReduceInPlace(gsum.begin(), gsum.end(), eckit::mpi::sum());
    comm.allReduceInPlace(gcount.begin(), gcount.end(), eckit::mpi::sum());
    Eigen::VectorXd floor(nheld);
    for (size_t r = 0; r < nheld; ++r) {
      floor(r) = gcount[group[r]] > 0.0 ? eps * gsum[group[r]] / gcount[group[r]] : 0.0;
    }
    pf::normalizeRows(ws, floor);

    // ---- the owned rows ----
    size_t nown = 0;
    for (size_t r = 0; r < nheld; ++r) nown += owned[r];
    const bool meanOnly = fp.meanOnly.value();
    pf::Observations obs;
    obs.w.resize(nown, nens);
    obs.scale.resize(nown);
    obs.rhs.resize(nown, meanOnly ? 1 : nens + 1);
    Eigen::VectorXd sigma = pf::rowStd(ypert);
    std::vector<size_t> ownRows;
    for (size_t r = 0; r < nheld; ++r) {
      if (!owned[r]) continue;
      const size_t k = ownRows.size();
      ownRows.push_back(r);
      obs.w.row(k) = ws.row(r);
      obs.scale(k) = sigma(r) / err[r];
      obs.rhs(k, 0) = dep[r] / err[r];
      if (!meanOnly) obs.rhs.row(k).tail(nens) = ypert.row(r) / err[r];
    }
    util::Timer timer("oops::PreemptiveForecast", "flowSolve");
    size_t nobsAll = nown;
    comm.allReduceInPlace(nobsAll, eckit::mpi::sum());
    if (nobsAll > nmod) {
      Log::info() << "Preemptive flow localization: " << nmod << " x " << nmod << " matrix, "
                  << 8.0e-9 * nmod * nmod << " GB on every task" << std::endl;
    }
    pf::Solution sol = pf::solve(obs, nens, comm);
    Log::info() << "Preemptive flow localization: " << sol.nobs << " observations, "
                << sol.triples.size() << " modulated members, eigenproblem in the "
                << (sol.observationSpace ? "observation" : "modulated-ensemble") << " space"
                << std::endl;

    // ---- fit to the observations before and after (owned rows) ----
    Eigen::MatrixXd wo(nown, nens);
    Eigen::VectorXd so(nown);
    for (size_t k = 0; k < nown; ++k) {
      wo.row(k) = ws.row(ownRows[k]);
      so(k) = sigma(ownRows[k]);
    }
    const Eigen::MatrixXd inc = pf::increments(wo, so, sol);
    double stats[5] = {0.0, 0.0, 0.0, 0.0, static_cast<double>(nown)};
    for (size_t k = 0; k < nown; ++k) {
      const size_t r = ownRows[k];
      const double d0 = dep[r] / err[r];
      const double d1 = (dep[r] - (1.0 - rtbf) * inc(k, 0)) / err[r];
      stats[0] += d0 * d0;
      stats[1] += d1 * d1;
      stats[2] += std::pow(sigma(r) / err[r], 2);
      if (!meanOnly) {
        Eigen::MatrixXd xb = ypert.row(r);
        Eigen::MatrixXd xa = xb + inc.row(k).tail(nens);
        ETKF_posteriorInflation(xb, xa, inflopt);
        xa = xb + (1.0 - rtbf) * (xa - xb);
        stats[3] += std::pow(pf::rowStd(xa)(0) / err[r], 2);
      } else {
        stats[3] += std::pow(sigma(r) / err[r], 2);
      }
    }
    comm.allReduceInPlace(stats, 5, eckit::mpi::sum());
    if (stats[4] > 0.0) {
      for (size_t k = 0; k < 4; ++k) stats[k] = std::sqrt(stats[k] / stats[4]);
      Log::info() << "Preemptive flow localization: rms of (O - H(x)) / error, before "
                  << stats[0] << ", after " << stats[1] << "; spread / error, before "
                  << stats[2] << ", after " << stats[3] << std::endl;
      Log::test() << "Preemptive flow localization: " << sol.nobs << " observations, rms "
                  << "normalized departure before " << stats[0] << " after " << stats[1]
                  << ", normalized spread before " << stats[2] << " after " << stats[3]
                  << std::endl;
    }
    return sol;
  }

  /// Flow-dependent localization, forecast side: the members \p fc updated at every time with
  /// the coefficients \p sol and their own smoothed, normalized perturbations \p fcPert
  void flowUpdate(const preemptive::flow::Solution & sol, const Geometry_ & geometry,
                  const IncrementSet_ & fcPert, const Variables & incvars,
                  const PreemptiveFlowParameters & fp, const eckit::LocalConfiguration & inflopt,
                  StateSet_ & fc) const {
    namespace pf = preemptive::flow;
    util::Timer timer("oops::PreemptiveForecast", "flowUpdate");
    const eckit::mpi::Comm & comm = geometry.getComm();
    const size_t nens = fcPert.ens_size();
    const double eps = fp.smoothingEpsilon.value();
    const double scaleKm = fp.smoothingScale.value();
    const double keep = 1.0 - fp.rtbf.value();
    const bool meanOnly = fp.meanOnly.value();
    const double miss = util::missingValue<double>();

    std::vector<double> lon, lat;
    for (GeometryIterator<MODEL> i = geometry.begin(); i != geometry.end(); ++i) {
      lon.push_back((*i)[0]);
      lat.push_back((*i)[1]);
    }
    const size_t ncell = lon.size();
    std::unique_ptr<pf::MeshSmoother> smoother;
    if (scaleKm > 0.0) smoother = std::make_unique<pf::MeshSmoother>(lon, lat, scaleKm, comm);

    std::vector<int> members(nens);
    std::iota(members.begin(), members.end(), 0);
    IncrementSet_ change(geometry, incvars, fcPert.times(), fcPert.commTime(), members);
    for (size_t jt = 0; jt < fcPert.time_size(); ++jt) {
      // the perturbations of all grid points: row j, column e * nens + m
      size_t nval = 0;
      Eigen::MatrixXd x;
      Eigen::MatrixXd X;
      std::vector<std::vector<char>> pad(ncell);
      size_t j = 0;
      for (GeometryIterator<MODEL> i = geometry.begin(); i != geometry.end(); ++i, ++j) {
        fcPert.packEigen(X, i, jt);
        if (j == 0) {
          nval = X.rows();
          x.resize(ncell, nval * nens);
        }
        if (static_cast<size_t>(X.rows()) != nval) {
          throw eckit::BadValue("preemptive.flow: the grid points have different numbers of "
                                "values (MPAS: use 'iterator dimension: 2')", Here());
        }
        pad[j].assign(nval, 0);
        for (size_t e = 0; e < nval; ++e) {
          for (size_t m = 0; m < nens; ++m) {
            double v = X(e, m);
            if (v == miss || !std::isfinite(v)) {
              v = 0.0;
              pad[j][e] = 1;
            }
            x(j, e * nens + m) = v;
          }
        }
      }
      size_t nvalMax = nval;
      comm.allReduceInPlace(nvalMax, eckit::mpi::max());
      if (ncell == 0) nval = nvalMax;
      if (nval != nvalMax) {
        throw eckit::BadValue("preemptive.flow: the grid points have different numbers of "
                              "values on different tasks", Here());
      }
      if (ncell == 0) x.resize(0, nval * nens);

      // smoothed perturbations and the floors of the normalization, per value of the column
      Eigen::MatrixXd s;
      Eigen::VectorXd meanSquare(nval * nens);
      if (smoother) {
        smoother->smooth(x, s, &meanSquare);
      } else {
        s = x;
        double count = ncell;
        comm.allReduceInPlace(count, eckit::mpi::sum());
        meanSquare = x.colwise().squaredNorm().transpose();
        comm.allReduceInPlace(meanSquare.data(), meanSquare.size(), eckit::mpi::sum());
        if (count > 0.0) meanSquare /= count;
      }
      Eigen::VectorXd floor(nval);
      for (size_t e = 0; e < nval; ++e) floor(e) = eps * meanSquare.segment(e * nens, nens).sum();

      // the change of every member at every grid point
      j = 0;
      Eigen::MatrixXd W(nval, nens), Xb(nval, nens), C(nval, nens);
      for (GeometryIterator<MODEL> i = geometry.begin(); i != geometry.end(); ++i, ++j) {
        for (size_t e = 0; e < nval; ++e) {
          W.row(e) = s.block(j, e * nens, 1, nens);
          Xb.row(e) = x.block(j, e * nens, 1, nens);
        }
        pf::normalizeRows(W, floor);
        const Eigen::MatrixXd inc = pf::increments(W, pf::rowStd(Xb), sol);
        Eigen::MatrixXd Xa = Xb;
        if (!meanOnly) {
          Xa += inc.rightCols(nens);
          ETKF_posteriorInflation(Xb, Xa, inflopt);
        }
        C = keep * ((Xa - Xb).colwise() + inc.col(0));
        for (size_t e = 0; e < nval; ++e) {
          if (pad[j][e]) C.row(e).setZero();
        }
        change.setEigen(C, i, jt);
      }
    }
    fc += change;
  }

  /// Verification of the mean and distance to the real forecast from the analysis, per
  /// increment variable: J = 1/2 e'e over all tasks (no weights, so compare a variable's
  /// values with each other, not across variables)
  void diagnostics(const size_t jf, const Geometry_ & geometry, const Variables & incvars,
                   const StateSet_ & fcMean, const StateSet_ & paMean,
                   const PreemptiveForecastItemParameters & item) const {
    const bool verify = item.verification.value() != boost::none;
    const bool real = item.fromAnalysis.value() != boost::none;
    if (!verify && !real) return;
    if (fcMean.time_size() != 1) {
      throw eckit::UserError("preemptive.forecasts: 'verification' and 'from analysis' need "
                             "an ensemble at one time", Here());
    }
    const State_ & xfb = fcMean[0];
    const State_ & xfp = paMean[0];
    const util::DateTime vt = xfb.validTime();
    std::unique_ptr<State_> verif;
    if (verify) verif = std::make_unique<State_>(geometry, *item.verification.value());
    std::unique_ptr<State_> xfa;
    if (real) xfa = std::make_unique<State_>(geometry, *item.fromAnalysis.value());
    if ((verif && verif->validTime() != vt) || (xfa && xfa->validTime() != vt)) {
      throw eckit::UserError("preemptive.forecasts: 'verification' and 'from analysis' must be "
                             "valid at the time of the forecasts, " + vt.toString(), Here());
    }

    const std::string name = "Preemptive forecast " + std::to_string(jf + 1);
    for (size_t jv = 0; jv < incvars.size(); ++jv) {
      const Variables var(std::vector<std::string>{incvars[jv].name()});
      auto halfSquare = [&](const State_ & x, const State_ & y) {
        Increment_ d(geometry, var, vt);
        d.diff(x, y);
        return 0.5 * d.dot_product_with(d);
      };
      const std::string what = name + " " + incvars[jv].name();
      if (verify) {
        const double jb = halfSquare(xfb, *verif);
        const double jp = halfSquare(xfp, *verif);
        Log::info() << what << " 1/2|error|^2: forecast from the background " << jb
                    << ", preemptive " << jp << " (change " << jp - jb << ")";
        Log::test() << what << " verification: background " << jb << ", preemptive " << jp
                    << ", change " << jp - jb;
        if (real) {
          const double ja = halfSquare(*xfa, *verif);
          Log::info() << ", real forecast from the analysis " << ja << " (change " << ja - jb
                      << ")";
          Log::test() << ", real " << ja << ", change " << ja - jb;
        }
        Log::info() << std::endl;
        Log::test() << std::endl;
      }
      if (real) {
        // |x_p - x_a| / |x_a - x_b|: 0 when the preemptive forecast is the real one
        const double dist = std::sqrt(halfSquare(xfp, *xfa));
        const double change = std::sqrt(halfSquare(*xfa, xfb));
        const double rel = change > 0.0 ? dist / change : 0.0;
        Log::info() << what << ": |preemptive - real forecast from the analysis| / |real "
                    << "forecast from the analysis - forecast from the background| = " << rel
                    << std::endl;
        Log::test() << what << ": relative distance to the real forecast " << rel
                    << std::endl;
      }
    }
  }

  std::string appname() const override {
    return "oops::PreemptiveForecast<" + MODEL::name() + ", " + OBS::name() + ">";
  }
};

}  // namespace oops

#endif  // OOPS_RUNS_PREEMPTIVEFORECAST_H_
