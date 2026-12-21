/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_RUNS_PREEMPTIVEFORECAST_H_
#define OOPS_RUNS_PREEMPTIVEFORECAST_H_

#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/assimilation/instantiateLocalEnsembleSolverFactory.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/assimilation/ObsPatchGeometry.h"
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

class PreemptiveParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(PreemptiveParameters, Parameters)
 public:
  RequiredParameter<std::vector<PreemptiveForecastItemParameters>> forecasts{"forecasts", this};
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
      std::unique_ptr<IncrementSet_> anaPert;
      preemptive::update(*solver, geometry, fcPert, incvars, anaPert);
      preemptive::formMembers(fc, fcMean, fcPert, *anaPert);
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
