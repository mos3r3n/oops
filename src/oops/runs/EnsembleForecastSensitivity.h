/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_RUNS_ENSEMBLEFORECASTSENSITIVITY_H_
#define OOPS_RUNS_ENSEMBLEFORECASTSENSITIVITY_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/assimilation/EFSOCalculator.h"
#include "oops/assimilation/EFSOEnergyNorm.h"
#include "oops/assimilation/EFSOMovingLocalization.h"
#include "oops/assimilation/instantiateLocalEnsembleSolverFactory.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
#include "oops/assimilation/ObsPatchGeometry.h"
#include "oops/assimilation/PreemptiveUpdate.h"
#include "oops/base/Geometry.h"
#include "oops/base/Increment.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/LocalIncrement.h"
#include "oops/base/ObsSpaces.h"
#include "oops/base/State.h"
#include "oops/base/StateSet.h"
#include "oops/base/Variables.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/util/Duration.h"
#include "oops/util/Logger.h"
#include "oops/util/parameters/OptionalParameter.h"
#include "oops/util/parameters/Parameter.h"
#include "oops/util/parameters/Parameters.h"
#include "oops/util/parameters/RequiredParameter.h"
#include "oops/util/TimeWindow.h"

namespace oops {

// -----------------------------------------------------------------------------
/// \brief Parameters of the "efso" section.

class EFSOForecastParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOForecastParameters, Parameters)
 public:
  /// members at the verification time: from the background members ("preemptive") or from
  /// the analysis members ("ensemble"), as many as the background
  RequiredParameter<eckit::LocalConfiguration> ensemble{"ensemble", this};
  /// forecast from the background mean (default: the mean of "ensemble")
  OptionalParameter<eckit::LocalConfiguration> backgroundMean{"background mean", this};
  /// forecast from the analysis mean: required by "ensemble"; with "preemptive" it is used
  /// only for the diagnostic of the actual change of the real forecast
  OptionalParameter<eckit::LocalConfiguration> fromAnalysis{"from analysis", this};
};

class EFSOVerificationParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOVerificationParameters, Parameters)
 public:
  RequiredParameter<eckit::LocalConfiguration> state{"state", this};
};

class EFSOTermParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOTermParameters, Parameters)
 public:
  RequiredParameter<std::string> name{"name", this};
  RequiredParameter<std::vector<std::string>> variables{"variables", this};
};

/// Total-energy norm with the weights computed here (efso::EnergyNorm): the geometry's cell
/// areas ("area", "owned" of Geometry::fields()) and the layer masses from a pressure field
class EFSOTotalEnergyParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOTotalEnergyParameters, Parameters)
 public:
  Parameter<double> referenceTemperature{"reference temperature", 280.0, this};
  Parameter<double> referencePressure{"reference pressure", 1.0e5, this};
  /// weight of the moist term (0: dry norm)
  Parameter<double> moistWeight{"moist weight", 1.0, this};
  /// [south, north, west, east] in degrees: only this region counts
  OptionalParameter<std::vector<double>> region{"region", this};
  /// Pa: layers with a lower pressure get no weight
  Parameter<double> topPressure{"top pressure", 0.0, this};
  /// layer pressure (Pa) for the layer masses, from "pressure state" (default: the
  /// verification state's file, read with this variable only)
  Parameter<std::string> pressureVariable{"pressure variable", "air_pressure", this};
  OptionalParameter<eckit::LocalConfiguration> pressureState{"pressure state", this};
  /// names of the increment variables of each kind
  Parameter<std::string> eastwardWind{"eastward wind", "eastward_wind", this};
  Parameter<std::string> northwardWind{"northward wind", "northward_wind", this};
  Parameter<std::string> temperature{"temperature", "air_temperature", this};
  Parameter<std::string> moisture{"moisture", "water_vapor_mixing_ratio_wrt_moist_air", this};
  Parameter<std::string> surfacePressure{"surface pressure", "air_pressure_at_surface", this};
};

class EFSONormParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSONormParameters, Parameters)
 public:
  /// total-energy norm computed from the geometry (default terms KE, PE, ME)
  OptionalParameter<EFSOTotalEnergyParameters> totalEnergy{"total energy", this};
  /// C as an increment file (e.g. total-energy weights), else C = scalar I
  OptionalParameter<eckit::LocalConfiguration> weights{"weights", this};
  Parameter<double> scalar{"scalar", 1.0, this};
  /// terms of the norm (default: one term "norm" with all increment variables)
  Parameter<std::vector<EFSOTermParameters>> terms{"terms", {}, this};
};

class EFSOMovingLocalizationParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOMovingLocalizationParameters, Parameters)
 public:
  /// fraction of the wind that moves the localization (Ota et al. 2013: 0.75)
  Parameter<double> factor{"factor", 0.75, this};
  /// time over which it moves (default: verification time - analysis time)
  OptionalParameter<util::Duration> leadTime{"lead time", this};
  /// eastward and northward wind variables
  Parameter<std::vector<std::string>> wind{"wind", {"eastward_wind", "northward_wind"}, this};
  /// column iterators: model level whose wind moves the column (-1: mean over the levels)
  Parameter<int> level{"level", -1, this};
  /// state with the wind (default: the forecast from the background mean)
  OptionalParameter<eckit::LocalConfiguration> windState{"wind state", this};
};

class EFSOOutputParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOOutputParameters, Parameters)
 public:
  /// obs-space groups <prefix>_<term> and <prefix>_total
  Parameter<std::string> prefix{"prefix", "EFSO", this};
};

class EFSOParameters : public Parameters {
  OOPS_CONCRETE_PARAMETERS(EFSOParameters, Parameters)
 public:
  /// "preemptive" or "ensemble"
  Parameter<std::string> method{"method", "preemptive", this};
  RequiredParameter<EFSOForecastParameters> forecast{"forecast", this};
  RequiredParameter<EFSOVerificationParameters> verification{"verification", this};
  Parameter<EFSONormParameters> norm{"norm", {}, this};
  OptionalParameter<EFSOMovingLocalizationParameters> moving{"moving localization", this};
  Parameter<EFSOOutputParameters> output{"output", {}, this};
  /// method "ensemble": analysis members' H(x) groups <prefix><i>
  Parameter<std::string> posteriorHofxPrefix{"posterior hofx prefix", "hofx1_", this};
  /// tests: stop if the sum of the impacts differs from the actual change by more than this
  /// (relative); not with moving localization
  OptionalParameter<double> testSumTolerance{"test sum tolerance", this};
};

// -----------------------------------------------------------------------------

/// \brief Ensemble forecast sensitivity to observations (EFSO) of the LETKF and GETKF.
///
/// Estimates how much each observation assimilated by a deterministic LETKF or GETKF changed
/// the error of a short-range forecast, measured by a norm against a verifying state, without
/// data-denial runs (Kalnay et al. 2012). It uses the solver and the observation localization
/// of the assimilation itself: "geometry", "time window", "background", "observations",
/// "local ensemble DA" and "driver" are those of the assimilation (obsdatain = its obsout
/// files, any obs distribution), and the "efso" section (EFSOParameters) adds:
///
///   efso:
///     method: preemptive              # or ensemble
///     forecast:
///       ensemble: {...}               # members at the verification time
///       background mean: {...}        # optional, default the members' mean
///       from analysis: {...}          # optional (required by "ensemble"): real forecast
///     verification:
///       state: {...}
///     norm:
///       total energy: {...}           # computed here (EFSOTotalEnergyParameters; terms KE,
///                                     # PE, ME by default), or
///       weights: {...}                # C from a file, or scalar: 1
///       terms: [{name: KE, variables: [eastward_wind, northward_wind]}, ...]
///     moving localization:            # optional (Ota et al. 2013)
///       factor: 0.75
///       wind: [eastward_wind, northward_wind]
///     output:
///       prefix: EFSO
///
/// Method "preemptive" (default): forecast ensemble started from the BACKGROUND members (e.g.
/// 3-h forecasts from T-1 h to verify at T+2 h), and the solver's own
/// Pa = [Z^T rho R^-1 Z + (N-1)/infl I]^-1 with its columns Z (members for the LETKF, modulated
/// members for the GETKF). The forecast from the analysis is formed with the same weights
/// (the preemptive forecast) and the impacts add up to its change of the norm, to rounding.
/// With "forecast.from analysis" the change of the real forecast from the analysis is also
/// reported, with the ratio of the sum of the impacts to it: how well the preemptive
/// (linear, localized) forecast stands for the real one at this lead time.
/// Method "ensemble" (LETKF only): Kalnay et al. (2012), with the forecasts from the ANALYSIS
/// members and their H(x) at the analysis time ("posterior hofx prefix", hofx1_<i>).
/// With RTPP/RTPS those are inflated and the impacts too large.
///
/// Moving localization: the forecast error at a grid point is attributed to the observations
/// local to its upstream point, the point that factor x wind x lead time carries there (wind
/// of the forecast from the background mean, or "wind state"; column iterators: the mean over
/// the levels or "level"). It needs the sparse localization at a location (UFO, L95). The
/// impacts then no longer add up exactly to the change; with factor 0 they do.
///
/// The observations' H(x) are read from the obs files the assimilation wrote ("driver.read HX
/// from disk", default true here): hofx0_<i> (and hofxm0_<k>_<i> for the GETKF),
/// EffectiveError0, EffectiveQC0. The impacts are saved per observation as
/// "<output.prefix>_<term>" and "<output.prefix>_total" (obsdataout) and summarised per obs
/// type in the log. Norm: J = 1/2 e^T C e with C diagonal.
template <typename MODEL, typename OBS>
class EnsembleForecastSensitivity : public Application {
  typedef Geometry<MODEL>                  Geometry_;
  typedef GeometryIterator<MODEL>          GeometryIterator_;
  typedef Increment<MODEL>                 Increment_;
  typedef IncrementSet<MODEL>              IncrementSet_;
  typedef LocalEnsembleSolver<MODEL, OBS>  LocalSolver_;
  typedef ObsSpaces<OBS>                   ObsSpaces_;
  typedef State<MODEL>                     State_;
  typedef StateSet<MODEL>                  StateSet_;

 public:
  explicit EnsembleForecastSensitivity(const eckit::mpi::Comm & comm = oops::mpi::world())
    : Application(comm) {
    instantiateLocalEnsembleSolverFactory<MODEL, OBS>();
  }

  virtual ~EnsembleForecastSensitivity() = default;

  int execute(const eckit::Configuration & fullConfig) const override {
    EFSOParameters params;
    params.validateAndDeserialize(eckit::LocalConfiguration(fullConfig, "efso"));
    const std::string method = params.method.value();
    if (method != "preemptive" && method != "ensemble") {
      throw eckit::UserError("efso.method must be 'preemptive' or 'ensemble'", Here());
    }
    const bool moving = params.moving.value() != boost::none;
    if (moving && params.moving.value()->factor.value() != 0.0 &&
        params.testSumTolerance.value() != boost::none) {
      throw eckit::UserError("efso: 'test sum tolerance' does not apply with moving "
                             "localization (the impacts no longer add up to the change)", Here());
    }

    const Geometry_ geometry(eckit::LocalConfiguration(fullConfig, "geometry"),
                             this->getComm());

    // ---- observations at the analysis time ----
    const util::TimeWindow timeWindow(fullConfig.getSubConfiguration("time window"));
    eckit::LocalConfiguration obsConfig =
        fullConfig.getSubConfiguration("observations").getSubConfiguration("observers");
    // Halo distribution: the patch of this task's grid points, as in the assimilation
    if (fullConfig.getBool("driver.update obs config with geometry info", true)) {
      updateObsConfigWithPatchGeometry(geometry, obsConfig);
    }
    const eckit::mpi::Comm & time = oops::mpi::myself();
    ObsSpaces_ obsdb(obsConfig, this->getComm(), timeWindow, time);

    // ---- background ensemble at the analysis time ----
    const StateSet_ bkg(geometry, eckit::LocalConfiguration(fullConfig, "background"));
    const size_t nens = bkg.ens_size();
    const StateSet_ bkgMean = bkg.ens_mean();
    const util::DateTime analysisTime = bkg[0].validTime();
    const Variables incvars = fullConfig.has("increment variables")
                              ? Variables(fullConfig, "increment variables") : bkg.variables();
    if (fullConfig.getBool("driver.use control member", false)) {
      throw eckit::NotImplemented("EFSO with 'driver.use control member'", Here());
    }

    // the solver of the assimilation, with its H(x)
    std::unique_ptr<LocalSolver_> solver =
        LocalEnsembleSolverFactory<MODEL, OBS>::create(obsdb, geometry, fullConfig, nens,
                                                       bkgMean, incvars);
    solver->checkImpactSupported(method);
    solver->computeHofX(bkg, 0, fullConfig.getBool("driver.read HX from disk", true));
    if (method == "ensemble") {
      solver->readPosteriorHofX(params.posteriorHofxPrefix.value(), nens);
    }
    // EnKF bias correction: the innovations and observation errors of the update, as in the
    // assimilation (nothing without "obs bias.enkf bc"); its output files are not rewritten
    solver->enkfBiasCorrection(false);

    // ---- forecasts valid at the verification time ----
    const EFSOForecastParameters & fcParams = params.forecast.value();
    const StateSet_ fc(geometry, fcParams.ensemble.value());
    if (fc.ens_size() != nens) {
      throw eckit::UserError("efso.forecast.ensemble must have as many members as the "
                             "background", Here());
    }
    const StateSet_ fcMean = fc.ens_mean();
    std::vector<int> members(nens);
    std::iota(members.begin(), members.end(), 0);
    const IncrementSet_ fcPert(fc, fcMean, incvars, members);
    const State_ verif(geometry, params.verification.value().state.value());
    const util::DateTime vt = verif.validTime();

    // mean forecast from the background (default: the members' mean)
    const State_ xfb = fcParams.backgroundMean.value() != boost::none
        ? State_(geometry, *fcParams.backgroundMean.value()) : fcMean[0];
    // real forecast from the analysis mean, if given
    std::unique_ptr<State_> xfaReal;
    if (fcParams.fromAnalysis.value() != boost::none) {
      xfaReal = std::make_unique<State_>(geometry, *fcParams.fromAnalysis.value());
    }
    // the forecast from the analysis whose change the impacts decompose
    std::unique_ptr<State_> xfa;
    // x_f^a - x_f^b: for the preemptive forecast the mean increment itself, not the difference
    // of two states (in single precision, as MPAS, the state round trip costs digits of the
    // increment)
    std::unique_ptr<Increment_> dxa;
    if (method == "preemptive") {
      // the solver's weights applied to the forecast perturbations (preemptive forecast)
      std::unique_ptr<IncrementSet_> anaPert;
      preemptive::update(*solver, geometry, fcPert, incvars, anaPert);
      dxa = std::make_unique<Increment_>(anaPert->ens_mean()[0]);
      xfa = std::make_unique<State_>(xfb);
      *xfa += *dxa;
      Log::info() << "EFSO: forecast from the analysis formed with the solver's weights"
                  << std::endl;
    } else if (xfaReal) {
      xfa = std::make_unique<State_>(*xfaReal);
    } else {
      throw eckit::UserError("efso method 'ensemble' needs efso.forecast.from analysis", Here());
    }

    // ---- norm weights C and gradient (1/2) C (e_a + e_b) ----
    const EFSONormParameters & normParams = params.norm.value();
    std::unique_ptr<Increment_> weights;
    if (normParams.totalEnergy.value() != boost::none) {
      if (normParams.weights.value() != boost::none) {
        throw eckit::UserError("efso.norm: 'total energy' or 'weights', not both", Here());
      }
      weights = energyWeights(geometry, incvars, vt, *normParams.totalEnergy.value(),
                              params.verification.value().state.value());
    } else if (normParams.weights.value() != boost::none) {
      weights = std::make_unique<Increment_>(geometry, incvars, vt);
      weights->read(*normParams.weights.value());
    }
    auto applyNorm = [&](Increment_ & dx) {
      if (weights) {
        dx.schur_product_with(*weights);
      } else {
        dx *= normParams.scalar.value();
      }
    };
    // e_a + e_b = 2 e_b + (x_f^a - x_f^b)
    Increment_ eb(geometry, incvars, vt);
    eb.diff(xfb, verif);
    Increment_ gradient(geometry, incvars, vt);
    if (dxa) {
      gradient = *dxa;
      gradient *= 0.5;
      gradient += eb;
    } else {
      gradient.diff(*xfa, verif);
      gradient += eb;
      gradient *= 0.5;
    }
    applyNorm(gradient);

    const auto termsAndMap = readTerms(normParams, incvars);
    const std::vector<std::string> & terms = std::get<0>(termsAndMap);
    const std::map<std::string, std::size_t> & termOfVariable = std::get<1>(termsAndMap);

    // ---- actual change (1/2)(e_a' C e_a - e_b' C e_b) = (e_a - e_b)' g, by term ----
    std::vector<double> actual;
    if (dxa) {
      actual = changeByTerm(*solver, geometry, *dxa, gradient, termOfVariable, terms.size());
    } else {
      actual = changeByTerm(*solver, geometry, *xfa, xfb, gradient, termOfVariable,
                            terms.size());
    }
    // the same for the real forecast from the analysis (its own gradient)
    std::vector<double> actualReal;
    if (xfaReal && method == "preemptive") {
      Increment_ gradReal(geometry, incvars, vt);
      gradReal.diff(*xfaReal, verif);
      gradReal += eb;
      gradReal *= 0.5;
      applyNorm(gradReal);
      actualReal = changeByTerm(*solver, geometry, *xfaReal, xfb, gradReal, termOfVariable,
                                terms.size());
    }

    // ---- moving localization ----
    efso::MovingLocalization<MODEL> movingLoc;
    std::unique_ptr<Increment_> wind;
    if (moving) {
      const EFSOMovingLocalizationParameters & mp = *params.moving.value();
      const std::vector<std::string> & w = mp.wind.value();
      if (w.size() != 2) {
        throw eckit::UserError("efso.moving localization.wind: eastward and northward wind",
                               Here());
      }
      std::vector<std::string> names{w[0]};
      if (w[1] != w[0]) names.push_back(w[1]);
      const State_ windState = mp.windState.value() != boost::none
          ? State_(geometry, *mp.windState.value()) : xfb;
      State_ zero(windState);
      zero.zero();
      wind = std::make_unique<Increment_>(geometry, Variables(names), windState.validTime());
      wind->diff(windState, zero);
      const util::Duration lead = mp.leadTime.value() != boost::none
          ? *mp.leadTime.value() : vt - analysisTime;
      movingLoc.wind = wind.get();
      movingLoc.eastward = w[0];
      movingLoc.northward = w[1];
      movingLoc.seconds = mp.factor.value() * static_cast<double>(lead.toSeconds());
      movingLoc.level = mp.level.value();
      Log::info() << "EFSO moving localization: " << mp.factor.value() << " x wind x "
                  << lead << std::endl;
    }

    // ---- impacts ----
    EFSOCalculator<OBS> efso(obsdb, solver->omb(), terms, this->getComm());
    solver->computeImpact(fcPert, gradient, termOfVariable, efso, method, movingLoc);

    const auto mask = solver->assimilatedMask();
    efso.printBlockStats(efso.computeBlockStats(mask, obsConfig));
    const std::vector<double> total = efso.totals(mask);
    for (size_t t = 0; t < terms.size(); ++t) {
      Log::info() << "EFSO " << terms[t] << ": sum of impacts " << total[t]
                  << ", actual change " << actual[t] << std::endl;
      Log::test() << "EFSO " << terms[t] << ": sum of impacts " << total[t]
                  << ", actual change " << actual[t] << std::endl;
      if (!actualReal.empty()) {
        Log::info() << "EFSO " << terms[t] << ": actual change of the real forecast from the "
                    << "analysis " << actualReal[t] << ", ratio sum of impacts / real change "
                    << (actualReal[t] != 0.0 ? total[t] / actualReal[t] : 0.0) << std::endl;
      }
      // tests: with the preemptive forecast the two agree to rounding
      if (params.testSumTolerance.value() != boost::none) {
        const double tol = *params.testSumTolerance.value();
        if (std::abs(total[t] - actual[t]) > tol * std::max(std::abs(actual[t]), 1.0e-30)) {
          throw eckit::BadValue("EFSO " + terms[t] + ": the sum of the impacts differs from "
                                "the actual change by more than 'test sum tolerance'", Here());
        }
      }
    }
    efso.savePerObservation(mask, obsdb, params.output.value().prefix.value());
    obsdb.save();
    return 0;
  }

 private:
  /// (x_a - x_b)' g summed by term over the grid points of all tasks
  std::vector<double> changeByTerm(const LocalSolver_ & solver, const Geometry_ & geometry,
                                   const State_ & xa, const State_ & xb, const Increment_ & g,
                                   const std::map<std::string, std::size_t> & termOfVariable,
                                   const size_t nterm) const {
    Increment_ change(geometry, g.variables(), g.validTime());
    change.diff(xa, xb);
    return changeByTerm(solver, geometry, change, g, termOfVariable, nterm);
  }

  /// dx' g summed by term over the grid points of all tasks
  std::vector<double> changeByTerm(const LocalSolver_ & solver, const Geometry_ & geometry,
                                   const Increment_ & change, const Increment_ & g,
                                   const std::map<std::string, std::size_t> & termOfVariable,
                                   const size_t nterm) const {
    std::vector<double> out(nterm, 0.0);
    for (GeometryIterator_ i = geometry.begin(); i != geometry.end(); ++i) {
      const Eigen::MatrixXd gl = solver.localGradient(g, i, termOfVariable, nterm);
      const LocalIncrement local = change.getLocal(i);
      const std::vector<double> & d = local.getVals();
      const Eigen::VectorXd part =
          gl.transpose() * Eigen::Map<const Eigen::VectorXd>(d.data(), gl.rows());
      for (size_t t = 0; t < nterm; ++t) out[t] += part(t);
    }
    this->getComm().allReduceInPlace(out.data(), out.size(), eckit::mpi::sum());
    return out;
  }

  /// Weights C of the total-energy norm, computed from the geometry and a pressure field
  std::unique_ptr<Increment_> energyWeights(const Geometry_ & geometry, const Variables & incvars,
                                            const util::DateTime & vt,
                                            const EFSOTotalEnergyParameters & te,
                                            const eckit::LocalConfiguration & verifConf) const {
    efso::EnergyNorm norm;
    norm.referenceTemperature = te.referenceTemperature.value();
    norm.referencePressure = te.referencePressure.value();
    norm.moistWeight = te.moistWeight.value();
    if (te.region.value() != boost::none) norm.region = *te.region.value();
    norm.topPressure = te.topPressure.value();
    norm.kinds = {{te.eastwardWind.value(), "u"}, {te.northwardWind.value(), "v"},
                  {te.temperature.value(), "T"}, {te.moisture.value(), "q"},
                  {te.surfacePressure.value(), "ps"}};

    const atlas::FieldSet & gfields = geometry.fields();
    if (!gfields.has("area")) {
      throw eckit::NotImplemented("efso total energy: the geometry has no 'area' field "
                                  "(use norm.weights)", Here());
    }
    const atlas::Field * owned = gfields.has("owned") ? &gfields["owned"] : nullptr;
    atlas::Field lonlat;
    if (!norm.region.empty()) lonlat = geometry.functionSpace().lonlat();

    // layer pressure, by default from the verification state's file
    eckit::LocalConfiguration pconf = te.pressureState.value() != boost::none
        ? *te.pressureState.value() : verifConf;
    const std::string pvar = te.pressureVariable.value();
    pconf.set("state variables", std::vector<std::string>{pvar});
    const State_ pstate(geometry, pconf);
    atlas::FieldSet pfields;
    pstate.toFieldSet(pfields);
    if (!pfields.has(pvar)) {
      throw eckit::UserError("efso total energy: no " + pvar + " in the pressure state", Here());
    }

    auto weights = std::make_unique<Increment_>(geometry, incvars, vt);
    weights->zero();
    atlas::FieldSet wfields;
    weights->toFieldSet(wfields);
    efso::fillEnergyWeights(wfields, gfields["area"], owned,
                            norm.region.empty() ? nullptr : &lonlat, pfields[pvar], norm,
                            this->getComm());
    weights->fromFieldSet(wfields);
    Log::info() << "EFSO total-energy norm: Tr " << norm.referenceTemperature << " K, pr "
                << norm.referencePressure << " Pa, moist weight " << norm.moistWeight
                << ", top pressure " << norm.topPressure << " Pa"
                << (norm.region.empty() ? std::string("") : ", region given") << std::endl;
    for (const auto & kv : norm.kinds) {
      if (!incvars.has(kv.first)) {
        Log::warning() << "EFSO total-energy norm: " << kv.first << " (" << kv.second
                       << ") is not an increment variable: its term is left out" << std::endl;
      }
    }
    return weights;
  }

  /// Terms and the term of each increment variable. Default: one term, "norm"; with the
  /// total-energy norm KE (winds), PE (temperature, surface pressure) and ME (moisture).
  static std::tuple<std::vector<std::string>, std::map<std::string, std::size_t>>
  readTerms(const EFSONormParameters & normParams, const Variables & incvars) {
    std::vector<std::string> terms;
    std::map<std::string, std::size_t> termOf;
    if (!normParams.terms.value().empty()) {
      for (const auto & term : normParams.terms.value()) {
        terms.push_back(term.name.value());
        for (const auto & var : term.variables.value()) {
          if (!incvars.has(var)) {
            throw eckit::UserError("efso.norm.terms: " + var + " is not an increment variable",
                                   Here());
          }
          termOf[var] = terms.size() - 1;
        }
      }
    } else if (normParams.totalEnergy.value() != boost::none) {
      const EFSOTotalEnergyParameters & te = *normParams.totalEnergy.value();
      const std::vector<std::pair<std::string, std::vector<std::string>>> energy{
          {"KE", {te.eastwardWind.value(), te.northwardWind.value()}},
          {"PE", {te.temperature.value(), te.surfacePressure.value()}},
          {"ME", {te.moisture.value()}}};
      for (const auto & term : energy) {
        bool any = false;
        for (const auto & var : term.second) {
          if (incvars.has(var)) {
            if (!any) terms.push_back(term.first);
            any = true;
            termOf[var] = terms.size() - 1;
          }
        }
      }
      if (terms.empty()) {
        throw eckit::UserError("efso total energy: none of its variables is an increment "
                               "variable", Here());
      }
    } else {
      terms.push_back("norm");
      for (size_t jv = 0; jv < incvars.size(); ++jv) termOf[incvars[jv].name()] = 0;
    }
    return std::make_tuple(terms, termOf);
  }

  std::string appname() const override {
    return "oops::EnsembleForecastSensitivity<" + MODEL::name() + ", " + OBS::name() + ">";
  }
};

}  // namespace oops

#endif  // OOPS_RUNS_ENSEMBLEFORECASTSENSITIVITY_H_
