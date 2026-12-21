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
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/assimilation/EFSOCalculator.h"
#include "oops/assimilation/instantiateLocalEnsembleSolverFactory.h"
#include "oops/assimilation/LocalEnsembleSolver.h"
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
#include "oops/util/Logger.h"
#include "oops/util/TimeWindow.h"

namespace oops {

/// \brief Ensemble forecast sensitivity to observations (EFSO) of the LETKF and GETKF.
///
/// Estimates how much each observation assimilated by a deterministic LETKF or GETKF changed
/// the error of a short-range forecast, measured by a norm against a verifying state, without
/// data-denial runs (Kalnay et al. 2012). It uses the solver and the observation localization
/// of the assimilation itself, configured by the same YAML blocks ("local ensemble DA",
/// "observations"), so the impacts belong to the update that was made.
///
/// Method "preemptive" (default): forecast ensemble started from the BACKGROUND members (e.g.
/// 12-h forecasts from T-6 to verify at T+6), and the solver's own
/// Pa = [Z^T rho R^-1 Z + (N-1)/infl I]^-1 with its columns Z (members for the LETKF, modulated
/// members for the GETKF). No analysis ensemble or analysis forecast is needed: the forecast
/// from the analysis is formed with the same weights, and the impacts then add up to the
/// change of the norm, to rounding.
/// Method "ensemble" (LETKF only): Kalnay et al. (2012), with the forecasts from the ANALYSIS
/// members and their H(x) at the analysis time ("efso.posterior hofx prefix", hofx1_<i>).
/// With RTPP/RTPS those are inflated and the impacts too large.
///
/// The observations' H(x) are read from the obs files the assimilation wrote ("driver.read HX
/// from disk", default true here): hofx0_<i> (and hofxm0_<k>_<i> for the GETKF),
/// EffectiveError0, EffectiveQC0. The impacts are saved per observation as
/// "<output prefix>_<term>" and "<output prefix>_total" (obsdataout), summarised per obs type in
/// the log, and compared with the actual change of the norm.
///
/// Norm: J = 1/2 e^T C e with C diagonal: "norm.weights" (an increment read from file holding
/// C, e.g. total-energy weights) or "norm.scalar" (C = scalar I, default 1).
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
    const eckit::LocalConfiguration efsoConf(fullConfig, "efso");
    const std::string method = efsoConf.getString("method", "preemptive");

    const Geometry_ geometry(eckit::LocalConfiguration(fullConfig, "geometry"),
                             this->getComm());

    // ---- observations at the analysis time ----
    const util::TimeWindow timeWindow(fullConfig.getSubConfiguration("time window"));
    const eckit::LocalConfiguration obsConfig =
        fullConfig.getSubConfiguration("observations").getSubConfiguration("observers");
    const eckit::mpi::Comm & time = oops::mpi::myself();
    ObsSpaces_ obsdb(obsConfig, this->getComm(), timeWindow, time);

    // ---- background ensemble at the analysis time ----
    const StateSet_ bkg(geometry, eckit::LocalConfiguration(fullConfig, "background"));
    const size_t nens = bkg.ens_size();
    const StateSet_ bkgMean = bkg.ens_mean();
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
      solver->readPosteriorHofX(efsoConf.getString("posterior hofx prefix", "hofx1_"), nens);
    }

    // ---- forecasts valid at the verification time ----
    const StateSet_ fc(geometry, eckit::LocalConfiguration(efsoConf, "forecast ensemble"));
    if (fc.ens_size() != nens) {
      throw eckit::UserError("efso.forecast ensemble must have as many members as the "
                             "background", Here());
    }
    const StateSet_ fcMean = fc.ens_mean();
    std::vector<int> members(nens);
    std::iota(members.begin(), members.end(), 0);
    const IncrementSet_ fcPert(fc, fcMean, incvars, members);
    const State_ verif(geometry, eckit::LocalConfiguration(efsoConf, "verification state"));
    const util::DateTime vt = verif.validTime();

    // mean forecast from the background (default: the members' mean, method "preemptive")
    const State_ xfb = efsoConf.has("background forecast")
        ? State_(geometry, eckit::LocalConfiguration(efsoConf, "background forecast"))
        : fcMean[0];
    // mean forecast from the analysis
    std::unique_ptr<State_> xfa;
    if (efsoConf.has("analysis forecast")) {
      xfa = std::make_unique<State_>(geometry,
                                     eckit::LocalConfiguration(efsoConf, "analysis forecast"));
    } else if (method == "preemptive") {
      // the solver's weights applied to the forecast perturbations (preemptive forecast)
      IncrementSet_ anaPert(geometry, incvars, fc.times(), fc.commTime(), members);
      solver->measurementUpdate(fcPert, anaPert);
      xfa = std::make_unique<State_>(xfb);
      *xfa += anaPert.ens_mean()[0];
      Log::info() << "EFSO: forecast from the analysis formed with the solver's weights"
                  << std::endl;
    } else {
      throw eckit::UserError("efso method 'ensemble' needs efso.analysis forecast", Here());
    }

    // ---- gradient (1/2) C (e_a + e_b) ----
    Increment_ gradient(geometry, incvars, vt);
    gradient.diff(*xfa, verif);
    Increment_ eb(geometry, incvars, vt);
    eb.diff(xfb, verif);
    gradient += eb;
    gradient *= 0.5;
    const eckit::LocalConfiguration normConf = efsoConf.getSubConfiguration("norm");
    if (normConf.has("weights")) {
      Increment_ weights(geometry, incvars, vt);
      weights.read(eckit::LocalConfiguration(normConf, "weights"));
      gradient.schur_product_with(weights);
    } else {
      gradient *= normConf.getDouble("scalar", 1.0);
    }

    // ---- actual change (1/2)(e_a' C e_a - e_b' C e_b) = (e_a - e_b)' g, by term ----
    Increment_ change(geometry, incvars, vt);
    change.diff(*xfa, xfb);
    const auto termsAndMap = readTerms(efsoConf, incvars);
    const std::vector<std::string> & terms = std::get<0>(termsAndMap);
    const std::map<std::string, std::size_t> & termOfVariable = std::get<1>(termsAndMap);
    std::vector<double> actual(terms.size(), 0.0);
    for (GeometryIterator_ i = geometry.begin(); i != geometry.end(); ++i) {
      const Eigen::MatrixXd g = solver->localGradient(gradient, i, termOfVariable, terms.size());
      const LocalIncrement local = change.getLocal(i);
      const std::vector<double> & d = local.getVals();
      const Eigen::VectorXd part =
          g.transpose() * Eigen::Map<const Eigen::VectorXd>(d.data(), g.rows());
      for (size_t t = 0; t < terms.size(); ++t) actual[t] += part(t);
    }
    this->getComm().allReduceInPlace(actual.data(), actual.size(), eckit::mpi::sum());

    // ---- impacts ----
    EFSOCalculator<OBS> efso(solver->omb().nobs(), terms);
    solver->computeImpact(fcPert, gradient, termOfVariable, efso, method);

    const auto mask = solver->assimilatedMask();
    efso.printBlockStats(efso.computeBlockStats(solver->omb(), mask, obsConfig));
    const std::vector<double> total = efso.totals(solver->omb(), mask);
    for (size_t t = 0; t < terms.size(); ++t) {
      Log::info() << "EFSO " << terms[t] << ": sum of impacts " << total[t]
                  << ", actual change " << actual[t] << std::endl;
      Log::test() << "EFSO " << terms[t] << ": sum of impacts " << total[t]
                  << ", actual change " << actual[t] << std::endl;
      // tests: with the preemptive forecast the two agree to rounding
      if (efsoConf.has("test sum tolerance")) {
        const double tol = efsoConf.getDouble("test sum tolerance");
        if (std::abs(total[t] - actual[t]) > tol * std::max(std::abs(actual[t]), 1.0e-30)) {
          throw eckit::BadValue("EFSO " + terms[t] + ": the sum of the impacts differs from "
                                "the actual change by more than 'test sum tolerance'", Here());
        }
      }
    }
    efso.savePerObservation(solver->omb(), mask, obsdb,
                            efsoConf.getString("output prefix", "EFSO"));
    obsdb.save();
    return 0;
  }

 private:
  /// Terms and the term of each increment variable. Default: one term, "total".
  static std::tuple<std::vector<std::string>, std::map<std::string, std::size_t>>
  readTerms(const eckit::Configuration & efsoConf, const Variables & incvars) {
    std::vector<std::string> terms;
    std::map<std::string, std::size_t> termOf;
    if (efsoConf.has("terms")) {
      for (const auto & term : efsoConf.getSubConfigurations("terms")) {
        terms.push_back(term.getString("name"));
        for (const auto & var : term.getStringVector("variables")) {
          if (!incvars.has(var)) {
            throw eckit::UserError("efso.terms: " + var + " is not an increment variable",
                                   Here());
          }
          termOf[var] = terms.size() - 1;
        }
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
