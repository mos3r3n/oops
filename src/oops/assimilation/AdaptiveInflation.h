/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_ADAPTIVEINFLATION_H_
#define OOPS_ASSIMILATION_ADAPTIVEINFLATION_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/base/Geometry.h"
#include "oops/base/Increment.h"
#include "oops/base/LocalIncrement.h"
#include "oops/base/StateSet.h"
#include "oops/base/Variables.h"
#include "oops/util/DateTime.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"

namespace oops {

// -----------------------------------------------------------------------------
/// Spatially varying adaptive prior inflation, after DART adaptive_inflate_mod: the Bayesian
/// update of an inflation value lambda (and its standard deviation) at every state value from
/// each observation's innovation, Anderson (2009, Tellus 61A, 72-83; DART inf_flavor 2) or the
/// enhanced inverse-gamma form of El Gharamti (2018, MWR 146, 623-640; inf_flavor 5).
/// The functions of this namespace are DART's, line by line.
namespace inflation {

struct Settings {
  bool enhanced = true;         ///< El Gharamti 2018 (true) or Anderson 2009
  double lowerBound = 1.0;      ///< inf_lower_bound
  double upperBound = 1.0e6;    ///< inf_upper_bound
  double sdLowerBound = 0.0;    ///< inf_sd_lower_bound
  double sdMaxChange = 1.05;    ///< inf_sd_max_change (enhanced)
};

namespace detail {
constexpr double pi = 3.14159265358979323846;
constexpr double tiny = std::numeric_limits<double>::min();      // Fortran TINY(0.0_r8)
constexpr double small = std::numeric_limits<double>::epsilon();  // DART "small"

/// DART solve_quadratic: roots of a x^2 + b x + c, scaled
inline void solveQuadratic(const double a, const double b, const double c, double & r1,
                           double & r2) {
  const double scaling = std::max({std::abs(a), std::abs(b), std::abs(c)});
  const double as = a / scaling, bs = b / scaling, cs = c / scaling;
  const double disc = std::sqrt(bs * bs - 4.0 * as * cs);
  r1 = bs > 0.0 ? (-bs - disc) / (2.0 * as) : (-bs + disc) / (2.0 * as);
  r2 = (cs / as) / r1;
}

/// DART change_GA_IG: rate of the inverse gamma with the mode and variance of the Gaussian
inline double changeGaIg(const double mode, const double var) {
  double vp[4], mp[10];
  vp[1] = var;
  for (int i = 2; i <= 3; ++i) vp[i] = vp[i - 1] * var;
  mp[1] = mode;
  for (int i = 2; i <= 9; ++i) mp[i] = mp[i - 1] * mode;
  const double AA = mp[4] * std::sqrt((vp[2] + 47.0 * var * mp[2] + 3.0 * mp[4]) / vp[3]);
  const double BB = 75.0 * vp[2] * mp[5];
  const double CC = 21.0 * var * mp[7];
  const double DD = vp[3] * mp[3];
  const double EE = (CC + BB + DD + mp[9] + 6.0 * std::sqrt(3.0) * AA * vp[3]) / vp[3];
  return (7.0 * var * mode + mp[3]) / (3.0 * var) + std::cbrt(EE) / 3.0 +
         mp[2] * (vp[2] + 14.0 * var * mp[2] + mp[4]) / (3.0 * vp[2] * std::cbrt(EE));
}

/// The root of the linearized posterior mode equation: DART takes the one closer to the prior
/// \p lmean. Here only roots where the linearized likelihood likeBar + likePrime (lambda -
/// lmean) is positive (and lambda > 0) are taken (DART's choice where it is one of them): for
/// a large innovation DART's closer root can lie where the linear likelihood is negative, and
/// lambda then falls (to the lower bound) instead of rising, e.g. El Gharamti, lambda 1.25,
/// sd 0.5, innovation 10, sigma_p^2 1 (deflated 0.8), sigma_o^2 0.5: DART 0.84 (lower bound
/// 1), the valid root 2.25. No valid root: \p lmean.
inline double pickRoot(const double r1, const double r2, const double lmean,
                       const double likeBar, const double likePrime) {
  auto valid = [&](const double r) {
    return std::isfinite(r) && r > 0.0 && likeBar + likePrime * (r - lmean) > 0.0;
  };
  const bool v1 = valid(r1), v2 = valid(r2);
  if (v1 && v2) return std::abs(r2 - lmean) < std::abs(r1 - lmean) ? r2 : r1;
  if (v1) return r1;
  if (v2) return r2;
  return lmean;
}

/// DART compute_new_density (Anderson 2009)
inline double computeNewDensity(const double dist2, const double sp2, const double so2,
                                const double lmean, const double lsd, const double gamma,
                                const double lambda) {
  const double expPrior = (lambda - lmean) * (lambda - lmean) / (-2.0 * lsd * lsd);
  const double f = 1.0 + gamma * (std::sqrt(lambda) - 1.0);
  const double theta2 = f * f * sp2 + so2;
  const double theta = std::sqrt(theta2);
  const double expLike = dist2 / (-2.0 * theta2);
  return std::exp(expLike + expPrior) / (2.0 * pi * lsd * theta);
}

/// DART enh_compute_new_density (El Gharamti 2018)
inline double enhComputeNewDensity(const double dist2, const int nens, const double sp2,
                                   const double so2, const double alpha, const double beta,
                                   const double gamma, const double lambda) {
  const double expPrior = -beta / lambda;
  const double f = 1.0 + gamma * (std::sqrt(lambda) - 1.0);
  const double fac1 = f * f;
  double fac2 = -1.0 / nens;
  if (fac1 < std::abs(fac2)) fac2 = 0.0;
  const double theta = std::sqrt((fac1 + fac2) * sp2 + so2);
  const double expLike = -0.5 * dist2 / (theta * theta);
  return std::pow(beta, alpha) / std::tgamma(alpha) * std::pow(lambda, -alpha - 1.0) /
         (std::sqrt(2.0 * pi) * theta) * std::exp(expLike + expPrior);
}

/// DART linear_bayes (Anderson 2009): mode of the posterior with a linearized likelihood
inline double linearBayes(const double dist2, const double sp2, const double so2,
                          const double lmean, const double lsd2, const double gamma) {
  const double f = 1.0 + gamma * (std::sqrt(lmean) - 1.0);
  const double thetaBar2 = f * f * sp2 + so2;
  const double thetaBar = std::sqrt(thetaBar2);
  const double uBar = 1.0 / (std::sqrt(2.0 * pi) * thetaBar);
  const double vBar = std::exp(dist2 / (-2.0 * thetaBar2));
  const double likeBar = uBar * vBar;
  if (likeBar <= 0.0) return lmean;
  const double dthetaDlambda = 0.5 * sp2 * gamma * (1.0 - gamma + gamma * std::sqrt(lmean)) /
                               (thetaBar * std::sqrt(lmean));
  const double likePrime = (uBar * vBar * dthetaDlambda / thetaBar) *
                           (dist2 / thetaBar2 - 1.0);
  if (likePrime == 0.0) return lmean;
  const double a = 1.0;
  const double b = likeBar / likePrime - 2.0 * lmean;
  const double c = lmean * lmean - lsd2 - likeBar * lmean / likePrime;
  double plus, minus;
  solveQuadratic(a, b, c, plus, minus);
  return pickRoot(plus, minus, lmean, likeBar, likePrime);
}

/// DART enh_linear_bayes (El Gharamti 2018)
inline double enhLinearBayes(const double dist2, const double sp2, const double so2,
                             const double lmean, const double gamma, const int nens,
                             const double beta) {
  const double f = 1.0 + gamma * (std::sqrt(lmean) - 1.0);
  const double fac1 = f * f;
  double fac2 = -1.0 / nens;
  if (fac1 < std::abs(fac2)) fac2 = 0.0;
  const double thetaBar2 = (fac1 + fac2) * sp2 + so2;
  const double thetaBar = std::sqrt(thetaBar2);
  const double likeBar = std::exp(-0.5 * dist2 / thetaBar2) / (std::sqrt(2.0 * pi) * thetaBar);
  if (likeBar <= 0.0) return lmean;
  const double derivTheta = 0.5 * sp2 * gamma * (1.0 - gamma + gamma * std::sqrt(lmean)) /
                            (thetaBar * std::sqrt(lmean));
  const double likePrime = likeBar * derivTheta * (dist2 / thetaBar2 - 1.0) / thetaBar;
  if (likePrime == 0.0 || std::abs(likeBar) <= tiny || std::abs(likePrime) <= tiny) {
    return lmean;
  }
  const double likeRatio = likeBar / likePrime;
  const double a = 1.0 - lmean / beta;
  const double b = likeRatio - 2.0 * lmean;
  const double c = lmean * lmean - likeRatio * lmean;
  double plus, minus;
  solveQuadratic(a, b, c, plus, minus);
  return pickRoot(plus, minus, lmean, likeBar, likePrime);
}
}  // namespace detail

/// DART bayes_cov_inflate: updated inflation mean and standard deviation
inline void bayesCovInflate(const int nens, const bool enhanced, const double xp,
                            const double sp2, const double yo, const double so2,
                            const double lmean, const double lsd, const double gamma,
                            const double sdLowerBound, const double sdMaxChange,
                            double & newMean, double & newSd) {
  newMean = lmean;
  newSd = lsd;
  if (gamma <= 0.0) return;
  const double lsd2 = lsd * lsd;
  const double dist2 = (yo - xp) * (yo - xp);
  if (!enhanced) {
    newMean = detail::linearBayes(dist2, sp2, so2, lmean, lsd2, gamma);
    if (std::abs(lsd - sdLowerBound) <= detail::tiny) return;
    const double newMax = detail::computeNewDensity(dist2, sp2, so2, lmean, lsd, gamma, newMean);
    const double new1sd = detail::computeNewDensity(dist2, sp2, so2, lmean, lsd, gamma,
                                                    newMean + lsd);
    if (std::abs(newMax) <= detail::tiny || std::abs(new1sd) <= detail::tiny) return;
    const double ratio = new1sd / newMax;
    if (ratio > 0.99) return;
    newSd = std::sqrt(-1.0 * lsd2 / (2.0 * std::log(ratio)));
    if (newSd > lsd) newSd = lsd;
    return;
  }
  const double rate = detail::changeGaIg(lmean, lsd2);
  newMean = detail::enhLinearBayes(dist2, sp2, so2, lmean, gamma, nens, rate);
  if (std::abs(lsd - sdLowerBound) <= detail::tiny) return;
  const double shapeOld = rate / lmean - 1.0;
  if (shapeOld <= 2.0) return;
  const double d1 = detail::enhComputeNewDensity(dist2, nens, sp2, so2, shapeOld, rate, gamma,
                                                 newMean + lsd);
  const double d2 = detail::enhComputeNewDensity(dist2, nens, sp2, so2, shapeOld, rate, gamma,
                                                 newMean);
  if (std::abs(d1) <= detail::tiny || std::abs(d2) <= detail::tiny || std::isnan(d1) ||
      std::isnan(d2)) return;
  const double ratio = d1 / d2;
  const double omega = std::log(newMean) / newMean + 1.0 / newMean -
                       std::log(newMean + lsd) / newMean - 1.0 / (newMean + lsd);
  const double rateNew = std::log(ratio) / omega;
  const double shapeNew = rateNew / newMean - 1.0;
  if (shapeNew <= 2.0) return;
  const double sdNew = std::sqrt(rateNew * rateNew /
                                 ((shapeNew - 1.0) * (shapeNew - 1.0) * (shapeNew - 2.0)));
  if (sdNew > sdMaxChange * lsd || std::isnan(sdNew)) return;
  newSd = sdNew;
}

/// DART update_varying_state_space_inflation (prior inflation, inflate_only false) and
/// update_inflation: one observation updates the inflation (\p lmean, \p lsd) of one state
/// value. \p lbase: the inflation applied to the prior; \p obsMean, \p obsVar: the prior
/// (inflated) observation mean and variance; \p loc: the localization factor; \p correl: the
/// prior correlation of the observation and the state value.
inline void updateVarying(const Settings & s, double & lmean, double & lsd, const double lbase,
                          const double obsMean, const double obsVar, const double yo,
                          const double obsErrVar, const int nens, const double loc,
                          const double correl) {
  if (lmean <= 0.0 || lsd <= 0.0) return;
  const double gamma = loc * std::abs(correl);
  double varDeflate = obsVar;
  if (std::abs(gamma) > detail::small) {
    const double f = 1.0 + gamma * (std::sqrt(lbase) - 1.0);
    varDeflate = obsVar / (f * f);
  }
  // update_inflation
  double newMean, newSd;
  bayesCovInflate(nens, s.enhanced, obsMean, varDeflate, yo, obsErrVar, lmean, lsd, gamma,
                  s.sdLowerBound, s.sdMaxChange, newMean, newSd);
  lmean = std::min(std::max(newMean, s.lowerBound), s.upperBound);
  lsd = std::max(newSd, s.sdLowerBound);
}

}  // namespace inflation

// -----------------------------------------------------------------------------
/// The inflation fields (mean and standard deviation of lambda) on the analysis variables, and
/// their use by LocalEnsembleDA: read (or initial values), damping, the inflation of the prior
/// ensemble before its H(x), the update by the solver (LocalEnsembleSolver::
/// updateAdaptiveInflation) and the output for the next cycle.
///
/// \code{.yaml}
/// local ensemble DA:
///   adaptive inflation:
///     method: enhanced          # enhanced (El Gharamti 2018, DART inf_flavor 5, default) or
///                               # anderson 2009 (inf_flavor 2)
///     initial mean: 1.0         # without input files (inf_initial)
///     initial sd: 0.6           # (inf_sd_initial)
///     damping: 0.9              # lambda -> 1 + damping (lambda - 1) before use (default 1)
///     lower bound: 1.0          # (inf_lower_bound, default 1)
///     upper bound: 100.0        # (inf_upper_bound, default 1e6)
///     sd lower bound: 0.6       # (inf_sd_lower_bound, default 0)
///     sd max change: 1.05       # (inf_sd_max_change, default 1.05)
///     input mean: {...}         # Increment read configuration (previous cycle's output)
///     input sd: {...}
///     output mean: {...}        # Increment write configuration
///     output sd: {...}
/// \endcode
template <typename MODEL>
class AdaptiveInflation {
  typedef Geometry<MODEL>   Geometry_;
  typedef Increment<MODEL>  Increment_;
  typedef StateSet<MODEL>   StateSet_;

 public:
  static const std::string classname() {return "oops::AdaptiveInflation";}

  AdaptiveInflation(const Geometry_ & geometry, const Variables & vars,
                    const util::DateTime & date, const eckit::Configuration & conf)
    : conf_(conf), mean_(geometry, vars, date), sd_(geometry, vars, date),
      base_(geometry, vars, date) {
    const std::string method = conf.getString("method", "enhanced");
    if (method != "enhanced" && method != "anderson 2009") {
      throw eckit::BadValue("adaptive inflation: 'method' must be 'enhanced' or "
                            "'anderson 2009'", Here());
    }
    settings_.enhanced = method == "enhanced";
    settings_.lowerBound = conf.getDouble("lower bound", 1.0);
    settings_.upperBound = conf.getDouble("upper bound", 1.0e6);
    settings_.sdLowerBound = conf.getDouble("sd lower bound", 0.0);
    settings_.sdMaxChange = conf.getDouble("sd max change", 1.05);
    damping_ = conf.getDouble("damping", 1.0);
    if (conf.has("input mean")) {
      mean_.read(eckit::LocalConfiguration(conf, "input mean"));
    } else {
      setConstant(mean_, conf.getDouble("initial mean", 1.0));
    }
    if (conf.has("input sd")) {
      sd_.read(eckit::LocalConfiguration(conf, "input sd"));
    } else {
      setConstant(sd_, conf.getDouble("initial sd", 0.6));
    }
    // damping of the mean towards 1 (DART inf_damping), then the inflation used for the prior
    if (damping_ != 1.0) {
      Increment_ one(mean_);
      setConstant(one, 1.0);
      mean_ -= one;
      mean_ *= damping_;
      mean_ += one;
    }
    base_ = mean_;
    Log::info() << "Adaptive inflation (" << (settings_.enhanced ? "El Gharamti 2018" :
                   "Anderson 2009") << "): damping " << damping_ << ", bounds ["
                << settings_.lowerBound << ", " << settings_.upperBound << "], sd lower bound "
                << settings_.sdLowerBound << std::endl;
    Log::info() << "Adaptive inflation, prior (after damping): " << mean_ << std::endl;
  }

  /// Inflates the analysis variables of the members about the ensemble mean by sqrt(lambda)
  void inflate(StateSet_ & ens, const StateSet_ & mean) const {
    if (ens.time_size() != 1) {
      throw eckit::NotImplemented("adaptive inflation: one time slot (3D) only", Here());
    }
    Increment_ factor(base_);   // sqrt(lambda) - 1
    LocalIncrementTransform(factor, [](const double l) {return std::sqrt(l) - 1.0;});
    for (size_t jj = 0; jj < ens.ens_size(); ++jj) {
      Increment_ dx(base_.geometry(), base_.variables(), ens(0, jj).validTime());
      dx.diff(ens(0, jj), mean[0]);
      dx.schur_product_with(factor);
      ens(0, jj) += dx;
    }
  }

  const inflation::Settings & settings() const {return settings_;}
  Increment_ & mean() {return mean_;}
  Increment_ & sd() {return sd_;}
  const Increment_ & applied() const {return base_;}

  /// Writes the updated fields (for the next cycle) and prints them
  void write() const {
    Log::info() << "Adaptive inflation, posterior: " << mean_ << std::endl;
    Log::test() << "Adaptive inflation mean: " << mean_ << std::endl;
    Log::test() << "Adaptive inflation sd: " << sd_ << std::endl;
    if (conf_.has("output mean")) mean_.write(eckit::LocalConfiguration(conf_, "output mean"));
    if (conf_.has("output sd")) sd_.write(eckit::LocalConfiguration(conf_, "output sd"));
  }

 private:
  /// Sets every value (not the missing padding) to \p value
  static void setConstant(Increment_ & dx, const double value) {
    LocalIncrementTransform(dx, [value](const double) {return value;});
  }
  /// Applies \p f to every value of \p dx (missing values kept)
  template <typename F>
  static void LocalIncrementTransform(Increment_ & dx, const F & f) {
    const double miss = util::missingValue<double>();
    for (auto it = dx.geometry().begin(); it != dx.geometry().end(); ++it) {
      LocalIncrement gp = dx.getLocal(it);
      std::vector<double> v = gp.getVals();
      for (double & x : v) {
        if (x != miss) x = f(x);
      }
      gp.setVals(v);
      dx.setLocal(gp, it);
    }
  }

  const eckit::LocalConfiguration conf_;
  inflation::Settings settings_;
  double damping_ = 1.0;
  Increment_ mean_;   ///< lambda: prior (after damping), then updated
  Increment_ sd_;     ///< its standard deviation
  Increment_ base_;   ///< lambda applied to the prior ensemble
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_ADAPTIVEINFLATION_H_
