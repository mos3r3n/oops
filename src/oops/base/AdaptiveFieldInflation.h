/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_BASE_ADAPTIVEFIELDINFLATION_H_
#define OOPS_BASE_ADAPTIVEFIELDINFLATION_H_

#include <algorithm>
#include <cmath>
#include <string>

#include "atlas/field.h"

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/base/Geometry.h"
#include "oops/base/Increment.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/InflationBase.h"
#include "oops/base/State.h"
#include "oops/base/StateSet.h"
#include "oops/base/Variables.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"

namespace oops {

/// \brief Inflation of the ensemble perturbations by a field of variance factors lambda, e.g.
/// the spatially varying adaptive inflation estimated by LocalEnsembleDA ("local ensemble
/// DA.adaptive inflation", output mean): every perturbation value is multiplied by
/// sqrt(lambda) at its grid point and level. For EDA, where the members do not go through
/// LocalEnsembleDA: the lambda of an LETKF/EAKF run of the same cycle (or an estimate-only run
/// on the EDA members' H(x)).
///
/// \code{.yaml}
/// inflation:
/// - method: Adaptive field
///   input mean:              # Increment read configuration of the lambda field
///     filename: ...
///     date: ...
///   variables: [x]           # variables of the lambda field (default: the analysis
///                            # variables); the others are not inflated
///   damping: 0.9             # lambda -> 1 + damping (lambda - 1) (default 1, DART inf_damping)
/// \endcode
///
/// Ensemble of states: x_i <- mean(x) + sqrt(lambda) (x_i - mean(x)).
/// Ensemble of analysis increments dxa_i (analysis x_b,i + dxa_i), as the Multiplicative method
/// with a field f = sqrt(lambda):
/// \f$ dxa_i <- f dxa_i + (f - 1) (xb'_i - dxa_mean)\f$, which multiplies the analysis
/// perturbations xb'_i + dxa_i - dxa_mean by f and keeps the analysis mean.
///
/// lambda is a prior inflation (it is estimated from the background spread and the
/// innovations). For the consistent use, inflate the background members (give them as the
/// "analysis" ensemble with "analysis type: state") before their minimizations; applied to the
/// analysis perturbations (posterior inflation, as the other methods) it is an approximation that
/// inflates somewhat more. Missing lambda values: no inflation there.
template <typename MODEL> class AdaptiveFieldInflation : public InflationBase<MODEL> {
  typedef Geometry<MODEL>                   Geometry_;
  typedef Increment<MODEL>                  Increment_;
  typedef IncrementSet<MODEL>               IncrementSet_;
  typedef State<MODEL>                      State_;
  typedef StateSet<MODEL>                   StateSet_;

 public:
  AdaptiveFieldInflation(const eckit::Configuration &, const Geometry_ &,
                         const StateSet_ &, const Variables &);

  void doInflation(IncrementSet_ &) override;
  void doInflation(StateSet_ &) override;

 private:
  /// \p a <- f a + (f - 1) b, f = sqrt(lambda), on the fields of \p a that lambda has (\p b
  /// null: 0)
  void scale(Increment_ & a, const Increment_ * b) const;

  Increment_ factor_;   ///< sqrt(lambda) after the damping (1 where lambda is missing)
};

// -----------------------------------------------------------------------------

template<typename MODEL>
AdaptiveFieldInflation<MODEL>::AdaptiveFieldInflation(const eckit::Configuration & conf,
                                                      const Geometry_ & geom,
                                                      const StateSet_ & bens,
                                                      const Variables & vars)
  : InflationBase<MODEL>(geom, bens, vars),
    factor_(geom, conf.has("variables") ? Variables(conf, "variables") : vars,
            bens[0].validTime())
{
  if (!conf.has("input mean")) {
    throw eckit::UserError("Adaptive field inflation: 'input mean' (the lambda field) is "
                           "required", Here());
  }
  const double damping = conf.getDouble("damping", 1.0);
  factor_.read(eckit::LocalConfiguration(conf, "input mean"));
  Log::info() << "Adaptive field inflation: lambda " << factor_ << std::endl;
  if (factor_.validTime() != bens[0].validTime()) {
    Log::warning() << "Adaptive field inflation: lambda valid at " << factor_.validTime()
                   << ", the ensemble at " << bens[0].validTime() << std::endl;
  }
  const double miss = util::missingValue<double>();
  size_t nmiss = 0;
  for (auto & field : factor_.fieldSet().fieldSet()) {
    auto view = atlas::array::make_view<double, 2>(field);
    for (int jnode = 0; jnode < field.shape(0); ++jnode) {
      for (int jlevel = 0; jlevel < field.shape(1); ++jlevel) {
        double & v = view(jnode, jlevel);
        if (v == miss || !std::isfinite(v)) {
          v = 1.0;
          ++nmiss;
        } else {
          v = std::sqrt(std::max(1.0 + damping * (v - 1.0), 0.0));
        }
      }
    }
  }
  factor_.synchronizeFields();
  Log::info() << "Adaptive field inflation: damping " << damping << ", variables "
              << factor_.variables() << ", " << nmiss << " missing values (not inflated)"
              << std::endl;
  Log::test() << "Adaptive field inflation factor sqrt(lambda): " << factor_ << std::endl;
}

// -----------------------------------------------------------------------------

template<typename MODEL>
void AdaptiveFieldInflation<MODEL>::scale(Increment_ & a, const Increment_ * b) const {
  const atlas::FieldSet & fs = factor_.fieldSet().fieldSet();
  for (auto & field : a.fieldSet().fieldSet()) {
    if (!fs.has(field.name())) continue;
    const atlas::Field ff = fs.field(field.name());
    ASSERT(ff.shape(0) == field.shape(0) && ff.shape(1) == field.shape(1));
    auto view = atlas::array::make_view<double, 2>(field);
    const auto fview = atlas::array::make_view<const double, 2>(ff);
    if (b) {
      const auto bview = atlas::array::make_view<const double, 2>(
          b->fieldSet().fieldSet().field(field.name()));
      for (int jnode = 0; jnode < field.shape(0); ++jnode) {
        for (int jlevel = 0; jlevel < field.shape(1); ++jlevel) {
          const double f = fview(jnode, jlevel);
          view(jnode, jlevel) = f * view(jnode, jlevel) + (f - 1.0) * bview(jnode, jlevel);
        }
      }
    } else {
      for (int jnode = 0; jnode < field.shape(0); ++jnode) {
        for (int jlevel = 0; jlevel < field.shape(1); ++jlevel) {
          view(jnode, jlevel) *= fview(jnode, jlevel);
        }
      }
    }
  }
  a.synchronizeFields();
}

// -----------------------------------------------------------------------------

template<typename MODEL>
void AdaptiveFieldInflation<MODEL>::doInflation(IncrementSet_ & anEns) {
  Log::test() << "Adaptive field Analysis Increment member 1:" << anEns[0] << std::endl;
  const StateSet_ bgMean = this->background().ens_mean();
  const IncrementSet_ anMean = anEns.ens_mean();
  Increment_ bgPert(this->geometry(), this->vars(), this->background()[0].validTime());
  for (size_t ii = 0; ii < anEns.size(); ++ii) {
    bgPert.diff(this->background()[ii], bgMean[0]);   // xb'_i
    bgPert -= anMean[0];                                // xb'_i - dxa_mean
    scale(anEns[ii], &bgPert);
  }
  Log::test() << "Adaptive field Updated Analysis Increment member 1:" << anEns[0] << std::endl;
}

// -----------------------------------------------------------------------------

template<typename MODEL>
void AdaptiveFieldInflation<MODEL>::doInflation(StateSet_ & anEns) {
  Log::test() << "Adaptive field Analysis member 1:" << anEns[0] << std::endl;
  const StateSet_ anMean = anEns.ens_mean();
  Increment_ pert(this->geometry(), this->vars(), anEns[0].validTime());
  for (size_t jj = 0; jj < anEns.size(); ++jj) {
    pert.diff(anEns[jj], anMean[0]);
    scale(pert, nullptr);
    // as the Multiplicative method: only the analysis variables of anEns[jj] change
    anEns[jj].zero();
    anEns[jj].accumul(1.0, anMean[0]);
    anEns[jj] += pert;
  }
  Log::test() << "Adaptive field Updated Analysis member 1:" << anEns[0] << std::endl;
}

// -----------------------------------------------------------------------------
}  // namespace oops

#endif  // OOPS_BASE_ADAPTIVEFIELDINFLATION_H_
