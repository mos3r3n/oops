/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LPFOPTIONS_H_
#define OOPS_ASSIMILATION_LPFOPTIONS_H_

#include <Eigen/Dense>
#include <algorithm>
#include <string>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/generic/ParticleFilterTransform.h"

namespace oops {
namespace lpf {

/// Options of the local particle filter ("local ensemble DA.lpf"), shared by the LPF solver and
/// the blend with the LETKF / GETKF (hybrid, SDL)
struct Options {
  double alpha = 1.0;        ///< "hybrid alpha": weight of the PF (1: pure PF)
  double target = 0.5;       ///< "target effective size": Neff/N of each tempering step
  int maxSteps = 5;          ///< "max tempering steps"
  bool limitLast = true;     ///< "limit last step": the last step keeps Neff/N >= target too
  bool perLevel = false;     ///< "vertical localization" present: PF weights per model level
  std::string modelCoordinate = "height";   ///< "vertical localization.model coordinate"
  std::vector<Eigen::MatrixXd> rotations;   ///< between tempering steps (same everywhere)

  // "two-stage": the PF on some observations first, then the solver on the others
  bool twoStage = false;
  std::vector<std::string> pfSpaces;     ///< "two-stage.obs spaces" (empty: all)
  bool adaptive = false;                 ///< "two-stage.selection": all | adaptive
  double minFractionAtMinimum = 0.2;     ///< adaptive: members tied at the ensemble minimum
  double skewness = 1.0;                 ///< adaptive: |skewness| of the observation prior
  double cutoff = 0.0;                   ///< "two-stage.horizontal cutoff" [m]

  Options(const eckit::Configuration & conf, const Eigen::Index nens) {
    alpha = conf.getDouble("hybrid alpha", 1.0);
    target = conf.getDouble("target effective size", 0.5);
    maxSteps = conf.getInt("max tempering steps", 5);
    limitLast = conf.getBool("limit last step", true);
    if (!(alpha >= 0.0 && alpha <= 1.0)) {
      throw eckit::BadValue("lpf: 'hybrid alpha' must be in [0, 1]");
    }
    if (!(target > 0.0 && target <= 1.0)) {
      throw eckit::BadValue("lpf: 'target effective size' must be in (0, 1]");
    }
    if (maxSteps < 1) throw eckit::BadValue("lpf: 'max tempering steps' must be >= 1");
    if (nens < 2) throw eckit::BadValue("lpf: at least 2 members are needed");
    perLevel = conf.has("vertical localization");
    if (perLevel) {
      modelCoordinate = conf.getString("vertical localization.model coordinate", "height");
      if (modelCoordinate != "height" && modelCoordinate != "pressure") {
        throw eckit::BadValue("lpf: 'vertical localization.model coordinate' must be height "
                              "or pressure");
      }
    }
    twoStage = conf.has("two-stage");
    if (twoStage) {
      if (conf.has("hybrid alpha")) {
        throw eckit::BadValue("lpf: 'hybrid alpha' (blend of the analyses) and 'two-stage' "
                              "exclude each other");
      }
      const eckit::LocalConfiguration ts(conf, "two-stage");
      if (ts.has("obs spaces")) pfSpaces = ts.getStringVector("obs spaces");
      const std::string sel = ts.getString("selection", "all");
      if (sel != "all" && sel != "adaptive") {
        throw eckit::BadValue("lpf: 'two-stage.selection' must be all or adaptive");
      }
      adaptive = (sel == "adaptive");
      minFractionAtMinimum = ts.getDouble("min fraction at minimum", 0.2);
      skewness = ts.getDouble("skewness", 1.0);
      if (!(minFractionAtMinimum > 0.0 && minFractionAtMinimum < 1.0) || !(skewness > 0.0)) {
        throw eckit::BadValue("lpf: 'two-stage.min fraction at minimum' must be in (0, 1) and "
                              "'skewness' > 0");
      }
      cutoff = ts.getDouble("horizontal cutoff", 0.0);
      if (!(cutoff > 0.0)) {
        throw eckit::BadValue("lpf: 'two-stage.horizontal cutoff' [m] is required (at least "
                              "the support of the PF observations' horizontal localization)");
      }
    }
    rotations = meanPreservingRotations(nens, std::max(maxSteps - 1, 0),
                                        conf.getUnsigned("random seed", 20261216));
  }
};

}  // namespace lpf
}  // namespace oops

#endif  // OOPS_ASSIMILATION_LPFOPTIONS_H_
