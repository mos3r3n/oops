/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_EFSOMOVINGLOCALIZATION_H_
#define OOPS_ASSIMILATION_EFSOMOVINGLOCALIZATION_H_

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "eckit/exception/Exceptions.h"
#include "eckit/geometry/Point3.h"
#include "oops/base/Increment.h"
#include "oops/base/LocalIncrement.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/util/missingValues.h"

namespace oops {
namespace efso {

constexpr double earthRadius = 6371229.0;   ///< m (as atlas::util::Earth)

/// \brief The point that a wind (\p u eastward, \p v northward, m/s) carries to \p p in
/// \p seconds, along a great circle: p = (longitude, latitude in degrees, vertical coordinate),
/// the vertical coordinate is kept. Zero displacement returns \p p itself.
inline eckit::geometry::Point3 upstream(const eckit::geometry::Point3 & p, double u, double v,
                                        double seconds) {
  const double speed = std::hypot(u, v);
  const double angle = speed * seconds / earthRadius;
  if (!(angle > 0.0)) return p;
  const double d2r = M_PI / 180.0;
  const double lon = p[0] * d2r, lat = p[1] * d2r;
  const double xyz[3] = {std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon),
                         std::sin(lat)};
  const double east[3] = {-std::sin(lon), std::cos(lon), 0.0};
  const double north[3] = {-std::sin(lat) * std::cos(lon), -std::sin(lat) * std::sin(lon),
                           std::cos(lat)};
  double q[3];
  for (int k = 0; k < 3; ++k) {
    const double back = -(u * east[k] + v * north[k]) / speed;   // against the wind
    q[k] = std::cos(angle) * xyz[k] + std::sin(angle) * back;
  }
  double lonq = std::atan2(q[1], q[0]) / d2r;
  if (p[0] >= 180.0 && lonq < 0.0) lonq += 360.0;   // keep 0-360 longitudes in 0-360
  const double latq = std::asin(std::max(-1.0, std::min(1.0, q[2]))) / d2r;
  return eckit::geometry::Point3(lonq, latq, p[2]);
}

/// \brief Moving localization of EFSO (Ota et al. 2013): the forecast error at a grid point is
/// attributed to the observations local to the point upstream of it, the point that
/// factor x wind x lead time carries there. \p wind holds the eastward and northward winds
/// (m/s) at the verification time; for column iterators \p level selects the level whose wind
/// moves the column (-1: the mean over the levels).
template <typename MODEL>
struct MovingLocalization {
  const Increment<MODEL> * wind = nullptr;
  std::string eastward;
  std::string northward;
  double seconds = 0.0;   ///< factor x lead time
  int level = -1;

  bool active() const {return wind != nullptr;}

  /// upstream point of grid point \p i, and the displacement (m)
  eckit::geometry::Point3 centre(const GeometryIterator<MODEL> & i, double & displacement) const {
    const LocalIncrement local = wind->getLocal(i);
    const std::vector<double> & vals = local.getVals();
    const std::vector<int> & lens = local.getVarLens();
    const Variables & vars = local.getVars();
    double uv[2] = {0.0, 0.0};
    const std::string names[2] = {eastward, northward};
    for (int c = 0; c < 2; ++c) {
      size_t off = 0;
      bool found = false;
      for (size_t jv = 0; jv < vars.size(); ++jv) {
        const size_t nlev = static_cast<size_t>(lens[jv]);
        if (vars[jv].name() == names[c]) {
          found = true;
          if (nlev == 0) break;
          if (level < 0) {
            // mean over the levels; padding (missing values, MPAS 2D iterator) left out
            const double missing = util::missingValue<double>();
            size_t n = 0;
            for (size_t k = 0; k < nlev; ++k) {
              if (vals[off + k] != missing) {
                uv[c] += vals[off + k];
                ++n;
              }
            }
            if (n > 0) uv[c] /= static_cast<double>(n);
          } else {
            if (static_cast<size_t>(level) >= nlev) {
              throw eckit::BadValue("efso moving localization: wind level " +
                                    std::to_string(level) + " but " + names[c] + " has " +
                                    std::to_string(nlev) + " levels here", Here());
            }
            uv[c] = vals[off + static_cast<size_t>(level)];
          }
          break;
        }
        off += nlev;
      }
      if (!found) {
        throw eckit::UserError("efso moving localization: no " + names[c] +
                               " in the wind fields", Here());
      }
    }
    displacement = std::hypot(uv[0], uv[1]) * std::abs(seconds);
    return upstream(*i, uv[0], uv[1], seconds);
  }
};

}  // namespace efso
}  // namespace oops

#endif  // OOPS_ASSIMILATION_EFSOMOVINGLOCALIZATION_H_
