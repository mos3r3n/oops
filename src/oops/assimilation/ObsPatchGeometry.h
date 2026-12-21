/*
 * (C) Copyright 2020 UCAR.
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_OBSPATCHGEOMETRY_H_
#define OOPS_ASSIMILATION_OBSPATCHGEOMETRY_H_

#include <cmath>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/geometry/Point2.h"
#include "eckit/geometry/Point3.h"
#include "eckit/geometry/Sphere.h"
#include "oops/base/Geometry.h"
#include "oops/interface/GeometryIterator.h"

namespace oops {

/// Centre (lon, lat in degrees) of the grid points of this task: the mean of their positions
/// on the unit sphere, back in spherical coordinates.
template <typename MODEL>
std::vector<double> patchCenter(const Geometry<MODEL> & geometry) {
  const double deg2rad = 3.14159265/180.0;
  double xmean = 0.0;
  double ymean = 0.0;
  double zmean = 0.0;
  int n = 0;
  for (GeometryIterator<MODEL> i = geometry.begin(); i != geometry.end(); ++i) {
    const eckit::geometry::Point3 p = *i;
    const double alon = p[0]*deg2rad;
    const double alat = p[1]*deg2rad;
    xmean += cos(alat)*cos(alon);
    ymean += cos(alat)*sin(alon);
    zmean += sin(alat);
    ++n;
  }
  xmean = xmean/static_cast<double>(n);
  ymean = ymean/static_cast<double>(n);
  zmean = zmean/static_cast<double>(n);
  const double rmean = sqrt(xmean*xmean + ymean*ymean);
  return {atan2(ymean, xmean)/deg2rad, atan2(zmean, rmean)/deg2rad};
}

/// Sets "obs space.distribution.center" and "radius" of every observer in \p obsConfig to the
/// patch of the grid points of this task, for the Halo distribution of the local ensemble
/// applications (driver.update obs config with geometry info).
template <typename MODEL>
void updateObsConfigWithPatchGeometry(const Geometry<MODEL> & geometry,
                                      eckit::LocalConfiguration & obsConfig) {
  const std::vector<double> centre = patchCenter(geometry);
  const double radius_earth = 6.371e6;
  double patchRadius = 0.0;
  const eckit::geometry::Point2 center(centre[0], centre[1]);
  for (GeometryIterator<MODEL> i = geometry.begin(); i != geometry.end(); ++i) {
    const eckit::geometry::Point2 p((*i)[0], (*i)[1]);
    patchRadius = fmax(patchRadius, eckit::geometry::Sphere::distance(radius_earth, center, p));
  }

  std::vector<eckit::LocalConfiguration> obsConfigs = obsConfig.getSubConfigurations();
  if (obsConfigs.size() > 0) {
    for (auto & conf : obsConfigs) {
      conf.set("obs space.distribution.center", centre);
      conf.set("obs space.distribution.radius", patchRadius);
    }
    eckit::LocalConfiguration tmp;
    tmp.set("observers", obsConfigs);
    obsConfig = tmp.getSubConfiguration("observers");
  } else {
    obsConfig.set("obs space.distribution.center", centre);
    obsConfig.set("obs space.distribution.radius", patchRadius);
  }
}

}  // namespace oops

#endif  // OOPS_ASSIMILATION_OBSPATCHGEOMETRY_H_
