/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_ASSIMILATION_EFSOREDUCTION_H_
#define TEST_ASSIMILATION_EFSOREDUCTION_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"
#include "eckit/mpi/Comm.h"
#include "eckit/testing/Test.h"

#include "oops/../test/TestEnvironment.h"
#include "oops/assimilation/EFSOEnergyNorm.h"
#include "oops/assimilation/EFSOMovingLocalization.h"
#include "oops/assimilation/EFSOReduction.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Test.h"
#include "oops/util/Expect.h"

namespace test {

namespace efsoreduction {

/// A reproducible pseudo-random number in [0, 1) from integers (the same on every task)
inline double uniform(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
  const std::uint64_t h = oops::efso::ObsKeyHash::mix(
      oops::efso::ObsKeyHash::mix(oops::efso::ObsKeyHash::mix(a) ^ b) ^ c);
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

/// A Halo-like layout known to every task: observation (space s, location l) is owned by
/// task owner(s, l) and also held by up to two neighbouring tasks; every holder computes a
/// partial sum (zero with probability 1/3). Locations are held in a shuffled order and ids
/// are not consecutive, as with a real obs distribution.
struct Layout {
  std::size_t nspace = 3, nloc = 157, nvar = 2, nterm = 3;
  std::uint64_t id(std::size_t s, std::size_t l) const {return 1000 * l + 7 * s + 3;}
  std::size_t owner(std::size_t s, std::size_t l, std::size_t ntask) const {
    return static_cast<std::size_t>(uniform(s, l, 1) * ntask);
  }
  bool holds(std::size_t s, std::size_t l, std::size_t task, std::size_t ntask) const {
    const std::size_t o = owner(s, l, ntask);
    if (task == o) return true;
    if (uniform(s, l, 2) < 0.5 && task == (o + 1) % ntask) return true;
    if (uniform(s, l, 3) < 0.3 && task == (o + ntask - 1) % ntask) return true;
    return false;
  }
  double partial(std::size_t s, std::size_t l, std::size_t v, std::size_t t,
                 std::size_t task) const {
    if (uniform(s * 31 + v, l, 100 + task) < 1.0 / 3.0) return 0.0;
    return uniform(s * 31 + v, l * 7 + t, 200 + task) - 0.5;
  }
};

/// An obs space as ioda's: location ids and a distribution that flags the owned locations
struct MockDistribution {
  std::vector<bool> patch;
  void patchObs(std::vector<bool> & p) const {p = patch;}
};
struct MockObsSpace {
  std::vector<std::size_t> ids;
  std::shared_ptr<const MockDistribution> dist;
  const std::vector<std::size_t> & index() const {return ids;}
  std::shared_ptr<const MockDistribution> distribution() const {return dist;}
};
struct NoIds {
  std::size_t nlocs() const {return 0;}
};

}  // namespace efsoreduction

CASE("assimilation/EFSOReduction/sumToOwners") {
  using efsoreduction::Layout;
  const eckit::mpi::Comm & comm = oops::mpi::world();
  const std::size_t ntask = comm.size(), me = comm.rank();
  const Layout lay;

  // this task's rows, locations in a shuffled order
  std::vector<oops::efso::ObsKey> keys;
  std::vector<bool> owner;
  std::vector<std::vector<double>> rows;
  for (std::size_t s = 0; s < lay.nspace; ++s) {
    for (std::size_t k = 0; k < lay.nloc; ++k) {
      const std::size_t l = (k * 61 + me * 13) % lay.nloc;   // 61 is prime to 157
      if (!lay.holds(s, l, me, ntask)) continue;
      for (std::size_t v = 0; v < lay.nvar; ++v) {
        keys.push_back(oops::efso::ObsKey{s, lay.id(s, l), v});
        owner.push_back(lay.owner(s, l, ntask) == me);
        std::vector<double> r(lay.nterm);
        for (std::size_t t = 0; t < lay.nterm; ++t) r[t] = lay.partial(s, l, v, t, me);
        rows.push_back(r);
      }
    }
  }
  Eigen::MatrixXd values(static_cast<Eigen::Index>(rows.size()),
                         static_cast<Eigen::Index>(lay.nterm));
  for (std::size_t r = 0; r < rows.size(); ++r) {
    for (std::size_t t = 0; t < lay.nterm; ++t) values(r, t) = rows[r][t];
  }

  oops::efso::sumToOwners(comm, keys, owner, values);

  // expected: the sum of the partial sums of all holders, on the owner; zero elsewhere
  std::size_t nowned = 0;
  double maxerr = 0.0;
  for (std::size_t r = 0; r < keys.size(); ++r) {
    const std::size_t s = keys[r].space, v = keys[r].var;
    const std::size_t l = (keys[r].id - 3 - 7 * s) / 1000;
    for (std::size_t t = 0; t < lay.nterm; ++t) {
      double expected = 0.0;
      if (owner[r]) {
        for (std::size_t task = 0; task < ntask; ++task) {
          if (lay.holds(s, l, task, ntask)) expected += lay.partial(s, l, v, t, task);
        }
      }
      maxerr = std::max(maxerr, std::abs(values(r, t) - expected));
    }
    if (owner[r]) ++nowned;
  }
  comm.allReduceInPlace(maxerr, eckit::mpi::max());
  comm.allReduceInPlace(nowned, eckit::mpi::sum());
  oops::Log::info() << "EFSOReduction: " << ntask << " tasks, " << nowned
                    << " owned values, max error " << maxerr << std::endl;
  EXPECT(nowned == lay.nspace * lay.nloc * lay.nvar);
  EXPECT(maxerr < 1.0e-12);
}

CASE("assimilation/EFSOReduction/locationLayout") {
  using efsoreduction::MockObsSpace;
  using efsoreduction::MockDistribution;
  EXPECT(oops::efso::HasLocationIds<MockObsSpace>::value);
  EXPECT_NOT(oops::efso::HasLocationIds<efsoreduction::NoIds>::value);
  MockObsSpace os;
  os.ids = {40, 7, 23};
  auto dist = std::make_shared<MockDistribution>();
  dist->patch = {true, false, true};
  os.dist = dist;
  // 3 locations x 2 variables, location-major
  std::vector<oops::efso::ObsKey> keys(8);
  std::vector<bool> owner(8, false);
  oops::efso::locationLayout(os, 5, 6, "mock", keys.begin() + 1, owner.begin() + 1);
  const std::vector<std::uint64_t> id{40, 40, 7, 7, 23, 23};
  const std::vector<bool> own{true, true, false, false, true, true};
  for (std::size_t j = 0; j < 6; ++j) {
    EXPECT(keys[j + 1].space == 5);
    EXPECT(keys[j + 1].id == id[j]);
    EXPECT(keys[j + 1].var == j % 2);
    EXPECT(owner[j + 1] == own[j]);
  }
  EXPECT_NOT(owner[0]);
  EXPECT_NOT(owner[7]);
  EXPECT_THROWS(oops::efso::locationLayout(os, 0, 7, "mock", keys.begin(), owner.begin()));
}

CASE("assimilation/EFSOReduction/movingLocalizationUpstream") {
  using oops::efso::upstream;
  const double r2d = 180.0 / M_PI;
  const double arc = 10.0 * 3600.0 / oops::efso::earthRadius * r2d;   // 10 m/s for 1 h
  // eastward wind on the equator: the point comes from the west
  eckit::geometry::Point3 p = upstream(eckit::geometry::Point3(30.0, 0.0, 5.0), 10.0, 0.0,
                                       3600.0);
  EXPECT(std::abs(p[0] - (30.0 - arc)) < 1.0e-10);
  EXPECT(std::abs(p[1]) < 1.0e-10);
  EXPECT(p[2] == 5.0);
  // northward wind: from the south
  p = upstream(eckit::geometry::Point3(100.0, 0.0, 0.0), 0.0, 10.0, 3600.0);
  EXPECT(std::abs(p[0] - 100.0) < 1.0e-10);
  EXPECT(std::abs(p[1] + arc) < 1.0e-10);
  // distance along the great circle = speed x time, anywhere
  const eckit::geometry::Point3 q(250.0, 47.0, 0.0);
  p = upstream(q, -12.0, 7.0, 10800.0);
  const double d2r = M_PI / 180.0;
  const double cosd = std::sin(q[1] * d2r) * std::sin(p[1] * d2r) +
                      std::cos(q[1] * d2r) * std::cos(p[1] * d2r) * std::cos((q[0] - p[0]) * d2r);
  EXPECT(std::abs(std::acos(cosd) * oops::efso::earthRadius - std::hypot(-12.0, 7.0) * 10800.0)
         < 1.0e-3);
  EXPECT(p[0] > 180.0);   // 0-360 longitudes stay in 0-360
  // no displacement: the point itself
  p = upstream(q, 0.0, 0.0, 10800.0);
  EXPECT(p[0] == q[0] && p[1] == q[1]);
  p = upstream(q, 5.0, 5.0, 0.0);
  EXPECT(p[0] == q[0] && p[1] == q[1]);
}

CASE("assimilation/EFSOReduction/totalEnergyWeights") {
  // 3 points (the third a halo copy of the first), 4 levels, pressure from 1000 to 250 hPa
  const eckit::mpi::Comm & comm = oops::mpi::myself();
  const size_t npts = 3, nlev = 4;
  using atlas::array::make_shape;
  using atlas::array::make_view;
  atlas::Field area("area", atlas::array::make_datatype<double>(), make_shape(npts, 1));
  atlas::Field owned("owned", atlas::array::make_datatype<int>(), make_shape(npts, 1));
  atlas::Field lonlat("lonlat", atlas::array::make_datatype<double>(), make_shape(npts, 2));
  atlas::Field pres("air_pressure", atlas::array::make_datatype<double>(),
                    make_shape(npts, nlev));
  {
    auto a = make_view<double, 2>(area);
    auto o = make_view<int, 2>(owned);
    auto ll = make_view<double, 2>(lonlat);
    auto p = make_view<double, 2>(pres);
    const double areas[3] = {1.0, 3.0, 1.0};
    const double lons[3] = {100.0, 250.0, 100.0};
    for (size_t jp = 0; jp < npts; ++jp) {
      a(jp, 0) = areas[jp];
      o(jp, 0) = jp < 2 ? 1 : 0;
      ll(jp, 0) = lons[jp];
      ll(jp, 1) = 1.0;
      for (size_t jl = 0; jl < nlev; ++jl) p(jp, jl) = 1.0e5 - 2.5e4 * jl;
    }
  }
  auto makeWeights = [&]() {
    atlas::FieldSet w;
    w.add(atlas::Field("u", atlas::array::make_datatype<double>(), make_shape(npts, nlev)));
    w.add(atlas::Field("t", atlas::array::make_datatype<float>(), make_shape(npts, nlev)));
    w.add(atlas::Field("q", atlas::array::make_datatype<double>(), make_shape(npts, nlev)));
    w.add(atlas::Field("ps", atlas::array::make_datatype<double>(), make_shape(npts, 1)));
    w.add(atlas::Field("other", atlas::array::make_datatype<double>(), make_shape(npts, nlev)));
    return w;
  };
  oops::efso::EnergyNorm norm;
  norm.kinds = {{"u", "u"}, {"t", "T"}, {"q", "q"}, {"ps", "ps"}};
  atlas::FieldSet w = makeWeights();
  oops::efso::fillEnergyWeights(w, area, &owned, &lonlat, pres, norm, comm);

  // owned points: the weights of a kind add up to its coefficient (area x mass shares = 1)
  auto sumOwned = [&](const std::string & name) {
    double s = 0.0;
    const atlas::Field & f = w[name];
    for (size_t jp = 0; jp < 2; ++jp) {
      for (size_t jl = 0; jl < static_cast<size_t>(f.shape(1)); ++jl) {
        s += f.datatype() == atlas::array::DataType::kind<double>()
            ? make_view<double, 2>(f)(jp, jl) : make_view<float, 2>(f)(jp, jl);
      }
    }
    return s;
  };
  const double cp = 1005.7, rd = 287.05, lv = 2.5e6, tr = 280.0, pr = 1.0e5;
  EXPECT(std::abs(sumOwned("u") - 1.0) < 1.0e-12);
  EXPECT(std::abs(sumOwned("t") - cp / tr) < 1.0e-5);
  EXPECT(std::abs(sumOwned("q") / (lv * lv / (cp * tr)) - 1.0) < 1.0e-12);
  EXPECT(std::abs(sumOwned("ps") - rd * tr / (pr * pr)) < 1.0e-18);
  EXPECT(sumOwned("other") == 0.0);
  // area shares 1/4 and 3/4; equal layers (constant 250 hPa spacing): 1/4 each
  const auto u = make_view<double, 2>(w["u"]);
  EXPECT(std::abs(u(0, 0) - 0.25 * 0.25) < 1.0e-12);
  EXPECT(std::abs(u(1, 3) - 0.75 * 0.25) < 1.0e-12);
  // the halo copy of point 0 has the weights of point 0, not counted in the area sum
  EXPECT(std::abs(u(2, 1) - u(0, 1)) < 1.0e-15);

  // region (the first point only) and a top at 600 hPa (levels 1000, 750 hPa kept)
  norm.region = {-10.0, 10.0, 90.0, 110.0};
  norm.topPressure = 6.0e4;
  atlas::FieldSet w2 = makeWeights();
  oops::efso::fillEnergyWeights(w2, area, &owned, &lonlat, pres, norm, comm);
  const auto u2 = make_view<double, 2>(w2["u"]);
  EXPECT(std::abs(u2(0, 0) - 0.5) < 1.0e-12);
  EXPECT(std::abs(u2(0, 1) - 0.5) < 1.0e-12);
  EXPECT(u2(0, 2) == 0.0 && u2(0, 3) == 0.0);
  for (size_t jl = 0; jl < nlev; ++jl) EXPECT(u2(1, jl) == 0.0);
  EXPECT(std::abs(make_view<double, 2>(w2["ps"])(0, 0) - rd * tr / (pr * pr)) < 1.0e-18);

  // the same with the levels top first (MPAS fieldsets): the same weights, reversed
  atlas::Field presTop("air_pressure", atlas::array::make_datatype<double>(),
                       make_shape(npts, nlev));
  {
    auto p = make_view<double, 2>(pres);
    auto pt = make_view<double, 2>(presTop);
    for (size_t jp = 0; jp < npts; ++jp) {
      for (size_t jl = 0; jl < nlev; ++jl) pt(jp, jl) = p(jp, nlev - 1 - jl);
    }
  }
  atlas::FieldSet w5 = makeWeights();
  oops::efso::fillEnergyWeights(w5, area, &owned, &lonlat, presTop, norm, comm);
  const auto u5 = make_view<double, 2>(w5["u"]);
  for (size_t jl = 0; jl < nlev; ++jl) EXPECT(std::abs(u5(0, jl) - u2(0, nlev - 1 - jl)) < 1e-12);

  // wrong level count and empty region are refused
  norm.region = {50.0, 60.0, 0.0, 10.0};
  atlas::FieldSet w3 = makeWeights();
  EXPECT_THROWS(oops::efso::fillEnergyWeights(w3, area, &owned, &lonlat, pres, norm, comm));
  norm.region.clear();
  atlas::FieldSet w4;
  w4.add(atlas::Field("u", atlas::array::make_datatype<double>(), make_shape(npts, nlev + 1)));
  EXPECT_THROWS(oops::efso::fillEnergyWeights(w4, area, &owned, &lonlat, pres, norm, comm));
}

CASE("assimilation/EFSOReduction/twoOwnersRefused") {
  const eckit::mpi::Comm & comm = oops::mpi::world();
  if (comm.size() < 2) return;
  // every task claims to own the same observation
  std::vector<oops::efso::ObsKey> keys{oops::efso::ObsKey{0, 42, 0}};
  std::vector<bool> owner{true};
  Eigen::MatrixXd values = Eigen::MatrixXd::Ones(1, 1);
  EXPECT_THROWS(oops::efso::sumToOwners(comm, keys, owner, values));
}

class EFSOReduction : public oops::Test {
 public:
  using oops::Test::Test;
 private:
  std::string testid() const override {return "test::EFSOReduction";}
  void register_tests() const override {}
  void clear() const override {}
};

}  // namespace test

#endif  // TEST_ASSIMILATION_EFSOREDUCTION_H_
