// Branch and bound for one image. See IDENTIFIABILITY.md for the inequalities.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace std;
constexpr int N = 5000;
constexpr double pi = 3.141592653589793;
double distmap[768][768], p[N][3], normp[N];
long long cells, checks;
int level;
double support[32][3], ends[30][4];

bool exclude(double x, double y, double z, double h, double s, double ds,
             double t, double dt, int depth) {
  ++cells;
  level = max(level, depth);
  double theta = sqrt(x * x + y * y + z * z), rad = sqrt(3.) * h;
  if (theta > pi + rad + 1e-9)
    return true;
  // Rodrigues formula at the center of the rotation-vector cube.
  double a = theta ? sin(theta) / theta : 1,
         b = theta ? (1 - cos(theta)) / (theta * theta) : .5;
  double r00 = 1 - b * (y * y + z * z), r01 = b * x * y - a * z,
         r02 = b * x * z + a * y;
  double r10 = b * x * y + a * z, r11 = 1 - b * (x * x + z * z),
         r12 = b * y * z - a * x;
  double r20 = b * x * z - a * y, r21 = b * y * z + a * x,
         r22 = 1 - b * (x * x + y * y);
  // An interior point projecting too far outside the observed silhouette
  // excludes every pose in this box. Allow 0.72 px for pixel rounding.
  for (int j = 0; j < N; ++j) {
    ++checks;
    double X = r00 * p[j][0] + r01 * p[j][1] + r02 * p[j][2];
    double Y = r10 * p[j][0] + r11 * p[j][1] + r12 * p[j][2];
    double Z = r20 * p[j][0] + r21 * p[j][1] + r22 * p[j][2];
    double den = s - t * Z, scale = 384 / den;
    int u = int(floor(384 + X * scale)), v = int(floor(384 - Y * scale));
    if (u < 0 || u >= 768 || v < 0 || v >= 768)
      continue;
    double d = distmap[v][u] - .72 - 5;
    if (d <= 0)
      continue;
    // Bound change of perspective projection over the entire box.
    double q = hypot(X, Y) / den, e = normp[j] * rad;
    double m = ds + dt * abs(Z), T = t + dt;
    if (d * (den - m - T * e) >
        384 * (e * sqrt(1 + q * q * T * T) + q * m) + .0001)
      return true;
  }
  // Conversely the shape must reach the core foreground extremes.
  // Skip this more expensive test on the coarsest boxes.
  if (rad < .28) {
    for (auto &ray : support) {
      double dx = ray[0], dy = ray[1], m = ray[2], nz = m * t;
      double nx = r00 * dx + r10 * dy + r20 * nz;
      double ny = r01 * dx + r11 * dy + r21 * nz;
      double localz = r02 * dx + r12 * dy + r22 * nz;
      double length = sqrt(1 + nz * nz);
      double delta = 3 * (length * rad + abs(m) * dt);
      // Support bound for the field including its bump and hit threshold.
      double rhs = (m * s - abs(m) * ds - delta) / length - .031;
      double sum = 0;
      for (int i = 0; i < 15; i++) {
        auto val = [&](int k) {
          auto pt = ends[k];
          return (nx * pt[0] + ny * pt[1] + localz * pt[2]) / length + pt[3];
        };
        sum += exp(8.5 * (max(val(i), val(i + 15)) - rhs));
        if (sum >= 1)
          break;
      }
      if (sum < .99999)
        return true;
    }
  }
  // Never silently count an unresolved box as excluded.
  if (depth > 22 || cells > 20000000) {
    printf("survivor w %g %g %g h %g s %g %g t %g %g\n", x, y, z, h, s, ds, t,
           dt);
    return false;
  }
  if (ds > 5 * h) {
    for (int i : {1, -1})
      if (!exclude(x, y, z, h, s + i * ds / 2, ds / 2, t, dt, depth + 1))
        return false;
  } else if (dt > 4 * h) {
    for (int i : {1, -1})
      if (!exclude(x, y, z, h, s, ds, t + i * dt / 2, dt / 2, depth + 1))
        return false;
  } else {
    h *= .5;
    for (int i : {-1, 1})
      for (int j : {-1, 1})
        for (int k : {-1, 1})
          if (!exclude(x + i * h, y + j * h, z + k * h, h, s, ds, t, dt,
                       depth + 1))
            return false;
  }
  return true;
}
int main(int argc, char **argv) {
  if (argc != 2 || abs(atoi(argv[1])) != 1)
    return 2;
  if (fread(p, sizeof(p), 1, stdin) != 1 ||
      fread(distmap, sizeof(distmap), 1, stdin) != 1)
    return 2;
  if (fread(support, sizeof(support), 1, stdin) != 1 ||
      fread(ends, sizeof(ends), 1, stdin) != 1)
    return 2;
  for (auto &pt : ends)
    pt[0] *= atoi(argv[1]);
  for (int i = 0; i < N; ++i) {
    p[i][0] *= atoi(argv[1]);
    normp[i] = sqrt(p[i][0] * p[i][0] + p[i][1] * p[i][1] + p[i][2] * p[i][2]);
  }
  // Superset of both camera ranges from geometry.py.
  bool ok = exclude(0, 0, 0, pi, 3.12625, .28976, .376, .081, 0);
  printf("%s cells %lld checks %lld max depth %d\n", ok ? "PASS" : "FAIL",
         cells, checks, level);
  return ok ? 0 : 1;
}
