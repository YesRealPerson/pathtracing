#include "bsdf.h"

#include <algorithm>
#include <iostream>
#include <utility>

#include "application/visual_debugger.h"

using std::max;
using std::min;
using std::swap;

namespace CGL {

// Mirror BSDF //

Vector3D MirrorBSDF::f(const Vector3D wo, const Vector3D wi) {
  return Vector3D();
}

Vector3D MirrorBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  reflect(wo, wi);
  *pdf = 1.0;
  return reflectance / abs_cos_theta(*wi);
}

void MirrorBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "Mirror BSDF"))
  {
    DragDouble3("Reflectance", &reflectance[0], 0.005);
    ImGui::TreePop();
  }
}

// Microfacet BSDF //

double MicrofacetBSDF::G(const Vector3D wo, const Vector3D wi) {
  return 1.0 / (1.0 + Lambda(wi) + Lambda(wo));
}

double MicrofacetBSDF::D(const Vector3D h) {
  if (h.z <= 0.0) return 0.0;
  double cos2 = h.z * h.z;
  double tan2 = (1.0 - cos2) / cos2;
  double a2 = alpha * alpha;
  return exp(-tan2 / a2) / (PI * a2 * cos2 * cos2);
}

Vector3D MicrofacetBSDF::F(const Vector3D wi) {
  double cosTheta = clamp(cos_theta(wi), 0.0, 1.0);
  double cos2 = cosTheta * cosTheta;
  Vector3D eta2_k2 = eta * eta + k * k;
  Vector3D two_eta_cos = 2.0 * eta * cosTheta;
  Vector3D rs = (eta2_k2 - two_eta_cos + Vector3D(cos2)) /
                (eta2_k2 + two_eta_cos + Vector3D(cos2));
  Vector3D rp = (eta2_k2 * cos2 - two_eta_cos + Vector3D(1.0)) /
                (eta2_k2 * cos2 + two_eta_cos + Vector3D(1.0));
  return 0.5 * (rs + rp);
}

Vector3D MicrofacetBSDF::f(const Vector3D wo, const Vector3D wi) {
  if (wo.z <= 0.0 || wi.z <= 0.0) return Vector3D();
  Vector3D h = wo + wi;
  if (h.norm2() == 0.0) return Vector3D();
  h.normalize();
  return F(wi) * (G(wo, wi) * D(h) / (4.0 * wo.z * wi.z));
}

Vector3D MicrofacetBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  if (wo.z <= 0.0) {
    *pdf = 0.0;
    return Vector3D();
  }
  Vector2D r = sampler.get_sample();
  double a2 = alpha * alpha;
  double tan2_h = -a2 * log(max(1.0 - r.x, 1e-12));
  double cos_h = 1.0 / sqrt(1.0 + tan2_h);
  double sin_h = sqrt(max(0.0, 1.0 - cos_h * cos_h));
  double phi_h = 2.0 * PI * r.y;
  Vector3D h(sin_h * cos(phi_h), sin_h * sin(phi_h), cos_h);

  double wo_dot_h = dot(wo, h);
  if (wo_dot_h <= 0.0) {
    *pdf = 0.0;
    return Vector3D();
  }
  *wi = 2.0 * wo_dot_h * h - wo;
  if (wi->z <= 0.0) {
    *pdf = 0.0;
    return Vector3D();
  }
  double p_h = D(h) * h.z;
  *pdf = p_h / (4.0 * wo_dot_h);
  return MicrofacetBSDF::f(wo, *wi);
}

// The GPU has one microfacet model (GGX, Schlick Fresnel; see PBR in
// gpu_pathtrace.cuh). A conductor maps onto it as a fully metallic surface
// whose color is the conductor's reflectance at normal incidence,
// ((eta - 1)^2 + k^2) / ((eta + 1)^2 + k^2) per channel. Beckmann alpha is
// used as the GGX alpha (roughness = sqrt(alpha)); the two lobes are close.
void MicrofacetBSDF::createGPU(GPUBSDF_t* bsdf) const {
  Vector3D f0;
  for (int c = 0; c < 3; c++) {
    double n = eta[c], kk = k[c];
    f0[c] = (float)(((n - 1) * (n - 1) + kk * kk) / ((n + 1) * (n + 1) + kk * kk));
  }
  bsdf->type = PBR;
  bsdf->reflectance = f0;
  bsdf->radiance = Vector3D();
  bsdf->metallic = 1.f;
  bsdf->roughness = (float)sqrt(std::max(alpha, 0.0));
  bsdf->mr_tex = gpu_no_texture();
}

// PBR BSDF //

namespace {

inline double pbr_ggx_D(double nh, double a2) {
  double d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}

inline double pbr_ggx_lambda(const Vector3D& w, double a2) {
  double c2 = (double)w.z * (double)w.z;
  double t2 = max(1.0 - c2, 0.0) / max(c2, 1e-12);
  return 0.5 * (sqrt(1.0 + a2 * t2) - 1.0);
}

inline double pbr_schlick_weight(double c) {
  double m = clamp(1.0 - c, 0.0, 1.0);
  double m2 = m * m;
  return m2 * m2 * m;
}

inline Vector3D pbr_sample_vndf(const Vector3D& wo, double a, double u1, double u2) {
  Vector3D vh = Vector3D(a * wo.x, a * wo.y, wo.z).unit();
  double lensq = (double)vh.x * (double)vh.x + (double)vh.y * (double)vh.y;
  Vector3D t1 = lensq > 0.0 ? Vector3D(-vh.y, vh.x, 0.0) / sqrt(lensq) : Vector3D(1.0, 0.0, 0.0);
  Vector3D t2 = cross(vh, t1);
  double r = sqrt(u1);
  double phi = 2.0 * PI * u2;
  double p1 = r * cos(phi), p2 = r * sin(phi);
  double sv = 0.5 * (1.0 + (double)vh.z);
  p2 = (1.0 - sv) * sqrt(max(1.0 - p1 * p1, 0.0)) + sv * p2;
  Vector3D nh = t1 * p1 + t2 * p2 + vh * sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
  return Vector3D(a * nh.x, a * nh.y, max((double)nh.z, 1e-6)).unit();
}

} // namespace

double PBRBSDF::spec_prob() const {
  double lum = max((double)base_color.illum(), 0.0);
  double ws = 0.04 * (1.0 - metallic) + max(lum, 0.04) * metallic;
  double wd = (1.0 - metallic) * 0.96 * lum;
  if (wd <= 0.0) return 1.0;
  return clamp(ws / (ws + wd), 0.25, 0.9);
}

double PBRBSDF::pdf_value(const Vector3D wo, const Vector3D wi) const {
  if (wo.z <= 0.0 || wi.z <= 0.0) return 0.0;
  Vector3D h = wo + wi;
  if (h.norm2() == 0.0) return 0.0;
  h.normalize();
  double r = clamp(roughness, 0.0, 1.0);
  double alpha = max(r * r, 1e-3);
  double a2 = alpha * alpha;
  double G1 = 1.0 / (1.0 + pbr_ggx_lambda(wo, a2));
  double pdf_spec = G1 * pbr_ggx_D(h.z, a2) / (4.0 * wo.z);
  double pdf_diff = wi.z / PI;
  double ps = spec_prob();
  return ps * pdf_spec + (1.0 - ps) * pdf_diff;
}

Vector3D PBRBSDF::f(const Vector3D wo, const Vector3D wi) {
  if (wo.z <= 0.0 || wi.z <= 0.0) return Vector3D();
  Vector3D h = wo + wi;
  double hl2 = h.norm2();
  if (!(hl2 > 0.0)) return Vector3D();
  h /= sqrt(hl2);

  double r = clamp(roughness, 0.0, 1.0);
  double m = clamp(metallic, 0.0, 1.0);
  double alpha = max(r * r, 1e-3);
  double a2 = alpha * alpha;
  double vh = max((double)dot(wo, h), 0.0);
  double fw = pbr_schlick_weight(vh);
  double D = pbr_ggx_D(h.z, a2);
  double G = 1.0 / (1.0 + pbr_ggx_lambda(wo, a2) + pbr_ggx_lambda(wi, a2));
  double spec = D * G / (4.0 * wo.z * wi.z);

  double F_d = 0.04 + 0.96 * fw;
  Vector3D F_m = base_color + (Vector3D(1.0) - base_color) * fw;
  Vector3D dielectric = base_color * ((1.0 - F_d) / PI) + Vector3D(spec * F_d);
  Vector3D metal = F_m * spec;
  return dielectric * (1.0 - m) + metal * m;
}

Vector3D PBRBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  if (wo.z <= 0.0) {
    *pdf = 0.0;
    return Vector3D();
  }
  double r = clamp(roughness, 0.0, 1.0);
  double alpha = max(r * r, 1e-3);
  if (random_uniform() < spec_prob()) {
    Vector3D h = pbr_sample_vndf(wo, alpha, random_uniform(), random_uniform());
    *wi = h * (2.0 * dot(wo, h)) - wo;
  } else {
    double unused;
    *wi = sampler.get_sample(&unused);
  }
  if (wi->z <= 0.0) {
    *pdf = 0.0;
    return Vector3D();
  }
  *pdf = pdf_value(wo, *wi);
  return PBRBSDF::f(wo, *wi);
}

void PBRBSDF::createGPU(GPUBSDF_t* bsdf) const {
  bsdf->type = PBR;
  bsdf->reflectance = base_color;
  bsdf->radiance = Vector3D();
  bsdf->metallic = (float)metallic;
  bsdf->roughness = (float)roughness;
  bsdf->mr_tex = metallic_roughness_tex;
}

void PBRBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "PBR BSDF"))
  {
    DragDouble3("Base color", &base_color[0], 0.005);
    DragDouble("Metallic", &metallic, 0.005);
    DragDouble("Roughness", &roughness, 0.005);
    ImGui::TreePop();
  }
}

void MicrofacetBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "Micofacet BSDF"))
  {
    DragDouble3("eta", &eta[0], 0.005);
    DragDouble3("K", &k[0], 0.005);
    DragDouble("alpha", &alpha, 0.005);
    ImGui::TreePop();
  }
}

// Refraction BSDF //

Vector3D RefractionBSDF::f(const Vector3D wo, const Vector3D wi) {
  return Vector3D();
}

Vector3D RefractionBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  if (!refract(wo, wi, ior)) {
    *pdf = 0.0;
    return Vector3D();
  }
  *pdf = 1.0;
  double eta = (wo.z > 0.0) ? (1.0 / ior) : ior;
  return transmittance / abs_cos_theta(*wi) * (eta * eta);
}

void RefractionBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "Refraction BSDF"))
  {
    DragDouble3("Transmittance", &transmittance[0], 0.005);
    DragDouble("ior", &ior, 0.005);
    ImGui::TreePop();
  }
}

// Glass BSDF //

Vector3D GlassBSDF::f(const Vector3D wo, const Vector3D wi) {
  return Vector3D();
}

Vector3D GlassBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  if (!refract(wo, wi, ior)) {
    reflect(wo, wi);
    *pdf = 1.0;
    return reflectance / abs_cos_theta(*wi);
  }
  double r0 = (1.0 - ior) / (1.0 + ior);
  r0 = r0 * r0;
  double cos_i = abs_cos_theta(wo);
  double R = r0 + (1.0 - r0) * pow(1.0 - cos_i, 5);
  if (coin_flip(R)) {
    reflect(wo, wi);
    *pdf = R;
    return R * reflectance / abs_cos_theta(*wi);
  }
  *pdf = 1.0 - R;
  double eta = (wo.z > 0.0) ? (1.0 / ior) : ior;
  return (1.0 - R) * transmittance / abs_cos_theta(*wi) * (eta * eta);
}

void GlassBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "Refraction BSDF"))
  {
    DragDouble3("Reflectance", &reflectance[0], 0.005);
    DragDouble3("Transmittance", &transmittance[0], 0.005);
    DragDouble("ior", &ior, 0.005);
    ImGui::TreePop();
  }
}

void BSDF::reflect(const Vector3D wo, Vector3D* wi) {
  *wi = Vector3D(-wo.x, -wo.y, wo.z);
}

bool BSDF::refract(const Vector3D wo, Vector3D* wi, double ior) {
  bool entering = wo.z > 0.0;
  double eta = entering ? (1.0 / ior) : ior;
  double cos_i = entering ? wo.z : -wo.z;
  double sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
  if (sin2_t >= 1.0) return false;
  double cos_t = sqrt(1.0 - sin2_t);
  *wi = Vector3D(-eta * wo.x, -eta * wo.y, entering ? -cos_t : cos_t);
  return true;
}

} // namespace CGL
