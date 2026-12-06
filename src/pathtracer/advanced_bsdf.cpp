#include "bsdf.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>

#include "application/visual_debugger.h"
#include "util/random_util.h"

using std::max;
using std::min;
using std::swap;

namespace CGL {

// Mirror BSDF //

Vector3D MirrorBSDF::f(const Vector3D wo, const Vector3D wi) {
  // A perfect mirror is a delta distribution, so its value is represented by
  // sample_f rather than by a finite-area evaluation.
  return Vector3D();
}

Vector3D MirrorBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  reflect(wo, wi);
  *pdf = 1.0;
  double cosine = abs_cos_theta(*wi);
  if (cosine == 0.0) return Vector3D();
  return reflectance / cosine;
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
  // TODO: proj3-2, part 3
  // Compute Beckmann normal distribution function (NDF) here.
  // You will need the roughness alpha.
  
  return 1.0;
}

Vector3D MicrofacetBSDF::F(const Vector3D wi) {
  // TODO: proj3-2, part 3
  // Compute Fresnel term for reflection on dielectric-conductor interface.
  // You will need both eta and etaK, both of which are Vector3D.

  double cosTheta = cos_theta(wi);
  
  return Vector3D();
}

Vector3D MicrofacetBSDF::f(const Vector3D wo, const Vector3D wi) {
  // TODO: proj3-2, part 3
  // Implement microfacet model here.

  return Vector3D();
}

Vector3D MicrofacetBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  // TODO: proj3-2, part 3
  // *Importance* sample Beckmann normal distribution function (NDF) here.
  // Note: You should fill in the sampled direction *wi and the corresponding *pdf,
  //       and return the sampled BRDF value.



  *wi = cosineHemisphereSampler.get_sample(pdf);

  return MicrofacetBSDF::f(wo, *wi);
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
  *wi = Vector3D();
  *pdf = 0.0;
  if (!refract(wo, wi, ior)) return Vector3D();

  double cosine = abs_cos_theta(*wi);
  if (cosine == 0.0) return Vector3D();

  double eta = wo.z > 0.0 ? 1.0 / ior : ior;
  *pdf = 1.0;
  return transmittance * (eta * eta / cosine);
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
  // Smooth glass is a delta BSDF; its reflection/transmission is sampled below.
  return Vector3D();
}

Vector3D GlassBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  // Start with an invalid sample; total internal reflection is handled below.
  *wi = Vector3D();
  *pdf = 0.0;
  if (ior <= 0.0) return Vector3D();

  // eta is the incident IOR divided by the transmitted IOR.
  double eta = wo.z > 0.0 ? 1.0 / ior : ior;
  bool canRefract = refract(wo, wi, ior);
  double fresnel = 1.0;

  if (canRefract) {
    // Average the s- and p-polarized Fresnel reflectances.
    double cosThetaI = fabs(wo.z);
    double cosThetaT = fabs(wi->z);
    double rs = (eta * cosThetaI - cosThetaT) /
                (eta * cosThetaI + cosThetaT);
    double rp = (cosThetaI - eta * cosThetaT) /
                (cosThetaI + eta * cosThetaT);
    fresnel = clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
  }

  // Choose reflection with probability F; total internal reflection always reflects.
  if (!canRefract || fresnel >= 1.0 || random_uniform() < fresnel) {
    reflect(wo, wi);
    double cosine = abs_cos_theta(*wi);
    if (cosine == 0.0) return Vector3D();
    *pdf = canRefract ? fresnel : 1.0;
    // Include the branch probability so the integrator's division by pdf cancels it.
    return reflectance * (*pdf / cosine);
  }

  double cosine = abs_cos_theta(*wi);
  if (cosine == 0.0) return Vector3D();
  *pdf = 1.0 - fresnel;
  // Transmit with probability 1-F, including the radiance-mode eta-squared factor.
  return transmittance * (*pdf * eta * eta / cosine);
}

void GlassBSDF::render_debugger_node()
{
  if (ImGui::TreeNode(this, "Glass BSDF"))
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
  *wi = Vector3D();
  if (ior <= 0.0) return false;

  double eta = wo.z > 0.0 ? 1.0 / ior : ior;
  double cosThetaI = fabs(wo.z);
  double sin2ThetaT = eta * eta * sin_theta2(wo);
  if (sin2ThetaT >= 1.0) return false;

  double cosThetaT = sqrt(1.0 - sin2ThetaT);
  *wi = Vector3D(-eta * wo.x, -eta * wo.y,
                 wo.z > 0.0 ? -cosThetaT : cosThetaT);
  return true;

}

// PBR BSDF (UNREVIEWED CLAUDE CODE, ported from the OptiX branch) //

Vector3D PBRBSDF::f(const Vector3D wo, const Vector3D wi) {
  return base_color * ((1.0 - metallic) / PI);  // diffuse part only (CPU)
}

Vector3D PBRBSDF::sample_f(const Vector3D wo, Vector3D* wi, double* pdf) {
  *wi = sampler.get_sample(pdf);
  return f(wo, *wi);
}

void PBRBSDF::createGPU(GPUBSDF_t* bsdf) const {
  bsdf->type = PBR;
  bsdf->reflectance = base_color;
  bsdf->transmittance = Vector3D();
  bsdf->radiance = Vector3D();
  bsdf->ior = 1.f;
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

} // namespace CGL
