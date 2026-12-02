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

  // TODO:
  // Implement MirrorBSDF
  
  return Vector3D();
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

  // TODO:
  // Implement RefractionBSDF
  
  
  return Vector3D();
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

  // TODO:
  // Compute Fresnel coefficient and either reflect or refract based on it.

  // compute Fresnel coefficient and use it as the probability of reflection
  // - Fundamentals of Computer Graphics page 305


  return Vector3D();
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

  // TODO:
  // Implement reflection of wo about normal (0,0,1) and store result in wi.
  


}

bool BSDF::refract(const Vector3D wo, Vector3D* wi, double ior) {

  // TODO:
  // Use Snell's Law to refract wo surface and store result ray in wi.
  // Return false if refraction does not occur due to total internal reflection
  // and true otherwise. When dot(wo,n) is positive, then wo corresponds to a
  // ray entering the surface through vacuum.




  return true;

}

} // namespace CGL
