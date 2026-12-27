output "namespace" {
  description = "Namespace that received the Helm release."
  value       = kubernetes_namespace_v1.this.metadata[0].name
}

output "release_name" {
  description = "Helm release name."
  value       = helm_release.this.name
}

output "release_status" {
  description = "Helm release status reported by the provider."
  value       = helm_release.this.status
}

output "chart_version" {
  description = "Installed chart version."
  value       = helm_release.this.metadata.version
}
