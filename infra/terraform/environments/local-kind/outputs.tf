output "cluster_name" {
  description = "kind cluster name."
  value       = kind_cluster.this.name
}

output "kube_context" {
  description = "kubectl context for the kind cluster."
  value       = kind_cluster.this.context_name
}

output "kubeconfig" {
  description = "kubeconfig contents for the kind cluster."
  value       = kind_cluster.this.kubeconfig
  sensitive   = true
}

output "namespace" {
  description = "Namespace that received the Helm release."
  value       = module.helm_release.namespace
}

output "gateway_url" {
  description = "Host URL for the gateway NodePort mapping."
  value       = "http://127.0.0.1:${var.gateway_host_port}"
}

output "router_url" {
  description = "Host URL for the router-service NodePort mapping."
  value       = "http://127.0.0.1:${var.router_host_port}"
}
