output "cluster_name" {
  description = "EKS cluster name."
  value       = module.eks.cluster_name
}

output "cluster_endpoint" {
  description = "EKS API server endpoint."
  value       = module.eks.cluster_endpoint
}

output "cluster_oidc_provider_arn" {
  description = "OIDC provider ARN for IRSA."
  value       = module.eks.oidc_provider_arn
}

output "vpc_id" {
  description = "VPC ID."
  value       = module.vpc.vpc_id
}

output "private_subnets" {
  description = "Private subnet IDs used by the node groups."
  value       = module.vpc.private_subnets
}

output "cpu_node_group" {
  description = "CPU managed node group name map."
  value       = module.eks.eks_managed_node_groups
}

output "namespace" {
  description = "Namespace that received the Helm release."
  value       = module.helm_release.namespace
}

output "configure_kubectl" {
  description = "Command to write a kubeconfig for this cluster."
  value       = "aws eks update-kubeconfig --name ${module.eks.cluster_name} --region ${var.aws_region}"
}
