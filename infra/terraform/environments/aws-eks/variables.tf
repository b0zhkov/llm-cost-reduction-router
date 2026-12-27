variable "aws_region" {
  description = "AWS region for the VPC and EKS cluster."
  type        = string
  default     = "eu-central-1"
}

variable "cluster_name" {
  description = "EKS cluster name."
  type        = string
  default     = "llm-cost-router"
}

variable "kubernetes_version" {
  description = "EKS Kubernetes version."
  type        = string
  default     = "1.33"
}

variable "vpc_cidr" {
  description = "CIDR for the dedicated VPC."
  type        = string
  default     = "10.42.0.0/16"
}

variable "availability_zones" {
  description = "Availability zones used for public and private subnets."
  type        = list(string)
  default     = ["eu-central-1a", "eu-central-1b", "eu-central-1c"]
}

variable "cpu_instance_types" {
  description = "Instance types for the CPU node group that runs gateway, router-service, and Redis."
  type        = list(string)
  default     = ["m6i.large"]
}

variable "cpu_desired_size" {
  description = "Desired size of the CPU managed node group."
  type        = number
  default     = 2
}

variable "cpu_min_size" {
  description = "Minimum size of the CPU managed node group."
  type        = number
  default     = 2
}

variable "cpu_max_size" {
  description = "Maximum size of the CPU managed node group."
  type        = number
  default     = 6
}

variable "enable_gpu_node_group" {
  description = "Create an optional GPU node group tainted for local-llm / GPU training."
  type        = bool
  default     = false
}

variable "gpu_instance_types" {
  description = "Instance types for the optional GPU node group."
  type        = list(string)
  default     = ["g4dn.xlarge"]
}

variable "gpu_desired_size" {
  description = "Desired size of the GPU node group when enable_gpu_node_group is true."
  type        = number
  default     = 1
}

variable "namespace" {
  description = "Namespace for the Helm release."
  type        = string
  default     = "llm-router"
}

variable "release_name" {
  description = "Helm release name."
  type        = string
  default     = "llm-cost-router"
}

variable "chart_path" {
  description = "Path to charts/llm-cost-router."
  type        = string
  default     = "../../../../charts/llm-cost-router"
}

variable "values_file" {
  description = "Helm values overlay used for the EKS install."
  type        = string
  default     = "../../../../charts/llm-cost-router/values-prod.yaml"
}

variable "tags" {
  description = "Tags applied to VPC and EKS resources."
  type        = map(string)
  default = {
    Project   = "llm-cost-reduction-router"
    ManagedBy = "terraform"
  }
}
