variable "cluster_name" {
  description = "kind cluster name."
  type        = string
  default     = "llm-cost-router"
}

variable "node_image" {
  description = "Optional kind node image pin. Empty uses the provider default."
  type        = string
  default     = ""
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
  description = "Path to charts/llm-cost-router, relative to this environment or absolute."
  type        = string
  default     = "../../../../charts/llm-cost-router"
}

variable "values_file" {
  description = "Helm values overlay used for the local kind install."
  type        = string
  default     = "../../../../charts/llm-cost-router/values-kind.yaml"
}

variable "gateway_host_port" {
  description = "Host port mapped to the gateway NodePort."
  type        = number
  default     = 8000
}

variable "router_host_port" {
  description = "Host port mapped to the router-service NodePort."
  type        = number
  default     = 8001
}
