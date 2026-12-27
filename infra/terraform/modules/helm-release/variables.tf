variable "namespace" {
  description = "Kubernetes namespace that will own the Helm release."
  type        = string
}

variable "release_name" {
  description = "Helm release name."
  type        = string
  default     = "llm-cost-router"
}

variable "chart_path" {
  description = "Filesystem path to the llm-cost-router Helm chart."
  type        = string
}

variable "values_files" {
  description = "Ordered list of Helm values files to merge."
  type        = list(string)
  default     = []
}

variable "set_values" {
  description = "Optional Helm --set overrides (name/value pairs)."
  type = list(object({
    name  = string
    value = string
    type  = optional(string)
  }))
  default = []
}

variable "timeout_seconds" {
  description = "Seconds to wait for the Helm release to become ready."
  type        = number
  default     = 600
}

variable "atomic" {
  description = "Roll back the release if install or upgrade fails."
  type        = bool
  default     = true
}

variable "labels" {
  description = "Labels applied to the managed namespace."
  type        = map(string)
  default     = {}
}
