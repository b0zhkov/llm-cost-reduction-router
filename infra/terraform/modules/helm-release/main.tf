resource "kubernetes_namespace_v1" "this" {
  metadata {
    name = var.namespace
    labels = merge(
      {
        "app.kubernetes.io/name"       = "llm-cost-router"
        "app.kubernetes.io/managed-by" = "terraform"
      },
      var.labels,
    )
  }
}

resource "helm_release" "this" {
  name             = var.release_name
  chart            = var.chart_path
  namespace        = kubernetes_namespace_v1.this.metadata[0].name
  create_namespace = false
  wait             = true
  timeout          = var.timeout_seconds
  atomic           = var.atomic
  cleanup_on_fail  = true

  values = [for path in var.values_files : file(path)]

  set = [
    for item in var.set_values : {
      name  = item.name
      value = item.value
      type  = try(item.type, "auto")
    }
  ]

  depends_on = [kubernetes_namespace_v1.this]
}
