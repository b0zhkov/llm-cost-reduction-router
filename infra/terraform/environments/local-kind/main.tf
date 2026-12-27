locals {
  chart_path  = abspath(var.chart_path)
  values_file = abspath(var.values_file)
}

resource "kind_cluster" "this" {
  name           = var.cluster_name
  wait_for_ready = true
  node_image     = var.node_image != "" ? var.node_image : null

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"

    node {
      role = "control-plane"

      extra_port_mappings {
        container_port = 30080
        host_port      = var.gateway_host_port
        protocol       = "TCP"
      }

      extra_port_mappings {
        container_port = 30081
        host_port      = var.router_host_port
        protocol       = "TCP"
      }
    }
  }
}

provider "kubernetes" {
  host                   = kind_cluster.this.endpoint
  client_certificate     = kind_cluster.this.client_certificate
  client_key             = kind_cluster.this.client_key
  cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
}

provider "helm" {
  kubernetes = {
    host                   = kind_cluster.this.endpoint
    client_certificate     = kind_cluster.this.client_certificate
    client_key             = kind_cluster.this.client_key
    cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
  }
}

module "helm_release" {
  source = "../../modules/helm-release"

  namespace    = var.namespace
  release_name = var.release_name
  chart_path   = local.chart_path
  values_files = [local.values_file]
  labels = {
    environment = "local-kind"
  }

  depends_on = [kind_cluster.this]
}
